//! Batch transcription CPU/priority coordination with the resident ASR service.
//!
//! `audio-transcribe process` runs heavy GigaAM/whisper transcription in the same machine as
//! the live service. In priority mode it takes a bounded batch slot, lowers its CPU priority,
//! caps ONNX/whisper threads to leave a reserve for live requests, and writes a lease JSON so
//! the service can report who is using the cores. `AUDIO_TRANSCRIBE_SCHEDULER=legacy` keeps
//! the previous unmanaged behavior (all cores, normal priority, no lease).

use anyhow::{bail, Context, Result};
use fs4::fs_std::FileExt;
use serde_json::json;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_NICE: i32 = 10;
const DEFAULT_MAX_CONCURRENT: usize = 1;
const DEFAULT_QUEUE_WAIT_S: u64 = 3600;

pub fn scheduler_legacy() -> bool {
    matches!(
        std::env::var("AUDIO_TRANSCRIBE_SCHEDULER")
            .unwrap_or_default()
            .as_str(),
        "legacy" | "off" | "0"
    )
}

pub fn cores() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(4)
}

/// Thread budget for one batch job: all cores minus a reserve for live work, or an explicit
/// `AUDIO_BATCH_THREADS` override. `AUDIO_BATCH_RESERVE_CORES` defaults to max(2, cores / 4).
pub fn computed_threads(
    cores: usize,
    override_threads: Option<usize>,
    reserve: Option<usize>,
) -> usize {
    if let Some(value) = override_threads.filter(|value| *value > 0) {
        return value.min(cores.max(1)).max(1);
    }
    let reserve = reserve
        .filter(|value| *value > 0)
        .unwrap_or_else(|| (cores / 4).max(2));
    cores.saturating_sub(reserve).max(1)
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
}

#[derive(Clone, Debug)]
struct BatchOptions {
    legacy: bool,
    cores: usize,
    threads: usize,
    nice: i32,
    max_concurrent: usize,
    queue_wait: Duration,
    lease_dir: PathBuf,
}

impl BatchOptions {
    fn from_env() -> Result<Self> {
        let legacy = scheduler_legacy();
        let cores = cores();
        let threads = if legacy {
            cores
        } else {
            computed_threads(
                cores,
                env_usize("AUDIO_BATCH_THREADS"),
                env_usize("AUDIO_BATCH_RESERVE_CORES"),
            )
        };
        let nice = if legacy {
            0
        } else {
            std::env::var("AUDIO_BATCH_NICE")
                .ok()
                .and_then(|value| value.trim().parse::<i32>().ok())
                .unwrap_or(DEFAULT_NICE)
                .clamp(0, 19)
        };
        let max_concurrent = env_usize("AUDIO_BATCH_MAX_CONCURRENT")
            .unwrap_or(DEFAULT_MAX_CONCURRENT)
            .max(1);
        let queue_wait = Duration::from_secs(
            std::env::var("AUDIO_BATCH_QUEUE_WAIT_S")
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .unwrap_or(DEFAULT_QUEUE_WAIT_S),
        );
        let lease_dir = std::env::var_os("AUDIO_TRANSCRIBE_LEASE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::stats::default_state_dir().join("leases"));
        Ok(Self {
            legacy,
            cores,
            threads,
            nice,
            max_concurrent,
            queue_wait,
            lease_dir,
        })
    }
}

pub struct BatchLease {
    lease_file: Option<PathBuf>,
    _slot_lock: Option<File>,
    pub legacy: bool,
    pub slot: usize,
    pub slots: usize,
    pub threads: usize,
    pub cores: usize,
    pub nice: i32,
}

impl Drop for BatchLease {
    fn drop(&mut self) {
        if let Some(path) = self.lease_file.take() {
            let _ = fs::remove_file(path);
        }
    }
}

impl BatchLease {
    pub fn acquire(input: &Path) -> Result<Self> {
        let options = BatchOptions::from_env()?;
        let lease = Self::acquire_with(input, &options)?;
        if !options.legacy {
            apply_runtime(&options);
            eprintln!(
                "batch scheduler: slot {}/{}, threads {}/{}, nice {}, lease {}",
                lease.slot + 1,
                lease.slots,
                lease.threads,
                lease.cores,
                lease.nice,
                options.lease_dir.display()
            );
        }
        Ok(lease)
    }

    fn acquire_with(input: &Path, options: &BatchOptions) -> Result<Self> {
        if options.legacy {
            return Ok(Self {
                lease_file: None,
                _slot_lock: None,
                legacy: true,
                slot: 0,
                slots: 1,
                threads: options.cores,
                cores: options.cores,
                nice: 0,
            });
        }
        fs::create_dir_all(&options.lease_dir)
            .with_context(|| format!("create lease dir {}", options.lease_dir.display()))?;
        let started = Instant::now();
        let mut warned = false;
        let (slot, slot_lock) = loop {
            let mut acquired = None;
            for slot in 0..options.max_concurrent {
                let path = options.lease_dir.join(format!("slot-{slot}.lock"));
                let file = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .open(&path)
                    .with_context(|| format!("open batch lock {}", path.display()))?;
                if FileExt::try_lock_exclusive(&file)? {
                    acquired = Some((slot, file));
                    break;
                }
            }
            if let Some(found) = acquired {
                break found;
            }
            if started.elapsed() >= options.queue_wait {
                bail!(
                    "batch queue wait exceeded {}s (all {} slot(s) busy)",
                    options.queue_wait.as_secs(),
                    options.max_concurrent
                );
            }
            if !warned {
                eprintln!(
                    "batch scheduler: all {} slot(s) busy, waiting (queue wait {}s)",
                    options.max_concurrent,
                    options.queue_wait.as_secs()
                );
                warned = true;
            }
            std::thread::sleep(Duration::from_millis(250));
        };
        let pid = std::process::id();
        let lease_file = options.lease_dir.join(format!("batch-{pid}.json"));
        let started_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_millis() as u64)
            .unwrap_or(0);
        let payload = json!({
            "schema": 1,
            "pid": pid,
            "input": input.display().to_string(),
            "slot": slot,
            "slots": options.max_concurrent,
            "threads": options.threads,
            "cores": options.cores,
            "nice": options.nice,
            "started_ms": started_ms,
        });
        let temp = options.lease_dir.join(format!("batch-{pid}.json.tmp"));
        fs::write(&temp, serde_json::to_vec_pretty(&payload)?)
            .with_context(|| format!("write batch lease {}", temp.display()))?;
        fs::rename(&temp, &lease_file)
            .with_context(|| format!("publish batch lease {}", lease_file.display()))?;
        Ok(Self {
            lease_file: Some(lease_file),
            _slot_lock: Some(slot_lock),
            legacy: false,
            slot,
            slots: options.max_concurrent,
            threads: options.threads,
            cores: options.cores,
            nice: options.nice,
        })
    }
}

fn apply_runtime(options: &BatchOptions) {
    if options.nice > 0 {
        // Raising our own nice value is allowed without root and is inherited by children.
        let rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, options.nice) };
        if rc != 0 {
            eprintln!(
                "batch scheduler: could not lower priority: {}",
                std::io::Error::last_os_error()
            );
        }
    }
    let threads = options.threads.to_string();
    for key in [
        "AUDIO_TRANSCRIBE_THREADS",
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ] {
        std::env::set_var(key, &threads);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_budget_leaves_a_reserve_for_live_requests() {
        assert_eq!(computed_threads(18, None, None), 14);
        assert_eq!(computed_threads(8, None, None), 6);
        assert_eq!(computed_threads(4, None, None), 2);
        assert_eq!(computed_threads(18, Some(4), None), 4);
        assert_eq!(computed_threads(18, Some(999), None), 18);
        assert_eq!(computed_threads(18, None, Some(2)), 16);
    }

    #[test]
    fn batch_lease_is_written_and_removed_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let opts = BatchOptions {
            legacy: false,
            cores: 18,
            threads: 14,
            nice: 10,
            max_concurrent: 1,
            queue_wait: Duration::from_secs(1),
            lease_dir: dir.path().to_path_buf(),
        };
        let input = dir.path().join("meeting.opus");
        let lease = BatchLease::acquire_with(&input, &opts).unwrap();
        assert_eq!(lease.slot, 0);
        assert_eq!(lease.threads, 14);
        let file = dir
            .path()
            .join(format!("batch-{}.json", std::process::id()));
        assert!(file.exists());
        let value: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(value["threads"], 14);
        assert_eq!(value["nice"], 10);
        drop(lease);
        assert!(!file.exists());
    }

    #[test]
    fn legacy_lease_does_not_touch_disk() {
        let dir = tempfile::tempdir().unwrap();
        let opts = BatchOptions {
            legacy: true,
            cores: 18,
            threads: 18,
            nice: 0,
            max_concurrent: 1,
            queue_wait: Duration::from_secs(1),
            lease_dir: dir.path().to_path_buf(),
        };
        let lease = BatchLease::acquire_with(Path::new("/tmp/a.opus"), &opts).unwrap();
        assert!(lease.legacy);
        assert!(!dir.path().join("slot-0.lock").exists());
    }
}
