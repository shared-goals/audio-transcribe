//! Crash-safe file writes, hashing and advisory locking.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use fs4::fs_std::FileExt;
use sha2::{Digest, Sha256};

/// Write `content` through a temporary file in the same directory, then rename.
/// Milliseconds rounding for timestamps: half-to-even, like Python's `round`.
pub fn round3(value: f64) -> f64 {
    (value * 1000.0).round_ties_even() / 1000.0
}

pub fn atomic_write_text(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
        }
    }
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    let temporary = unique_temp(directory);
    let result = (|| -> Result<()> {
        let mut file =
            File::create(&temporary).with_context(|| format!("create {}", temporary.display()))?;
        file.write_all(content.as_bytes())?;
        file.flush()?;
        fs::rename(&temporary, path).with_context(|| format!("rename to {}", path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn unique_temp(directory: &Path) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    directory.join(format!(".at-{}-{}.tmp", std::process::id(), sequence))
}

/// SHA-256 of a file, streamed.
pub fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// SHA-256 of a string.
pub fn text_sha256(text: &str) -> String {
    let mut digest = Sha256::new();
    digest.update(text.as_bytes());
    format!("{:x}", digest.finalize())
}

/// Hold an exclusive advisory lock on `<path>.lock`, exactly like `util.file_lock`.
pub fn file_lock<T>(path: &Path, action: impl FnOnce() -> Result<T>) -> Result<T> {
    let lock_path = path.with_file_name(format!(
        "{}.lock",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("state")
    ));
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let handle = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&lock_path)
        .with_context(|| format!("open lock {}", lock_path.display()))?;
    handle.lock_exclusive()?;
    let result = action();
    let _ = FileExt::unlock(&handle);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_replaces_existing_file() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("nested/note.md");
        atomic_write_text(&path, "первый").expect("first write");
        atomic_write_text(&path, "второй").expect("second write");
        assert_eq!(fs::read_to_string(&path).expect("read"), "второй");
        let leftovers: Vec<_> = fs::read_dir(path.parent().expect("parent"))
            .expect("list")
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary files must not survive");
    }

    #[test]
    fn sha256_matches_known_digest() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("data.bin");
        fs::write(&path, "abc").expect("write");
        assert_eq!(
            file_sha256(&path).expect("hash"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(text_sha256("abc"), file_sha256(&path).expect("hash"));
    }
}
