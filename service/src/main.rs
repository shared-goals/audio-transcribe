//! HTTP front for the resident audio-transcribe ASR worker (issue #4).
//!
//! The service owns HTTP, the request queue, timeouts and the worker lifecycle;
//! ASR itself lives in `python -m audio_transcribe.asr_worker`, reached over a
//! Unix socket with JSON lines. `POST /v1/audio/transcriptions` keeps the
//! OpenAI-compatible shape (file, model, language, prompt, response_format) so a
//! client can switch to it by configuration only.
//!
//! Configuration comes from the environment:
//!   ASR_BIND           bind address, default 127.0.0.1:8765
//!   ASR_SOCKET         worker socket, default $HOME/.audio-transcribe/asr.sock
//!   ASR_TOKEN_FILE     file with the bearer token (0600); unset = no auth
//!   ASR_WORKER_CMD     worker command, default "python3 -m audio_transcribe.asr_worker"
//!   ASR_TONE_MODEL_DIR T-one model directory; unset = no degraded fallback
//!   ASR_TONE_PROMPT    "1" feeds the T-one text to the final pass as initial_prompt
//!   ASR_WHISPER_MODEL  default "large-v3"
//!   ASR_LANGUAGE       language used when the request omits it, default "ru"
//!   ASR_TIMEOUT_S      per-request timeout including live queue wait, default 60
//!   ASR_LIVE_WORKERS   parallel live workers, default 2 (legacy mode forces 1)
//!   ASR_QUEUE_MAX      max requests waiting for a live worker, default 8
//!   ASR_QUEUE_WAIT_MS  max live queue wait before an early 429, default 8000
//!   AUDIO_TRANSCRIBE_SCHEDULER  "legacy" restores one worker and no queue rejection
//!   AUDIO_TRANSCRIBE_LEASE_DIR  batch lease directory, default $HOME/.audio-transcribe/leases
//!   ASR_LOG_FILE       JSON-lines event log, default $HOME/.audio-transcribe/asr-events.jsonl
//!   ASR_LOG_MAX_BYTES  rotate above this size, default 4194304
//!   ASR_LOG_KEEP       rotated files kept next to the current one, default 5

use std::env;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Semaphore};
use tokio::time::timeout;

const MAX_UPLOAD_BYTES: usize = 30 * 1024 * 1024;

struct Config {
    bind: String,
    socket: PathBuf,
    token: Option<String>,
    worker_cmd: Vec<String>,
    whisper_model: String,
    timeout: Duration,
    scheduler_legacy: bool,
    live_workers: usize,
    queue_max: usize,
    queue_wait: Duration,
    lease_dir: PathBuf,
    log_file: PathBuf,
    log_max_bytes: u64,
    log_keep: u32,
}

impl Config {
    fn worker_socket(&self, slot: usize) -> PathBuf {
        if self.live_workers <= 1 {
            return self.socket.clone();
        }
        let mut name = self.socket.clone().into_os_string();
        name.push(format!(".{slot}"));
        PathBuf::from(name)
    }
}

/// Bounded JSON-lines event log: one line per request and lifecycle event,
/// rotated by size so the service can never fill the disk. The analyzer in
/// `scripts/asr_log_review.py` reads these files; the launchd stdio files keep
/// only startup lines, because per-request output does not go there.
struct Logger {
    path: PathBuf,
    max_bytes: u64,
    keep: u32,
    lock: std::sync::Mutex<()>,
}

impl Logger {
    fn new(path: PathBuf, max_bytes: u64, keep: u32) -> Self {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        Self {
            path,
            max_bytes: max_bytes.max(1024),
            keep: keep.max(1),
            lock: std::sync::Mutex::new(()),
        }
    }

    fn write(&self, event: &str, mut fields: Value) {
        let _guard = match self.lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        fields["ts"] = json!(now_ms());
        fields["event"] = json!(event);
        let mut line = fields.to_string();
        line.push('\n');
        self.rotate_if_needed();
        use std::io::Write;
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            Ok(mut file) => {
                let _ = file.write_all(line.as_bytes());
            }
            Err(error) => eprintln!("asr log {}: {error}", self.path.display()),
        }
    }

    fn rotate_if_needed(&self) {
        let size = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if size < self.max_bytes {
            return;
        }
        for index in (1..self.keep).rev() {
            let from = self.numbered(index);
            let to = self.numbered(index + 1);
            let _ = std::fs::rename(&from, &to);
        }
        let _ = std::fs::rename(&self.path, self.numbered(1));
        for index in (1..=self.keep).rev() {
            if index > self.keep {
                continue;
            }
            let _ = std::fs::remove_file(self.numbered(index + 1));
        }
    }

    fn numbered(&self, index: u32) -> PathBuf {
        let mut name = self.path.clone().into_os_string();
        name.push(format!(".{index}"));
        PathBuf::from(name)
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct Conn {
    _child: Child,
    pid: Option<u32>,
    read: BufReader<OwnedReadHalf>,
    write: OwnedWriteHalf,
    next_id: u64,
}

struct App {
    cfg: Arc<Config>,
    workers: Vec<Mutex<Option<Conn>>>,
    available_slots: std::sync::Mutex<Vec<usize>>,
    permits: Arc<Semaphore>,
    queue_depth: AtomicUsize,
    counter: AtomicU64,
    log: Arc<Logger>,
    /// Engine name reported by the last successful worker reply, for `/health`.
    last_engine: std::sync::Mutex<Option<String>>,
}

#[derive(Clone, Default)]
struct RequestTrace {
    scheduler: &'static str,
    priority: &'static str,
    workers: usize,
    queue_depth: usize,
    queue_wait_ms: u64,
    batch: Value,
    decision: String,
}

struct QueueGuard<'a> {
    app: &'a App,
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        self.app.queue_depth.fetch_sub(1, Ordering::SeqCst);
    }
}

struct SlotLease<'a> {
    app: &'a App,
    slot: usize,
}

impl Drop for SlotLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut slots) = self.app.available_slots.lock() {
            slots.push(self.slot);
        }
    }
}

fn batch_pid_alive(pid: i64) -> bool {
    if pid <= 0 || pid > i32::MAX as i64 {
        return false;
    }
    let rc = unsafe { libc::kill(pid as i32, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Active batch leases written by `audio-transcribe process`. A dead pid is ignored.
fn active_batch_leases(dir: &Path) -> Value {
    let mut leases: Vec<Value> = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Value::Array(leases);
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !(name.starts_with("batch-") && name.ends_with(".json")) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let Ok(mut value) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let pid = value.get("pid").and_then(Value::as_i64).unwrap_or(0);
        if !batch_pid_alive(pid) {
            continue;
        }
        if let Some(object) = value.as_object_mut() {
            object.insert("lease".into(), json!(name.to_string()));
        }
        leases.push(value);
    }
    leases.sort_by_key(|value| value.get("pid").and_then(Value::as_i64).unwrap_or(0));
    Value::Array(leases)
}

fn worker_kind(worker_cmd: &[String]) -> &'static str {
    let joined = worker_cmd.join(" ");
    if joined.contains("asr-worker") {
        "rust"
    } else if joined.contains("audio_transcribe.asr_worker") {
        "python"
    } else {
        "custom"
    }
}

/// Upload staging directory that removes itself: a dropped handler must not leave
/// chunk audio behind in the system temp directory.
struct TempDir(PathBuf);

impl TempDir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Whether the worker's reply belongs to the request with this id.
fn answers(id: u64, value: &Value) -> bool {
    value.get("id").and_then(Value::as_u64) == Some(id)
}

/// Marks the chunk as unwanted once the client that asked for it goes away.
///
/// Without it a hung-up chunk still occupies the single serialized worker, and the next live
/// request — which has its own 10 s client limit — gives up too: the queue feeds itself.
struct Abandoned(Arc<std::sync::atomic::AtomicBool>);

impl Drop for Abandoned {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Hands one exchange to its own task, so dropping the caller cannot leave a half-read
/// reply behind.
fn run_detached(
    app: Arc<App>,
    payload: Value,
    staging: TempDir,
    abandoned: Arc<std::sync::atomic::AtomicBool>,
    audio_bytes: usize,
    language: String,
    started: std::time::Instant,
) -> tokio::task::JoinHandle<Result<Value, String>> {
    tokio::spawn(async move {
        let _staging = staging;
        let (result, trace) = app.request(payload, abandoned, started).await;
        log_transcribe(
            &app,
            result.as_ref(),
            audio_bytes,
            &language,
            started,
            &trace,
        );
        result
    })
}

/// Writes the `transcribe` event for one chunk, including the scheduler decision.
///
/// Called from the detached exchange task rather than the handler: a chunk computed for a
/// client that already hung up still has to appear in the log, otherwise the failure the log
/// exists to expose looks like silence again.
fn log_transcribe(
    app: &App,
    result: Result<&Value, &String>,
    audio_bytes: usize,
    language: &str,
    started: std::time::Instant,
    trace: &RequestTrace,
) {
    let duration_ms = started.elapsed().as_millis() as u64;
    let scheduler = json!({
        "mode": trace.scheduler,
        "priority": trace.priority,
        "workers": trace.workers,
        "queue_depth": trace.queue_depth,
        "queue_wait_ms": trace.queue_wait_ms,
        "batch": trace.batch,
        "decision": trace.decision,
    });
    let event = match result {
        Ok(value) => json!({
            "ok": true,
            "degraded": value.get("degraded").and_then(Value::as_bool).unwrap_or(false),
            "engine": value.get("engine").cloned().unwrap_or(Value::Null),
            "audio_bytes": audio_bytes,
            "duration_ms": duration_ms,
            "language": language,
            "chars": value.get("text").and_then(Value::as_str).unwrap_or_default().chars().count(),
            "timings_ms": value.get("timings_ms").cloned().unwrap_or(Value::Null),
            "tone_error": value.get("tone_error").cloned().unwrap_or(Value::Null),
            "scheduler": scheduler,
        }),
        Err(message) => json!({
            "ok": false,
            "audio_bytes": audio_bytes,
            "duration_ms": duration_ms,
            "language": language,
            "error": message,
            "scheduler": scheduler,
        }),
    };
    app.log.write("transcribe", event);
}

fn env_or(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.to_string())
}

fn load_config() -> Result<Config, String> {
    let home = env::var("HOME").map_err(|_| "HOME is not set".to_string())?;
    let token = match env::var("ASR_TOKEN_FILE") {
        Ok(path) if !path.trim().is_empty() => {
            let raw = std::fs::read_to_string(&path)
                .map_err(|e| format!("read ASR_TOKEN_FILE {path}: {e}"))?;
            let trimmed = raw.trim().to_string();
            if trimmed.is_empty() {
                return Err(format!("ASR_TOKEN_FILE {path} is empty"));
            }
            Some(trimmed)
        }
        _ => None,
    };
    let worker_cmd = env_or("ASR_WORKER_CMD", "python3 -m audio_transcribe.asr_worker")
        .split_whitespace()
        .map(str::to_string)
        .collect::<Vec<_>>();
    if worker_cmd.is_empty() {
        return Err("ASR_WORKER_CMD is empty".to_string());
    }
    let scheduler_legacy = matches!(
        env_or("AUDIO_TRANSCRIBE_SCHEDULER", "priority").as_str(),
        "legacy" | "off" | "0"
    );
    let live_workers = if scheduler_legacy {
        1
    } else {
        env_or("ASR_LIVE_WORKERS", "2")
            .parse::<usize>()
            .map_err(|e| format!("ASR_LIVE_WORKERS: {e}"))?
            .clamp(1, 16)
    };
    let state_dir = env::var_os("AUDIO_TRANSCRIBE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&home).join(".audio-transcribe"));
    Ok(Config {
        bind: env_or("ASR_BIND", "127.0.0.1:8765"),
        socket: PathBuf::from(env_or(
            "ASR_SOCKET",
            &state_dir.join("asr.sock").display().to_string(),
        )),
        token,
        worker_cmd,
        whisper_model: env_or("ASR_WHISPER_MODEL", "large-v3"),
        timeout: Duration::from_secs(
            env_or("ASR_TIMEOUT_S", "60")
                .parse()
                .map_err(|e| format!("ASR_TIMEOUT_S: {e}"))?,
        ),
        scheduler_legacy,
        live_workers,
        queue_max: env_or("ASR_QUEUE_MAX", "8")
            .parse()
            .map_err(|e| format!("ASR_QUEUE_MAX: {e}"))?,
        queue_wait: Duration::from_millis(
            env_or("ASR_QUEUE_WAIT_MS", "8000")
                .parse()
                .map_err(|e| format!("ASR_QUEUE_WAIT_MS: {e}"))?,
        ),
        lease_dir: PathBuf::from(env_or(
            "AUDIO_TRANSCRIBE_LEASE_DIR",
            &state_dir.join("leases").display().to_string(),
        )),
        log_file: PathBuf::from(env_or(
            "ASR_LOG_FILE",
            &state_dir.join("asr-events.jsonl").display().to_string(),
        )),
        log_max_bytes: env_or("ASR_LOG_MAX_BYTES", "4194304")
            .parse()
            .map_err(|e| format!("ASR_LOG_MAX_BYTES: {e}"))?,
        log_keep: env_or("ASR_LOG_KEEP", "5")
            .parse()
            .map_err(|e| format!("ASR_LOG_KEEP: {e}"))?,
    })
}

fn authorized(cfg: &Config, headers: &HeaderMap) -> bool {
    let Some(expected) = cfg.token.as_deref() else {
        return true;
    };
    headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(|got| got.trim() == expected)
        .unwrap_or(false)
}

async fn spawn_worker(cfg: &Config, slot: usize) -> Result<Conn, String> {
    let socket = cfg.worker_socket(slot);
    let mut command = Command::new(&cfg.worker_cmd[0]);
    command.args(&cfg.worker_cmd[1..]);
    command.arg("--socket").arg(&socket);
    command.arg("--whisper-model").arg(&cfg.whisper_model);
    command.stdin(Stdio::null());
    // Per-request worker output goes to the JSONL event log, not to launchd's
    // stdio files, so those files cannot grow with traffic.
    command.stdout(Stdio::null());
    command.stderr(Stdio::null());
    command.kill_on_drop(true);
    if let Some(parent) = socket.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    eprintln!("starting ASR worker on {} (slot {slot})", socket.display());
    let child = command
        .spawn()
        .map_err(|e| format!("spawn ASR worker {:?}: {e}", cfg.worker_cmd))?;
    let pid = child.id();
    let mut last_error = String::new();
    for _ in 0..150 {
        match UnixStream::connect(&socket).await {
            Ok(stream) => {
                let (read, write) = stream.into_split();
                return Ok(Conn {
                    _child: child,
                    pid,
                    read: BufReader::new(read),
                    write,
                    next_id: 1,
                });
            }
            Err(error) => {
                last_error = error.to_string();
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
    Err(format!(
        "ASR worker did not open {}: {last_error}",
        socket.display()
    ))
}

impl App {
    /// Send one request to a pooled live worker, with a bounded priority queue.
    ///
    /// In priority mode (the default) the queue wait is bounded and counted in the request
    /// deadline; overflow returns an early `busy:` error instead of hanging for the full timeout.
    /// `AUDIO_TRANSCRIBE_SCHEDULER=legacy` keeps the old single-worker blocking behavior.
    async fn request(
        &self,
        mut payload: Value,
        abandoned: Arc<std::sync::atomic::AtomicBool>,
        arrival: std::time::Instant,
    ) -> (Result<Value, String>, RequestTrace) {
        let mode = if self.cfg.scheduler_legacy {
            "legacy"
        } else {
            "priority"
        };
        let mut trace = RequestTrace {
            scheduler: mode,
            priority: "live",
            workers: self.cfg.live_workers,
            queue_depth: 0,
            queue_wait_ms: 0,
            batch: active_batch_leases(&self.cfg.lease_dir),
            decision: "admitted".to_string(),
        };
        if abandoned.load(Ordering::Relaxed) {
            trace.decision = "abandoned_before_start".to_string();
            return (
                Err("client gave up before the chunk started".to_string()),
                trace,
            );
        }
        let queue_started = std::time::Instant::now();
        let permit = if let Ok(permit) = self.permits.clone().try_acquire_owned() {
            trace.queue_depth = self.queue_depth.load(Ordering::SeqCst);
            permit
        } else {
            let queue_depth = self.queue_depth.fetch_add(1, Ordering::SeqCst) + 1;
            trace.queue_depth = queue_depth;
            let queue_guard = QueueGuard { app: self };
            if !self.cfg.scheduler_legacy && queue_depth > self.cfg.queue_max {
                trace.queue_wait_ms = queue_started.elapsed().as_millis() as u64;
                trace.decision = "rejected_queue_full".to_string();
                drop(queue_guard);
                self.log.write(
                    "queue_reject",
                    json!({
                        "reason": "queue_full",
                        "queued": queue_depth,
                        "max": self.cfg.queue_max,
                        "workers": self.cfg.live_workers,
                        "batch": trace.batch,
                    }),
                );
                let message = format!(
                    "busy: live queue full (queued={}, max={}, workers={}, batch={})",
                    queue_depth, self.cfg.queue_max, self.cfg.live_workers, trace.batch
                );
                return (Err(message), trace);
            }
            let permit = if self.cfg.scheduler_legacy {
                match self.permits.clone().acquire_owned().await {
                    Ok(permit) => permit,
                    Err(_) => {
                        trace.decision = "rejected_closed".to_string();
                        drop(queue_guard);
                        return (Err("busy: scheduler closed".to_string()), trace);
                    }
                }
            } else {
                match timeout(self.cfg.queue_wait, self.permits.clone().acquire_owned()).await {
                    Ok(Ok(permit)) => permit,
                    Ok(Err(_)) => {
                        trace.decision = "rejected_closed".to_string();
                        drop(queue_guard);
                        return (Err("busy: scheduler closed".to_string()), trace);
                    }
                    Err(_) => {
                        trace.queue_wait_ms = queue_started.elapsed().as_millis() as u64;
                        trace.decision = "rejected_queue_wait".to_string();
                        drop(queue_guard);
                        self.log.write(
                            "queue_reject",
                            json!({
                                "reason": "queue_wait",
                                "wait_ms": trace.queue_wait_ms,
                                "queued": queue_depth,
                                "max": self.cfg.queue_max,
                                "workers": self.cfg.live_workers,
                                "batch": trace.batch,
                            }),
                        );
                        let message = format!(
                            "busy: live queue wait exceeded {} ms (queued={}, max={}, workers={}, batch={})",
                            self.cfg.queue_wait.as_millis(),
                            queue_depth,
                            self.cfg.queue_max,
                            self.cfg.live_workers,
                            trace.batch
                        );
                        return (Err(message), trace);
                    }
                }
            };
            drop(queue_guard);
            permit
        };
        trace.queue_wait_ms = queue_started.elapsed().as_millis() as u64;
        if abandoned.load(Ordering::Relaxed) {
            drop(permit);
            trace.decision = "abandoned_after_wait".to_string();
            return (
                Err("client gave up before the chunk started".to_string()),
                trace,
            );
        }
        let remaining = if self.cfg.scheduler_legacy {
            self.cfg.timeout
        } else {
            let elapsed = arrival.elapsed();
            if elapsed >= self.cfg.timeout {
                drop(permit);
                trace.decision = "rejected_deadline".to_string();
                self.log.write(
                    "queue_reject",
                    json!({
                        "reason": "deadline",
                        "wait_ms": trace.queue_wait_ms,
                        "timeout_s": self.cfg.timeout.as_secs(),
                        "batch": trace.batch,
                    }),
                );
                let message = format!(
                    "busy: live deadline {}s exhausted after queue wait {} ms (workers={}, batch={})",
                    self.cfg.timeout.as_secs(),
                    trace.queue_wait_ms,
                    self.cfg.live_workers,
                    trace.batch
                );
                return (Err(message), trace);
            }
            self.cfg.timeout.saturating_sub(elapsed)
        };
        let slot = match self
            .available_slots
            .lock()
            .ok()
            .and_then(|mut slots| slots.pop())
        {
            Some(slot) => slot,
            None => {
                drop(permit);
                trace.decision = "rejected_no_slot".to_string();
                return (
                    Err("busy: no live worker slot available".to_string()),
                    trace,
                );
            }
        };
        let _slot_lease = SlotLease { app: self, slot };
        let mut guard = self.workers[slot].lock().await;
        if abandoned.load(Ordering::Relaxed) {
            trace.decision = "abandoned_before_start".to_string();
            return (
                Err("client gave up before the chunk started".to_string()),
                trace,
            );
        }
        if guard.is_none() {
            let started = timeout(remaining, spawn_worker(&self.cfg, slot)).await;
            let spawned = match started {
                Ok(spawned) => spawned,
                Err(_) => Err(format!(
                    "worker did not start within {:.1}s",
                    remaining.as_secs_f64()
                )),
            };
            match spawned {
                Ok(conn) => {
                    self.log.write(
                        "worker_start",
                        json!({
                            "socket": self.cfg.worker_socket(slot).display().to_string(),
                            "slot": slot,
                            "pid": conn.pid,
                        }),
                    );
                    *guard = Some(conn);
                }
                Err(error) => {
                    self.log
                        .write("worker_start_failed", json!({"error": error, "slot": slot}));
                    trace.decision = "worker_start_failed".to_string();
                    return (Err(error), trace);
                }
            }
        }
        let conn = guard.as_mut().expect("worker connection");
        let id = conn.next_id;
        conn.next_id += 1;
        payload["id"] = json!(id);
        let mut line = match serde_json::to_vec(&payload) {
            Ok(line) => line,
            Err(error) => {
                trace.decision = "encode_error".to_string();
                return (Err(error.to_string()), trace);
            }
        };
        line.push(b'\n');
        let exchange_budget = if self.cfg.scheduler_legacy {
            self.cfg.timeout
        } else {
            let left = self.cfg.timeout.saturating_sub(arrival.elapsed());
            if left.is_zero() {
                trace.decision = "rejected_deadline".to_string();
                let message = format!(
                    "busy: live deadline {}s exhausted before worker exchange (queue wait {} ms, batch={})",
                    self.cfg.timeout.as_secs(),
                    trace.queue_wait_ms,
                    trace.batch
                );
                return (Err(message), trace);
            }
            left
        };
        let exchange = async {
            conn.write.write_all(&line).await?;
            conn.write.flush().await?;
            let mut buf = String::new();
            conn.read.read_line(&mut buf).await?;
            Ok::<String, std::io::Error>(buf)
        };
        match timeout(exchange_budget, exchange).await {
            Ok(Ok(buf)) if !buf.trim().is_empty() => {
                let value: Value = match serde_json::from_str(buf.trim()) {
                    Ok(value) => value,
                    Err(error) => {
                        // The line was consumed, but keep the invariant single-shaped: a reply
                        // we cannot read is no better than a mismatched one.
                        *guard = None;
                        self.log.write(
                            "worker_dropped",
                            json!({"reason": format!("unreadable reply: {error}"), "slot": slot}),
                        );
                        trace.decision = "worker_invalid_reply".to_string();
                        return (Err(format!("worker returned invalid json: {error}")), trace);
                    }
                };
                if !answers(id, &value) {
                    // A stale reply is worse than none: it would ship the previous chunk's
                    // text. Drop the worker so the next request starts on a clean pipe.
                    *guard = None;
                    self.log.write(
                        "worker_dropped",
                        json!({"reason": "reply id mismatch", "slot": slot}),
                    );
                    trace.decision = "worker_id_mismatch".to_string();
                    return (
                        Err("worker answered a different request".to_string()),
                        trace,
                    );
                }
                if value.get("ok").and_then(Value::as_bool) == Some(true) {
                    if let Some(engine) = value.get("engine").and_then(Value::as_str) {
                        if let Ok(mut slot) = self.last_engine.lock() {
                            *slot = Some(engine.to_string());
                        }
                    }
                    trace.decision = "served".to_string();
                    (Ok(value), trace)
                } else {
                    trace.decision = "worker_error".to_string();
                    (
                        Err(value
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("worker failed")
                            .to_string()),
                        trace,
                    )
                }
            }
            Ok(Ok(_)) => {
                *guard = None;
                self.log.write(
                    "worker_dropped",
                    json!({"reason": "closed the connection", "slot": slot}),
                );
                trace.decision = "worker_closed".to_string();
                (Err("worker closed the connection".to_string()), trace)
            }
            Ok(Err(error)) => {
                *guard = None;
                self.log.write(
                    "worker_dropped",
                    json!({"reason": format!("io error: {error}"), "slot": slot}),
                );
                trace.decision = "worker_io_error".to_string();
                (Err(format!("worker io error: {error}")), trace)
            }
            Err(_) => {
                // shortcut: a timed-out worker is killed and respawned instead of
                // cancelled in place; cheaper than thread-level cancellation.
                *guard = None;
                self.log
                    .write("worker_dropped", json!({"reason": "timeout", "slot": slot}));
                trace.decision = "timeout".to_string();
                let message = if self.cfg.scheduler_legacy {
                    format!(
                        "transcription timed out after {}s",
                        self.cfg.timeout.as_secs()
                    )
                } else {
                    format!(
                        "busy: live request timed out after {:.1}s (queue wait {} ms, batch={})",
                        exchange_budget.as_secs_f64(),
                        trace.queue_wait_ms,
                        trace.batch
                    )
                };
                (Err(message), trace)
            }
        }
    }
}

async fn health(State(app): State<Arc<App>>) -> Response {
    // A probe must not wait behind a queued chunk: a busy service is not a dead one.
    let available = app.permits.available_permits();
    let any_alive = app.workers.iter().any(|slot| match slot.try_lock() {
        Ok(guard) => guard.is_some(),
        Err(_) => true,
    });
    let worker = if available == 0 {
        "busy"
    } else if any_alive {
        "ready"
    } else {
        "idle"
    };
    let engine = app.last_engine.lock().ok().and_then(|slot| slot.clone());
    Json(json!({
        "ok": true,
        "worker": worker,
        "model": app.cfg.whisper_model,
        "tone_model": null,
        "version": env!("CARGO_PKG_VERSION"),
        "worker_kind": worker_kind(&app.cfg.worker_cmd),
        "worker_cmd": app.cfg.worker_cmd.join(" "),
        "engine": engine,
        "scheduler": if app.cfg.scheduler_legacy { "legacy" } else { "priority" },
        "live_workers": app.cfg.live_workers,
        "available_workers": available,
        "queue_max": app.cfg.queue_max,
        "queue_depth": app.queue_depth.load(Ordering::SeqCst),
        "batch_leases": active_batch_leases(&app.cfg.lease_dir),
    }))
    .into_response()
}

fn extension_for(file_name: Option<&str>, content_type: Option<&str>) -> String {
    if let Some(name) = file_name {
        if let Some(ext) = Path::new(name).extension().and_then(|e| e.to_str()) {
            if !ext.is_empty() && ext.len() <= 8 {
                return ext.to_lowercase();
            }
        }
    }
    match content_type.unwrap_or("").split(';').next().unwrap_or("") {
        "audio/webm" => "webm",
        "audio/ogg" | "audio/opus" => "ogg",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "m4a",
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/flac" => "flac",
        _ => "bin",
    }
    .to_string()
}

async fn transcribe(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    if !authorized(&app.cfg, &headers) {
        app.log
            .write("unauthorized", json!({"path": "/v1/audio/transcriptions"}));
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"message": "missing or invalid bearer token"}})),
        )
            .into_response();
    }

    let mut audio: Option<(String, Bytes)> = None;
    let mut language = env_or("ASR_LANGUAGE", "ru");
    let mut prompt = String::new();
    let mut response_format = "json".to_string();
    let mut model = app.cfg.whisper_model.clone();

    loop {
        let field =
            match multipart.next_field().await {
                Ok(Some(field)) => field,
                Ok(None) => break,
                Err(error) => return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": format!("invalid multipart body: {error}")}})),
                )
                    .into_response(),
            };
        let name = field.name().unwrap_or_default().to_string();
        let file_name = field.file_name().map(str::to_string);
        let content_type = field.content_type().map(str::to_string);
        match name.as_str() {
            "file" => {
                let bytes =
                    match field.bytes().await {
                        Ok(bytes) => bytes,
                        Err(error) => return (
                            StatusCode::BAD_REQUEST,
                            Json(
                                json!({"error": {"message": format!("read file field: {error}")}}),
                            ),
                        )
                            .into_response(),
                    };
                let ext = extension_for(file_name.as_deref(), content_type.as_deref());
                audio = Some((ext, bytes));
            }
            "language" => language = field.text().await.unwrap_or_default().trim().to_string(),
            "prompt" => prompt = field.text().await.unwrap_or_default(),
            "response_format" => {
                response_format = field.text().await.unwrap_or_default().trim().to_string()
            }
            "model" => model = field.text().await.unwrap_or_default().trim().to_string(),
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let Some((ext, bytes)) = audio else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "missing 'file' field"}})),
        )
            .into_response();
    };
    if bytes.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "empty audio upload"}})),
        )
            .into_response();
    }

    let stamp = app.counter.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("asr-{}-{stamp}", std::process::id()));
    if let Err(error) = std::fs::create_dir_all(&dir) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": format!("temp dir: {error}")}})),
        )
            .into_response();
    }
    let dir = TempDir(dir);
    let path = dir.path().join(format!("audio.{ext}"));
    if let Err(error) = std::fs::write(&path, &bytes) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": format!("write upload: {error}")}})),
        )
            .into_response();
    }

    let payload = json!({
        "audio": path.display().to_string(),
        "language": if language.is_empty() { Value::Null } else { json!(language) },
        "prompt": prompt,
        "model": model,
    });
    let started = std::time::Instant::now();
    let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _gave_up = Abandoned(abandoned.clone());
    let audio_len = bytes.len();
    let result = run_detached(
        app,
        payload,
        dir,
        abandoned,
        audio_len,
        language.clone(),
        started,
    )
    .await
    .unwrap_or_else(|error| Err(format!("worker task failed: {error}")));

    match result {
        Ok(value) => {
            let text = value
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if response_format == "text" {
                return ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text)
                    .into_response();
            }
            Json(json!({"text": text})).into_response()
        }
        Err(message) => {
            let busy = message.starts_with("busy:");
            let status = if busy {
                StatusCode::TOO_MANY_REQUESTS
            } else {
                StatusCode::BAD_GATEWAY
            };
            let code = if busy { "busy" } else { "worker_error" };
            let mut response = (
                status,
                Json(json!({"error": {"message": message, "code": code}})),
            )
                .into_response();
            if busy {
                response
                    .headers_mut()
                    .insert(header::RETRY_AFTER, "1".parse().unwrap());
            }
            response
        }
    }
}

#[tokio::main]
async fn main() {
    let cfg = match load_config() {
        Ok(cfg) => Arc::new(cfg),
        Err(error) => {
            eprintln!("configuration error: {error}");
            std::process::exit(2);
        }
    };
    let log = Arc::new(Logger::new(
        cfg.log_file.clone(),
        cfg.log_max_bytes,
        cfg.log_keep,
    ));
    log.write(
        "service_start",
        json!({
            "bind": cfg.bind,
            "model": cfg.whisper_model,
            "auth": cfg.token.is_some(),
            "timeout_s": cfg.timeout.as_secs(),
            "log_max_bytes": cfg.log_max_bytes,
            "log_keep": cfg.log_keep,
            "version": env!("CARGO_PKG_VERSION"),
            "worker_cmd": cfg.worker_cmd.join(" "),
            "scheduler": if cfg.scheduler_legacy { "legacy" } else { "priority" },
            "live_workers": cfg.live_workers,
            "queue_max": cfg.queue_max,
            "queue_wait_ms": cfg.queue_wait.as_millis() as u64,
            "lease_dir": cfg.lease_dir.display().to_string(),
        }),
    );
    let app = Arc::new(App {
        cfg: cfg.clone(),
        workers: (0..cfg.live_workers).map(|_| Mutex::new(None)).collect(),
        available_slots: std::sync::Mutex::new((0..cfg.live_workers).rev().collect()),
        permits: Arc::new(Semaphore::new(cfg.live_workers)),
        queue_depth: AtomicUsize::new(0),
        counter: AtomicU64::new(0),
        log,
        last_engine: std::sync::Mutex::new(None),
    });
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/audio/transcriptions", post(transcribe))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(app);

    let listener = match tokio::net::TcpListener::bind(&cfg.bind).await {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("bind {}: {error}", cfg.bind);
            std::process::exit(2);
        }
    };
    eprintln!("audio-transcribe service listening on {}", cfg.bind);
    if let Err(error) = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        eprintln!("server error: {error}");
        std::process::exit(1);
    }
    // Dropping the router drops `App`, and with it the worker child
    // (`kill_on_drop`), so a stopped service does not leave an orphan worker.
}

async fn shutdown_signal() {
    let mut term = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(signal) => signal,
        Err(error) => {
            eprintln!("SIGTERM handler: {error}");
            return;
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(token: Option<&str>) -> Config {
        Config {
            bind: "127.0.0.1:0".into(),
            socket: PathBuf::from("/tmp/asr-test.sock"),
            token: token.map(str::to_string),
            worker_cmd: vec!["python3".into()],
            whisper_model: "large-v3".into(),
            timeout: Duration::from_secs(1),
            scheduler_legacy: false,
            live_workers: 1,
            queue_max: 8,
            queue_wait: Duration::from_millis(8000),
            lease_dir: PathBuf::from("/tmp/asr-test-leases"),
            log_file: PathBuf::from("/tmp/asr-test-events.jsonl"),
            log_max_bytes: 1_048_576,
            log_keep: 2,
        }
    }

    #[test]
    fn token_is_required_when_configured() {
        let cfg = config(Some("secret"));
        let mut headers = HeaderMap::new();
        assert!(!authorized(&cfg, &headers));
        headers.insert(header::AUTHORIZATION, "Bearer wrong".parse().unwrap());
        assert!(!authorized(&cfg, &headers));
        headers.insert(header::AUTHORIZATION, "Bearer secret".parse().unwrap());
        assert!(authorized(&cfg, &headers));
    }

    #[test]
    fn auth_is_optional_without_token_file() {
        assert!(authorized(&config(None), &HeaderMap::new()));
    }

    #[test]
    fn the_event_log_rotates_and_stays_bounded() {
        let dir = std::env::temp_dir().join(format!("asr-log-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.jsonl");
        let logger = Logger::new(path.clone(), 2048, 3);
        for index in 0..200 {
            logger.write(
                "transcribe",
                json!({"index": index, "padding": "x".repeat(80)}),
            );
        }
        let mut total = 0u64;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            total += entry.metadata().unwrap().len();
        }
        // keep=3 means the current file plus two rotations; nothing unbounded.
        assert!(total <= 2048 * 3, "log grew to {total} bytes");
        assert!(path.exists());
        assert!(path.with_extension("jsonl.1").exists());
        assert!(!path.with_extension("jsonl.3").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The regression that cost 268 of 272 logged errors: a client that hung up left the
    /// worker's reply unread, and the next request was answered with it.
    #[tokio::test]
    async fn a_hung_up_request_does_not_answer_the_next_one() {
        let dir = std::env::temp_dir().join(format!("asr-cancel-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("worker.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        // Stands in for the python worker: answers every line with its own id, slowly.
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            let mut lines = BufReader::new(read).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let request: Value = serde_json::from_str(&line).unwrap();
                tokio::time::sleep(Duration::from_millis(300)).await;
                let reply = json!({"id": request["id"], "ok": true, "text": format!("block {}", request["id"])});
                let _ = write.write_all(format!("{reply}\n").as_bytes()).await;
            }
        });

        let mut cfg = config(None);
        cfg.socket = socket;
        // The worker itself never runs; the listener above already owns the socket.
        cfg.worker_cmd = vec!["sleep".into(), "5".into()];
        cfg.timeout = Duration::from_secs(5);
        cfg.log_file = dir.join("events.jsonl");
        let cfg_log = cfg.log_file.clone();
        let log = Arc::new(Logger::new(cfg.log_file.clone(), 1_048_576, 2));
        let app = Arc::new(App {
            cfg: Arc::new(cfg),
            workers: vec![Mutex::new(None)],
            available_slots: std::sync::Mutex::new(vec![0]),
            permits: Arc::new(Semaphore::new(1)),
            queue_depth: AtomicUsize::new(0),
            counter: AtomicU64::new(0),
            log: log.clone(),
            last_engine: std::sync::Mutex::new(None),
        });

        let staging = TempDir({
            let path = dir.join("upload");
            std::fs::create_dir_all(&path).unwrap();
            path
        });
        let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let client = tokio::spawn({
            let app = app.clone();
            let abandoned = abandoned.clone();
            async move {
                // The guard lives in the client task, so aborting it is what a hang-up does.
                let _gave_up = Abandoned(abandoned.clone());
                run_detached(
                    app,
                    json!({"audio": "a"}),
                    staging,
                    abandoned,
                    10,
                    "ru".into(),
                    std::time::Instant::now(),
                )
                .await
            }
        });
        // The client hangs up while the worker is still thinking.
        tokio::time::sleep(Duration::from_millis(100)).await;
        client.abort();
        let _ = client.await;
        assert!(
            abandoned.load(Ordering::Relaxed),
            "abort did not drop the guard"
        );

        let second = run_detached(
            app.clone(),
            json!({"audio": "b"}),
            TempDir({
                let path = dir.join("upload2");
                std::fs::create_dir_all(&path).unwrap();
                path
            }),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            10,
            "ru".into(),
            std::time::Instant::now(),
        )
        .await
        .unwrap();
        assert_eq!(second.unwrap()["text"], "block 2");
        // A chunk nobody waits for any more is dropped instead of queueing behind the worker.
        let skipped = run_detached(
            app.clone(),
            json!({"audio": "c"}),
            TempDir({
                let path = dir.join("upload3");
                std::fs::create_dir_all(&path).unwrap();
                path
            }),
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
            10,
            "ru".into(),
            std::time::Instant::now(),
        )
        .await
        .unwrap();
        assert!(skipped.unwrap_err().contains("gave up"));
        // The chunk nobody will receive is still in the log: silence is what hid the bug.
        let events = std::fs::read_to_string(&cfg_log).unwrap();
        assert!(
            events.contains("\"transcribe\"") && events.contains("\"ok\":true"),
            "the abandoned chunk left no transcribe event: {events}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reply_only_counts_for_the_request_it_answers() {
        assert!(answers(7, &json!({"id": 7, "ok": true})));
        // A reply left over from an abandoned request must never pass as an answer.
        assert!(!answers(7, &json!({"id": 6, "ok": true})));
        assert!(!answers(7, &json!({"ok": true})));
        assert!(!answers(7, &json!({"id": "7"})));
    }

    #[test]
    fn the_staging_dir_removes_itself() {
        let path = std::env::temp_dir().join(format!("asr-tempdir-test-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        {
            let _guard = TempDir(path.clone());
            assert!(path.is_dir());
        }
        assert!(
            !path.exists(),
            "a dropped handler left {} behind",
            path.display()
        );
    }

    #[test]
    fn worker_kind_names_the_fronts_worker() {
        assert_eq!(
            worker_kind(&[
                "python3".into(),
                "-m".into(),
                "audio_transcribe.asr_worker".into()
            ]),
            "python"
        );
        assert_eq!(
            worker_kind(&["/Users/demo/bin/audio-transcribe".into(), "asr-worker".into()]),
            "rust"
        );
        assert_eq!(worker_kind(&["my-worker".into()]), "custom");
    }

    fn test_app(cfg: Config, log: Arc<Logger>) -> Arc<App> {
        let workers = cfg.live_workers;
        Arc::new(App {
            cfg: Arc::new(cfg),
            workers: (0..workers).map(|_| Mutex::new(None)).collect(),
            available_slots: std::sync::Mutex::new((0..workers).rev().collect()),
            permits: Arc::new(Semaphore::new(workers)),
            queue_depth: AtomicUsize::new(0),
            counter: AtomicU64::new(0),
            log,
            last_engine: std::sync::Mutex::new(None),
        })
    }

    fn fake_worker_listener(
        path: PathBuf,
        delay: Duration,
        label: &'static str,
    ) -> tokio::task::JoinHandle<()> {
        let _ = std::fs::remove_file(&path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            let mut lines = BufReader::new(read).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let request: Value = serde_json::from_str(&line).unwrap();
                tokio::time::sleep(delay).await;
                let reply = json!({"id": request["id"], "ok": true, "text": label});
                let _ = write.write_all(format!("{reply}\n").as_bytes()).await;
            }
        })
    }

    #[tokio::test]
    async fn two_live_requests_use_two_workers_and_log_wait() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(None);
        cfg.socket = dir.path().join("asr.sock");
        cfg.live_workers = 2;
        cfg.queue_max = 8;
        cfg.queue_wait = Duration::from_secs(2);
        cfg.timeout = Duration::from_secs(5);
        cfg.worker_cmd = vec!["sleep".into(), "5".into()];
        cfg.lease_dir = dir.path().join("leases");
        cfg.log_file = dir.path().join("events.jsonl");
        let _w0 =
            fake_worker_listener(cfg.worker_socket(0), Duration::from_millis(350), "worker-0");
        let _w1 =
            fake_worker_listener(cfg.worker_socket(1), Duration::from_millis(350), "worker-1");
        let log = Arc::new(Logger::new(cfg.log_file.clone(), 1_048_576, 2));
        let app = test_app(cfg, log);

        let make = |app: Arc<App>, dir: &Path, name: &str| {
            let staging = dir.join(name);
            std::fs::create_dir_all(&staging).unwrap();
            run_detached(
                app,
                json!({"audio": name}),
                TempDir(staging),
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                10,
                "ru".into(),
                std::time::Instant::now(),
            )
        };
        let started = std::time::Instant::now();
        let (a, b) = tokio::join!(
            make(app.clone(), dir.path(), "a"),
            make(app.clone(), dir.path(), "b")
        );
        let elapsed = started.elapsed();
        let a = a.unwrap().unwrap();
        let b = b.unwrap().unwrap();
        let mut texts = vec![
            a["text"].as_str().unwrap().to_string(),
            b["text"].as_str().unwrap().to_string(),
        ];
        texts.sort();
        assert_eq!(texts, vec!["worker-0", "worker-1"]);
        assert!(
            elapsed < Duration::from_millis(700),
            "parallel workers serialized: {elapsed:?}"
        );
        let events = std::fs::read_to_string(&app.cfg.log_file).unwrap();
        assert!(
            events.matches("\"decision\":\"served\"").count() >= 2,
            "{events}"
        );
        assert!(events.contains("\"queue_wait_ms\""), "{events}");
        assert!(events.contains("\"workers\":2"), "{events}");
    }

    #[tokio::test]
    async fn queue_overflow_is_rejected_early_and_logged() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(None);
        cfg.socket = dir.path().join("asr.sock");
        cfg.live_workers = 1;
        cfg.queue_max = 0;
        cfg.queue_wait = Duration::from_secs(2);
        cfg.timeout = Duration::from_secs(5);
        cfg.worker_cmd = vec!["sleep".into(), "5".into()];
        cfg.lease_dir = dir.path().join("leases");
        cfg.log_file = dir.path().join("events.jsonl");
        let _w = fake_worker_listener(cfg.worker_socket(0), Duration::from_millis(500), "slow");
        let log = Arc::new(Logger::new(cfg.log_file.clone(), 1_048_576, 2));
        let app = test_app(cfg, log);

        let make = |app: Arc<App>, dir: &Path, name: &str| {
            let staging = dir.join(name);
            std::fs::create_dir_all(&staging).unwrap();
            run_detached(
                app,
                json!({"audio": name}),
                TempDir(staging),
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                10,
                "ru".into(),
                std::time::Instant::now(),
            )
        };
        let first = make(app.clone(), dir.path(), "a");
        tokio::time::sleep(Duration::from_millis(120)).await;
        let second = make(app.clone(), dir.path(), "b");
        let second_result = tokio::time::timeout(Duration::from_millis(300), second)
            .await
            .expect("rejection was not early")
            .unwrap();
        let err = second_result.unwrap_err();
        assert!(err.starts_with("busy:"), "{err}");
        assert!(first.await.unwrap().is_ok());
        let events = std::fs::read_to_string(&app.cfg.log_file).unwrap();
        assert!(events.contains("\"reason\":\"queue_full\""), "{events}");
        assert!(
            events.contains("\"decision\":\"rejected_queue_full\""),
            "{events}"
        );
    }

    #[tokio::test]
    async fn queue_wait_timeout_rejects_with_wait_ms_and_batch_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(None);
        cfg.socket = dir.path().join("asr.sock");
        cfg.live_workers = 1;
        cfg.queue_max = 2;
        cfg.queue_wait = Duration::from_millis(120);
        cfg.timeout = Duration::from_secs(5);
        cfg.worker_cmd = vec!["sleep".into(), "5".into()];
        cfg.lease_dir = dir.path().join("leases");
        cfg.log_file = dir.path().join("events.jsonl");
        std::fs::create_dir_all(&cfg.lease_dir).unwrap();
        std::fs::write(
            cfg.lease_dir.join(format!("batch-{}.json", std::process::id())),
            json!({"pid": std::process::id(), "input": "/tmp/meeting.opus", "threads": 14, "nice": 10}).to_string(),
        )
        .unwrap();
        let _w = fake_worker_listener(cfg.worker_socket(0), Duration::from_millis(500), "slow");
        let log = Arc::new(Logger::new(cfg.log_file.clone(), 1_048_576, 2));
        let app = test_app(cfg, log);

        let make = |app: Arc<App>, dir: &Path, name: &str| {
            let staging = dir.join(name);
            std::fs::create_dir_all(&staging).unwrap();
            run_detached(
                app,
                json!({"audio": name}),
                TempDir(staging),
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                10,
                "ru".into(),
                std::time::Instant::now(),
            )
        };
        let first = make(app.clone(), dir.path(), "a");
        tokio::time::sleep(Duration::from_millis(100)).await;
        let second = make(app.clone(), dir.path(), "b");
        let second_result = tokio::time::timeout(Duration::from_millis(500), second)
            .await
            .expect("queue wait did not time out early")
            .unwrap();
        let err = second_result.unwrap_err();
        assert!(err.contains("live queue wait exceeded"), "{err}");
        assert!(
            err.contains("/tmp/meeting.opus"),
            "batch snapshot missing: {err}"
        );
        assert!(first.await.unwrap().is_ok());
        let events = std::fs::read_to_string(&app.cfg.log_file).unwrap();
        assert!(
            events.contains("\"decision\":\"rejected_queue_wait\""),
            "{events}"
        );
        assert!(events.contains("\"queue_wait_ms\""), "{events}");
    }

    #[tokio::test]
    async fn legacy_scheduler_waits_without_rejecting() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(None);
        cfg.socket = dir.path().join("asr.sock");
        cfg.scheduler_legacy = true;
        cfg.live_workers = 1;
        cfg.queue_max = 0;
        cfg.queue_wait = Duration::from_millis(50);
        cfg.timeout = Duration::from_secs(5);
        cfg.worker_cmd = vec!["sleep".into(), "5".into()];
        cfg.lease_dir = dir.path().join("leases");
        cfg.log_file = dir.path().join("events.jsonl");
        let _w = fake_worker_listener(cfg.worker_socket(0), Duration::from_millis(250), "legacy");
        let log = Arc::new(Logger::new(cfg.log_file.clone(), 1_048_576, 2));
        let app = test_app(cfg, log);

        let make = |app: Arc<App>, dir: &Path, name: &str| {
            let staging = dir.join(name);
            std::fs::create_dir_all(&staging).unwrap();
            run_detached(
                app,
                json!({"audio": name}),
                TempDir(staging),
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
                10,
                "ru".into(),
                std::time::Instant::now(),
            )
        };
        let first = make(app.clone(), dir.path(), "a");
        tokio::time::sleep(Duration::from_millis(80)).await;
        let second = make(app.clone(), dir.path(), "b");
        let result = tokio::time::timeout(Duration::from_secs(1), second)
            .await
            .expect("legacy request did not wait")
            .unwrap();
        assert_eq!(result.unwrap()["text"], "legacy");
        assert!(first.await.unwrap().is_ok());
        let events = std::fs::read_to_string(&app.cfg.log_file).unwrap();
        assert!(events.contains("\"mode\":\"legacy\""), "{events}");
    }

    #[test]
    fn upload_extension_prefers_filename_then_content_type() {
        assert_eq!(extension_for(Some("note.M4A"), Some("audio/webm")), "m4a");
        assert_eq!(extension_for(None, Some("audio/webm; codecs=opus")), "webm");
        assert_eq!(extension_for(None, None), "bin");
    }
}
