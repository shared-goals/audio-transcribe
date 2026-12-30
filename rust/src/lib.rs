//! Rust port of `audio-transcribe`. Issue #17 covers the non-ML half: queue,
//! checkpoints, note parsing/writing, attribution, the CLI and audio decoding.

pub mod aligner;
pub mod asr;
pub mod asr_gigaam;
pub mod asr_gigaam_ml;
pub mod asr_router;
pub mod asr_service;
pub mod asr_whisper;
pub mod asr_worker;
pub mod attribution;
pub mod audio;
pub mod batch;
pub mod capture;
pub mod capture_system;
pub mod checkpoints;
pub mod corrections;
pub mod diarize;
pub mod difflib;
pub mod format;
pub mod hotwords;
pub mod json_py;
pub mod live;
pub mod markdown;
pub mod note_diarize;
pub mod pipeline;
pub mod queue;
pub mod retime;
pub mod source;
pub mod stats;
pub mod util;
pub mod view;
pub mod yaml;

/// Version of this crate; checkpoint identity is derived from it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Serialises the tests that rewrite process-wide environment variables.
///
/// `AUDIO_TRANSCRIBE_HOME` decides where models are looked up, and `cargo test` runs the suite in
/// parallel: a session test that points it at a temp dir made the denoise test see no RNNoise
/// weights and fail intermittently. Both take this lock.
pub fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
