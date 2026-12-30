//! GigaAM Multilingual v2 ru+en (`transcribe-cpp`, GGUF/ggml) — default Rust ASR engine (#116).
//!
//! The GGUF in `egorsok/gigaam-multilingual-v2-ruen-e2e-rnnt-gguf` replaces row 1 (`ru`)
//! of the language embedding with `(E_ru + E_en) / 2`. That averaged pair is selected
//! ONLY when `RunOptions.language` is `"ru"` — `None` or `"auto"` picks slot 0 (`auto`),
//! which degrades quality. Models are local files; runtime never touches the network.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use transcribe_cpp::{Model, RunOptions, Session, TimestampKind};

use crate::live::ChunkText;

pub const MODEL_DIR_NAME: &str = "gigaam-multilingual-v2-ruen";
pub const GGUF_FILE: &str = "gigaam-multilingual-v2-ruen-e2e-rnnt-Q8_0.gguf";
pub const GGUF_SIZE: u64 = 827_548_800;
pub const GGUF_SHA256: &str = "93b4e2af6c5c11222fcd2c57995c69536620676ea08df73f1d48275ab732d6a3";
pub const GGUF_REVISION: &str = "fef088b3ab4c5195f60d20fd4341e9a6bd616aac";

/// Selecting language `"ru"` in this GGUF activates the averaged ru+en embedding row.
pub const RUN_LANGUAGE: &str = "ru";

const RATE: u32 = 16_000;

/// Engine name reported to artifacts, `/health` and the journal.
pub const ENGINE_NAME: &str = "gigaam-ml-v2-ruen";

pub fn model_dir() -> PathBuf {
    crate::asr_whisper::default_model_dir().join(MODEL_DIR_NAME)
}

pub fn model_path() -> PathBuf {
    model_dir().join(GGUF_FILE)
}

/// Whether the Q8_0 GGUF is installed locally.
pub fn is_installed() -> bool {
    model_dir().join(GGUF_FILE).is_file()
}

/// Cache key: weights size + sha256 of the pinned export + language conditioning.
pub fn fingerprint(dir: &Path) -> String {
    let size = std::fs::metadata(dir.join(GGUF_FILE))
        .map(|meta| meta.len())
        .unwrap_or(0);
    format!(
        "gigaam-ml-v2-ruen|gguf|{}|{size}|sha256:{}|lang:ru+en",
        GGUF_REVISION,
        &GGUF_SHA256[..16]
    )
}

pub struct GigaAmMl {
    /// `Session` holds `Arc<ModelInner>`, so the model stays alive as long as the session.
    session: Session,
    opts: RunOptions,
}

impl GigaAmMl {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join(GGUF_FILE);
        let model = Model::load(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let session = model.session().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            session,
            opts: RunOptions {
                language: Some(RUN_LANGUAGE.to_string()),
                timestamps: TimestampKind::None,
                ..Default::default()
            },
        })
    }

    /// Decode 16 kHz mono PCM. GigaAM Multilingual v2 windows long input internally
    /// (`plan_windows`, overlapping windows), which avoids 15 s hard-cut word stutter.
    pub fn decode(&mut self, samples: &[f32]) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }
        let out = self
            .session
            .run(samples, &self.opts)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("transcribe-cpp GigaAM Multilingual v2 decode")?;
        Ok(out.text.trim().to_string())
    }

    pub fn chunk_text(&mut self, samples: &[f32], rate: u32) -> Result<ChunkText> {
        let samples = crate::audio::resample(samples, rate, RATE)?;
        let text = self.decode(&samples)?;
        let seconds = samples.len() as f64 / f64::from(RATE);
        Ok(crate::live::guard_text(&text, seconds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_paths_and_constants_match_pinned_export() {
        assert_eq!(model_path().file_name().unwrap(), GGUF_FILE);
        assert_eq!(
            model_dir().file_name().unwrap().to_str().unwrap(),
            MODEL_DIR_NAME
        );
        assert_eq!(GGUF_SIZE, 827_548_800);
        assert_eq!(RUN_LANGUAGE, "ru");
        assert!(GGUF_SHA256.starts_with("93b4e2af6c5c"));
    }

    #[test]
    fn fingerprint_tracks_model_file_size() {
        let dir = tempfile::tempdir().unwrap();
        let missing = fingerprint(dir.path());
        std::fs::write(dir.path().join(GGUF_FILE), b"12345").unwrap();
        let present = fingerprint(dir.path());
        assert_ne!(missing, present);
        assert!(present.contains("lang:ru+en"));
        assert!(present.contains("93b4e2af6c5c1122"));
    }
}
