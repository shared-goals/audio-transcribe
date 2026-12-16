//! Client for the resident ASR service on `asr-host` (OpenAI-compatible `/v1/audio/transcriptions`).
//!
//! The service runs `mlx large-v3` in fp16 with VAD chunking — the path the bb plugin measured as
//! better than the local ggml q5_0 weights. The core prefers it and keeps the local engine as the
//! fallback, because transcription must happen even when the service is unreachable.
//!
//! shortcut: multipart is posted through `curl` instead of an HTTP dependency, upgrade to a real
//! client when response streaming or keep-alive starts to matter.

use anyhow::{Context, Result};
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

/// A failing service must not cost every chunk: after one failure the client leaves it alone for a
/// minute, so an unreachable or dead service costs one wait per minute instead of one per chunk
/// (measured offline: three chunks against a blackholed host added 3 s of connect timeout each).
pub const RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// Whether the service may be called now, given the moment it last failed.
pub fn service_due(down_since: Option<std::time::Instant>, now: std::time::Instant) -> bool {
    down_since.is_none_or(|at| now.duration_since(at) >= RETRY_AFTER)
}

pub struct Service {
    pub url: String,
    pub token_file: Option<std::path::PathBuf>,
    pub model: String,
    /// The service is single-threaded and answers a chunk in about three seconds; a longer wait
    /// means it is busy with a bulk run, and the local engine must take over instead of hanging.
    pub timeout_s: u64,
}

impl Service {
    /// Settings the bb plugin already uses, so there is one place to configure the service.
    pub fn from_bb_config() -> Option<Self> {
        let path = std::env::var_os("HOME")
            .map(std::path::PathBuf::from)?
            .join(".local/share/bb-thunder-forge/asr-service.json");
        let raw = std::fs::read_to_string(path).ok()?;
        let parsed: serde_json::Value = serde_json::from_str(&raw).ok()?;
        Some(Self {
            url: parsed.get("transcribeUrl")?.as_str()?.to_string(),
            token_file: parsed
                .get("transcribeTokenFile")
                .and_then(|value| value.as_str())
                .map(std::path::PathBuf::from),
            model: "large-v3".to_string(),
            timeout_s: 10,
        })
    }

    /// POST one 16 kHz mono WAV and return the recognised text.
    pub fn transcribe(&self, wav: &[u8], language: &str) -> Result<String> {
        self.transcribe_with(wav, language, None)
    }

    /// Same call with a terms prompt. Measured 24.11.2026: a comma list of terms fixed
    /// «диоризация» → «диаризация» and did not leak unrelated words into the text.
    pub fn transcribe_with(
        &self,
        wav: &[u8],
        language: &str,
        prompt: Option<&str>,
    ) -> Result<String> {
        self.transcribe_with_timeout(wav, language, prompt, Duration::from_secs(self.timeout_s))
    }

    /// The same call with a per-request budget: the window waits 45 s on an import, dictation 10,
    /// and the budget belongs to the caller (#70 Q19), not to the client object.
    pub fn transcribe_with_timeout(
        &self,
        wav: &[u8],
        language: &str,
        prompt: Option<&str>,
        timeout: Duration,
    ) -> Result<String> {
        let endpoint = format!("{}/v1/audio/transcriptions", self.url.trim_end_matches('/'));
        let mut file = tempfile();
        file.write_all(wav).context("cannot stage the chunk")?;
        file.flush()?;
        let path = file.path().to_path_buf();
        let mut command = Command::new("curl");
        command.args([
            "-sS",
            // Without -f a 401 answer looks like success and returns no text at all.
            "-f",
            "--connect-timeout",
            "3",
            "--max-time",
            &timeout.as_secs().max(1).to_string(),
            "-F",
            &format!("file=@{}", path.display()),
            "-F",
            &format!("model={}", self.model),
        ]);
        // An OpenAI-compatible endpoint knows no `auto`: omit the field and it detects the language.
        let spoken = language.trim();
        if !spoken.is_empty() && spoken != "auto" {
            command.args(["-F", &format!("language={spoken}")]);
        }
        if let Some(prompt) = prompt.map(str::trim).filter(|p| !p.is_empty()) {
            command.args(["-F", &format!("prompt={prompt}")]);
        }
        if let Some(token_file) = &self.token_file {
            if let Ok(token) = std::fs::read_to_string(token_file) {
                let token = token.trim();
                if !token.is_empty() {
                    command.args(["-H", &format!("Authorization: Bearer {token}")]);
                }
            }
        }
        let output = command
            .arg(&endpoint)
            .stdin(Stdio::null())
            .output()
            .context("curl is not available for the ASR service call")?;
        if !output.status.success() {
            anyhow::bail!(
                "ASR service refused: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        let body: serde_json::Value =
            serde_json::from_slice(&output.stdout).context("ASR service answered non-JSON")?;
        let Some(text) = body.get("text").and_then(serde_json::Value::as_str) else {
            anyhow::bail!("ASR service answered without text: {body}");
        };
        Ok(text.trim().to_string())
    }
}

/// Temp file that removes itself: chunk audio is too small to keep, too big to pass on stdin twice.
struct StagedFile {
    path: std::path::PathBuf,
    handle: std::fs::File,
}

impl StagedFile {
    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Write for StagedFile {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.handle.write(buffer)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.handle.flush()
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn tempfile() -> StagedFile {
    let path = std::env::temp_dir().join(format!(
        "audio-transcribe-chunk-{}-{}.wav",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0)
    ));
    let handle = std::fs::File::create(&path).expect("cannot create a chunk file");
    StagedFile { path, handle }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn a_failing_service_is_left_alone_for_a_minute() {
        let now = Instant::now();
        assert!(
            service_due(None, now),
            "a service that never failed is always due"
        );
        assert!(
            !service_due(Some(now), now),
            "the chunk right after a failure must not wait again"
        );
        assert!(!service_due(Some(now - Duration::from_secs(59)), now));
        assert!(service_due(Some(now - RETRY_AFTER), now));
    }
}
