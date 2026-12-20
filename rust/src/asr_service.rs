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

/// Parse the first server from the multiline `transcribeUrl` list, like the bb plugin does.
///
/// Blank lines and `#` comments are skipped; an optional token-file path after the URL overrides
/// the default. Returns `("", default_token)` when the list has no server.
pub fn first_server(
    raw: &str,
    default_token: Option<&str>,
) -> Result<(String, Option<std::path::PathBuf>)> {
    let default_token = default_token
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from);
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() > 2 {
            anyhow::bail!("expected \"URL\" or \"URL token-file\"");
        }
        let lowered = parts[0].to_ascii_lowercase();
        if !lowered.starts_with("http://") && !lowered.starts_with("https://") {
            anyhow::bail!("expected http:// or https:// URL, got {:?}", parts[0]);
        }
        let token = parts
            .get(1)
            .map(|value| std::path::PathBuf::from(*value))
            .or(default_token);
        return Ok((parts[0].trim_end_matches('/').to_string(), token));
    }
    Ok((String::new(), default_token))
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

impl Service {
    /// Settings the bb plugin already uses, so there is one place to configure the service.
    pub fn from_bb_config() -> Option<Self> {
        Self::resolve(None, None, "large-v3", 10).ok().flatten()
    }

    /// Resolve URL and token file the way the bb plugin and `asr/live.py` do:
    /// explicit arguments, then `THUNDER_FORGE_ASR_URL`/`THUNDER_FORGE_ASR_TOKEN_FILE`, then
    /// `~/.local/share/bb-thunder-forge/asr-service.json`, then `bb plugin config thunder-forge`.
    /// The first server of a multiline `transcribeUrl` wins, with its per-line token override.
    pub fn resolve(
        service_arg: Option<&str>,
        token_arg: Option<&std::path::Path>,
        model: &str,
        timeout_s: u64,
    ) -> Result<Option<Self>> {
        if service_arg == Some("") {
            return Ok(None);
        }
        let mut reasons: Vec<String> = Vec::new();
        let mut url = non_empty(service_arg).map(str::to_string);
        let mut token = token_arg.map(std::path::Path::to_path_buf);
        if url.is_none() {
            if let Some(value) = std::env::var("THUNDER_FORGE_ASR_URL")
                .ok()
                .as_deref()
                .and_then(|v| non_empty(Some(v)))
            {
                url = Some(value.to_string());
            }
        }
        if token.is_none() {
            if let Some(value) = std::env::var("THUNDER_FORGE_ASR_TOKEN_FILE")
                .ok()
                .as_deref()
                .and_then(|v| non_empty(Some(v)))
            {
                token = Some(std::path::PathBuf::from(value));
            }
        }
        if url.is_none() {
            if let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) {
                let path = home.join(".local/share/bb-thunder-forge/asr-service.json");
                match std::fs::read_to_string(&path) {
                    Ok(raw) => {
                        let parsed: serde_json::Value =
                            serde_json::from_str(&raw).map_err(|error| {
                                anyhow::anyhow!("invalid {}: {error}", path.display())
                            })?;
                        let raw_url = parsed
                            .get("transcribeUrl")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("");
                        let default_token = non_empty(
                            parsed
                                .get("transcribeTokenFile")
                                .and_then(serde_json::Value::as_str),
                        );
                        let (found, found_token) =
                            first_server(raw_url, default_token).map_err(|error| {
                                anyhow::anyhow!("invalid {}: {error}", path.display())
                            })?;
                        if !found.is_empty() {
                            url = Some(found);
                            if token.is_none() {
                                token = found_token;
                            }
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => reasons.push(format!("{}: {error}", path.display())),
                }
            }
        }
        if url.is_none() {
            match std::process::Command::new("bb")
                .args(["plugin", "config", "thunder-forge", "--json"])
                .output()
            {
                Ok(output) if output.status.success() => {
                    let text = String::from_utf8_lossy(&output.stdout);
                    match serde_json::from_str::<serde_json::Value>(&text) {
                        Ok(parsed) => {
                            let values = parsed.get("values").cloned().unwrap_or_default();
                            let raw_url = values
                                .get("transcribeUrl")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("");
                            let default_token = non_empty(
                                values
                                    .get("transcribeTokenFile")
                                    .and_then(serde_json::Value::as_str),
                            );
                            match first_server(raw_url, default_token) {
                                Ok((found, found_token)) => {
                                    if !found.is_empty() {
                                        url = Some(found);
                                        if token.is_none() {
                                            token = found_token;
                                        }
                                    }
                                }
                                Err(error) => {
                                    anyhow::bail!(
                                        "invalid transcribeUrl in bb plugin config: {error}"
                                    );
                                }
                            }
                        }
                        Err(error) => {
                            reasons.push(format!("bb plugin config returned invalid JSON: {error}"))
                        }
                    }
                }
                Ok(output) => {
                    let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
                    reasons.push(format!(
                        "bb plugin config exited {}: {detail}",
                        output.status.code().unwrap_or(-1)
                    ));
                }
                Err(error) => reasons.push(format!("bb not usable: {error}")),
            }
        }
        let Some(url) = url else {
            let _ = reasons;
            return Ok(None);
        };
        Ok(Some(Self {
            url,
            token_file: token,
            model: model.to_string(),
            timeout_s,
        }))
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
            let token = std::fs::read_to_string(token_file)
                .with_context(|| format!("cannot read ASR token file {}", token_file.display()))?;
            let token = token.trim();
            if !token.is_empty() {
                command.args(["-H", &format!("Authorization: Bearer {token}")]);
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
    fn multiline_url_takes_the_first_server_and_its_token_override() {
        let raw = "# fallback list\n\n  http://asr-host.example.net:8788/  /tmp/line-token \nhttp://asr-host.example.net:8788\n";
        let (url, token) = first_server(raw, Some("/tmp/default-token")).expect("parse");
        assert_eq!(url, "http://asr-host.example.net:8788");
        assert_eq!(
            token.as_deref(),
            Some(std::path::Path::new("/tmp/line-token"))
        );
        let (url, token) =
            first_server("http://host:8788\n", Some("/tmp/default-token")).expect("parse");
        assert_eq!(url, "http://host:8788");
        assert_eq!(
            token.as_deref(),
            Some(std::path::Path::new("/tmp/default-token"))
        );
    }

    #[test]
    fn multiline_url_rejects_malformed_lines() {
        assert!(first_server("http://host:8788 extra more\n", None).is_err());
        assert!(first_server("ftp://host:8788\n", None).is_err());
        assert_eq!(first_server("# only comments\n", None).unwrap().0, "");
    }

    #[test]
    fn explicit_empty_service_disables_it() {
        let resolved = Service::resolve(Some(""), None, "large-v3", 10).expect("resolve");
        assert!(resolved.is_none());
    }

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
