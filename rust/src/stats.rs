//! Historical run records for `~/.audio-transcribe/history.json` — the same
//! schema the Python `StatsStore` reads and writes.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;
use serde_json::{Map, Value};

use crate::json_py;
use crate::util::{atomic_write_text, file_lock};

pub fn default_path() -> PathBuf {
    state_dir().join("history.json")
}

pub fn default_state_dir() -> PathBuf {
    state_dir()
}

/// `AUDIO_TRANSCRIBE_HOME` overrides the state directory (tests, alternate hosts).
pub(crate) fn state_dir() -> PathBuf {
    match std::env::var_os("AUDIO_TRANSCRIBE_HOME") {
        Some(root) => PathBuf::from(root),
        None => std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".audio-transcribe"),
    }
}

/// File-based store for historical pipeline run records.
pub struct StatsStore {
    path: PathBuf,
}

impl StatsStore {
    pub fn open(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, record: &Value) -> Result<()> {
        file_lock(&self.path, || {
            let mut records = self.load_raw()?;
            records.push(record.clone());
            atomic_write_text(
                &self.path,
                &serde_json::to_string_pretty(&Value::Array(records))?,
            )
        })
    }

    pub fn load(&self) -> Result<Vec<Value>> {
        self.load_raw()
    }

    pub fn last(&self, n: usize) -> Result<Vec<Value>> {
        let records = self.load_raw()?;
        let start = records.len().saturating_sub(n);
        Ok(records[start..].to_vec())
    }

    pub fn clear(&self) -> Result<()> {
        file_lock(&self.path, || atomic_write_text(&self.path, "[]"))
    }

    fn load_raw(&self) -> Result<Vec<Value>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let text = std::fs::read_to_string(&self.path)?;
        match serde_json::from_str::<Value>(&text)? {
            Value::Array(records) => Ok(records),
            _ => Ok(Vec::new()),
        }
    }
}

/// Machine hardware fingerprint, same fields as `stats/hardware.py`.
pub fn detect_hardware() -> Value {
    let chip =
        sysctl("machdep.cpu.brand_string").unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cores = std::thread::available_parallelism()
        .map(|count| count.get() as i64)
        .unwrap_or(1);
    let memory_gb = sysctl("hw.memsize")
        .and_then(|value| value.parse::<i64>().ok())
        .map(|bytes| bytes / (1024 * 1024 * 1024))
        .unwrap_or(0);
    let mut map = Map::new();
    map.insert("chip".into(), Value::String(chip));
    map.insert("cores_physical".into(), Value::from(cores));
    map.insert("memory_gb".into(), Value::from(memory_gb));
    map.insert(
        "os".into(),
        Value::String(format!(
            "{} {}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )),
    );
    map.insert(
        "python".into(),
        Value::String(format!("rust {}", env!("CARGO_PKG_VERSION"))),
    );
    Value::Object(map)
}

fn sysctl(name: &str) -> Option<String> {
    let output = Command::new("sysctl").args(["-n", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

/// Build one `RunRecord` in the dataclass field order.
#[allow(clippy::too_many_arguments)]
pub fn run_record(
    id: &str,
    input_file: &str,
    duration_s: f64,
    file_size_mb: f64,
    language: &str,
    model: &str,
    backend: &str,
    min_speakers: i64,
    max_speakers: i64,
    stages: &[(String, f64, f64)],
    quality: Value,
    corrections_applied: i64,
    total_time_s: f64,
    realtime_ratio: f64,
) -> Value {
    let mut record = Map::new();
    record.insert("id".into(), Value::String(id.to_string()));
    record.insert("hardware".into(), detect_hardware());
    let mut input = Map::new();
    input.insert("file".into(), Value::String(input_file.to_string()));
    input.insert("duration_s".into(), Value::from(duration_s));
    input.insert("file_size_mb".into(), Value::from(file_size_mb));
    input.insert("sample_rate".into(), Value::from(16_000));
    record.insert("input".into(), Value::Object(input));
    let mut config = Map::new();
    config.insert("language".into(), Value::String(language.to_string()));
    config.insert("model".into(), Value::String(model.to_string()));
    config.insert("backend".into(), Value::String(backend.to_string()));
    config.insert("min_speakers".into(), Value::from(min_speakers));
    config.insert("max_speakers".into(), Value::from(max_speakers));
    config.insert("align_model".into(), Value::Null);
    record.insert("config".into(), Value::Object(config));
    let mut stage_map = Map::new();
    for (name, time_s, peak_rss_mb) in stages {
        let mut stage = Map::new();
        stage.insert("time_s".into(), Value::from(*time_s));
        stage.insert("peak_rss_mb".into(), Value::from(*peak_rss_mb));
        stage_map.insert(name.clone(), Value::Object(stage));
    }
    record.insert("stages".into(), Value::Object(stage_map));
    record.insert("quality".into(), quality);
    record.insert(
        "corrections_applied".into(),
        Value::from(corrections_applied),
    );
    record.insert("total_time_s".into(), Value::from(total_time_s));
    record.insert("realtime_ratio".into(), Value::from(realtime_ratio));
    Value::Object(record)
}

/// Quality scorecard from the artifact segments, like `quality/scorecard.py`.
pub fn compute_quality(segments: &[Value]) -> Value {
    let mut words_total = 0_i64;
    let mut words_aligned = 0_i64;
    let mut speakers: Vec<String> = Vec::new();
    let mut segments_with_speaker = 0_i64;
    let mut transitions = 0_i64;
    let mut previous: Option<String> = None;

    for segment in segments {
        let speaker = segment
            .get("speaker")
            .and_then(Value::as_str)
            .unwrap_or("UNKNOWN")
            .to_string();
        if speaker != "UNKNOWN" {
            if !speakers.contains(&speaker) {
                speakers.push(speaker.clone());
            }
            segments_with_speaker += 1;
        }
        if let Some(previous) = &previous {
            if speaker != "UNKNOWN" && previous != "UNKNOWN" && *previous != speaker {
                transitions += 1;
            }
        }
        if speaker != "UNKNOWN" {
            previous = Some(speaker);
        }
        match segment.get("words").and_then(Value::as_array) {
            Some(words) => {
                for word in words {
                    words_total += 1;
                    if word.get("start").is_some() {
                        words_aligned += 1;
                    }
                }
            }
            None => {
                words_total += segment
                    .get("text")
                    .and_then(Value::as_str)
                    .map(|text| text.split_whitespace().count() as i64)
                    .unwrap_or(0);
            }
        }
    }

    let alignment_pct = if words_total > 0 {
        words_aligned as f64 / words_total as f64 * 100.0
    } else {
        0.0
    };
    let speaker_coverage_pct = if segments.is_empty() {
        0.0
    } else {
        segments_with_speaker as f64 / segments.len() as f64 * 100.0
    };

    let mut quality = Map::new();
    quality.insert("segments".into(), Value::from(segments.len() as i64));
    quality.insert("words_total".into(), Value::from(words_total));
    quality.insert("words_aligned".into(), Value::from(words_aligned));
    quality.insert(
        "alignment_pct".into(),
        Value::from((alignment_pct * 10.0).round() / 10.0),
    );
    quality.insert(
        "speakers_detected".into(),
        Value::from(speakers.len() as i64),
    );
    quality.insert(
        "speaker_coverage_pct".into(),
        Value::from((speaker_coverage_pct * 10.0).round() / 10.0),
    );
    quality.insert("speaker_transitions".into(), Value::from(transitions));
    Value::Object(quality)
}

/// One status line per job in `stats`, mirroring the Python table columns.
pub fn format_table(records: &[Value]) -> String {
    let mut lines = vec![format!("Last {} runs", records.len())];
    lines.push(format!(
        "{:<16}  {:<32}  {:>8}  {:>10}  {:>8}  {:<10}  {}",
        "Date", "File", "Duration", "Total time", "RT ratio", "Model", "Backend"
    ));
    for record in records {
        let id = record.get("id").and_then(Value::as_str).unwrap_or_default();
        let date =
            if id.len() >= 4 && id.as_bytes()[..4].iter().all(u8::is_ascii_digit) && id.len() >= 16
            {
                id[..16].replace('T', " ")
            } else {
                id.chars().take(12).collect()
            };
        let file = record
            .get("input")
            .and_then(|input| input.get("file"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let name = Path::new(file)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(file);
        let duration = record
            .get("input")
            .and_then(|input| input.get("duration_s"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let total = record
            .get("total_time_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let ratio = record
            .get("realtime_ratio")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let config = record.get("config").cloned().unwrap_or(Value::Null);
        let model = config
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let backend = config
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or_default();
        lines.push(format!(
            "{date:<16}  {name:<32}  {:>7.0}s  {total:>9.1}s  {ratio:>7.2}x  {model:<10}  {backend}",
            duration
        ));
    }
    lines.join("\n")
}

/// JSON rendering used by `stats --json`-style consumers in tests.
pub fn as_json(records: &[Value]) -> String {
    json_py::dumps(&Value::Array(records.to_vec()))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn appends_and_reads_last_records_under_a_lock() {
        let directory = tempfile::tempdir().expect("tempdir");
        let store = StatsStore::open(directory.path().join("history.json"));
        store
            .append(&json!({"id": "2026-11-17T01:00:00"}))
            .expect("append");
        store
            .append(&json!({"id": "2026-11-17T02:00:00"}))
            .expect("append");
        assert_eq!(store.load().expect("load").len(), 2);
        assert_eq!(store.last(1).expect("last")[0]["id"], "2026-11-17T02:00:00");
        store.clear().expect("clear");
        assert!(store.load().expect("load").is_empty());
    }

    #[test]
    fn quality_counts_words_speakers_and_transitions() {
        let segments = vec![
            json!({"start": 0.0, "end": 1.0, "text": "раз два", "speaker": "SPEAKER_00", "words": [{"start": 0.0}, {"start": 0.5}]}),
            json!({"start": 1.0, "end": 2.0, "text": "три", "speaker": "SPEAKER_01", "words": [{"start": 1.0}]}),
            json!({"start": 2.0, "end": 3.0, "text": "четыре"}),
        ];
        let quality = compute_quality(&segments);
        assert_eq!(quality["segments"], 3);
        assert_eq!(quality["words_total"], 4);
        assert_eq!(quality["words_aligned"], 3);
        assert_eq!(quality["alignment_pct"], 75.0);
        assert_eq!(quality["speakers_detected"], 2);
        assert_eq!(quality["speaker_coverage_pct"], 66.7);
        assert_eq!(quality["speaker_transitions"], 1);
    }
}
