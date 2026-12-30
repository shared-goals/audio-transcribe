//! Resumable run workspaces and machine-readable manifests — same layout as
//! `audio_transcribe/checkpoints.py`, so an interrupted Python run can be
//! resumed by the Rust binary and vice versa.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{SecondsFormat, Utc};
use serde_json::{Map, Value};

use crate::json_py;
use crate::util::{atomic_write_text, file_sha256};

pub const STAGES: [&str; 6] = [
    "preprocess",
    "transcribe",
    "align",
    "diarize",
    "correct",
    "format",
];

fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false)
}

/// Persistent state for one input/configuration combination.
#[derive(Debug, Clone)]
pub struct RunManifest {
    pub run_id: String,
    pub version: String,
    pub input_path: String,
    pub input_sha256: String,
    pub config: Value,
    pub started_at: String,
    pub updated_at: String,
    pub status: String,
    /// Stage name → `{"status": "complete", "time_s": ..., "at": ...}`.
    pub stages: Map<String, Value>,
    pub output: Option<String>,
    pub error: Option<String>,
}

impl RunManifest {
    /// Render in dataclass field order, which is what the Python writer emits.
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("run_id".into(), Value::String(self.run_id.clone()));
        map.insert("version".into(), Value::String(self.version.clone()));
        map.insert("input_path".into(), Value::String(self.input_path.clone()));
        map.insert(
            "input_sha256".into(),
            Value::String(self.input_sha256.clone()),
        );
        map.insert("config".into(), self.config.clone());
        map.insert("started_at".into(), Value::String(self.started_at.clone()));
        map.insert("updated_at".into(), Value::String(self.updated_at.clone()));
        map.insert("status".into(), Value::String(self.status.clone()));
        map.insert("stages".into(), Value::Object(self.stages.clone()));
        map.insert(
            "output".into(),
            self.output
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        map.insert(
            "error".into(),
            self.error.clone().map(Value::String).unwrap_or(Value::Null),
        );
        Value::Object(map)
    }

    fn from_value(value: &Value) -> Result<Self> {
        let text = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string()
        };
        let optional = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_string);
        Ok(Self {
            run_id: text("run_id"),
            version: text("version"),
            input_path: text("input_path"),
            input_sha256: text("input_sha256"),
            config: value
                .get("config")
                .cloned()
                .unwrap_or(Value::Object(Map::new())),
            started_at: text("started_at"),
            updated_at: text("updated_at"),
            status: text("status"),
            stages: value
                .get("stages")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            output: optional("output"),
            error: optional("error"),
        })
    }
}

/// Store JSON-safe stage results in a stable per-run workspace.
pub struct CheckpointStore {
    pub root: PathBuf,
    manifest_path: PathBuf,
    pub manifest: RunManifest,
}

impl CheckpointStore {
    pub fn open(
        input_path: &Path,
        config: &Value,
        root: &Path,
        force: bool,
        version: &str,
    ) -> Result<Self> {
        let input_hash = file_sha256(input_path)?;
        let resolved = std::fs::canonicalize(input_path).with_context(|| "resolve input path")?;
        let config_json = json_py::dumps_canonical(config);
        let identity = format!(
            "{version}:{}:{input_hash}:{config_json}",
            resolved.display()
        );
        let run_id = crate::util::text_sha256(&identity)[..20].to_string();
        let root = root.join(&run_id);
        std::fs::create_dir_all(&root)?;
        let manifest_path = root.join("manifest.json");

        let mut store = Self {
            root,
            manifest_path: manifest_path.clone(),
            manifest: RunManifest {
                run_id,
                version: version.to_string(),
                input_path: resolved.display().to_string(),
                input_sha256: input_hash,
                config: config.clone(),
                started_at: String::new(),
                updated_at: String::new(),
                status: "running".to_string(),
                stages: Map::new(),
                output: None,
                error: None,
            },
        };
        if manifest_path.exists() && !force {
            let raw = std::fs::read_to_string(&manifest_path)?;
            let parsed: Value = serde_json::from_str(&raw)?;
            store.manifest = RunManifest::from_value(&parsed)?;
            store.manifest.status = "running".to_string();
            store.manifest.error = None;
        } else {
            let now = now_iso();
            store.manifest.started_at = now.clone();
            store.manifest.updated_at = now;
        }
        store.save_manifest()?;
        Ok(store)
    }

    pub fn stage_path(&self, stage: &str) -> PathBuf {
        self.root.join(format!("{stage}.json"))
    }

    /// Load a completed checkpoint, or return None.
    pub fn load(&self, stage: &str) -> Result<Option<Value>> {
        let complete = self
            .manifest
            .stages
            .get(stage)
            .and_then(|entry| entry.get("status"))
            .and_then(Value::as_str)
            == Some("complete");
        let path = self.stage_path(stage);
        if !complete || !path.exists() {
            return Ok(None);
        }
        Ok(Some(serde_json::from_str(&std::fs::read_to_string(path)?)?))
    }

    /// Atomically persist a JSON-safe stage result.
    pub fn complete_stage(&mut self, stage: &str, value: &Value, elapsed_s: f64) -> Result<()> {
        atomic_write_text(&self.stage_path(stage), &json_py::dumps(value))?;
        let mut entry = Map::new();
        entry.insert("status".into(), Value::String("complete".into()));
        entry.insert("time_s".into(), Value::from(elapsed_s.round_to_millis()));
        entry.insert("at".into(), Value::String(now_iso()));
        self.manifest
            .stages
            .insert(stage.to_string(), Value::Object(entry));
        self.save_manifest()
    }

    /// Delete a stage and all downstream checkpoints.
    pub fn invalidate_from(&mut self, stage: &str) -> Result<()> {
        let Some(index) = STAGES.iter().position(|name| *name == stage) else {
            anyhow::bail!(
                "unknown restart stage {stage:?}; choose one of: {}",
                STAGES.join(", ")
            );
        };
        for name in &STAGES[index..] {
            self.manifest.stages.remove(*name);
            let _ = std::fs::remove_file(self.stage_path(name));
        }
        self.save_manifest()
    }

    pub fn finish(&mut self, output: Option<&str>) -> Result<()> {
        self.manifest.status = "complete".to_string();
        self.manifest.output = output.map(str::to_string);
        self.save_manifest()
    }

    pub fn fail(&mut self, error: &str) -> Result<()> {
        self.manifest.status = "failed".to_string();
        self.manifest.error = Some(error.to_string());
        self.save_manifest()
    }

    pub fn save_manifest(&mut self) -> Result<()> {
        self.manifest.updated_at = now_iso();
        let text = serde_json::to_string_pretty(&self.manifest.to_value())?;
        atomic_write_text(&self.manifest_path, &text)
    }
}

/// Python's `round(x, 3)` for the values that reach a checkpoint.
trait RoundMillis {
    fn round_to_millis(self) -> f64;
}

impl RoundMillis for f64 {
    fn round_to_millis(self) -> f64 {
        (self * 1000.0).round_ties_even() / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn source(directory: &Path) -> PathBuf {
        let path = directory.join("meeting.wav");
        std::fs::write(&path, b"audio").expect("write");
        path
    }

    #[test]
    fn run_id_is_stable_for_same_input_and_config() {
        let directory = tempfile::tempdir().expect("tempdir");
        let input = source(directory.path());
        let config = json!({"model": "large-v3", "language": "ru"});
        let root = directory.path().join("runs");
        let first = CheckpointStore::open(&input, &config, &root, false, "0.17.0").expect("open");
        let second = CheckpointStore::open(&input, &config, &root, false, "0.17.0").expect("open");
        assert_eq!(first.manifest.run_id, second.manifest.run_id);
        assert_eq!(first.manifest.run_id.len(), 20);
        assert_eq!(first.root, second.root);
    }

    #[test]
    fn checkpoint_survives_reopen_and_resume_skips_completed_stages() {
        let directory = tempfile::tempdir().expect("tempdir");
        let input = source(directory.path());
        let root = directory.path().join("runs");
        let config = json!({"model": "large-v3"});
        {
            let mut store =
                CheckpointStore::open(&input, &config, &root, false, "0.17.0").expect("open");
            store
                .complete_stage(
                    "transcribe",
                    &json!({"segments": [{"text": "привет"}], "language": "ru"}),
                    1.2345,
                )
                .expect("complete");
        }
        let store = CheckpointStore::open(&input, &config, &root, false, "0.17.0").expect("reopen");
        let loaded = store.load("transcribe").expect("load").expect("checkpoint");
        assert_eq!(loaded["language"], "ru");
        assert!(store.load("align").expect("load").is_none());
        let raw = std::fs::read_to_string(store.stage_path("transcribe")).expect("read");
        assert_eq!(
            raw,
            r#"{"segments": [{"text": "привет"}], "language": "ru"}"#
        );
        let manifest = std::fs::read_to_string(&store.manifest_path).expect("read manifest");
        assert!(manifest.contains("\"time_s\": 1.234"), "{manifest}");
        assert_eq!(store.manifest.status, "running");
    }

    #[test]
    fn invalidate_removes_stage_and_downstream() {
        let directory = tempfile::tempdir().expect("tempdir");
        let input = source(directory.path());
        let root = directory.path().join("runs");
        let mut store =
            CheckpointStore::open(&input, &json!({}), &root, false, "0.17.0").expect("open");
        store
            .complete_stage("preprocess", &json!("a.wav"), 0.1)
            .expect("preprocess");
        store
            .complete_stage("transcribe", &json!({}), 1.0)
            .expect("transcribe");
        store.invalidate_from("transcribe").expect("invalidate");
        assert!(store.load("preprocess").expect("load").is_some());
        assert!(store.load("transcribe").expect("load").is_none());
        assert!(store.invalidate_from("nope").is_err());
    }
}
