//! Versioned speaker attribution: append-only log plus in-place note update.
//!
//! Every manual correction is a new version. The log holds operations only; the
//! transcript text and previous versions are never rewritten.

use std::path::{Path, PathBuf};

use anyhow::Result;
use chrono::{SecondsFormat, Utc};
use regex::Regex;
use serde_json::{Map, Value};

use crate::format::format_time;
use crate::json_py;
use crate::markdown::{parse_meeting, MeetingDoc};
use crate::util::{atomic_write_text, text_sha256};
use crate::yaml::Node;

pub const LOG_DIR: &str = ".attribution";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeKind {
    Segment,
    Range,
    Cluster,
}

impl ScopeKind {
    fn as_str(self) -> &'static str {
        match self {
            ScopeKind::Segment => "segment",
            ScopeKind::Range => "range",
            ScopeKind::Cluster => "cluster",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scope {
    pub kind: ScopeKind,
    pub index: Option<i64>,
    pub start: Option<f64>,
    pub end: Option<f64>,
}

impl Scope {
    pub fn segment(index: i64) -> Self {
        Self {
            kind: ScopeKind::Segment,
            index: Some(index),
            start: None,
            end: None,
        }
    }

    pub fn range(start: f64, end: f64) -> Result<Self> {
        let scope = Self {
            kind: ScopeKind::Range,
            index: None,
            start: Some(start),
            end: Some(end),
        };
        scope.validate()?;
        Ok(scope)
    }

    pub fn cluster(start: Option<f64>, end: Option<f64>) -> Result<Self> {
        let scope = Self {
            kind: ScopeKind::Cluster,
            index: None,
            start,
            end,
        };
        scope.validate()?;
        Ok(scope)
    }

    fn validate(&self) -> Result<()> {
        match self.kind {
            ScopeKind::Segment if self.index.is_none() => {
                anyhow::bail!("segment scope requires index")
            }
            ScopeKind::Range => match (self.start, self.end) {
                (Some(start), Some(end)) if end > start => Ok(()),
                _ => anyhow::bail!("range scope requires start < end"),
            },
            ScopeKind::Cluster => {
                if self.start.is_some() != self.end.is_some() {
                    anyhow::bail!("cluster scope range needs both bounds");
                }
                Ok(())
            }
            ScopeKind::Segment => Ok(()),
        }
    }

    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("kind".into(), Value::String(self.kind.as_str().into()));
        if let Some(index) = self.index {
            map.insert("index".into(), Value::from(index));
        }
        if let Some(start) = self.start {
            map.insert("start".into(), Value::from(start));
        }
        if let Some(end) = self.end {
            map.insert("end".into(), Value::from(end));
        }
        Value::Object(map)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Version {
    pub version: i64,
    pub base_version: i64,
    pub at: String,
    pub author: String,
    pub operations: Vec<Value>,
    pub note_before_sha256: String,
    pub reason: String,
}

impl Version {
    /// Render one log line in dataclass field order with Python separators.
    pub fn to_line(&self) -> String {
        let mut map = Map::new();
        map.insert("version".into(), Value::from(self.version));
        map.insert("base_version".into(), Value::from(self.base_version));
        map.insert("at".into(), Value::String(self.at.clone()));
        map.insert("author".into(), Value::String(self.author.clone()));
        map.insert("operations".into(), Value::Array(self.operations.clone()));
        map.insert(
            "note_before_sha256".into(),
            Value::String(self.note_before_sha256.clone()),
        );
        map.insert("reason".into(), Value::String(self.reason.clone()));
        json_py::dumps(&Value::Object(map))
    }
}

pub fn log_path(meeting: &Path) -> PathBuf {
    let stem = meeting
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("meeting");
    meeting
        .with_file_name(LOG_DIR)
        .join(format!("{stem}.jsonl"))
}

pub fn load_versions(path: &Path) -> Result<Vec<Version>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(path)?;
    let mut versions = Vec::new();
    for (number, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let payload: Value = serde_json::from_str(line).map_err(|error| {
            anyhow::anyhow!(
                "{}:{}: некорректная строка лога: {error}",
                path.display(),
                number + 1
            )
        })?;
        versions.push(Version {
            version: payload.get("version").and_then(Value::as_i64).unwrap_or(0),
            base_version: payload
                .get("base_version")
                .and_then(Value::as_i64)
                .unwrap_or(0),
            at: payload
                .get("at")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            author: payload
                .get("author")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            operations: payload
                .get("operations")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
            note_before_sha256: payload
                .get("note_before_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            reason: payload
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        });
    }
    Ok(versions)
}

pub fn current_version(path: &Path) -> Result<i64> {
    Ok(load_versions(path)?
        .last()
        .map(|version| version.version)
        .unwrap_or(0))
}

/// The label `format_segment` would print for this acoustic id.
pub fn rendered_label(speaker_id: &str, speakers: &[(String, Node)]) -> String {
    if let Some((_, value)) = speakers.iter().find(|(id, _)| id == speaker_id) {
        return value
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| "Unknown".to_string());
    }
    if speaker_id == "UNKNOWN" {
        "Unknown".to_string()
    } else {
        speaker_id.to_string()
    }
}

fn segment_speaker(segment: &Value) -> String {
    segment
        .get("speaker")
        .and_then(Value::as_str)
        .unwrap_or("UNKNOWN")
        .to_string()
}

fn segment_time(segment: &Value, key: &str) -> f64 {
    segment.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

fn affected(segments: &[Value], scope: &Scope) -> Result<Vec<usize>> {
    match scope.kind {
        ScopeKind::Segment => {
            let index = scope.index.unwrap_or(-1);
            if index < 0 || index as usize >= segments.len() {
                anyhow::bail!(
                    "сегмент {index} вне диапазона 0..{}",
                    segments.len().saturating_sub(1)
                );
            }
            Ok(vec![index as usize])
        }
        ScopeKind::Range => {
            let (start, end) = (scope.start.unwrap_or(0.0), scope.end.unwrap_or(0.0));
            let picked: Vec<usize> = segments
                .iter()
                .enumerate()
                .filter(|(_, segment)| {
                    segment_time(segment, "start") >= start && segment_time(segment, "end") <= end
                })
                .map(|(index, _)| index)
                .collect();
            if picked.is_empty() {
                anyhow::bail!("в указанном диапазоне нет целых реплик");
            }
            Ok(picked)
        }
        ScopeKind::Cluster => {
            let picked: Vec<usize> = segments
                .iter()
                .enumerate()
                .filter(|(_, segment)| match (scope.start, scope.end) {
                    (Some(start), Some(end)) => {
                        segment_time(segment, "start") >= start
                            && segment_time(segment, "end") <= end
                    }
                    _ => true,
                })
                .map(|(index, _)| index)
                .collect();
            if picked.is_empty() {
                anyhow::bail!("в указанном диапазоне нет реплик");
            }
            Ok(picked)
        }
    }
}

#[derive(Debug)]
pub struct PlannedCorrection {
    pub markdown: String,
    pub operation: Value,
    pub affected: Vec<usize>,
}

/// Return the updated markdown and operation; nothing is written here.
pub fn plan_correction(
    meeting_path: &Path,
    scope: &Scope,
    speaker_id: &str,
    label: Option<&str>,
    target_speaker_id: Option<&str>,
    version: i64,
    audio_data: Option<&Path>,
) -> Result<PlannedCorrection> {
    let text = std::fs::read_to_string(meeting_path)?;
    let doc = parse_meeting(&text)?;
    let stored = match audio_data {
        Some(path) => read_audio_data(path)?,
        None => load_audio_data(meeting_path, &doc)?,
    };
    let segments: &[Value] = stored
        .get("segments")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if segments.is_empty() {
        anyhow::bail!("в артефакте нет сегментов: правка спикера невозможна");
    }

    let known: Vec<String> = segments.iter().map(segment_speaker).collect();
    if !known.iter().any(|speaker| speaker == speaker_id) {
        anyhow::bail!("спикер {speaker_id} отсутствует в транскрипте");
    }

    let mut picked = affected(segments, scope)?;
    if scope.kind == ScopeKind::Cluster {
        picked.retain(|index| known[*index] == speaker_id);
        if picked.is_empty() {
            anyhow::bail!("реплик {speaker_id} в указанной области нет");
        }
    }

    let mut speakers: Vec<(String, Node)> = match doc.frontmatter_value("speakers") {
        Some(Node::Map(entries)) => entries.clone(),
        _ => Vec::new(),
    };
    let old_label = rendered_label(speaker_id, &speakers);

    let target_id = target_speaker_id.unwrap_or(speaker_id).to_string();
    if target_id != speaker_id && !known.contains(&target_id) {
        anyhow::bail!("целевой спикер {target_id} отсутствует в транскрипте");
    }
    if target_id == speaker_id && label.is_none() {
        anyhow::bail!("нужна новая метка или другой существующий спикер");
    }

    let cluster_all: Vec<usize> = known
        .iter()
        .enumerate()
        .filter(|(_, speaker)| **speaker == speaker_id)
        .map(|(index, _)| index)
        .collect();
    let mut sorted_picked = picked.clone();
    sorted_picked.sort_unstable();
    let mut sorted_cluster = cluster_all.clone();
    sorted_cluster.sort_unstable();
    let partial_label =
        label.is_some() && target_id == speaker_id && sorted_picked != sorted_cluster;

    let new_label = match label {
        Some(label) if target_id == speaker_id => label.to_string(),
        _ => rendered_label(&target_id, &speakers),
    };
    if new_label.is_empty() || new_label == target_id {
        anyhow::bail!("у спикера {target_id} нет метки в заметке");
    }

    let mut doc = doc;
    let section = doc.section("Transcript").unwrap_or("").to_string();
    let mut lines: Vec<String> = section.split('\n').map(str::to_string).collect();
    let line_regex = Regex::new(r"^\[([\d:]+)\]\s(.*?):\s(.*)$").expect("valid line regex");
    let mut used: Vec<usize> = Vec::new();
    let mut relabelled_lines = 0_usize;
    let mut preserved_lines = 0_usize;

    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for index in &picked {
        let stamp = format_time(segment_time(&segments[*index], "start"));
        match groups.iter_mut().find(|(name, _)| *name == stamp) {
            Some((_, indexes)) => indexes.push(*index),
            None => groups.push((stamp, vec![*index])),
        }
    }

    for (stamp, indexes) in &groups {
        let matches_line = |number: usize| -> Option<regex::Captures<'_>> {
            if used.contains(&number) {
                return None;
            }
            match line_regex.captures(&lines[number]) {
                Some(found) if &found[1] == stamp => Some(found),
                _ => None,
            }
        };
        let mut candidates: Vec<usize> = (0..lines.len())
            .filter(|number| matches_line(*number).is_some())
            .collect();
        if candidates.len() < indexes.len() {
            anyhow::bail!(
                "в заметке {} строк на {stamp}, а реплик {}; заметка и артефакт разошлись — правка отменена",
                candidates.len(),
                indexes.len()
            );
        }
        for index in indexes {
            let expected = if target_id == speaker_id {
                old_label.clone()
            } else {
                rendered_label(&segment_speaker(&segments[*index]), &speakers)
            };
            let matched = candidates
                .iter()
                .copied()
                .find(|number| {
                    line_regex
                        .captures(&lines[*number])
                        .map(|found| found[2] == expected)
                        .unwrap_or(false)
                })
                .unwrap_or(candidates[0]);
            candidates.retain(|number| *number != matched);
            used.push(matched);
            let found = line_regex
                .captures(&lines[matched])
                .expect("candidate matched");
            let actual = found[2].to_string();
            if actual != expected {
                if scope.kind == ScopeKind::Cluster {
                    preserved_lines += 1;
                    continue;
                }
                relabelled_lines += 1;
            }
            lines[matched] = format!("[{stamp}] {new_label}: {}", &found[3]);
        }
    }

    doc.replace_section("Transcript", &lines.join("\n"), None);
    if target_id == speaker_id && !partial_label {
        match speakers.iter_mut().find(|(id, _)| id == speaker_id) {
            Some((_, value)) => *value = Node::Str(new_label.clone()),
            None => speakers.push((speaker_id.to_string(), Node::Str(new_label.clone()))),
        }
        doc.set_frontmatter("speakers", Node::Map(speakers));
        let legend = doc.section("Speakers").unwrap_or("").to_string();
        if !legend.is_empty() {
            doc.replace_section(
                "Speakers",
                &legend.replace(&format!("**{old_label}**"), &format!("**{new_label}**")),
                None,
            );
        }
    }

    doc.set_frontmatter("attribution_version", Node::Int(version));
    doc.set_frontmatter("reanalyze", Node::Bool(true));

    let mut operation = Map::new();
    operation.insert("scope".into(), scope.to_json());
    operation.insert("speaker".into(), Value::String(speaker_id.to_string()));
    operation.insert("target_speaker".into(), Value::String(target_id));
    operation.insert("label_before".into(), Value::String(old_label));
    operation.insert("label_after".into(), Value::String(new_label));
    operation.insert("segments".into(), Value::from(picked.len()));
    operation.insert("relabelled_lines".into(), Value::from(relabelled_lines));
    operation.insert("preserved_lines".into(), Value::from(preserved_lines));
    operation.insert("partial".into(), Value::Bool(partial_label));

    Ok(PlannedCorrection {
        markdown: doc.to_markdown(),
        operation: Value::Object(operation),
        affected: picked,
    })
}

fn read_audio_data(path: &Path) -> Result<Value> {
    if !path.exists() {
        anyhow::bail!("нет артефакта сегментов: {}", path.display());
    }
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(&text).map_err(|error| {
        anyhow::anyhow!("повреждён артефакт сегментов: {} — {error}", path.display())
    })
}

/// The artifact path recorded in the note frontmatter.
pub fn load_audio_data(meeting_path: &Path, doc: &MeetingDoc) -> Result<Value> {
    let relative = doc
        .frontmatter_value("audio_data")
        .and_then(Node::as_str)
        .unwrap_or_default();
    if relative.is_empty() {
        anyhow::bail!("Meeting note has no audio_data path in frontmatter");
    }
    let path = meeting_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(relative);
    if !path.exists() {
        anyhow::bail!("Audio data not found: {}", path.display());
    }
    read_audio_data(&path)
}

#[derive(Debug)]
pub struct AppliedCorrection {
    pub version: Version,
}

/// Append a version and update the note in place.
// Arguments mirror the Python API and the CLI flags one-to-one.
#[allow(clippy::too_many_arguments)]
pub fn apply_correction(
    meeting_path: &Path,
    scope: &Scope,
    speaker_id: &str,
    label: Option<&str>,
    target_speaker_id: Option<&str>,
    author: &str,
    reason: &str,
    base_version: Option<i64>,
    now: Option<&str>,
    audio_data: Option<&Path>,
) -> Result<AppliedCorrection> {
    if author.trim().is_empty() {
        anyhow::bail!("нужен автор правки");
    }
    let path = log_path(meeting_path);
    let current = current_version(&path)?;
    if let Some(expected) = base_version {
        if expected != current {
            anyhow::bail!("устаревшая база: ожидалась версия {expected}, текущая {current}");
        }
    }

    let before = std::fs::read_to_string(meeting_path)?;
    let planned = plan_correction(
        meeting_path,
        scope,
        speaker_id,
        label,
        target_speaker_id,
        current + 1,
        audio_data,
    )?;

    let version = Version {
        version: current + 1,
        base_version: current,
        at: now
            .map(str::to_string)
            .unwrap_or_else(|| Utc::now().to_rfc3339_opts(SecondsFormat::Secs, false)),
        author: author.to_string(),
        operations: vec![planned.operation],
        note_before_sha256: text_sha256(&before),
        reason: reason.to_string(),
    };

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let previous_size = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
    {
        use std::io::Write;
        let mut handle = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        handle.write_all(version.to_line().as_bytes())?;
        handle.write_all(b"\n")?;
        handle.flush()?;
    }
    if let Err(error) = atomic_write_text(meeting_path, &planned.markdown) {
        let handle = std::fs::OpenOptions::new().write(true).open(&path)?;
        handle.set_len(previous_size)?;
        return Err(error);
    }
    Ok(AppliedCorrection { version })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOTE: &str = "---\ntype: meeting\ntitle: 2026-11-10 meeting\ndate: '2026-11-10'\naudio_file: /Users/demo/Movies/demo.mp3\naudio_data: .audio-data/demo.json\nspeakers:\n  SPEAKER_00: Speaker A\n  SPEAKER_01: Speaker B\n---\n\n## Speakers\n\n- **Speaker A**: SPEAKER_00\n- **Speaker B**: SPEAKER_01\n\n## Transcript\n\n[00:01] Speaker A: первая реплика\n[00:05] Speaker B: вторая реплика\n[00:10] Speaker A: третья реплика, текст не трогаем\n";

    const SEGMENTS: &str = r#"{"audio_file": "/Users/demo/Movies/demo.mp3", "language": "ru", "model": "large-v3", "processing_time_s": 1.0, "segments": [
  {"start": 1.0, "end": 4.0, "text": "первая реплика", "speaker": "SPEAKER_00"},
  {"start": 5.0, "end": 8.0, "text": "вторая реплика", "speaker": "SPEAKER_01"},
  {"start": 10.0, "end": 14.0, "text": "третья реплика, текст не трогаем", "speaker": "SPEAKER_00"}
]}"#;

    fn fixture() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().expect("tempdir");
        let meetings = directory.path().join("meetings");
        std::fs::create_dir_all(meetings.join(".audio-data")).expect("dirs");
        let note = meetings.join("demo.md");
        std::fs::write(&note, NOTE).expect("note");
        std::fs::write(meetings.join(".audio-data/demo.json"), SEGMENTS).expect("artifact");
        (directory, note)
    }

    #[test]
    fn whole_cluster_rename_updates_note_legend_and_log() {
        let (_directory, note) = fixture();
        let applied = apply_correction(
            &note,
            &Scope::cluster(None, None).expect("scope"),
            "SPEAKER_00",
            Some("[[actors/demo|Демо]]"),
            None,
            "anton",
            "узнал голос",
            None,
            Some("2026-11-13T10:00:00+00:00"),
            None,
        )
        .expect("apply");
        assert_eq!(applied.version.version, 1);

        let text = std::fs::read_to_string(&note).expect("read");
        assert!(
            text.contains("SPEAKER_00: '[[actors/demo|Демо]]'")
                || text.contains("SPEAKER_00: \"[[actors/demo|Демо]]\""),
            "{text}"
        );
        assert!(text.contains("attribution_version: 1"), "{text}");
        assert!(text.contains("reanalyze: true"));
        assert!(text.contains("[00:01] [[actors/demo|Демо]]: первая реплика"));
        assert!(text.contains("[00:10] [[actors/demo|Демо]]: третья реплика, текст не трогаем"));
        assert!(text.contains("- **[[actors/demo|Демо]]**: SPEAKER_00"));
        assert!(text.contains("[00:05] Speaker B: вторая реплика"));

        let versions = load_versions(&log_path(&note)).expect("versions");
        assert_eq!(versions.len(), 1);
        assert_eq!(versions[0].version, 1);
        assert_eq!(versions[0].operations[0]["segments"], 2);
        assert_eq!(versions[0].reason, "узнал голос");
    }

    #[test]
    fn single_segment_relabel_keeps_cluster_label() {
        let (_directory, note) = fixture();
        apply_correction(
            &note,
            &Scope::segment(0),
            "SPEAKER_00",
            Some("Демо"),
            None,
            "anton",
            "",
            None,
            None,
            None,
        )
        .expect("apply");
        let text = std::fs::read_to_string(&note).expect("read");
        assert!(text.contains("[00:01] Демо: первая реплика"));
        assert!(text.contains("[00:10] Speaker A: третья реплика"));
        assert!(
            text.contains("SPEAKER_00: Speaker A"),
            "cluster label kept:\n{text}"
        );
        let versions = load_versions(&log_path(&note)).expect("versions");
        assert_eq!(versions[0].operations[0]["partial"], true);
    }

    #[test]
    fn cluster_edit_preserves_hand_labelled_lines() {
        let (_directory, note) = fixture();
        let mut text = std::fs::read_to_string(&note).expect("read");
        text = text.replace("[00:10] Speaker A:", "[00:10] Ромащенко:");
        std::fs::write(&note, text).expect("write");

        apply_correction(
            &note,
            &Scope::cluster(None, None).expect("scope"),
            "SPEAKER_00",
            Some("Демо"),
            None,
            "anton",
            "",
            None,
            None,
            None,
        )
        .expect("apply");
        let text = std::fs::read_to_string(&note).expect("read");
        assert!(text.contains("[00:01] Демо: первая реплика"));
        assert!(text.contains("[00:10] Ромащенко: третья реплика"), "{text}");
        let versions = load_versions(&log_path(&note)).expect("versions");
        assert_eq!(versions[0].operations[0]["preserved_lines"], 1);
    }

    #[test]
    fn rejects_unknown_speaker_and_stale_base() {
        let (_directory, note) = fixture();
        let error = plan_correction(
            &note,
            &Scope::cluster(None, None).expect("scope"),
            "SPEAKER_09",
            Some("X"),
            None,
            1,
            None,
        )
        .expect_err("unknown speaker");
        assert!(error.to_string().contains("SPEAKER_09"));

        let error = apply_correction(
            &note,
            &Scope::cluster(None, None).expect("scope"),
            "SPEAKER_00",
            Some("X"),
            None,
            "anton",
            "",
            Some(3),
            None,
            None,
        )
        .expect_err("stale base");
        assert!(error.to_string().contains("устаревшая база"));
    }

    #[test]
    fn log_line_matches_python_json() {
        let version = Version {
            version: 1,
            base_version: 0,
            at: "2026-11-13T10:00:00+00:00".into(),
            author: "anton".into(),
            operations: vec![Value::Object(Map::from_iter([
                ("speaker".to_string(), Value::String("SPEAKER_00".into())),
                ("segments".to_string(), Value::from(2)),
            ]))],
            note_before_sha256: "abc".into(),
            reason: "узнал голос".into(),
        };
        assert_eq!(
            version.to_line(),
            r#"{"version": 1, "base_version": 0, "at": "2026-11-13T10:00:00+00:00", "author": "anton", "operations": [{"speaker": "SPEAKER_00", "segments": 2}], "note_before_sha256": "abc", "reason": "узнал голос"}"#
        );
    }
}
