//! Diarize an existing meeting note and update it in place.
//!
//! Mirrors the Python phase 2: the transcript text is preserved, only speaker
//! labels are added; the artifact gets the labeled segments and the report, and
//! the note gets `Speakers`, `speakers`, `reanalyze` and `diarization_ts`.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::Local;
use regex::Regex;
use serde_json::{Map, Value};

use crate::attribution::load_audio_data;
use crate::diarize::{
    assign_speakers, diarization_report, diarize, hygiene, DiarizationParams, DiarizerBackend,
};
use crate::format::{build_speaker_legend, format_time};
use crate::markdown::parse_meeting;
use crate::util::atomic_write_text;
use crate::yaml::Node;

#[derive(Debug, Clone)]
pub struct DiarizeMeetingOptions {
    pub audio_file: Option<PathBuf>,
    pub min_speakers: i64,
    pub max_speakers: i64,
    pub num_speakers: Option<i64>,
    pub expected_speakers: Option<i64>,
    pub diarizer: DiarizerBackend,
    pub force: bool,
    /// ISO timestamp override for tests and replays.
    pub at: Option<String>,
}

#[derive(Debug)]
pub struct DiarizedMeeting {
    pub segments: usize,
    pub clusters: usize,
}

/// Run diarization on the recording behind an existing note and write it back in place.
pub fn diarize_meeting(
    meeting_path: &Path,
    opts: &DiarizeMeetingOptions,
) -> Result<DiarizedMeeting> {
    let text = std::fs::read_to_string(meeting_path)
        .with_context(|| format!("read meeting note {}", meeting_path.display()))?;
    let doc = parse_meeting(&text)?;
    if doc.section("Speakers").is_some() && !opts.force {
        anyhow::bail!("already diarized — pass --force to re-diarize");
    }
    let stored = load_audio_data(meeting_path, &doc)?;
    let segments = stored
        .get("segments")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if segments.is_empty() {
        anyhow::bail!("в артефакте нет сегментов: диаризовать нечего");
    }

    let source = opts
        .audio_file
        .clone()
        .or_else(|| {
            doc.frontmatter_value("audio_file")
                .and_then(Node::as_str)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            stored
                .get("audio_file")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_default();
    if source.as_os_str().is_empty() || !source.is_file() {
        anyhow::bail!("исходное аудио недоступно: {}", source.display());
    }

    let audio = crate::audio::load_mono_16k(&source)?;
    let params = DiarizationParams {
        speakers: opts.num_speakers.map(|count| count.clamp(1, 255) as u8),
        min_speakers: opts.min_speakers.clamp(1, 255) as u8,
        max_speakers: opts.max_speakers.clamp(1, 255) as u8,
        model_dir: None,
        backend: opts.diarizer,
    };
    if params.min_speakers > params.max_speakers {
        anyhow::bail!("speaker range must satisfy 1 <= min_speakers <= max_speakers");
    }
    let turns = diarize(&audio, &params)?;
    let mut labeled = segments;
    assign_speakers(&mut labeled, &turns);
    let (labeled, merged) = hygiene(&labeled, opts.num_speakers.is_some());
    for record in &merged {
        eprintln!(
            "diarization: {} merged into {} ({} segments)",
            record["from"].as_str().unwrap_or("?"),
            record["to"].as_str().unwrap_or("?"),
            record["segments"]
        );
    }
    let report = diarization_report(&labeled, opts.num_speakers, opts.expected_speakers);
    for warning in report["warnings"].as_array().into_iter().flatten() {
        eprintln!("diarization: {}", warning.as_str().unwrap_or(""));
    }
    let at = opts.at.clone().unwrap_or_else(|| {
        Local::now()
            .naive_local()
            .format("%Y-%m-%dT%H:%M:%S%.6f")
            .to_string()
    });

    let (updated, data) = render_diarized(&text, &stored, &labeled, &report, &at)?;
    let relative = doc
        .frontmatter_value("audio_data")
        .and_then(Node::as_str)
        .unwrap_or_default();
    let artifact = meeting_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(relative);
    atomic_write_text(&artifact, &serde_json::to_string_pretty(&data)?)?;
    atomic_write_text(meeting_path, &updated)?;

    let clusters = report
        .get("clusters")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    Ok(DiarizedMeeting {
        segments: labeled.len(),
        clusters,
    })
}

/// Apply already computed speaker labels to a note and its artifact.
///
/// Kept separate from the audio call so the note contract is testable without models.
pub(crate) fn render_diarized(
    text: &str,
    stored: &Value,
    segments: &[Value],
    report: &Value,
    at: &str,
) -> Result<(String, Value)> {
    let mut doc = parse_meeting(text)?;
    let legend = build_speaker_legend(segments);

    // One queue entry per segment preserves the segment-to-line order even when a
    // segment has no speaker: a missing label must consume its own line, not shift
    // the next segment's label onto an earlier line with the same timestamp.
    let mut ts_to_speakers: HashMap<String, VecDeque<Option<String>>> = HashMap::new();
    for segment in segments {
        let ts = format_time(segment.get("start").and_then(Value::as_f64).unwrap_or(0.0));
        let label = segment
            .get("speaker")
            .and_then(Value::as_str)
            .and_then(|id| legend.iter().find(|(legend_id, _)| legend_id == id))
            .map(|(_, label)| label.clone());
        ts_to_speakers.entry(ts).or_default().push_back(label);
    }

    let line_ts = Regex::new(r"^\[(\d[\d:]+)]").expect("valid timestamp regex");
    let prefix = Regex::new(r"^(?:Speaker [A-Z]{1,2}|SPEAKER_\d+|Unknown|None):\s*")
        .expect("valid speaker prefix regex");
    let existing_transcript = doc.section("Transcript").unwrap_or("").to_string();
    let mut new_lines: Vec<String> = Vec::new();
    for line in existing_transcript.split('\n') {
        let mut out_line = line.to_string();
        if let Some(found) = line_ts.captures(line) {
            let ts = &found[1];
            if let Some(entries) = ts_to_speakers.get_mut(ts) {
                if let Some(Some(speaker)) = entries.pop_front() {
                    if let Some(bracket) = line.find("] ") {
                        let mut text_part = line[bracket + 2..].to_string();
                        while let Some(found) = prefix.find(&text_part) {
                            if found.start() != 0 {
                                break;
                            }
                            text_part = text_part[found.end()..].to_string();
                        }
                        out_line = if text_part.is_empty() {
                            format!("[{ts}] {speaker}:")
                        } else {
                            format!("[{ts}] {speaker}: {text_part}")
                        };
                    }
                }
            }
        }
        new_lines.push(out_line);
    }
    let transcript_content = new_lines.join("\n");

    let speaker_lines: Vec<String> = legend
        .iter()
        .map(|(id, label)| format!("- **{label}**: {id}"))
        .collect();
    doc.replace_section("Speakers", &speaker_lines.join("\n"), Some("Transcript"));
    doc.replace_section("Transcript", &transcript_content, None);
    doc.set_frontmatter(
        "speakers",
        Node::Map(
            legend
                .iter()
                .map(|(id, label)| (id.clone(), Node::Str(label.clone())))
                .collect(),
        ),
    );
    doc.set_frontmatter("reanalyze", Node::Bool(true));
    doc.set_frontmatter("diarization_ts", Node::Str(at.to_string()));

    let mut data = stored.clone();
    if let Some(object) = data.as_object_mut() {
        object.insert("segments".into(), Value::Array(segments.to_vec()));
        object.insert("diarization".into(), report.clone());
    } else {
        let mut object = Map::new();
        object.insert("segments".into(), Value::Array(segments.to_vec()));
        object.insert("diarization".into(), report.clone());
        data = Value::Object(object);
    }

    Ok((doc.to_markdown(), data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{format_meeting_note, format_segment};
    use serde_json::json;

    fn artifact() -> Value {
        json!({
            "audio_file": "2026-01-01_test.wav",
            "language": "ru",
            "model": "gigaam-v4",
            "processing_time_s": 1.0,
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "привет"},
                {"start": 2.0, "end": 4.0, "text": "да"}
            ]
        })
    }

    fn labeled() -> Vec<Value> {
        vec![
            json!({"start": 0.0, "end": 2.0, "text": "привет", "speaker": "SPEAKER_00"}),
            json!({"start": 2.0, "end": 4.0, "text": "да", "speaker": "SPEAKER_01"}),
        ]
    }

    #[test]
    fn labels_note_and_artifact_preserving_transcript_bytes() {
        let base = artifact();
        let note = format_meeting_note(&base, ".audio-data/test.json").expect("note");
        assert!(note.contains("[00:00] Unknown: привет"));
        let report = json!({"clusters": [], "warnings": []});
        let (updated, data) = render_diarized(
            &note,
            &base,
            &labeled(),
            &report,
            "2026-01-01T12:00:00.000000",
        )
        .expect("diarized");

        assert!(updated.contains("## Speakers"));
        assert!(updated.contains("- **Speaker A**: SPEAKER_00"));
        assert!(updated.contains("- **Speaker B**: SPEAKER_01"));
        assert!(updated.contains("[00:00] Speaker A: привет"));
        assert!(updated.contains("[00:02] Speaker B: да"));
        let updated_doc = parse_meeting(&updated).expect("updated note");
        assert_eq!(
            updated_doc
                .frontmatter_value("diarization_ts")
                .and_then(Node::as_str),
            Some("2026-01-01T12:00:00.000000")
        );
        assert!(updated.contains("reanalyze: true"));
        assert_eq!(data["segments"][0]["speaker"], "SPEAKER_00");
        assert_eq!(data["diarization"], report);
        assert_eq!(data["audio_file"], base["audio_file"]);

        let actual_doc = parse_meeting(&updated).expect("actual note");
        let legend = build_speaker_legend(&labeled());
        let expected_transcript = labeled()
            .iter()
            .map(|segment| format_segment(segment, Some(&legend)))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            actual_doc.section("Transcript"),
            Some(expected_transcript.as_str())
        );
    }

    #[test]
    fn preserves_manual_text_and_strips_stacked_prefixes() {
        let base = artifact();
        let note = "---\ntype: meeting\naudio_file: 2026-01-01_test.wav\naudio_data: .audio-data/test.json\n---\n\n## Transcript\n\n[00:00] Unknown: привет, правка вручную\n[00:02] Speaker A: Unknown: да\n";
        let (updated, _) = render_diarized(
            note,
            &base,
            &labeled(),
            &json!({}),
            "2026-01-01T12:00:00.000000",
        )
        .expect("diarized");
        assert!(updated.contains("[00:00] Speaker A: привет, правка вручную"));
        assert!(updated.contains("[00:02] Speaker B: да"));
    }

    #[test]
    fn duplicate_timestamps_are_assigned_in_segment_order() {
        let base = json!({
            "audio_file": "a.wav",
            "segments": [
                {"start": 1.0, "end": 1.4, "text": "раз"},
                {"start": 1.4, "end": 1.9, "text": "два"}
            ]
        });
        let note = "---\ntype: meeting\naudio_file: a.wav\naudio_data: .audio-data/a.json\n---\n\n## Transcript\n\n[00:01] Unknown: раз\n[00:01] Unknown: два\n";
        let segments = vec![
            json!({"start": 1.0, "end": 1.4, "text": "раз", "speaker": "SPEAKER_00"}),
            json!({"start": 1.4, "end": 1.9, "text": "два", "speaker": "SPEAKER_01"}),
        ];
        let (updated, _) =
            render_diarized(note, &base, &segments, &json!({}), "t").expect("diarized");
        assert!(updated.contains("[00:01] Speaker A: раз"));
        assert!(updated.contains("[00:01] Speaker B: два"));
    }

    #[test]
    fn diarized_transcript_text_matches_full_pipeline_lines() {
        let base = artifact();
        let phase_one = format_meeting_note(&base, ".audio-data/test.json").expect("note");
        let (updated, data) = render_diarized(
            &phase_one,
            &base,
            &labeled(),
            &json!({}),
            "2026-01-01T12:00:00.000000",
        )
        .expect("diarized");
        let full = format_meeting_note(&data, ".audio-data/test.json").expect("full note");

        fn transcript_lines(note: &str) -> Vec<String> {
            let after = note
                .split("## Transcript\n")
                .nth(1)
                .expect("transcript section");
            after
                .lines()
                .filter(|line| line.starts_with('['))
                .map(str::to_string)
                .collect()
        }

        let two_phase = transcript_lines(&updated);
        let process_full = transcript_lines(&full);
        assert_eq!(two_phase.len(), 2);
        assert_eq!(two_phase, process_full);
        assert!(two_phase[0].contains("] Speaker A:"));
    }

    #[test]
    fn unlabeled_segment_does_not_shift_the_next_speaker_in_the_same_second() {
        let base = json!({
            "audio_file": "a.wav",
            "segments": [
                {"start": 1.0, "end": 1.4, "text": "да"},
                {"start": 1.4, "end": 1.9, "text": "нет"}
            ]
        });
        let note = "---\ntype: meeting\naudio_file: a.wav\naudio_data: .audio-data/a.json\n---\n\n## Transcript\n\n[00:01] Unknown: да\n[00:01] Unknown: нет\n";
        let segments = vec![
            json!({"start": 1.0, "end": 1.4, "text": "да", "speaker": "UNKNOWN"}),
            json!({"start": 1.4, "end": 1.9, "text": "нет", "speaker": "SPEAKER_00"}),
        ];
        let (updated, _) =
            render_diarized(note, &base, &segments, &json!({}), "t").expect("diarized");
        assert!(updated.contains("[00:01] Unknown: да"));
        assert!(updated.contains("[00:01] Speaker A: нет"));
    }

    #[test]
    fn empty_segment_text_drops_the_unknown_prefix() {
        let base = json!({
            "audio_file": "a.wav",
            "segments": [{"start": 3.0, "end": 3.0, "text": ""}]
        });
        let note = "---\ntype: meeting\naudio_file: a.wav\naudio_data: .audio-data/a.json\n---\n\n## Transcript\n\n[00:03] Unknown:\n";
        let segments = vec![json!({"start": 3.0, "end": 3.0, "text": "", "speaker": "SPEAKER_00"})];
        let (updated, _) =
            render_diarized(note, &base, &segments, &json!({}), "t").expect("diarized");
        assert!(updated.contains("[00:03] Speaker A:\n"));
        assert!(!updated.contains("[00:03] Speaker A: Unknown:"));
    }

    #[test]
    fn already_diarized_note_is_not_recomputed_without_force() {
        let dir = tempfile::tempdir().expect("tempdir");
        let note = dir.path().join("meeting.md");
        std::fs::write(
            &note,
            "---\ntype: meeting\naudio_file: missing.wav\naudio_data: .audio-data/meeting.json\n---\n\n## Speakers\n\n- **Speaker A**: SPEAKER_00\n\n## Transcript\n\n[00:00] Speaker A: привет\n",
        )
        .expect("note");
        let error = diarize_meeting(
            &note,
            &DiarizeMeetingOptions {
                audio_file: None,
                min_speakers: 2,
                max_speakers: 6,
                num_speakers: None,
                expected_speakers: None,
                diarizer: DiarizerBackend::Sherpa,
                force: false,
                at: None,
            },
        )
        .expect_err("must refuse");
        assert!(error.to_string().contains("already diarized"));
    }
}
