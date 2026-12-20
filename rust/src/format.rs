//! Format stage: turn the `.audio-data` artifact into the canonical note.

use anyhow::Result;
use chrono::Local;
use regex::Regex;
use serde_json::Value;

use crate::yaml::{self, Frontmatter, Node};

/// Format seconds as `MM:SS` or `H:MM:SS` (truncating, like `int()`).
pub fn format_time(seconds: f64) -> String {
    let total = seconds as i64;
    let hours = total / 3600;
    let remainder = total % 3600;
    let minutes = remainder / 60;
    let secs = remainder % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes:02}:{secs:02}")
    }
}

/// Speaker letter: A, B, ..., Z, AA, AB, ...
pub fn speaker_letter(index: usize) -> String {
    if index < 26 {
        return format!("{}", (b'A' + index as u8) as char);
    }
    let first = (b'A' + (index / 26 - 1) as u8) as char;
    let second = (b'A' + (index % 26) as u8) as char;
    format!("{first}{second}")
}

fn speaker_label(index: usize) -> String {
    format!("Speaker {}", speaker_letter(index))
}

/// Map speaker IDs to friendly labels in order of first appearance.
pub fn build_speaker_legend(segments: &[Value]) -> Vec<(String, String)> {
    let mut legend: Vec<(String, String)> = Vec::new();
    for segment in segments {
        let speaker = segment
            .get("speaker")
            .and_then(Value::as_str)
            .unwrap_or("UNKNOWN");
        if speaker != "UNKNOWN" && !legend.iter().any(|(id, _)| id == speaker) {
            legend.push((speaker.to_string(), speaker_label(legend.len())));
        }
    }
    legend
}

fn truthy_speaker(segment: &Value) -> bool {
    match segment.get("speaker") {
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Null) | None => false,
        Some(other) => !other.is_null(),
    }
}

/// Format one segment as `[MM:SS] Speaker: text` (no trailing space when empty).
pub fn format_segment(segment: &Value, legend: Option<&[(String, String)]>) -> String {
    let start = segment.get("start").and_then(Value::as_f64).unwrap_or(0.0);
    let speaker_id = segment
        .get("speaker")
        .map(json_str)
        .unwrap_or_else(|| "UNKNOWN".to_string());
    let text = segment
        .get("text")
        .map(json_str)
        .unwrap_or_default()
        .trim()
        .to_string();

    let speaker = match legend.and_then(|legend| legend.iter().find(|(id, _)| *id == speaker_id)) {
        Some((_, label)) => label.clone(),
        None if speaker_id == "UNKNOWN" => "Unknown".to_string(),
        None => speaker_id,
    };

    let prefix = format!("[{}] {speaker}:", format_time(start));
    if text.is_empty() {
        prefix
    } else {
        format!("{prefix} {text}")
    }
}

fn json_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(flag) => if *flag { "True" } else { "False" }.to_string(),
        Value::Number(number) => number.to_string(),
        other => other.to_string(),
    }
}

/// Total audio duration from segment timestamps.
pub fn compute_duration(segments: &[Value]) -> f64 {
    segments
        .iter()
        .filter_map(|segment| segment.get("end").and_then(Value::as_f64))
        .fold(0.0_f64, f64::max)
}

fn segments_of(data: &Value) -> &[Value] {
    data.get("segments")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn text_of<'a>(data: &'a Value, key: &str, fallback: &'a str) -> String {
    match data.get(key) {
        Some(Value::String(text)) => text.clone(),
        Some(other) => json_str(other),
        None => fallback.to_string(),
    }
}

fn legend_lines(legend: &[(String, String)]) -> Vec<String> {
    legend
        .iter()
        .map(|(speaker_id, label)| format!("- **{label}**: {speaker_id}"))
        .collect()
}

/// The auto-generated title of a dated recording: `2026-11-26 meeting`.
///
/// The list recognises this shape to show the file name instead, so the two places must not drift.
pub fn auto_title(date: &str) -> String {
    format!("{date} meeting")
}

/// Title for a recording whose file name carries no date: the file name itself.
fn audio_stem(audio_file: &str) -> String {
    std::path::Path::new(audio_file)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("meeting")
        .to_string()
}

/// The date a recording carries in its own name: `2026-11-26_…` or `26.11.2026`.
pub fn date_from_name(audio_file: &str) -> Option<chrono::NaiveDate> {
    let file_name = std::path::Path::new(audio_file).file_name()?.to_str()?;
    let iso = Regex::new(r"(\d{4})-(\d{2})-(\d{2})").expect("valid iso date regex");
    if let Some(found) = iso.captures(file_name) {
        return chrono::NaiveDate::from_ymd_opt(
            found[1].parse().ok()?,
            found[2].parse().ok()?,
            found[3].parse().ok()?,
        );
    }
    let dotted = Regex::new(r"(\d{1,2})\.(\d{1,2})\.(\d{4})").expect("valid dotted date regex");
    let found = dotted.captures(file_name)?;
    chrono::NaiveDate::from_ymd_opt(
        found[3].parse().ok()?,
        found[2].parse().ok()?,
        found[1].parse().ok()?,
    )
}

/// The day the audio file was last written. Weakest evidence of when the meeting happened: for a
/// downloaded or copied recording it is the transfer day, so the container stamp is tried first.
fn date_of_file(audio_file: &str) -> Option<chrono::NaiveDate> {
    let modified = std::fs::metadata(audio_file).ok()?.modified().ok()?;
    Some(chrono::DateTime::<Local>::from(modified).date_naive())
}

/// Format the artifact as the reactive-pipeline meeting note.
pub fn format_meeting_note(data: &Value, audio_data_path: &str) -> Result<String> {
    let segments = segments_of(data);
    let audio_file = text_of(data, "audio_file", "unknown");
    let language = text_of(data, "language", "unknown");
    let model = text_of(data, "model", "unknown");
    let processing_time = data
        .get("processing_time_s")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    let has_speakers = segments.iter().any(truthy_speaker);
    let legend = if has_speakers {
        build_speaker_legend(segments)
    } else {
        Vec::new()
    };
    let duration = compute_duration(segments);

    let dated = date_from_name(&audio_file);
    // The name carries the date a human gave the recording; when it has none, the container's own
    // creation stamp (an m4a from a phone writes one) beats the day the file was last written.
    let date_str = dated
        .or_else(|| crate::audio::probe_creation_date(std::path::Path::new(&audio_file)))
        .or_else(|| date_of_file(&audio_file))
        .map(|date| date.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| Local::now().format("%Y-%m-%d").to_string());
    // A name without a date would give every such file the same title (`2026-11-29 meeting`), so
    // an undated recording is titled after the file it came from. Dated names keep the old form.
    let title = match dated {
        Some(_) => auto_title(&date_str),
        None => audio_stem(&audio_file),
    };

    let mut frontmatter: Frontmatter = vec![
        ("type".to_string(), Node::Str("meeting".into())),
        ("title".to_string(), Node::Str(title)),
        ("date".to_string(), Node::Str(date_str)),
        ("duration".to_string(), Node::Str(format_time(duration))),
        ("language".to_string(), Node::Str(language)),
        ("model".to_string(), Node::Str(model)),
        (
            "processing_time_s".to_string(),
            Node::Float(processing_time),
        ),
        ("reanalyze".to_string(), Node::Bool(true)),
        ("audio_file".to_string(), Node::Str(audio_file)),
        (
            "audio_data".to_string(),
            Node::Str(audio_data_path.to_string()),
        ),
    ];
    if !legend.is_empty() {
        frontmatter.push((
            "speakers".to_string(),
            Node::Map(
                legend
                    .iter()
                    .map(|(id, label)| (id.clone(), Node::Str(label.clone())))
                    .collect(),
            ),
        ));
    }

    let mut lines: Vec<String> = vec![
        "---".to_string(),
        yaml::dump(&frontmatter),
        "---".to_string(),
        String::new(),
    ];
    if !legend.is_empty() {
        lines.push("## Speakers".to_string());
        lines.push(String::new());
        lines.extend(legend_lines(&legend));
        lines.push(String::new());
    }
    lines.push("## Transcript".to_string());
    lines.push(String::new());
    for segment in segments {
        lines.push(format_segment(segment, Some(&legend)));
    }
    lines.push(String::new());
    Ok(lines.join("\n"))
}

/// Format the artifact as a standalone transcript with a metadata header.
pub fn format_transcript(data: &Value) -> String {
    let segments = segments_of(data);
    let audio_file = text_of(data, "audio_file", "unknown");
    let language = text_of(data, "language", "unknown");
    let model = text_of(data, "model", "unknown");
    let processing_time = data
        .get("processing_time_s")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    let legend = build_speaker_legend(segments);
    let duration = compute_duration(segments);

    let mut lines: Vec<String> = vec![
        "---".to_string(),
        format!("audio_file: {audio_file}"),
        format!("duration: {}", format_time(duration)),
        format!("language: {language}"),
        format!("model: {model}"),
        format!("speakers: {}", legend.len()),
        format!("processing_time_s: {}", yaml::python_float(processing_time)),
        "---".to_string(),
        String::new(),
    ];
    if !legend.is_empty() {
        lines.push("## Speakers".to_string());
        lines.push(String::new());
        lines.extend(legend_lines(&legend));
        lines.push(String::new());
    }
    lines.push("## Transcript".to_string());
    lines.push(String::new());
    for segment in segments {
        lines.push(format_segment(segment, Some(&legend)));
    }
    lines.push(String::new());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn formats_time_like_python() {
        assert_eq!(format_time(0.0), "00:00");
        assert_eq!(format_time(65.9), "01:05");
        assert_eq!(format_time(3725.0), "1:02:05");
    }

    #[test]
    fn speaker_labels_continue_past_z() {
        assert_eq!(speaker_label(0), "Speaker A");
        assert_eq!(speaker_label(25), "Speaker Z");
        assert_eq!(speaker_label(26), "Speaker AA");
        assert_eq!(speaker_label(27), "Speaker AB");
    }

    #[test]
    fn empty_segment_has_no_trailing_space() {
        let segment = json!({"start": 3.2, "end": 4.0, "text": "  ", "speaker": "SPEAKER_00"});
        let legend = vec![("SPEAKER_00".to_string(), "Speaker A".to_string())];
        assert_eq!(
            format_segment(&segment, Some(&legend)),
            "[00:03] Speaker A:"
        );
    }

    #[test]
    fn meeting_note_without_speakers_uses_unknown() {
        let data = json!({
            "audio_file": "/tmp/2026-01-01_demo-meeting.mp3",
            "language": "ru",
            "model": "large-v3",
            "processing_time_s": 68.3,
            "segments": [{"start": 0.4, "end": 9.4, "text": "привет"}],
        });
        let note = format_meeting_note(&data, ".audio-data/x.json").expect("note");
        assert!(
            note.starts_with("---\ntype: meeting\ntitle: 2026-01-01 meeting\ndate: '2026-01-01'\n"),
            "{note}"
        );
        assert!(note.contains("processing_time_s: 68.3\n"), "{note}");
        assert!(note.contains("## Transcript\n\n[00:00] Unknown: привет\n"));
        assert!(!note.contains("## Speakers"));
    }

    #[test]
    fn an_undated_file_name_titles_the_note_after_the_file() {
        let data = json!({
            "audio_file": "/tmp/61.m4a",
            "language": "ru",
            "model": "large-v3",
            "processing_time_s": 1.0,
            "segments": [{"start": 0.0, "end": 2.0, "text": "привет"}],
        });
        let note = format_meeting_note(&data, ".audio-data/61.json").expect("note");
        assert!(note.contains("title: '61'\n"), "{note}");
    }

    #[test]
    fn a_date_is_read_from_the_name_in_either_shape() {
        let data = json!({
            "audio_file": "/tmp/26.11.2026.MP3",
            "language": "ru",
            "model": "large-v3",
            "processing_time_s": 1.0,
            "segments": [{"start": 0.0, "end": 2.0, "text": "привет"}],
        });
        let note = format_meeting_note(&data, ".audio-data/26.11.2026.json").expect("note");
        assert!(
            note.contains("title: 2026-11-26 meeting\ndate: '2026-11-26'\n"),
            "{note}"
        );

        let mut iso = data.clone();
        iso["audio_file"] = json!("/tmp/2026-11-26_15-43-32_dir-vacations-planning.mp3");
        let note = format_meeting_note(&iso, ".audio-data/x.json").expect("note");
        assert!(note.contains("date: '2026-11-26'\n"), "{note}");
    }

    #[test]
    fn an_undated_recording_prefers_the_container_stamp_over_the_day_it_was_written() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("ffmpeg missing: container-stamp precedence test skipped");
            return;
        }
        let directory = tempfile::tempdir().expect("tempdir");
        let audio = directory.path().join("запись.m4a");
        let written = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-metadata",
                "creation_time=2026-11-25T14:21:20Z",
            ])
            .arg(&audio)
            .status()
            .expect("ffmpeg");
        assert!(written.success(), "the fixture was not written");
        // A transfer day later than the recording: the stamp must still win over mtime.
        std::fs::File::options()
            .write(true)
            .open(&audio)
            .expect("open")
            .set_times(std::fs::FileTimes::new().set_modified(
                std::time::SystemTime::now() - std::time::Duration::from_secs(60 * 60 * 24 * 5),
            ))
            .expect("set mtime");
        let want = chrono::DateTime::parse_from_rfc3339("2026-11-25T14:21:20Z")
            .expect("rfc3339")
            .with_timezone(&Local)
            .date_naive()
            .format("%Y-%m-%d")
            .to_string();
        let data = json!({
            "audio_file": audio.to_str().expect("path"),
            "language": "ru",
            "model": "gigaam-v4",
            "processing_time_s": 1.0,
            "segments": [{"start": 0.0, "end": 2.0, "text": "привет"}],
        });
        let note = format_meeting_note(&data, ".audio-data/x.json").expect("note");
        assert!(note.contains(&format!("date: '{want}'\n")), "{note}");
        // An undated name still titles the note after the file, not after the recovered date.
        assert!(note.contains("title: запись\n"), "{note}");
    }

    #[test]
    fn an_undated_recording_takes_the_day_the_file_was_written() {
        let directory = tempfile::tempdir().expect("tempdir");
        let audio = directory.path().join("61.m4a");
        std::fs::write(&audio, b"x").expect("write");
        let written =
            std::time::SystemTime::now() - std::time::Duration::from_secs(60 * 60 * 24 * 30);
        std::fs::File::options()
            .write(true)
            .open(&audio)
            .expect("open")
            .set_times(std::fs::FileTimes::new().set_modified(written))
            .expect("set mtime");
        let expect_date = chrono::DateTime::<Local>::from(written)
            .date_naive()
            .format("%Y-%m-%d")
            .to_string();

        let data = json!({
            "audio_file": audio.to_str().expect("path"),
            "language": "ru",
            "model": "large-v3",
            "processing_time_s": 1.0,
            "segments": [{"start": 0.0, "end": 2.0, "text": "привет"}],
        });
        let note = format_meeting_note(&data, ".audio-data/61.json").expect("note");
        assert!(note.contains(&format!("date: '{expect_date}'\n")), "{note}");
        assert!(note.contains("title: '61'\n"), "{note}");
    }

    #[test]
    fn meeting_note_with_speakers_writes_legend_and_frontmatter() {
        let data = json!({
            "audio_file": "/tmp/2026-01-01_demo-meeting.mp3",
            "language": "ru",
            "model": "large-v3",
            "processing_time_s": 1.0,
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "первая", "speaker": "SPEAKER_01"},
                {"start": 2.0, "end": 4.0, "text": "вторая", "speaker": "SPEAKER_00"},
                {"start": 4.0, "end": 6.0, "text": "третья", "speaker": "SPEAKER_01"},
            ],
        });
        let note = format_meeting_note(&data, ".audio-data/x.json").expect("note");
        assert!(
            note.contains("speakers:\n  SPEAKER_01: Speaker A\n  SPEAKER_00: Speaker B\n"),
            "{note}"
        );
        assert!(note.contains("- **Speaker A**: SPEAKER_01\n- **Speaker B**: SPEAKER_00"));
        assert!(note.contains("[00:02] Speaker B: вторая"));
    }
}
