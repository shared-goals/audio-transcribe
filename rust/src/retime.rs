//! Timestamp shifting and display-stamp restoration.

use crate::util::round3;
use anyhow::Result;
use regex::Regex;
use serde_json::Value;

use crate::yaml::python_float;

/// Return a copy with all segment and word times moved by `offset_s`.
pub fn shift_timings(result: &Value, offset_s: f64) -> Value {
    if offset_s <= 0.0 {
        return result.clone();
    }
    let mut shifted = result.clone();
    let segments = result
        .get("segments")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut moved = Vec::with_capacity(segments.len());
    for segment in &segments {
        let mut item = segment.clone();
        if let Some(object) = item.as_object_mut() {
            let start = object.get("start").and_then(Value::as_f64).unwrap_or(0.0);
            let end = object.get("end").and_then(Value::as_f64).unwrap_or(0.0);
            object.insert("start".into(), Value::from(round3(start + offset_s)));
            object.insert("end".into(), Value::from(round3(end + offset_s)));
            if let Some(Value::Array(words)) = object.get("words") {
                let words = words
                    .iter()
                    .map(|word| {
                        let mut word = word.clone();
                        if let Some(fields) = word.as_object_mut() {
                            let start = fields.get("start").and_then(Value::as_f64).unwrap_or(0.0);
                            let end = fields.get("end").and_then(Value::as_f64).unwrap_or(0.0);
                            fields.insert("start".into(), Value::from(round3(start + offset_s)));
                            fields.insert("end".into(), Value::from(round3(end + offset_s)));
                        }
                        word
                    })
                    .collect();
                object.insert("words".into(), Value::Array(words));
            }
        }
        moved.push(item);
    }
    if let Some(object) = shifted.as_object_mut() {
        object.insert("segments".into(), Value::Array(moved));
    }
    shifted
}

/// `MM:SS` or `H:MM:SS` to seconds.
pub fn parse_stamp(value: &str) -> Result<f64> {
    let parts: Vec<&str> = value.trim().split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        anyhow::bail!("invalid stamp: {value}");
    }
    let mut total = 0.0;
    for part in parts {
        total = total * 60.0 + part.parse::<f64>()?;
    }
    Ok(total)
}

pub fn format_stamp(seconds: f64) -> String {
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

const LINE_PATTERN: &str = r"^\[([\d:]+)\]\s(.*)$";

/// Shift transcript lines and segments by `offset_s`; returns (text, data, lines).
pub fn retime_document(text: &str, data: &Value, offset_s: f64) -> Result<(String, Value, usize)> {
    let mut shifted = if offset_s > 0.0 {
        shift_timings(data, offset_s)
    } else {
        data.clone()
    };
    if offset_s > 0.0 {
        if let Some(object) = shifted.as_object_mut() {
            object.insert(
                "timing_offset_s".into(),
                Value::from(round3(data_offset(data) + offset_s)),
            );
        }
    }

    let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
    let line_regex = Regex::new(LINE_PATTERN).expect("valid line regex");
    let mut indexes: Vec<usize> = Vec::new();
    let mut in_transcript = false;
    for (index, line) in lines.iter().enumerate() {
        if line.starts_with("## ") {
            in_transcript = line.trim() == "## Transcript";
            continue;
        }
        if in_transcript && line_regex.is_match(line) {
            indexes.push(index);
        }
    }

    let segments = shifted
        .get("segments")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if indexes.len() != segments.len() {
        anyhow::bail!(
            "строк транскрипта {}, сегментов {} — заметка правилась вручную, автоматическая перестановка отменена",
            indexes.len(),
            segments.len()
        );
    }
    for (line_index, segment) in indexes.iter().zip(segments.iter()) {
        let found = line_regex
            .captures(&lines[*line_index])
            .expect("matched line");
        let stamp = format_stamp(segment.get("start").and_then(Value::as_f64).unwrap_or(0.0));
        lines[*line_index] = format!("[{stamp}] {}", &found[2]).trim_end().to_string();
    }
    Ok((lines.join("\n"), shifted, segments.len()))
}

/// Add or bump `timing_offset_s` in the frontmatter.
pub fn with_offset_marker(text: &str, offset_s: f64) -> String {
    let block_regex = Regex::new(r"(?s)^---\n(.*?)\n---\n").expect("valid frontmatter regex");
    let captures = match block_regex.captures(text) {
        Some(captures) => captures,
        None => return text.to_string(),
    };
    let found = captures;
    let whole = found.get(0).expect("whole match");
    let mut block = found[1].to_string();
    let offset_regex =
        Regex::new(r"(?m)^timing_offset_s:\s*([0-9.]+)\s*$").expect("valid offset regex");
    let existing = offset_regex
        .captures(&block)
        .map(|found| found[1].to_string());
    let total = offset_s
        + existing
            .as_deref()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(0.0);
    let line = format!("timing_offset_s: {}", python_float(round3(total)));
    match offset_regex.find(&block) {
        Some(found) => block.replace_range(found.start()..found.end(), &line),
        None => {
            block.push('\n');
            block.push_str(&line);
        }
    }
    format!("---\n{block}\n---\n{}", &text[whole.end()..])
}

pub fn current_offset(text: &str) -> f64 {
    let offset_regex =
        Regex::new(r"(?m)^timing_offset_s:\s*([0-9.]+)\s*$").expect("valid offset regex");
    offset_regex
        .captures(text)
        .and_then(|found| found[1].parse::<f64>().ok())
        .unwrap_or(0.0)
}

pub fn data_offset(data: &Value) -> f64 {
    data.get("timing_offset_s")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn artifact() -> Value {
        json!({
            "audio_file": "a.mp3",
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "первая", "words": [{"word": "первая", "start": 0.0, "end": 2.0}]},
                {"start": 3.0, "end": 5.0, "text": "вторая", "words": [{"word": "вторая", "start": 3.0, "end": 5.0}]}
            ]
        })
    }

    const NOTE: &str = "---\ntype: meeting\naudio_data: .audio-data/a.json\n---\n\n## Transcript\n\n[00:00] Speaker A: первая\n[00:03] Speaker B: вторая\n";

    #[test]
    fn shifts_segments_and_words() {
        let shifted = shift_timings(&artifact(), 1.5);
        assert_eq!(shifted["segments"][0]["start"], 1.5);
        assert_eq!(shifted["segments"][1]["end"], 6.5);
        assert_eq!(shifted["segments"][0]["words"][0]["start"], 1.5);
        assert_eq!(shift_timings(&artifact(), 0.0), artifact());
    }

    #[test]
    fn retime_document_rewrites_stamps_and_records_offset() {
        let (text, data, lines) = retime_document(NOTE, &artifact(), 1.5).expect("retime");
        assert_eq!(lines, 2);
        assert_eq!(text, "---\ntype: meeting\naudio_data: .audio-data/a.json\n---\n\n## Transcript\n\n[00:01] Speaker A: первая\n[00:04] Speaker B: вторая\n");
        assert_eq!(data["timing_offset_s"], 1.5);
        assert_eq!(data["segments"][0]["start"], 1.5);
    }

    #[test]
    fn retime_without_offset_is_a_noop_restamp() {
        let (text, data, _lines) = retime_document(NOTE, &artifact(), 0.0).expect("retime");
        assert_eq!(text, NOTE);
        assert!(data.get("timing_offset_s").is_none());
    }

    #[test]
    fn retime_refuses_when_line_count_diverges() {
        let broken = NOTE.replace("[00:03] Speaker B: вторая\n", "");
        let error = retime_document(&broken, &artifact(), 1.0).expect_err("must refuse");
        assert!(error.to_string().contains("заметка правилась вручную"));
    }

    #[test]
    fn offset_marker_is_added_once_and_bumped() {
        let once = with_offset_marker(NOTE, 1.5);
        assert!(once.contains("timing_offset_s: 1.5\n---"), "{once}");
        assert_eq!(current_offset(&once), 1.5);
        let twice = with_offset_marker(&once, 2.0);
        assert!(twice.contains("timing_offset_s: 3.5"));
        assert_eq!(twice.matches("timing_offset_s").count(), 1);
    }

    #[test]
    fn stamps_parse_and_format_like_python() {
        assert_eq!(parse_stamp("01:05").expect("parse"), 65.0);
        assert_eq!(parse_stamp("1:02:05").expect("parse"), 3725.0);
        assert_eq!(format_stamp(65.9), "01:05");
        assert_eq!(format_stamp(3725.0), "1:02:05");
    }

    #[test]
    fn data_offset_reads_numeric_marker_only() {
        assert_eq!(data_offset(&json!({"timing_offset_s": 2.5})), 2.5);
        assert_eq!(data_offset(&json!({"timing_offset_s": "2.5"})), 0.0);
        assert_eq!(data_offset(&json!({})), 0.0);
    }
}
