//! Segments of one recording: the `.audio-data` artifact, or a live session's JSONL.
//!
//! There is no model confidence in the artifact, so every flag here is derived from the timings
//! and the note's speaker legend alone and must never be presented as confidence.

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Deserialize;
use serde_json::Value;

use crate::attribution;
use crate::view::{label_of, note_doc, speaker_labels, Entry, SESSION_FILES};
use crate::yaml::Node;

/// Padding around a segment when it is played back, in seconds.
pub const PLAY_PADDING_S: f64 = 0.2;
/// Segments shorter than this are flagged as uncertain.
const SHORT_SEGMENT_S: f64 = 0.6;
/// A second speaker inside one segment only counts as mixed when it holds at least this many
/// words and this share of the segment — ordinary word-level diarization noise triggers the flag.
const MIXED_MIN_WORDS: usize = 2;
const MIXED_MIN_SHARE: f64 = 0.2;
const MIXED_MIN_SEGMENT_S: f64 = 1.5;

/// One segment as the playlist shows it: acoustic id, human label, derived flag.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentLine {
    pub start: f64,
    pub end: f64,
    pub speaker: String,
    pub label: String,
    pub text: String,
    pub uncertain: bool,
    /// Which track said it: a two-track session keeps the microphone and the tap in two files, and
    /// a reply has to be played from the file it was recognised from.
    pub source: Option<String>,
}

impl SegmentLine {
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "label": self.label,
            "text": self.text,
            "uncertain": self.uncertain,
            "source": self.source,
        })
    }
}

/// Playback window for a segment, padded and clamped to `[0, duration]`.
pub fn play_window(segment: &SegmentLine, duration: f64) -> (f64, f64) {
    let known = duration.is_finite() && duration > 0.0;
    let mut start = (segment.start - PLAY_PADDING_S).max(0.0);
    if known {
        // A reply can sit past the end of the recording (a live session whose clock overran it).
        // Seeking there makes the player jump to the end and stop, so the window is clamped.
        start = start.min(duration);
    }
    let end = if known {
        (segment.end + PLAY_PADDING_S).min(duration)
    } else {
        segment.end + PLAY_PADDING_S
    };
    (start, end.max(start))
}

/// The segments of one recording, in playback order.
pub fn load(entry: &Entry) -> Result<Vec<SegmentLine>> {
    let doc = note_doc(entry);
    let speakers = doc.as_ref().map(speaker_labels).unwrap_or_default();
    if let Some(doc) = doc.as_ref() {
        if let Ok(data) = attribution::load_audio_data(&entry.note_path, doc) {
            return from_artifact(data, &speakers);
        }
        // `audio_data` is optional in older notes: the artifact still sits in its usual place.
        let beside = entry
            .note_path
            .with_file_name(".audio-data")
            .join(format!("{}.json", entry.stem));
        if let Ok(text) = std::fs::read_to_string(&beside) {
            return from_artifact(serde_json::from_str(&text)?, &speakers);
        }
    }
    for name in SESSION_FILES {
        let path = session_file(entry, name);
        if let Ok(text) = std::fs::read_to_string(path) {
            return Ok(from_jsonl(&text, &speakers));
        }
    }
    anyhow::bail!(
        "нет сегментов: у {} нет `.audio-data` и нет {}",
        entry.note_path.display(),
        SESSION_FILES.join(" / ")
    )
}

/// A live session keeps its text beside the draft; the entry may point at the session or its note.
fn session_file(entry: &Entry, name: &str) -> PathBuf {
    entry.base_dir().join(name)
}

#[derive(Debug, Deserialize)]
struct Artifact {
    #[serde(default)]
    segments: Vec<RawSegment>,
}

#[derive(Debug, Deserialize)]
struct RawSegment {
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default)]
    text: String,
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    words: Vec<RawWord>,
}

#[derive(Debug, Deserialize)]
struct RawWord {
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default)]
    speaker: Option<String>,
}

fn from_artifact(data: Value, speakers: &[(String, Node)]) -> Result<Vec<SegmentLine>> {
    let artifact: Artifact = serde_json::from_value(data)?;
    Ok(artifact
        .segments
        .iter()
        .map(|segment| line(segment, speakers))
        .collect())
}

/// A live session writes one JSON object per line and records no speaker at all, so every line
/// comes out as `UNKNOWN`: a draft or canon has no diarization behind it.
fn from_jsonl(text: &str, speakers: &[(String, Node)]) -> Vec<SegmentLine> {
    let mut lines = Vec::new();
    for value in text
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
    {
        let start = value
            .get("at_s")
            .or_else(|| value.get("start"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let audio_s = value.get("audio_s").and_then(Value::as_f64).unwrap_or(0.0);
        let source = value
            .get("source")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let segment = RawSegment {
            start,
            end: start + audio_s,
            text: value
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            speaker: value
                .get("speaker")
                .and_then(Value::as_str)
                .map(str::to_owned),
            words: Vec::new(),
        };
        if !segment.text.trim().is_empty() {
            let mut parsed = line(&segment, speakers);
            parsed.source = source;
            lines.push(parsed);
        }
    }
    lines
}

fn line(segment: &RawSegment, speakers: &[(String, Node)]) -> SegmentLine {
    let speaker = segment
        .speaker
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .unwrap_or("UNKNOWN")
        .to_owned();
    SegmentLine {
        start: segment.start,
        end: segment.end,
        label: label_of(&speaker, speakers),
        uncertain: uncertain(segment, speakers),
        speaker,
        text: segment.text.clone(),
        // A note's artifact carries one recording, so a source only comes from a session's log.
        source: None,
    }
}

/// Why a segment or its speaker cannot be trusted as-is: an unknown or unmapped cluster, words
/// that disagree about the speaker, or a reply too short to carry one.
fn uncertain(segment: &RawSegment, speakers: &[(String, Node)]) -> bool {
    if !speakers
        .iter()
        .any(|(id, _)| Some(id.as_str()) == segment.speaker.as_deref())
    {
        return true;
    }
    mixed_words(segment) || segment.end - segment.start < SHORT_SEGMENT_S
}

/// One stray word assigned to a neighbour is diarization noise, not a mixed segment: require a
/// meaningful share of both words and time.
fn mixed_words(segment: &RawSegment) -> bool {
    let duration = segment.end - segment.start;
    if duration < MIXED_MIN_SEGMENT_S {
        return false;
    }
    let main = segment.speaker.as_deref().unwrap_or("UNKNOWN");
    let mut foreign_words = 0usize;
    let mut foreign_time = 0.0_f64;
    for word in &segment.words {
        if word.speaker.as_deref().unwrap_or("UNKNOWN") == main {
            continue;
        }
        foreign_words += 1;
        foreign_time += (word.end - word.start).max(0.0);
    }
    foreign_words >= MIXED_MIN_WORDS && foreign_time / duration >= MIXED_MIN_SHARE
}

/// The recording's length in seconds; a live session's clock can overrun it.
///
/// Walks the RIFF chunk list rather than assuming the canonical 44-byte layout, so a file with an
/// extra `LIST` chunk before `data` (ffmpeg writes one when handed metadata) still measures.
pub fn wav_seconds(path: &Path) -> Option<f64> {
    const HEAD: usize = 64 * 1024;
    let mut head = vec![0_u8; HEAD];
    let read = std::fs::File::open(path).ok()?.read(&mut head).ok()?;
    head.truncate(read);
    if head.len() < 12 || &head[..4] != b"RIFF" || &head[8..12] != b"WAVE" {
        return None;
    }
    let u32_at = |at: usize| -> Option<usize> {
        let bytes: [u8; 4] = head.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes) as usize)
    };
    let (mut rate, mut block, mut data) = (None, None, None);
    let mut at = 12;
    while at + 8 <= head.len() {
        let id = &head[at..at + 4];
        let size = u32_at(at + 4)?;
        let body = at + 8;
        if id == b"fmt " {
            rate = Some(u32_at(body + 4)?);
            // `block_align` already covers channels × bytes per sample.
            let align = u16::from_le_bytes(head.get(body + 12..body + 14)?.try_into().ok()?);
            block = Some(usize::from(align.max(1)));
        } else if id == b"data" {
            data = Some(size);
            break;
        }
        // Chunks are word-aligned: an odd size carries one pad byte.
        at = body + size + (size & 1);
    }
    let (rate, block, data) = (rate?, block?, data?);
    let bytes_per_second = rate.checked_mul(block)?;
    (bytes_per_second > 0).then(|| data as f64 / bytes_per_second as f64)
}

/// The recording's length as `mm:ss`, for the sidebar row.
pub fn wav_duration(path: &Path) -> Option<String> {
    wav_seconds(path).map(crate::format::format_time)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry_at(note_path: PathBuf, stem: &str) -> Entry {
        Entry {
            stem: stem.to_owned(),
            title: stem.to_owned(),
            date: None,
            duration: None,
            source: crate::view::Source::Vault,
            note_path,
            speakers: 0,
            audio_file: None,
            audio_path: None,
            system_path: None,
        }
    }

    fn wav_file(extra_chunk: bool, seconds: f64) -> Vec<u8> {
        let rate = 16000_u32;
        let data = (seconds * f64::from(rate) * 2.0) as u32;
        let mut out = Vec::new();
        let extra = if extra_chunk { 20_u32 } else { 0 };
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data + extra).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2_u16.to_le_bytes());
        out.extend_from_slice(&16_u16.to_le_bytes());
        if extra_chunk {
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&12_u32.to_le_bytes());
            out.extend_from_slice(b"INFOxxxxyyyy");
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data.to_le_bytes());
        out.extend(std::iter::repeat_n(0_u8, data as usize));
        out
    }

    #[test]
    fn wav_seconds_reads_our_writer_and_a_file_with_an_extra_chunk() {
        let directory = tempfile::tempdir().expect("tempdir");
        for (extra, name) in [(false, "plain.wav"), (true, "listed.wav")] {
            let path = directory.path().join(name);
            std::fs::write(&path, wav_file(extra, 3.0)).expect("write");
            let seconds = wav_seconds(&path).expect("measured");
            assert!((seconds - 3.0).abs() < 0.01, "{name}: {seconds}");
        }
        assert_eq!(wav_seconds(&directory.path().join("missing.wav")), None);
    }

    #[test]
    fn a_reply_past_the_end_is_clamped_to_the_recording() {
        // The screenshot case: a session clock of 36.5 s over a 26.8 s recording.
        let beyond = SegmentLine {
            start: 29.74,
            end: 36.54,
            speaker: "UNKNOWN".into(),
            label: "Unknown".into(),
            text: "третья фраза".into(),
            uncertain: true,
            source: None,
        };
        let (start, end) = play_window(&beyond, 26.84);
        assert!(
            (start - 26.84).abs() < 1e-9,
            "seek lands on the last sample"
        );
        assert!(
            (end - 26.84).abs() < 1e-9,
            "and the window is empty, not negative"
        );
    }

    #[test]
    fn play_window_pads_and_clamps() {
        let segment = SegmentLine {
            start: 1.0,
            end: 2.0,
            speaker: "SPEAKER_00".into(),
            label: "Спикер A".into(),
            text: "раз".into(),
            uncertain: false,
            source: None,
        };
        assert_eq!(play_window(&segment, 100.0), (0.8, 2.2));
        let at_zero = SegmentLine {
            start: 0.1,
            ..segment.clone()
        };
        assert_eq!(
            play_window(&at_zero, 100.0),
            (0.0, 2.2),
            "start clamps at zero"
        );
        assert_eq!(
            play_window(&segment, 1.9),
            (0.8, 1.9),
            "end clamps to duration"
        );
        assert_eq!(
            play_window(&segment, 0.0),
            (0.8, 2.2),
            "an unknown duration clamps nothing"
        );
        let degenerate = SegmentLine {
            start: 5.0,
            end: 5.0,
            ..segment
        };
        assert_eq!(play_window(&degenerate, 100.0), (4.8, 5.2));
    }

    #[test]
    fn opens_the_artifact_and_flags_only_what_is_untrusted() {
        let directory = tempfile::tempdir().expect("tempdir");
        let meetings = directory.path().join("meetings");
        std::fs::create_dir_all(meetings.join(".audio-data")).expect("dirs");
        std::fs::write(
            meetings.join("one.md"),
            "---\ntype: meeting\ntitle: one\naudio_data: .audio-data/one.json\nspeakers:\n  SPEAKER_00: Speaker A\n  SPEAKER_01: '[[actors/anton|Демо]]'\n---\n\n## Transcript\n\n[00:01] Speaker A: раз\n",
        )
        .expect("note");
        std::fs::write(
            meetings.join(".audio-data/one.json"),
            r#"{"segments": [
  {"start": 1.0, "end": 4.0, "text": "раз", "speaker": "SPEAKER_00"},
  {"start": 4.0, "end": 4.2, "text": "два", "speaker": "SPEAKER_01"},
  {"start": 4.2, "end": 9.0, "text": "три", "speaker": "SPEAKER_09"},
  {"start": 9.0, "end": 13.0, "text": "четыре", "speaker": "SPEAKER_00",
   "words": [{"start": 9.0, "end": 10.5, "speaker": "SPEAKER_00"},
             {"start": 10.5, "end": 11.75, "speaker": "SPEAKER_00"},
             {"start": 11.75, "end": 12.4, "speaker": "SPEAKER_01"},
             {"start": 12.4, "end": 13.0, "speaker": "SPEAKER_01"}]}
]}"#,
        )
        .expect("artifact");
        let entry = entry_at(meetings.join("one.md"), "one");
        let segments = load(&entry).expect("load");
        assert_eq!(segments.len(), 4);
        assert_eq!(segments[0].label, "Speaker A");
        assert!(!segments[0].uncertain, "mapped and long enough");
        assert_eq!(segments[1].label, "Демо", "wiki link is stripped");
        assert!(segments[1].uncertain, "0.2 s cannot carry a speaker");
        assert!(segments[2].uncertain, "SPEAKER_09 has no label in the note");
        assert_eq!(segments[2].label, "Спикер J");
        assert!(
            segments[3].uncertain,
            "two foreign words hold most of the segment"
        );
    }

    #[test]
    fn opens_a_live_session_from_its_jsonl() {
        let directory = tempfile::tempdir().expect("tempdir");
        let session = directory.path().join("2026-11-10_09-41-21");
        std::fs::create_dir_all(&session).expect("session");
        std::fs::write(
            session.join("canon_blocks.jsonl"),
            "{\"at_s\": 1.5, \"audio_s\": 3.0, \"text\": \"привет\"}\n\n{\"at_s\": 6.0, \"audio_s\": 2.0, \"text\": \"мир\"}\n",
        )
        .expect("canon");
        let entry = entry_at(session, "2026-11-10_09-41-21");
        let segments = load(&entry).expect("load");
        assert_eq!(segments.len(), 2);
        assert_eq!((segments[0].start, segments[0].end), (1.5, 4.5));
        assert_eq!(segments[0].speaker, "UNKNOWN");
        assert_eq!(segments[0].label, "Unknown");
        assert!(segments[0].uncertain, "a canon carries no diarization");
        assert_eq!(segments[1].text, "мир");
    }

    #[test]
    fn a_note_without_any_artifact_is_an_error() {
        let directory = tempfile::tempdir().expect("tempdir");
        let missing = directory.path().join("nothing.md");
        std::fs::write(&missing, "---\ntype: meeting\n---\n").expect("note");
        let error = load(&entry_at(missing, "nothing")).expect_err("no segments");
        assert!(error.to_string().contains("нет сегментов"), "{error}");
    }
}
