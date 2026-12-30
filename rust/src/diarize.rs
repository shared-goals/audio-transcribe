//! Diarization stage on sherpa-onnx (pyannote segmentation 3.0 + WeSpeaker
//! ResNet34-LM embeddings, fast clustering), with polyvoice (VBx) as fallback.
//!
//! The measured contract: `--speakers N` gives exactly N clusters via
//! `FastClusteringConfig.num_clusters` on sherpa-onnx (polyvoice VBx treats N
//! only as a ceiling and collapses long meetings into one cluster). Without
//! `--speakers`, `num_clusters = -1` clusters automatically. Turns are then
//! projected onto the ASR segments and words by dominant time overlap, exactly
//! like `whisperx.assign_word_speakers`, so the artifact keeps the Python shape.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use polyvoice::models::ModelRegistry;
use polyvoice::types::{Profile, SampleRate};
use polyvoice::{Pipeline, PipelineConfig};
use serde_json::{Map, Value};
use sherpa_onnx::{
    FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig,
};

use crate::audio::Audio;

/// `SPEAKER_00` … `SPEAKER_NN`, the label format the notes and the artifact use.
pub fn speaker_label(id: u32) -> String {
    format!("SPEAKER_{id:02}")
}

/// Local model directory for polyvoice (`~/.audio-transcribe/models/polyvoice`).
pub fn default_model_dir() -> PathBuf {
    crate::stats::default_state_dir()
        .join("models")
        .join("polyvoice")
}

/// Local model directory for sherpa-onnx (`~/.audio-transcribe/models/sherpa-diar`).
pub fn default_sherpa_model_dir() -> PathBuf {
    crate::stats::default_state_dir()
        .join("models")
        .join("sherpa-diar")
}

pub const SHERPA_SEGMENTATION_FILE: &str = "segmentation-3.0.onnx";
pub const SHERPA_EMBEDDING_FILE: &str = "wespeaker_resnet34_LM.onnx";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiarizerBackend {
    #[default]
    Sherpa,
    Polyvoice,
}

impl DiarizerBackend {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "sherpa" | "sherpa-onnx" => Ok(Self::Sherpa),
            "polyvoice" | "vbx" => Ok(Self::Polyvoice),
            other => anyhow::bail!("unknown diarizer {other:?}; expected sherpa or polyvoice"),
        }
    }

    /// CLI `--diarizer`, then `AUDIO_TRANSCRIBE_DIARIZER`, then `sherpa`.
    pub fn resolve(cli: Option<&str>) -> Result<Self> {
        if let Some(value) = cli.filter(|v| !v.trim().is_empty()) {
            return Self::parse(value);
        }
        match std::env::var("AUDIO_TRANSCRIBE_DIARIZER") {
            Ok(value) if !value.trim().is_empty() => Self::parse(&value),
            _ => Ok(Self::default()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sherpa => "sherpa",
            Self::Polyvoice => "polyvoice",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiarizationParams {
    /// Exact number of participants when known; exact cluster count on sherpa,
    /// a ceiling on polyvoice VBx.
    pub speakers: Option<u8>,
    pub min_speakers: u8,
    pub max_speakers: u8,
    /// Model directory of the active backend (sherpa-diar or polyvoice).
    pub model_dir: Option<PathBuf>,
    pub backend: DiarizerBackend,
}

impl DiarizationParams {
    /// The clusterer ceiling actually passed to polyvoice.
    pub fn cluster_ceiling(&self) -> u8 {
        self.speakers.unwrap_or(self.max_speakers).max(1)
    }
}

/// Exact `num_clusters` from `--speakers`, or `-1` for automatic clustering.
pub fn sherpa_clustering(speakers: Option<u8>) -> FastClusteringConfig {
    FastClusteringConfig {
        num_clusters: speakers.map_or(-1, i32::from),
        threshold: 0.5,
        compute_confidence: false,
    }
}

/// One speaker turn in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub speaker: u32,
    pub start: f64,
    pub end: f64,
}

/// Run speaker diarization offline. Models come from local directories; nothing is fetched.
pub fn diarize(audio: &Audio, params: &DiarizationParams) -> Result<Vec<Turn>> {
    if audio.sample_rate != crate::audio::TARGET_RATE {
        anyhow::bail!(
            "diarization expects 16 kHz mono, got {} Hz",
            audio.sample_rate
        );
    }
    match params.backend {
        DiarizerBackend::Sherpa => diarize_sherpa(audio, params),
        DiarizerBackend::Polyvoice => diarize_polyvoice(audio, params),
    }
}

fn diarize_sherpa(audio: &Audio, params: &DiarizationParams) -> Result<Vec<Turn>> {
    let model_dir = params
        .model_dir
        .clone()
        .unwrap_or_else(default_sherpa_model_dir);
    let segmentation = model_dir.join(SHERPA_SEGMENTATION_FILE);
    let embedding = model_dir.join(SHERPA_EMBEDDING_FILE);
    for file in [&segmentation, &embedding] {
        if !file.is_file() {
            anyhow::bail!(
                "sherpa-onnx model {} is missing; run scripts/install-sherpa-diar-models.sh \
                 or pass --diarizer polyvoice (AUDIO_TRANSCRIBE_DIARIZER=polyvoice)",
                file.display()
            );
        }
    }

    let mut config = OfflineSpeakerDiarizationConfig::default();
    config.segmentation.pyannote.model = Some(segmentation.to_string_lossy().into_owned());
    config.embedding.model = Some(embedding.to_string_lossy().into_owned());
    config.clustering = sherpa_clustering(params.speakers);

    let diarizer = OfflineSpeakerDiarization::create(&config)
        .context("create sherpa-onnx OfflineSpeakerDiarization (check local ONNX models)")?;
    if diarizer.sample_rate() != audio.sample_rate as i32 {
        anyhow::bail!(
            "sherpa-onnx diarizer expects {} Hz, got {} Hz",
            diarizer.sample_rate(),
            audio.sample_rate
        );
    }
    let result = diarizer
        .process(&audio.samples)
        .context("run sherpa-onnx diarization")?;
    Ok(result
        .sort_by_start_time()
        .into_iter()
        .map(|segment| Turn {
            speaker: segment.speaker.max(0) as u32,
            start: f64::from(segment.start),
            end: f64::from(segment.end),
        })
        .collect())
}

/// Run VBx diarization on polyvoice models.
fn diarize_polyvoice(audio: &Audio, params: &DiarizationParams) -> Result<Vec<Turn>> {
    let model_dir = params.model_dir.clone().unwrap_or_else(default_model_dir);
    let registry = ModelRegistry::with_local_dir(&model_dir)
        .with_context(|| format!("polyvoice models are not in {}", model_dir.display()))?;
    let plda_dir = registry.ensure_vbx_plda_dir()?;

    let mut config = PipelineConfig::default();
    config.profile = Profile::Balanced;
    config.max_speakers = params.cluster_ceiling();
    config.min_cluster_size = 1;
    config.vbx_plda_dir = Some(plda_dir);
    config.max_audio_samples = audio.samples.len();

    let pipeline = Pipeline::builder()
        .config(config)
        .max_speakers(params.cluster_ceiling())
        .with_models_from(registry)
        .build()
        .context("build the polyvoice pipeline")?;
    let rate = SampleRate::new(audio.sample_rate).context("unsupported sample rate")?;
    let result = pipeline
        .run(&audio.samples, rate)
        .context("run diarization")?;
    Ok(result
        .turns
        .iter()
        .map(|turn| Turn {
            speaker: turn.speaker.0,
            start: turn.time.start,
            end: turn.time.end,
        })
        .collect())
}

/// Dominant speaker by summed intersection, or `None` when nothing overlaps.
fn dominant_speaker(turns: &[Turn], start: f64, end: f64) -> Option<u32> {
    let mut totals: Vec<(u32, f64)> = Vec::new();
    for turn in turns {
        let overlap = turn.end.min(end) - turn.start.max(start);
        if overlap <= 0.0 {
            continue;
        }
        match totals
            .iter_mut()
            .find(|(speaker, _)| *speaker == turn.speaker)
        {
            Some((_, total)) => *total += overlap,
            None => totals.push((turn.speaker, overlap)),
        }
    }
    // `max` keeps the first of equal totals, matching the Python dict order.
    let mut best: Option<(u32, f64)> = None;
    for (speaker, total) in totals {
        if best.is_none_or(|(_, best_total)| total > best_total) {
            best = Some((speaker, total));
        }
    }
    best.map(|(speaker, _)| speaker)
}

fn number(segment: &Value, key: &str) -> f64 {
    segment.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

/// Assign `speaker` to segments and words by overlap. Returns the number of
/// speaker transitions, which the stats card reports.
pub fn assign_speakers(segments: &mut [Value], turns: &[Turn]) -> usize {
    let mut transitions = 0_usize;
    let mut previous: Option<String> = None;
    for segment in segments.iter_mut() {
        let start = number(segment, "start");
        let end = number(segment, "end");
        let Some(object) = segment.as_object_mut() else {
            continue;
        };
        if let Some(speaker) = dominant_speaker(turns, start, end) {
            object.insert("speaker".into(), Value::String(speaker_label(speaker)));
        }
        if let Some(Value::Array(words)) = object.get_mut("words") {
            for word in words.iter_mut() {
                let word_start = number(word, "start");
                let word_end = word
                    .get("end")
                    .and_then(Value::as_f64)
                    .unwrap_or(word_start);
                let Some(word_object) = word.as_object_mut() else {
                    continue;
                };
                if let Some(speaker) = dominant_speaker(turns, word_start, word_end) {
                    word_object.insert("speaker".into(), Value::String(speaker_label(speaker)));
                }
            }
        }
        if let Some(speaker) = object.get("speaker").and_then(Value::as_str) {
            if previous.as_deref().is_some_and(|last| last != speaker) {
                transitions += 1;
            }
            previous = Some(speaker.to_string());
        }
    }
    transitions
}

pub const MIN_CLUSTER_SECONDS: f64 = 30.0;
pub const MIN_CLUSTER_SHARE: f64 = 0.02;
pub const UNKNOWN_WARN_SHARE: f64 = 0.05;
pub const UNKNOWN: &str = "UNKNOWN";

fn duration(segment: &Value) -> f64 {
    (number(segment, "end") - number(segment, "start")).max(0.0)
}

fn segment_speaker(segment: &Value) -> String {
    segment
        .get("speaker")
        .and_then(Value::as_str)
        .filter(|speaker| !speaker.is_empty())
        .unwrap_or(UNKNOWN)
        .to_string()
}

/// Total seconds per cluster, in first-appearance order.
pub fn cluster_seconds(segments: &[Value]) -> Vec<(String, f64)> {
    let mut totals: Vec<(String, f64)> = Vec::new();
    for segment in segments {
        let speaker = segment_speaker(segment);
        match totals.iter_mut().find(|(known, _)| *known == speaker) {
            Some((_, total)) => *total += duration(segment),
            None => totals.push((speaker, duration(segment))),
        }
    }
    totals
}

/// Clusters too short to be a speaker: shorter than 30 s or under 2 % of speech.
pub fn small_clusters(segments: &[Value]) -> Vec<String> {
    let totals = cluster_seconds(segments);
    let total: f64 = totals.iter().map(|(_, seconds)| *seconds).sum();
    let mut small: Vec<String> = totals
        .iter()
        .filter(|(speaker, seconds)| {
            speaker != UNKNOWN
                && (*seconds < MIN_CLUSTER_SECONDS
                    || (total > 0.0 && seconds / total < MIN_CLUSTER_SHARE))
        })
        .map(|(speaker, _)| speaker.clone())
        .collect();
    small.sort();
    small
}

fn nearest_label(segment: &Value, segments: &[Value], small: &[String]) -> Option<String> {
    let middle = (number(segment, "start") + number(segment, "end")) / 2.0;
    let mut best: Option<(f64, String)> = None;
    for other in segments {
        let speaker = segment_speaker(other);
        if small.contains(&speaker) || speaker == UNKNOWN {
            continue;
        }
        let other_middle = (number(other, "start") + number(other, "end")) / 2.0;
        let distance = (other_middle - middle).abs();
        if best
            .as_ref()
            .is_none_or(|(best_distance, _)| distance < *best_distance)
        {
            best = Some((distance, speaker));
        }
    }
    best.map(|(_, speaker)| speaker)
}

/// Move tiny clusters to their nearest labelled neighbour; returns the
/// segments and one merge record per moved cluster.
pub fn merge_small_clusters(segments: &[Value]) -> (Vec<Value>, Vec<Value>) {
    let small = small_clusters(segments);
    let labelled: Vec<String> = cluster_seconds(segments)
        .into_iter()
        .map(|(speaker, _)| speaker)
        .filter(|speaker| speaker != UNKNOWN)
        .collect();
    if small.is_empty() || labelled.is_empty() || small.len() >= labelled.len() {
        return (segments.to_vec(), Vec::new());
    }
    let mut merged: Vec<(String, Value)> = Vec::new();
    let mut result = Vec::with_capacity(segments.len());
    for segment in segments {
        let speaker = segment_speaker(segment);
        let mut item = segment.clone();
        if small.contains(&speaker) {
            let target =
                nearest_label(segment, segments, &small).unwrap_or_else(|| UNKNOWN.to_string());
            if let Some(object) = item.as_object_mut() {
                object.insert("speaker".into(), Value::String(target.clone()));
            }
            let entry = match merged.iter_mut().find(|(from, _)| *from == speaker) {
                Some((_, entry)) => entry,
                None => {
                    let mut entry = Map::new();
                    entry.insert("from".into(), Value::String(speaker.clone()));
                    entry.insert("to".into(), Value::String(target.clone()));
                    entry.insert("segments".into(), Value::from(0));
                    entry.insert("seconds".into(), Value::from(0.0));
                    merged.push((speaker.clone(), Value::Object(entry)));
                    &mut merged.last_mut().expect("just pushed").1
                }
            };
            if let Some(fields) = entry.as_object_mut() {
                let count = fields.get("segments").and_then(Value::as_i64).unwrap_or(0) + 1;
                let seconds = fields.get("seconds").and_then(Value::as_f64).unwrap_or(0.0)
                    + duration(segment);
                fields.insert("segments".into(), Value::from(count));
                fields.insert(
                    "seconds".into(),
                    Value::from((seconds * 1000.0).round() / 1000.0),
                );
            }
        }
        result.push(item);
    }
    merged.sort_by(|left, right| left.0.cmp(&right.0));
    (result, merged.into_iter().map(|(_, entry)| entry).collect())
}

/// Cluster hygiene: dissolve artefact clusters unless the caller asserted the
/// exact speaker count. A short recording with two real speakers has two short
/// clusters, and `--speakers 2` is an operator statement, not a guess.
pub fn hygiene(segments: &[Value], exact_speaker_count: bool) -> (Vec<Value>, Vec<Value>) {
    if exact_speaker_count {
        (segments.to_vec(), Vec::new())
    } else {
        merge_small_clusters(segments)
    }
}

/// Report that makes oversplit and unassigned speech visible.
pub fn diarization_report(
    segments: &[Value],
    expected_speakers: Option<i64>,
    planned_speakers: Option<i64>,
) -> Value {
    let totals = cluster_seconds(segments);
    let total: f64 = totals.iter().map(|(_, seconds)| *seconds).sum();
    let mut labelled: Vec<(String, f64)> = totals
        .iter()
        .filter(|(speaker, _)| speaker != UNKNOWN)
        .map(|(speaker, seconds)| (speaker.clone(), *seconds))
        .collect();
    let unknown = totals
        .iter()
        .find(|(speaker, _)| speaker == UNKNOWN)
        .map(|(_, seconds)| *seconds)
        .unwrap_or(0.0);
    let unknown_share = if total > 0.0 { unknown / total } else { 0.0 };

    let mut warnings: Vec<String> = Vec::new();
    if let Some(expected) = expected_speakers {
        if labelled.len() as i64 != expected {
            warnings.push(format!(
                "кластеров {}, ожидалось {expected}",
                labelled.len()
            ));
        }
    }
    if let (None, Some(planned)) = (expected_speakers, planned_speakers) {
        if labelled.len() as i64 != planned {
            let hint = if (labelled.len() as i64) > planned {
                "гости или дробление"
            } else {
                "кто-то молчал или кластеры склеены"
            };
            warnings.push(format!(
                "кластеров {}, по приглашению {planned} — возможно, {hint}",
                labelled.len()
            ));
        }
    }
    labelled.sort_by(|left, right| left.0.cmp(&right.0));
    for (speaker, seconds) in &labelled {
        if *seconds < MIN_CLUSTER_SECONDS {
            warnings.push(format!(
                "{speaker}: {seconds:.0} с — короче {MIN_CLUSTER_SECONDS:.0} с"
            ));
        }
    }
    if unknown_share > UNKNOWN_WARN_SHARE {
        warnings.push(format!("UNKNOWN {:.0}% речи", unknown_share * 100.0));
    }

    labelled.sort_by(|left, right| right.1.total_cmp(&left.1));
    let clusters: Vec<Value> = labelled
        .iter()
        .map(|(speaker, seconds)| {
            let mut entry = Map::new();
            entry.insert("speaker".into(), Value::String(speaker.clone()));
            entry.insert(
                "seconds".into(),
                Value::from((seconds * 10.0).round() / 10.0),
            );
            let share = if total > 0.0 { seconds / total } else { 0.0 };
            entry.insert(
                "share".into(),
                Value::from((share * 1000.0).round() / 1000.0),
            );
            Value::Object(entry)
        })
        .collect();

    let mut report = Map::new();
    report.insert("clusters".into(), Value::Array(clusters));
    report.insert(
        "unknown_seconds".into(),
        Value::from((unknown * 10.0).round() / 10.0),
    );
    report.insert(
        "unknown_share".into(),
        Value::from((unknown_share * 1000.0).round() / 1000.0),
    );
    report.insert(
        "planned_speakers".into(),
        planned_speakers.map(Value::from).unwrap_or(Value::Null),
    );
    report.insert(
        "warnings".into(),
        Value::Array(warnings.into_iter().map(Value::String).collect()),
    );
    Value::Object(report)
}

/// Local polyvoice model directory must exist for the stage to run offline.
pub fn ensure_models(model_dir: Option<&Path>) -> Result<PathBuf> {
    let dir = model_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_model_dir);
    if !dir.is_dir() {
        anyhow::bail!(
            "polyvoice models are not in {}; diarization needs a local model directory",
            dir.display()
        );
    }
    Ok(dir)
}

/// A span the engine should recognise as one note line, with the speaker already known.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub start: f64,
    pub end: f64,
    pub speaker: Option<u32>,
}

/// Shortest span worth a decode: below this the engine hears a click, not a word.
pub const MIN_PIECE_S: f64 = 0.3;
/// Shortest turn worth a line of its own. A turn this short is a backchannel («да», «угу») or
/// a diarization slip; cutting the audio there hands the engine a fragment and it answers
/// «Хотя вот.» — the words that belonged to the neighbours are gone.
const MIN_TURN_S: f64 = 0.5;
/// A group of words this small or this quick inside a cut is noise, not a reply.
const MIN_GROUP_WORDS: usize = 2;
const MIN_GROUP_S: f64 = 0.5;
/// A gap this small between two turns of one speaker is a breath, not a turn change.
const BRIDGE_GAP_S: f64 = 0.6;
/// Padding on both sides, so a turn boundary trimmed to the sample does not cut a word.
const PAD_S: f64 = 0.12;
/// The engines work in blocks of this length; a long turn is cut here and keeps its speaker.
pub const MAX_PIECE_S: f64 = 30.0;

/// Turns of one speaker separated by less than a breath become one span, and anything longer
/// than the engine's block is cut. Without the merge a backchannel («да», «угу») becomes its
/// own decode, which the engine answers with silence or an invention.
pub fn pieces_from_turns(turns: &[Turn]) -> Vec<Piece> {
    let mut merged: Vec<Piece> = Vec::new();
    for turn in turns {
        // A turn too short to be a reply joins the line before it: the audio stays in the
        // transcript and keeps the neighbour's speaker, instead of becoming its own fragment.
        if turn.end - turn.start < MIN_TURN_S {
            if let Some(last) = merged.last_mut() {
                last.end = last.end.max(turn.end);
            }
            continue;
        }
        match merged.last_mut() {
            Some(last)
                if last.speaker == Some(turn.speaker) && turn.start - last.end <= BRIDGE_GAP_S =>
            {
                last.end = last.end.max(turn.end);
            }
            _ => merged.push(Piece {
                start: turn.start,
                end: turn.end,
                speaker: Some(turn.speaker),
            }),
        }
    }

    // Pad, then cut over-long spans. Padding comes first so the pieces still tile the audio
    // without gaps once the neighbours are clipped against each other.
    let total = merged.last().map(|piece| piece.end).unwrap_or(0.0);
    for piece in merged.iter_mut() {
        piece.start = (piece.start - PAD_S).max(0.0);
        piece.end = (piece.end + PAD_S).min(total.max(0.0));
    }
    for index in 1..merged.len() {
        let (left_end, right_start) = (merged[index - 1].end, merged[index].start);
        if right_start < left_end {
            let middle = (left_end + right_start) / 2.0;
            merged[index - 1].end = middle;
            merged[index].start = middle;
        }
    }

    let mut pieces: Vec<Piece> = Vec::new();
    for piece in merged {
        let mut from = piece.start;
        while piece.end - from > MAX_PIECE_S {
            pieces.push(Piece {
                start: from,
                end: from + MAX_PIECE_S,
                speaker: piece.speaker,
            });
            from += MAX_PIECE_S;
        }
        if piece.end - from >= MIN_PIECE_S {
            pieces.push(Piece {
                start: from,
                end: piece.end,
                speaker: piece.speaker,
            });
        }
    }
    pieces
}

/// Cuts segments at the speaker changes inside them, using the word timings the engine
/// returned. A segment without words is left whole: there is nothing to cut it by, and a cut
/// by proportion would assign words to the wrong person without saying so.
pub fn split_by_turns(segments: &[Value], turns: &[Turn]) -> (Vec<Value>, usize) {
    let mut out: Vec<Value> = Vec::new();
    let mut cuts = 0_usize;
    for segment in segments {
        let words = segment
            .get("words")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if words.len() < 2 {
            out.push(segment.clone());
            continue;
        }
        // Group consecutive words by the speaker under their midpoint.
        let mut groups: Vec<(Option<u32>, Vec<Value>)> = Vec::new();
        for word in words {
            let start = number(&word, "start");
            let end = word.get("end").and_then(Value::as_f64).unwrap_or(start);
            let speaker = dominant_speaker(turns, (start + end) / 2.0, (start + end) / 2.0 + 0.001);
            match groups.last_mut() {
                Some((last, words)) if *last == speaker => words.push(word),
                _ => groups.push((speaker, vec![word])),
            }
        }
        if groups.len() < 2 {
            out.push(segment.clone());
            continue;
        }
        // Small or quick groups are noise: a cut there splits one person's sentence into
        // fragments labelled with two speakers. They join the previous group, and groups that
        // end up with the same speaker are one line again.
        let mut kept: Vec<(Option<u32>, Vec<Value>)> = Vec::new();
        for (speaker, words) in groups {
            let start = number(&words[0], "start");
            let end = words
                .last()
                .map(|word| {
                    word.get("end")
                        .and_then(Value::as_f64)
                        .unwrap_or_else(|| number(word, "start"))
                })
                .unwrap_or(start);
            let weak = words.len() < MIN_GROUP_WORDS || end - start < MIN_GROUP_S;
            let joins = matches!(kept.last(), Some((previous, _)) if weak || *previous == speaker);
            if joins {
                kept.last_mut().expect("kept is non-empty").1.extend(words);
            } else {
                kept.push((speaker, words));
            }
        }
        if kept.len() < 2 {
            out.push(segment.clone());
            continue;
        }
        cuts += kept.len() - 1;
        for (speaker, words) in kept {
            let start = number(&words[0], "start");
            let end = words
                .last()
                .map(|word| {
                    word.get("end")
                        .and_then(Value::as_f64)
                        .unwrap_or_else(|| number(word, "start"))
                })
                .unwrap_or(start);
            let text = words
                .iter()
                .filter_map(|word| word.get("word").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(" ");
            let mut fields = Map::new();
            fields.insert("start".into(), Value::from(round3(start)));
            fields.insert("end".into(), Value::from(round3(end.max(start))));
            fields.insert("text".into(), Value::String(text));
            if let Some(speaker) = speaker {
                fields.insert("speaker".into(), Value::String(speaker_label(speaker)));
            }
            fields.insert("words".into(), Value::Array(words));
            out.push(Value::Object(fields));
        }
    }
    (out, cuts)
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_breath_does_not_start_a_new_line() {
        // Two turns of one speaker 0.3 s apart became two decodes before the merge, and the
        // engine answered the second one (a 0.4 s breath) with silence or an invention.
        let turns = vec![
            Turn {
                speaker: 0,
                start: 1.0,
                end: 4.0,
            },
            Turn {
                speaker: 0,
                start: 4.3,
                end: 6.0,
            },
            Turn {
                speaker: 1,
                start: 6.5,
                end: 9.0,
            },
        ];
        let pieces = pieces_from_turns(&turns);
        assert_eq!(pieces.len(), 2, "{pieces:?}");
        assert_eq!(pieces[0].speaker, Some(0));
        assert_eq!(pieces[1].speaker, Some(1));
        // Padding widens each span, and neighbouring spans must not overlap.
        assert!(pieces[0].end <= pieces[1].start + 1e-9);
    }

    #[test]
    fn a_turn_longer_than_a_block_is_cut_and_keeps_its_speaker() {
        let turns = vec![Turn {
            speaker: 2,
            start: 0.0,
            end: 75.0,
        }];
        let pieces = pieces_from_turns(&turns);
        assert_eq!(pieces.len(), 3, "{pieces:?}");
        assert!(pieces.iter().all(|piece| piece.speaker == Some(2)));
        assert!(pieces
            .iter()
            .all(|piece| piece.end - piece.start <= MAX_PIECE_S + 1e-9));
    }

    #[test]
    fn a_blip_shorter_than_a_word_is_dropped() {
        let turns = vec![Turn {
            speaker: 1,
            start: 5.0,
            end: 5.1,
        }];
        assert!(pieces_from_turns(&turns).is_empty());
    }

    #[test]
    fn words_are_cut_by_the_speaker_under_the_midpoint() {
        let turns = vec![
            Turn {
                speaker: 0,
                start: 0.0,
                end: 3.0,
            },
            Turn {
                speaker: 1,
                start: 3.0,
                end: 8.0,
            },
        ];
        let words: Vec<Value> = vec![
            json!({"word": "Коллега,", "start": 0.2, "end": 0.6}),
            json!({"word": "привет!", "start": 0.7, "end": 1.2}),
            json!({"word": "Привет,", "start": 3.4, "end": 3.8}),
            json!({"word": "Демо.", "start": 3.9, "end": 4.4}),
        ];
        let segments = vec![json!({
            "start": 0.0,
            "end": 5.0,
            "text": "Коллега, привет! Привет, Демо.",
            "words": words,
        })];
        let (split, cuts) = split_by_turns(&segments, &turns);
        assert_eq!(cuts, 1);
        assert_eq!(split.len(), 2, "{split:?}");
        assert_eq!(split[0]["speaker"], "SPEAKER_00");
        assert_eq!(split[1]["speaker"], "SPEAKER_01");
        assert_eq!(split[1]["text"], "Привет, Демо.");
    }

    #[test]
    fn one_short_backchannel_does_not_split_a_sentence() {
        // «Подожди, 1 декабря, какая ноябрьская?» is one person. Diarization flipped on single
        // short words, and cutting there gave four lines with two speakers — worse than the
        // block it came from, because the mistake looked authoritative.
        let turns = vec![
            Turn {
                speaker: 0,
                start: 0.0,
                end: 4.0,
            },
            Turn {
                speaker: 1,
                start: 1.2,
                end: 1.35,
            },
        ];
        let word =
            |text: &str, start: f64, end: f64| json!({"word": text, "start": start, "end": end});
        let words = vec![
            word("Подожди,", 0.4, 0.8),
            word("1", 1.25, 1.32),
            word("декабря,", 1.5, 1.9),
            word("какая", 2.0, 2.4),
            word("ноябрьская?", 2.5, 3.1),
        ];
        let segments = vec![json!({
            "start": 0.0,
            "end": 4.0,
            "text": "Подожди, 1 декабря, какая ноябрьская?",
            "words": words,
        })];
        let (split, cuts) = split_by_turns(&segments, &turns);
        assert_eq!(cuts, 0, "{split:?}");
        assert_eq!(split.len(), 1);
        assert_eq!(split[0]["text"], "Подожди, 1 декабря, какая ноябрьская?");
    }

    #[test]
    fn a_short_turn_joins_the_line_before_it_instead_of_becoming_a_fragment() {
        // Before the merge, a 0.4 s turn was skipped entirely: the audio never reached the
        // engine and those words disappeared from the transcript.
        let turns = vec![
            Turn {
                speaker: 0,
                start: 1.0,
                end: 4.0,
            },
            Turn {
                speaker: 1,
                start: 4.05,
                end: 4.45,
            },
        ];
        let pieces = pieces_from_turns(&turns);
        assert_eq!(pieces.len(), 1, "{pieces:?}");
        assert_eq!(pieces[0].speaker, Some(0));
        assert!(
            pieces[0].end >= 4.4,
            "the backchannel was cut out of the audio"
        );
    }

    #[test]
    fn a_segment_without_words_is_left_alone() {
        // GigaAM returns no word timings; cutting its text by proportion would mislabel words
        // without ever saying so, so the segment is kept whole instead.
        let turns = vec![
            Turn {
                speaker: 0,
                start: 0.0,
                end: 2.0,
            },
            Turn {
                speaker: 1,
                start: 2.0,
                end: 5.0,
            },
        ];
        let segments = vec![json!({"start": 0.0, "end": 5.0, "text": "одна строка"})];
        let (split, cuts) = split_by_turns(&segments, &turns);
        assert_eq!(cuts, 0);
        assert_eq!(split.len(), 1);
        assert_eq!(split[0]["text"], "одна строка");
    }

    fn turns() -> Vec<Turn> {
        vec![
            Turn {
                speaker: 0,
                start: 0.0,
                end: 10.0,
            },
            Turn {
                speaker: 1,
                start: 10.0,
                end: 20.0,
            },
        ]
    }

    #[test]
    fn labels_follow_the_artifact_format() {
        assert_eq!(speaker_label(0), "SPEAKER_00");
        assert_eq!(speaker_label(12), "SPEAKER_12");
    }

    #[test]
    fn segments_and_words_take_the_dominant_overlap() {
        let mut segments = vec![json!({
            "start": 1.0,
            "end": 12.0,
            "text": "первая вторая",
            "words": [
                {"word": "первая", "start": 1.0, "end": 3.0},
                {"word": "вторая", "start": 11.0, "end": 12.0}
            ]
        })];
        let transitions = assign_speakers(&mut segments, &turns());
        assert_eq!(segments[0]["speaker"], "SPEAKER_00");
        assert_eq!(segments[0]["words"][0]["speaker"], "SPEAKER_00");
        assert_eq!(segments[0]["words"][1]["speaker"], "SPEAKER_01");
        assert_eq!(transitions, 0);
    }

    #[test]
    fn speech_without_overlap_keeps_no_speaker() {
        let mut segments = vec![json!({"start": 30.0, "end": 31.0, "text": "тишина"})];
        assign_speakers(&mut segments, &turns());
        assert!(segments[0].get("speaker").is_none());
    }

    #[test]
    fn short_cluster_moves_to_the_nearest_speaker() {
        let segments = vec![
            json!({"start": 0.0, "end": 40.0, "speaker": "SPEAKER_00"}),
            json!({"start": 40.0, "end": 42.0, "speaker": "SPEAKER_03"}),
            json!({"start": 42.0, "end": 90.0, "speaker": "SPEAKER_00"}),
        ];
        let (merged, records) = merge_small_clusters(&segments);
        assert_eq!(merged[1]["speaker"], "SPEAKER_00");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["from"], "SPEAKER_03");
        assert_eq!(records[0]["to"], "SPEAKER_00");
        assert_eq!(records[0]["segments"], 1);
    }

    #[test]
    fn exact_speaker_count_skips_the_merge() {
        let segments = vec![
            json!({"start": 0.0, "end": 61.0, "speaker": "SPEAKER_01"}),
            json!({"start": 61.0, "end": 76.0, "speaker": "SPEAKER_00"}),
        ];
        let (merged, records) = hygiene(&segments, true);
        assert_eq!(merged, segments);
        assert!(records.is_empty());
        let (merged, records) = hygiene(&segments, false);
        assert_eq!(merged[1]["speaker"], "SPEAKER_01");
        assert_eq!(records.len(), 1);
    }

    #[test]
    fn two_short_clusters_are_left_alone() {
        let segments = vec![
            json!({"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}),
            json!({"start": 5.0, "end": 10.0, "speaker": "SPEAKER_01"}),
        ];
        let (merged, records) = merge_small_clusters(&segments);
        assert_eq!(merged, segments);
        assert!(records.is_empty());
    }

    #[test]
    fn report_counts_clusters_and_warns_about_the_plan() {
        let segments = vec![
            json!({"start": 0.0, "end": 60.0, "speaker": "SPEAKER_00"}),
            json!({"start": 60.0, "end": 100.0, "speaker": "SPEAKER_01"}),
            json!({"start": 100.0, "end": 110.0, "speaker": "UNKNOWN"}),
        ];
        let report = diarization_report(&segments, Some(3), None);
        assert_eq!(report["clusters"].as_array().expect("clusters").len(), 2);
        assert_eq!(report["clusters"][0]["speaker"], "SPEAKER_00");
        assert!((report["unknown_share"].as_f64().expect("share") - 0.091).abs() < 0.001);
        let warnings = report["warnings"].as_array().expect("warnings");
        assert!(warnings
            .iter()
            .any(|warning| warning.as_str().unwrap_or("").contains("ожидалось 3")));
        assert!(warnings
            .iter()
            .any(|warning| warning.as_str().unwrap_or("").contains("UNKNOWN 9%")));
    }

    #[test]
    fn report_with_only_a_planned_count_uses_the_invitation_warning() {
        let segments = vec![
            json!({"start": 0.0, "end": 60.0, "speaker": "SPEAKER_00"}),
            json!({"start": 60.0, "end": 100.0, "speaker": "SPEAKER_01"}),
        ];
        let report = diarization_report(&segments, None, Some(3));
        let warnings = report["warnings"].as_array().expect("warnings");
        assert!(warnings
            .iter()
            .any(|warning| warning.as_str().unwrap_or("").contains("по приглашению 3")));
    }

    #[test]
    fn ceiling_prefers_the_exact_speaker_count() {
        let params = DiarizationParams {
            speakers: Some(2),
            min_speakers: 2,
            max_speakers: 6,
            model_dir: None,
            backend: DiarizerBackend::Polyvoice,
        };
        assert_eq!(params.cluster_ceiling(), 2);
        let params = DiarizationParams {
            speakers: None,
            min_speakers: 2,
            max_speakers: 6,
            model_dir: None,
            backend: DiarizerBackend::Polyvoice,
        };
        assert_eq!(params.cluster_ceiling(), 6);
    }

    #[test]
    fn sherpa_num_clusters_is_exact_k_or_auto() {
        let exact = sherpa_clustering(Some(2));
        assert_eq!(exact.num_clusters, 2);
        assert!((exact.threshold - 0.5).abs() < f32::EPSILON);
        assert_eq!(sherpa_clustering(Some(4)).num_clusters, 4);
        assert_eq!(sherpa_clustering(None).num_clusters, -1);
    }

    #[test]
    fn diarizer_backend_parses_names_and_defaults_to_sherpa() {
        assert_eq!(
            DiarizerBackend::parse("sherpa").unwrap(),
            DiarizerBackend::Sherpa
        );
        assert_eq!(
            DiarizerBackend::parse("sherpa-onnx").unwrap(),
            DiarizerBackend::Sherpa
        );
        assert_eq!(
            DiarizerBackend::parse("polyvoice").unwrap(),
            DiarizerBackend::Polyvoice
        );
        assert_eq!(
            DiarizerBackend::parse("vbx").unwrap(),
            DiarizerBackend::Polyvoice
        );
        assert!(DiarizerBackend::parse("pyannote").is_err());
        assert_eq!(DiarizerBackend::default(), DiarizerBackend::Sherpa);
    }
}
