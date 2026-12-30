//! Pipeline orchestration: preprocess → transcribe → align → diarize → correct
//! → format, with resumable checkpoints and the canonical note as the output.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{Map, Value};

use crate::audio;
use crate::checkpoints::CheckpointStore;
use crate::corrections::{apply_corrections, load_corrections};
use crate::format::{compute_duration, format_meeting_note, format_transcript};
use crate::retime::shift_timings;
use crate::stats::{compute_quality, default_state_dir, run_record, StatsStore};
use crate::util::{atomic_write_text, round3};

/// Speaker diarization input, mirroring the Python `diarize_stage` contract.
#[derive(Debug, Clone, PartialEq)]
pub struct DiarizeOptions {
    pub min_speakers: i64,
    pub max_speakers: i64,
    pub num_speakers: Option<i64>,
}

/// Operator's stop request. One run at a time, so one flag is enough.
static CANCELLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ask the running pass to stop at its next checkpoint.
pub fn cancel() {
    CANCELLED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Clear the flag before a new run; a stale `true` would end the next run at once.
pub fn reset_cancel() {
    CANCELLED.store(false, std::sync::atomic::Ordering::SeqCst);
}

pub fn cancelled() -> bool {
    CANCELLED.load(std::sync::atomic::Ordering::SeqCst)
}

/// The same stop flag, for the recognition seam: a call already inside ONNX or curl is not
/// interruptible, so the engine has to see the operator's request before it starts a block.
pub fn cancel_flag() -> &'static std::sync::atomic::AtomicBool {
    &CANCELLED
}

/// Error text of a stopped run, so callers do not each invent their own.
pub fn stopped() -> anyhow::Error {
    anyhow::anyhow!("прогон остановлен оператором")
}

/// Bail out of a stage the operator stopped.
pub fn check_cancel() -> anyhow::Result<()> {
    if cancelled() {
        return Err(stopped());
    }
    Ok(())
}

/// How far a run has got, for an ETA in the window.
///
/// `fraction` is the share of the whole run, not of one stage: the window divides its elapsed time
/// by it, so a stage that takes most of the time (ASR blocks) moves the estimate the most.
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    pub fraction: f64,
    pub stage: &'static str,
}

/// Where a run reports its progress. Dropping the receiver must never fail a run.
pub type ProgressSink = std::sync::mpsc::Sender<Progress>;

/// Report progress without letting a closed channel break the run.
pub fn report(sink: Option<&ProgressSink>, fraction: f64, stage: &'static str) {
    if let Some(sink) = sink {
        let _ = sink.send(Progress {
            fraction: fraction.clamp(0.0, 1.0),
            stage,
        });
    }
}

/// One pipeline run's configuration.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub audio_file: PathBuf,
    pub language: String,
    pub model: String,
    pub backend: String,
    pub min_speakers: i64,
    pub max_speakers: i64,
    pub num_speakers: Option<i64>,
    /// Where the run reports its progress; `None` when nobody listens (CLI, tests).
    pub progress: Option<ProgressSink>,
    pub expected_speakers: Option<i64>,
    pub skip_align: bool,
    pub skip_diarize: bool,
    /// Where a note line ends: at the engine's own speech block, at a speaker turn, or at the
    /// speaker change inside a block (the latter needs word timings from the engine).
    pub split: Split,
    /// Local model directory of the diarizer backend; defaults to its shared models dir.
    pub diarize_model_dir: Option<PathBuf>,
    pub diarizer: crate::diarize::DiarizerBackend,
    pub output_dir: PathBuf,
    pub transcript: Option<PathBuf>,
    pub corrections_path: Option<PathBuf>,
    pub resume: bool,
    pub force: bool,
    pub restart_from: Option<String>,
    pub keep_workdir: bool,
    pub state_dir: PathBuf,
    /// History file override; defaults to `~/.audio-transcribe/history.json`.
    pub stats_path: Option<PathBuf>,
    /// Denoise the engine's copy of the recording before ASR (ffmpeg `arnndn`); off for an A/B.
    pub denoise: bool,
    /// Also keep the denoised copy next to the note as `<stem>.clean.wav`, for listening to.
    pub save_clean: bool,
    /// Everything the transcript depends on besides the audio: resolved weight file and the ASR
    /// parameters. It keys the transcript cache, because the model *name* does not: `large-v3`
    /// resolves to different files (q5_0, f16), and a stale cache would hand back the old text.
    pub asr_fingerprint: Option<String>,
}

/// Where a note line ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// The engine's own speech blocks: what every run did before turns existed.
    Blocks,
    /// One note line per diarized speaker turn: the engine is asked to recognise each turn.
    Turns,
    /// One note line per speaker change inside a block, cut by the engine's word timings.
    Words,
}

impl Split {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("turns") | Some("спикеры") => Split::Turns,
            Some("words") | Some("слова") => Split::Words,
            _ => Split::Blocks,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Split::Blocks => "blocks",
            Split::Turns => "turns",
            Split::Words => "words",
        }
    }
}

impl PipelineConfig {
    pub fn checkpoint_config(&self) -> Value {
        let mut map = Map::new();
        map.insert("language".into(), Value::String(self.language.clone()));
        map.insert("model".into(), Value::String(self.model.clone()));
        map.insert("backend".into(), Value::String(self.backend.clone()));
        map.insert(
            "asr".into(),
            self.asr_fingerprint
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
        map.insert("min_speakers".into(), Value::from(self.min_speakers));
        map.insert("max_speakers".into(), Value::from(self.max_speakers));
        map.insert("align_model".into(), Value::Null);
        map.insert("skip_align".into(), Value::Bool(self.skip_align));
        map.insert("skip_diarize".into(), Value::Bool(self.skip_diarize));
        map.insert("diarizer".into(), Value::from(self.diarizer.as_str()));
        map.insert("num_speakers".into(), Value::from(self.num_speakers));
        map.insert("denoise".into(), Value::Bool(self.denoise));
        // The line breaks are part of the artifact: a cached transcript from another split mode
        // would hand back the old segmentation and look like the flag did nothing.
        map.insert("split".into(), Value::String(self.split.key().into()));
        Value::Object(map)
    }
}

/// A note path that belongs to this recording only.
///
/// Two files named `part.mp3` from different folders share a stem, and the second import used to
/// overwrite the first note. A taken stem that points at another recording becomes `part-2.md`.
fn free_note_path(output_dir: &Path, stem: &str, audio: &Path) -> PathBuf {
    let candidate = output_dir.join(format!("{stem}.md"));
    let owns = |path: &Path| {
        std::fs::read_to_string(path)
            .ok()
            .map(|text| {
                crate::markdown::parse_meeting(&text)
                    .ok()
                    .and_then(|doc| {
                        doc.frontmatter_value("audio_file")
                            .and_then(|node| node.as_str())
                            .map(str::to_owned)
                    })
                    .is_some_and(|recorded| recorded == audio.display().to_string())
            })
            .unwrap_or(false)
    };
    if !candidate.exists() || owns(&candidate) {
        return candidate;
    }
    for suffix in 2..100 {
        let next = output_dir.join(format!("{stem}-{suffix}.md"));
        if !next.exists() || owns(&next) {
            return next;
        }
    }
    candidate
}

/// Options for the transcription stage, kept next to the config for stats.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrOptions {
    pub language: String,
    pub model: String,
}

#[derive(Debug, Clone, Default)]
pub struct StageTiming {
    pub time_s: f64,
    pub peak_rss_mb: f64,
}

pub struct PipelineResult {
    pub output: Value,
    pub note_path: PathBuf,
    pub transcript_path: Option<PathBuf>,
}

/// Diarization settings from the run configuration.
fn diarization_params(config: &PipelineConfig) -> crate::diarize::DiarizationParams {
    crate::diarize::DiarizationParams {
        speakers: config.num_speakers.map(|count| count.clamp(1, 255) as u8),
        min_speakers: config.min_speakers.clamp(1, 255) as u8,
        max_speakers: config.max_speakers.clamp(1, 255) as u8,
        model_dir: config.diarize_model_dir.clone(),
        backend: config.diarizer,
    }
}

/// Word timings for the segments that have none, using the local CTC aligner.
///
/// Whisper returns word timings itself; GigaAM cannot (its export carries the whole decoding
/// loop and no per-frame logits), so an engine without timings gets them here instead of the
/// words pass silently doing nothing. Returns how many segments were aligned.
fn word_timings_enabled(config: &PipelineConfig) -> bool {
    config.split == Split::Words && !config.skip_align
}

fn attach_word_timings(audio_path: &Path, segments: &mut [Value]) -> usize {
    // Tags a segment that needs no timing and carries no words: nothing to cut it by.
    if !crate::aligner::is_installed() {
        return 0;
    }
    let missing = segments
        .iter()
        .any(|segment| segment.get("words").is_none());
    if !missing {
        return 0;
    }
    let Ok(audio) = audio::load_mono_16k(audio_path) else {
        return 0;
    };
    let Ok(mut aligner) = crate::aligner::Aligner::load(&crate::aligner::model_dir()) else {
        eprintln!("выравнивание: модель не загрузилась, режу без таймингов");
        return 0;
    };
    let rate = f64::from(audio.sample_rate);
    let mut done = 0_usize;
    for segment in segments.iter_mut() {
        if segment.get("words").is_some() {
            continue;
        }
        let text = segment.get("text").and_then(Value::as_str).unwrap_or("");
        let start = segment.get("start").and_then(Value::as_f64).unwrap_or(0.0);
        let end = segment.get("end").and_then(Value::as_f64).unwrap_or(start);
        if text.trim().is_empty() || end <= start {
            continue;
        }
        // A little air on both sides: CTC needs to see the syllables that the block cut in half.
        let from = ((start - 0.15).max(0.0) * rate) as usize;
        let to = (((end + 0.15) * rate) as usize).min(audio.samples.len());
        if to <= from {
            continue;
        }
        let slice = audio::Audio {
            samples: audio.samples[from..to].to_vec(),
            sample_rate: audio.sample_rate,
        };
        let offset = from as f64 / rate;
        let Ok(Some(words)) = aligner.align(&slice, text) else {
            continue;
        };
        let words: Vec<Value> = words
            .into_iter()
            .map(|(word, from_s, to_s)| {
                let mut fields = Map::new();
                fields.insert("word".into(), Value::String(word));
                fields.insert("start".into(), Value::from(from_s + offset));
                fields.insert("end".into(), Value::from(to_s + offset));
                Value::Object(fields)
            })
            .collect();
        if let Some(object) = segment.as_object_mut() {
            object.insert("words".into(), Value::Array(words));
        }
        done += 1;
    }
    done
}

/// Keep the real speech and drop what an engine invented in one decoded block.
///
/// Two rules with two scopes, unchanged from the whisper pass this replaced: markers are phrases
/// nobody says, so they are judged per line — per block one hallucinated line would take the whole
/// fifteen seconds of real speech with it; density is calibrated on chunks of seconds, so it is
/// judged on the block — per line it deletes short real replies. Marker lines never count towards
/// the block's density.
fn keep_segments(segments: &[crate::asr_router::Segment], duration_s: f64) -> Kept {
    let mut kept: Vec<crate::asr_router::Segment> = Vec::new();
    let mut speech = String::new();
    let mut dropped = 0_usize;
    for segment in segments {
        if crate::live::has_invention_marker(&segment.text) {
            dropped += 1;
            continue;
        }
        if !speech.is_empty() {
            speech.push(' ');
        }
        speech.push_str(&segment.text);
        kept.push(segment.clone());
    }
    if crate::live::too_dense(&speech, duration_s) {
        return Kept {
            segments: Vec::new(),
            dropped_lines: kept.len() + dropped,
            dropped_block: true,
        };
    }
    Kept {
        segments: kept,
        dropped_lines: dropped,
        dropped_block: false,
    }
}

/// What one decoded block contributes to the note.
struct Kept {
    /// Lines worth keeping, on the block's own clock.
    segments: Vec<crate::asr_router::Segment>,
    /// Lines thrown away: marker lines, or every line of a block whose speech is impossibly dense.
    dropped_lines: usize,
    /// The whole block was thrown away for density.
    dropped_block: bool,
}

/// One segment in the artifact shape, moved onto the recording's clock.
fn segment_value(segment: &crate::asr_router::Segment, offset_s: f64) -> Value {
    let mut fields = Map::new();
    fields.insert(
        "start".into(),
        Value::from(round3(segment.start_s + offset_s)),
    );
    fields.insert("end".into(), Value::from(round3(segment.end_s + offset_s)));
    fields.insert("text".into(), Value::String(segment.text.clone()));
    if !segment.words.is_empty() {
        let words: Vec<Value> = segment
            .words
            .iter()
            .map(|word| {
                let mut fields = Map::new();
                fields.insert("word".into(), Value::String(word.word.clone()));
                fields.insert("start".into(), Value::from(round3(word.start_s + offset_s)));
                fields.insert("end".into(), Value::from(round3(word.end_s + offset_s)));
                Value::Object(fields)
            })
            .collect();
        fields.insert("words".into(), Value::Array(words));
    }
    Value::Object(fields)
}

/// Recognise the recording block by block through the recognition seam.
///
/// The pipeline cuts the blocks, not the engine (#73): speaker turns when `--split turns` asked for
/// them, the import ceiling of the one planner otherwise. One engine call per block keeps memory
/// flat and lets the seam swap the engine underneath without the split moving to two places.
fn transcribe_blocks(
    audio_path: &Path,
    config: &PipelineConfig,
    router: &mut crate::asr_router::Router,
    ask: &crate::asr_router::Ask<'_>,
    pieces: Option<&[crate::diarize::Piece]>,
) -> Result<Value> {
    let audio = audio::load_mono_16k(audio_path)?;
    let audio = crate::asr_whisper::trim_tail(&audio);
    let blocks: Vec<(f64, audio::Audio)> = match pieces {
        Some(pieces) if !pieces.is_empty() => crate::asr_whisper::slice_pieces(&audio, pieces),
        _ => crate::live::plan(&audio, crate::live::Ceiling::Import)
            .into_iter()
            .map(|span| (span.start_s, span.audio))
            .collect(),
    };
    if blocks.is_empty() {
        // Decoding the whole file here is what invents "Продолжение следует…" on silence, so the
        // empty answer is the honest one — and the operator hears about it.
        eprintln!("речи не найдено: заметка останется без реплик");
        return Ok(artifact(config, None, None, Vec::new()));
    }
    let total_blocks = blocks.len().max(1);
    let mut segments: Vec<Value> = Vec::new();
    let mut language: Option<String> = None;
    let mut model: Option<String> = None;
    let mut dropped_blocks = 0_usize;
    let mut dropped_lines = 0_usize;
    for (done, (start_s, block)) in blocks.iter().enumerate() {
        // ASR takes most of a run: it owns the 0.05..0.90 slice of the whole estimate.
        check_cancel()?;
        report(
            config.progress.as_ref(),
            0.05 + 0.85 * (done as f64 / total_blocks as f64),
            "transcribe",
        );
        let decoded = router
            .decode(block, ask, cancel_flag())
            .map_err(anyhow::Error::from)?;
        if let Some(seen) = decoded.language.filter(|seen| !seen.trim().is_empty()) {
            language.get_or_insert(seen);
        }
        model = Some(decoded.model.clone());
        if decoded.dropped.is_some() {
            // The seam already threw this block's text away: the note must not receive what the
            // guard dropped.
            continue;
        }
        let kept = keep_segments(&decoded.segments, block.duration_s());
        dropped_lines += kept.dropped_lines;
        if kept.dropped_block {
            dropped_blocks += 1;
        }
        for segment in &kept.segments {
            segments.push(segment_value(segment, *start_s));
        }
    }
    if dropped_blocks > 0 || dropped_lines > 0 {
        eprintln!("выдуманный текст отброшен: блоков {dropped_blocks}, строк {dropped_lines}");
    }
    Ok(artifact(
        config,
        language.as_deref(),
        model.as_deref(),
        segments,
    ))
}

/// The transcript artifact: the same keys an empty answer and a full one must both carry.
///
/// `language` and `model` say what the engine actually answered with, so a note cannot name a
/// language nobody asked for or a model that never ran.
fn artifact(
    config: &PipelineConfig,
    language: Option<&str>,
    model: Option<&str>,
    segments: Vec<Value>,
) -> Value {
    let mut result = Map::new();
    result.insert(
        "language".into(),
        Value::String(language.unwrap_or(&config.language).to_string()),
    );
    result.insert(
        "model".into(),
        Value::String(model.unwrap_or(&config.model).to_string()),
    );
    result.insert("segments".into(), Value::Array(segments));
    Value::Object(result)
}

/// Run the pipeline and write the note.
pub fn run(
    config: &PipelineConfig,
    router: &mut crate::asr_router::Router,
    ask: &crate::asr_router::Ask<'_>,
) -> Result<PipelineResult> {
    if config.min_speakers < 1 || config.max_speakers < config.min_speakers {
        anyhow::bail!("speaker range must satisfy 1 <= min_speakers <= max_speakers");
    }
    if !config.audio_file.is_file() {
        anyhow::bail!("input audio not found: {}", config.audio_file.display());
    }

    let started = Instant::now();
    report(config.progress.as_ref(), 0.02, "preprocess");
    check_cancel()?;
    let mut timings: Vec<(String, StageTiming)> = Vec::new();
    let mut checkpoints = if config.resume {
        let root = config.state_dir.join("runs");
        Some(CheckpointStore::open(
            &config.audio_file,
            &config.checkpoint_config(),
            &root,
            config.force,
            env!("CARGO_PKG_VERSION"),
        )?)
    } else {
        None
    };
    if let (Some(store), Some(stage)) = (checkpoints.as_mut(), config.restart_from.as_deref()) {
        store.invalidate_from(stage)?;
    }

    let mut temp_workspace: Option<PathBuf> = None;
    let outcome = (|| -> Result<PipelineResult> {
        let mut trim_offset_s = 0.0_f64;
        let clean_path = match checkpoints
            .as_ref()
            .and_then(|store| store.load("preprocess").ok().flatten())
        {
            Some(Value::String(path)) if Path::new(&path).exists() => PathBuf::from(path),
            _ => {
                let workspace = match checkpoints.as_ref() {
                    Some(store) => store.root.join("audio.16k.wav"),
                    None => {
                        let stamp = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|elapsed| elapsed.as_nanos())
                            .unwrap_or(0);
                        let dir = config
                            .state_dir
                            .join("runs")
                            .join(format!("noresume-{}-{stamp}", std::process::id()));
                        std::fs::create_dir_all(&dir)?;
                        let workspace = dir.join("audio.16k.wav");
                        temp_workspace = Some(workspace.clone());
                        workspace
                    }
                };
                let stage_started = Instant::now();
                let (path, offset) = audio::preprocess_with_progress(
                    &config.audio_file,
                    Some(&workspace),
                    config.denoise,
                    config.progress.as_ref().map(|sink| (sink, 0.02, 0.05)),
                )?;
                timings.push((
                    "preprocess".to_string(),
                    StageTiming {
                        time_s: stage_started.elapsed().as_secs_f64(),
                        peak_rss_mb: peak_rss_mb(),
                    },
                ));
                if let Some(store) = checkpoints.as_mut() {
                    store.complete_stage(
                        "preprocess",
                        &Value::String(path.display().to_string()),
                        elapsed(&timings, "preprocess"),
                    )?;
                }
                trim_offset_s = offset;
                path
            }
        };

        // The cleaned copy is promised on every run, so it is written outside the preprocess branch:
        // a cached preprocess must not mean a missing file.
        if config.save_clean {
            if config.denoise {
                save_clean_copy(&clean_path, &config.output_dir, &config.audio_file)?;
            } else {
                eprintln!("--save-clean без --denoise: очищенной копии не будет, писать нечего");
            }
        }

        // Turns mode needs the boundaries before recognition, not after: the pipeline cuts the
        // recording at the turns, so both the line break and the speaker come from the same call.
        let mut turns_ready: Option<Vec<crate::diarize::Turn>> = None;
        let mut turn_pieces: Vec<crate::diarize::Piece> = Vec::new();
        if config.split == Split::Turns {
            if config.skip_diarize {
                anyhow::bail!("--split turns требует диаризацию: уберите --no-diarize");
            }
            check_cancel()?;
            report(config.progress.as_ref(), 0.03, "diarize");
            let stage_started = Instant::now();
            let audio = audio::load_mono_16k(&clean_path)?;
            let audio = crate::asr_whisper::trim_tail(&audio);
            let turns = crate::diarize::diarize(&audio, &diarization_params(config))?;
            turn_pieces = crate::diarize::pieces_from_turns(&turns);
            eprintln!(
                "нарезка по спикерам: {} реплик на {} ходов",
                turn_pieces.len(),
                turns.len()
            );
            timings.push((
                "diarize".to_string(),
                StageTiming {
                    time_s: stage_started.elapsed().as_secs_f64(),
                    peak_rss_mb: peak_rss_mb(),
                },
            ));
            turns_ready = Some(turns);
        }

        let mut result = {
            // shortcut: in turns mode the transcript cache is neither read nor written —
            // its key would have to include the diarization result. Diarization is the
            // expensive half anyway, and a wrong reuse would mislabel every line.
            let cached = checkpoints
                .as_ref()
                .filter(|_| config.split != Split::Turns)
                .and_then(|store| store.load("transcribe").ok().flatten());
            match cached {
                Some(cached) => cached,
                None => {
                    let stage_started = Instant::now();
                    let transcript =
                        transcribe_blocks(&clean_path, config, router, ask, Some(&turn_pieces))?;
                    timings.push((
                        "transcribe".to_string(),
                        StageTiming {
                            time_s: stage_started.elapsed().as_secs_f64(),
                            peak_rss_mb: peak_rss_mb(),
                        },
                    ));
                    if let Some(store) = checkpoints
                        .as_mut()
                        .filter(|_| config.split != Split::Turns)
                    {
                        store.complete_stage(
                            "transcribe",
                            &transcript,
                            elapsed(&timings, "transcribe"),
                        )?;
                    }
                    transcript
                }
            }
        };

        if result.get("audio_file").is_none() {
            if let Some(object) = result.as_object_mut() {
                object.insert(
                    "audio_file".into(),
                    Value::String(config.audio_file.display().to_string()),
                );
            }
        }

        // Preprocess trims leading silence; every later timestamp is relative to
        // the trimmed file while the note points at the original recording.
        if trim_offset_s <= 0.0 {
            let original = audio::probe_duration(&config.audio_file);
            let trimmed = audio::probe_duration(&clean_path);
            if original > 0.0 && trimmed > 0.0 {
                trim_offset_s = (original - trimmed).max(0.0);
            }
        }

        let effective_language = result
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or(&config.language)
            .to_string();

        let mut diarization: Option<Value> = None;
        check_cancel()?;
        report(config.progress.as_ref(), 0.92, "diarize");
        if !config.skip_diarize {
            // Words mode cuts by word timings, so it cannot reuse a cached labeling that has none.
            let cached = checkpoints
                .as_ref()
                .filter(|_| config.split != Split::Words)
                .and_then(|store| store.load("diarize").ok().flatten());
            if let Some(cached) = cached {
                result = cached;
            } else {
                let stage_started = Instant::now();
                let turns = match turns_ready {
                    Some(turns) => turns,
                    None => {
                        let audio = audio::load_mono_16k(&clean_path)?;
                        let audio = crate::asr_whisper::trim_tail(&audio);
                        crate::diarize::diarize(&audio, &diarization_params(config))?
                    }
                };
                let mut segments = result
                    .get("segments")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                // Label the blocks first: the words pass only re-labels the pieces it cuts,
                // and a block with nothing to cut must keep its speaker.
                crate::diarize::assign_speakers(&mut segments, &turns);
                if config.split == Split::Words {
                    if word_timings_enabled(config) {
                        let timed = attach_word_timings(&clean_path, &mut segments);
                        if timed > 0 {
                            eprintln!("выравнивание: тайминги слов у {timed} блоков");
                        }
                    }
                    let (split, cuts) = crate::diarize::split_by_turns(&segments, &turns);
                    eprintln!("разрез по словам: {cuts} смен говорящего внутри блоков");
                    segments = split;
                }
                let (segments, merged) =
                    crate::diarize::hygiene(&segments, config.num_speakers.is_some());
                for record in &merged {
                    eprintln!(
                        "diarization: {} merged into {} ({} segments)",
                        record["from"].as_str().unwrap_or("?"),
                        record["to"].as_str().unwrap_or("?"),
                        record["segments"]
                    );
                }
                let report = crate::diarize::diarization_report(
                    &segments,
                    config.num_speakers,
                    config.expected_speakers,
                );
                if let Some(object) = result.as_object_mut() {
                    object.insert("segments".into(), Value::Array(segments.clone()));
                }
                diarization = Some(report);
                timings.push((
                    "diarize".to_string(),
                    StageTiming {
                        time_s: stage_started.elapsed().as_secs_f64(),
                        peak_rss_mb: peak_rss_mb(),
                    },
                ));
                if let Some(store) = checkpoints.as_mut() {
                    store.complete_stage("diarize", &result, elapsed(&timings, "diarize"))?;
                }
            }
        }

        let corrections = load_corrections(
            &config
                .corrections_path
                .clone()
                .unwrap_or_else(|| default_state_dir().join("corrections.yaml")),
            &effective_language,
        )?;
        let mut corrections_applied = 0_i64;
        if !corrections.is_empty() {
            let segments = result
                .get("segments")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let stage_started = Instant::now();
            let (segments, count) = apply_corrections(&segments, &corrections)?;
            timings.push((
                "correct".to_string(),
                StageTiming {
                    time_s: stage_started.elapsed().as_secs_f64(),
                    peak_rss_mb: peak_rss_mb(),
                },
            ));
            corrections_applied = count as i64;
            if let Some(object) = result.as_object_mut() {
                object.insert("segments".into(), Value::Array(segments.clone()));
            }
            if let Some(store) = checkpoints.as_mut() {
                let mut value = Map::new();
                value.insert("segments".into(), Value::Array(segments));
                value.insert("count".into(), Value::from(count));
                store.complete_stage(
                    "correct",
                    &Value::Object(value),
                    elapsed(&timings, "correct"),
                )?;
            }
        }

        std::fs::create_dir_all(&config.output_dir)?;
        let stem = config
            .audio_file
            .file_stem()
            .and_then(|stem| stem.to_str())
            .context("audio file has no usable stem")?;
        let data_dir = config.output_dir.join(".audio-data");
        let json_path = data_dir.join(format!("{stem}.json"));
        let relative_json = format!(".audio-data/{stem}.json");

        let mut output = shift_timings(&result, trim_offset_s);
        if let Some(report) = diarization {
            if let Some(object) = output.as_object_mut() {
                object.insert("diarization".into(), report);
            }
        }
        if trim_offset_s > 0.0 {
            if let Some(object) = output.as_object_mut() {
                object.insert(
                    "timing_offset_s".into(),
                    Value::from((trim_offset_s * 1000.0).round_ties_even() / 1000.0),
                );
            }
        }
        if let Some(object) = output.as_object_mut() {
            let total = started.elapsed().as_secs_f64();
            object.insert(
                "processing_time_s".into(),
                Value::from((total * 10.0).round() / 10.0),
            );
            object.insert(
                "binary_version".into(),
                Value::from(env!("CARGO_PKG_VERSION")),
            );
        }
        check_cancel()?;
        atomic_write_text(&json_path, &serde_json::to_string_pretty(&output)?)?;

        report(config.progress.as_ref(), 0.99, "format");
        let markdown = format_meeting_note(&output, &relative_json)?;
        let note_path = free_note_path(&config.output_dir, stem, &config.audio_file);
        atomic_write_text(&note_path, &markdown)?;

        let mut transcript_path = None;
        if let Some(path) = &config.transcript {
            atomic_write_text(path, &format_transcript(&output))?;
            transcript_path = Some(path.clone());
        }

        if let Some(store) = checkpoints.as_mut() {
            store.complete_stage("format", &output, elapsed(&timings, "format"))?;
            store.finish(Some(&json_path.display().to_string()))?;
        }

        let store = StatsStore::open(
            config
                .stats_path
                .clone()
                .unwrap_or_else(crate::stats::default_path),
        );
        let duration_s = compute_duration(
            output
                .get("segments")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
        );
        let total = started.elapsed().as_secs_f64();
        let file_size_mb = std::fs::metadata(&config.audio_file)
            .map(|meta| meta.len() as f64 / 1_048_576.0)
            .unwrap_or(0.0);
        let stages: Vec<(String, f64, f64)> = timings
            .iter()
            .map(|(name, timing)| {
                (
                    name.clone(),
                    (timing.time_s * 10.0).round() / 10.0,
                    timing.peak_rss_mb,
                )
            })
            .collect();
        let record = run_record(
            &chrono::Local::now()
                .naive_local()
                .format("%Y-%m-%dT%H:%M:%S%.6f")
                .to_string(),
            &config.audio_file.display().to_string(),
            duration_s,
            file_size_mb,
            &effective_language,
            &config.model,
            &config.backend,
            config.min_speakers,
            config.max_speakers,
            &stages,
            compute_quality(
                output
                    .get("segments")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
            ),
            corrections_applied,
            (total * 10.0).round() / 10.0,
            if duration_s > 0.0 {
                (total / duration_s * 100.0).round() / 100.0
            } else {
                0.0
            },
        );
        store.append(&record)?;

        if !config.keep_workdir {
            if let Some(store) = checkpoints.as_ref() {
                if clean_path.starts_with(&store.root) {
                    let _ = std::fs::remove_file(&clean_path);
                }
            } else {
                let _ = std::fs::remove_file(&clean_path);
                if let Some(parent) = clean_path.parent() {
                    if parent.starts_with(config.state_dir.join("runs")) {
                        let _ = std::fs::remove_dir(parent);
                    }
                }
            }
        }

        Ok(PipelineResult {
            output,
            note_path,
            transcript_path,
        })
    })();

    match outcome {
        Ok(result) => Ok(result),
        Err(error) => {
            if let Some(store) = checkpoints.as_mut() {
                store.fail(&error.to_string())?;
            } else if !config.keep_workdir {
                if let Some(path) = temp_workspace.as_ref() {
                    let _ = std::fs::remove_file(path);
                    if let Some(parent) = path.parent() {
                        if parent.starts_with(config.state_dir.join("runs")) {
                            let _ = std::fs::remove_dir(parent);
                        }
                    }
                }
            }
            Err(error)
        }
    }
}

fn elapsed(timings: &[(String, StageTiming)], stage: &str) -> f64 {
    timings
        .iter()
        .find(|(name, _)| name == stage)
        .map(|(_, timing)| (timing.time_s * 1000.0).round() / 1000.0)
        .unwrap_or(0.0)
}

/// Keep the denoised 16 kHz copy beside the note: the recording the engine heard, listenable.
fn save_clean_copy(clean: &Path, output_dir: &Path, audio_file: &Path) -> Result<()> {
    let stem = audio_file
        .file_stem()
        .and_then(|stem| stem.to_str())
        .context("audio file has no usable stem")?;
    std::fs::create_dir_all(output_dir)?;
    let target = output_dir.join(format!("{stem}.clean.wav"));
    std::fs::copy(clean, &target)
        .with_context(|| format!("clean copy not written to {}", target.display()))?;
    Ok(())
}

/// Peak resident set size of this process, in MB.
pub fn peak_rss_mb() -> f64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage fills the struct we pass and returns 0 on success.
        let code = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if code != 0 {
            return 0.0;
        }
        let usage = unsafe { usage.assume_init() };
        // macOS reports bytes, Linux kilobytes.
        if cfg!(target_os = "macos") {
            usage.ru_maxrss as f64 / (1024.0 * 1024.0)
        } else {
            usage.ru_maxrss as f64 / 1024.0
        }
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_taken_stem_that_belongs_to_another_recording_gets_a_suffix() {
        let directory = tempfile::tempdir().expect("tempdir");
        let first = directory.path().join("part.mp3");
        let second = directory.path().join("other").join("part.mp3");
        std::fs::create_dir_all(second.parent().expect("parent")).expect("dirs");
        std::fs::write(
            directory.path().join("part.md"),
            format!(
                "---\ntype: meeting\ntitle: first\ndate: '2026-12-01'\naudio_file: {}\n---\n\n## Transcript\n",
                first.display()
            ),
        )
        .expect("note");

        let same = free_note_path(directory.path(), "part", &first);
        assert_eq!(same, directory.path().join("part.md"), "own note is reused");

        let other = free_note_path(directory.path(), "part", &second);
        assert_eq!(
            other,
            directory.path().join("part-2.md"),
            "foreign note is not overwritten"
        );

        std::fs::write(
            &other,
            "---\ntype: meeting\ntitle: second\ndate: '2026-12-01'\n---\n",
        )
        .expect("note");
        // A note that does not say which recording it belongs to is not adopted either: the next
        // free suffix is used instead of overwriting something we cannot attribute.
        let third = free_note_path(directory.path(), "part", &second);
        assert_eq!(
            third,
            directory.path().join("part-3.md"),
            "an unattributed note is left alone"
        );
    }

    use super::*;

    /// An engine behind the recognition seam that answers every block with the same lines: these
    /// tests are about the pipeline's own work, and loading a model to see it is not worth minutes.
    struct Fixed {
        segments: Vec<crate::asr_router::Segment>,
    }

    impl crate::asr_router::Adapter for Fixed {
        fn capabilities(&self) -> crate::asr_router::Capabilities {
            crate::asr_router::Capabilities {
                timings: crate::asr_router::Timings::None,
                prompt: false,
                language: true,
                streaming: false,
            }
        }

        fn model(&self) -> &str {
            "fixed"
        }

        fn decode(
            &mut self,
            _audio: &crate::audio::Audio,
            _ask: &crate::asr_router::Ask<'_>,
            _cancel: &std::sync::atomic::AtomicBool,
        ) -> crate::asr_router::Result<crate::asr_router::Decoded> {
            Ok(crate::asr_router::Decoded {
                text: self
                    .segments
                    .iter()
                    .map(|segment| segment.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" "),
                segments: self.segments.clone(),
                model: "fixed".into(),
                language: Some("ru".into()),
                timings: crate::asr_router::Timings::None,
                prompt_applied: false,
                dropped: None,
                fallback: None,
            })
        }
    }

    /// The seam with one engine behind it: a router that can answer with [`Fixed`] and nothing else.
    #[test]
    fn checkpoint_config_distinguishes_diarizer_and_exact_speakers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = config(dir.path());
        let mut other = base.clone();
        other.diarizer = crate::diarize::DiarizerBackend::Polyvoice;
        other.num_speakers = Some(2);
        assert_ne!(base.checkpoint_config(), other.checkpoint_config());
    }

    fn router(segments: Vec<crate::asr_router::Segment>) -> crate::asr_router::Router {
        crate::asr_router::Router::new(
            None,
            Some(crate::asr_router::Local::Ready(Box::new(Fixed {
                segments,
            }))),
            crate::asr_router::Policy::LocalOnly,
        )
    }

    fn ask() -> crate::asr_router::Ask<'static> {
        crate::asr_router::Ask::dictation("ru", None, std::time::Duration::from_secs(1))
    }

    fn line(text: &str, end_s: f64) -> crate::asr_router::Segment {
        crate::asr_router::Segment {
            start_s: 0.0,
            end_s,
            text: text.to_string(),
            words: Vec::new(),
        }
    }

    /// Speech-like tone: silence yields no block at all, and a run without blocks has no segments.
    fn write_tone(audio_file: &Path, samples: usize) {
        let samples: Vec<f32> = (0..samples)
            .map(|index| (index as f32 * 0.05).sin() * 0.2)
            .collect();
        std::fs::write(
            audio_file,
            crate::audio::to_wav_s16(&crate::audio::Audio {
                samples,
                sample_rate: 16_000,
            }),
        )
        .expect("write wav");
    }

    /// The decoded 16 kHz file the preprocess stage leaves in the run workspace.
    fn find_workspace_wav(state_dir: &Path) -> std::path::PathBuf {
        std::fs::read_dir(state_dir.join("runs"))
            .expect("runs")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path().join("audio.16k.wav"))
            .find(|path| path.is_file())
            .expect("workspace wav")
    }

    fn config(directory: &Path) -> PipelineConfig {
        PipelineConfig {
            audio_file: directory.join("2026-01-01_demo-meeting.wav"),
            language: "ru".into(),
            model: "large-v2".into(),
            backend: "whisper-cpp".into(),
            min_speakers: 2,
            max_speakers: 6,
            num_speakers: None,
            progress: None,
            expected_speakers: None,
            skip_align: true,
            skip_diarize: true,
            split: Split::Blocks,
            diarize_model_dir: None,
            diarizer: crate::diarize::DiarizerBackend::default(),
            output_dir: directory.join("out"),
            transcript: None,
            corrections_path: Some(directory.join("corrections.yaml")),
            resume: false,
            force: false,
            restart_from: None,
            keep_workdir: false,
            state_dir: directory.join("state"),
            stats_path: Some(directory.join("history.json")),
            denoise: false,
            save_clean: false,
            asr_fingerprint: Some("test-model|et=2.8".into()),
        }
    }

    #[test]
    fn invented_text_is_dropped_by_line_and_by_block() {
        // One hallucinated line must not take the real speech of its block with it.
        let mixed = keep_segments(
            &[
                line("обсудили сроки и бюджет", 1.0),
                line("Продолжение следует…", 1.0),
            ],
            15.0,
        );
        assert_eq!(
            mixed.dropped_lines, 1,
            "the marker line is the only casualty"
        );
        assert!(!mixed.dropped_block);
        assert_eq!(mixed.segments.len(), 1);

        // Density is judged on the block: two hundred and fifty words in fifteen seconds is a
        // loop, and everything the block said goes with it.
        let noisy = "слово ".repeat(250);
        let dense = keep_segments(&[line(&noisy, 15.0), line("да", 15.0)], 15.0);
        assert!(dense.dropped_block);
        assert!(dense.segments.is_empty());
        assert_eq!(dense.dropped_lines, 2, "every line of the block is lost");
    }

    #[test]
    fn a_stop_request_is_visible_to_the_running_pass_and_can_be_cleared() {
        reset_cancel();
        assert!(!cancelled(), "a fresh run starts unpaused");
        assert!(check_cancel().is_ok());
        cancel();
        assert!(cancelled());
        assert!(check_cancel().is_err(), "the pass must see the stop");
        reset_cancel();
        assert!(check_cancel().is_ok(), "the next run must not end at once");
    }

    #[test]
    fn a_run_reports_progress_that_only_grows_and_ends_near_done() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("ffmpeg missing: progress test skipped");
            return;
        }
        let directory = tempfile::tempdir().expect("tempdir");
        let mut config = config(directory.path());
        config.min_speakers = 1;
        config.max_speakers = 1;
        write_tone(&config.audio_file, 32_000);
        let (tx, rx) = std::sync::mpsc::channel::<Progress>();
        config.progress = Some(tx);
        let mut router = router(vec![line("реплика", 1.0)]);
        run(&config, &mut router, &ask()).expect("run");
        let seen: Vec<Progress> = rx.try_iter().collect();
        assert!(
            !seen.is_empty(),
            "the run must report at least one milestone"
        );
        let mut previous = 0.0;
        for step in &seen {
            assert!(step.fraction >= previous, "{seen:?}");
            previous = step.fraction;
        }
        assert!(
            seen.iter().any(|step| step.stage == "format"),
            "the last stage must be announced: {seen:?}"
        );
        assert!(previous > 0.9, "the run must end near 1.0, got {previous}");
    }

    #[test]
    fn the_clean_copy_survives_a_cached_preprocess() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("ffmpeg missing: clean-copy test skipped");
            return;
        }
        let directory = tempfile::tempdir().expect("tempdir");
        let mut config = config(directory.path());
        config.resume = true;
        // Without this the workspace is deleted after the first run, the cached path is never taken,
        // and the test would pass even if the copy went back inside the preprocess branch.
        config.keep_workdir = true;
        config.denoise = true;
        config.save_clean = true;
        // A two-second speech-like tone, so preprocess has something to denoise.
        write_tone(&config.audio_file, 32_000);
        let clean = config
            .output_dir
            .join("2026-01-01_demo-meeting.clean.wav");

        let mut first = router(vec![line("реплика", 1.0)]);
        run(&config, &mut first, &ask()).expect("first run");
        assert!(clean.is_file(), "the first run writes the copy");
        // The cached workspace is the evidence: a second preprocessing would rewrite it, so an
        // unchanged modification time proves the cache was really used.
        let workspace = find_workspace_wav(&config.state_dir);
        let cached = std::fs::metadata(&workspace)
            .expect("workspace")
            .modified()
            .expect("mtime");
        std::fs::remove_file(&clean).expect("drop the copy");

        // Second run reuses the cached preprocess: the promised file must come back anyway.
        let mut second = router(vec![line("реплика", 1.0)]);
        run(&config, &mut second, &ask()).expect("cached run");
        assert!(
            clean.is_file(),
            "a cached preprocess still yields the clean copy"
        );
        assert_eq!(
            std::fs::metadata(&workspace)
                .expect("workspace")
                .modified()
                .expect("mtime"),
            cached,
            "the second run must take the cached preprocess, not redo it"
        );
    }

    #[test]
    fn word_timings_follow_split_and_skip_align() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut config = config(directory.path());
        config.split = Split::Words;
        config.skip_align = false;
        assert!(word_timings_enabled(&config));
        config.skip_align = true;
        assert!(!word_timings_enabled(&config));
        config.split = Split::Blocks;
        config.skip_align = false;
        assert!(!word_timings_enabled(&config));
    }

    #[test]
    fn non_resume_run_keeps_16k_workspace_out_of_the_input_folder() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("ffmpeg missing: workspace test skipped");
            return;
        }
        let directory = tempfile::tempdir().expect("tempdir");
        let first_config = config(directory.path());
        write_tone(&first_config.audio_file, 32_000);
        let input = first_config.audio_file.clone();
        let sibling = input.with_file_name("2026-01-01_demo-meeting.16k.wav");
        let mut first_router = router(vec![line("реплика", 1.0)]);
        run(&first_config, &mut first_router, &ask()).expect("run");
        assert!(!sibling.exists(), "workspace wav leaked beside the input");
        assert!(
            std::fs::read_dir(first_config.state_dir.join("runs"))
                .map(|entries| entries.count())
                .unwrap_or(0)
                == 0,
            "no-resume run must clean its workspace"
        );

        let mut keep_config = config(directory.path());
        keep_config.keep_workdir = true;
        let mut keep_router = router(vec![line("реплика", 1.0)]);
        run(&keep_config, &mut keep_router, &ask()).expect("keep run");
        assert!(!sibling.exists());
        assert!(find_workspace_wav(&keep_config.state_dir).is_file());
    }

    #[test]
    fn writes_artifact_note_and_stats() {
        let directory = tempfile::tempdir().expect("tempdir");
        let config = config(directory.path());
        write_tone(&config.audio_file, 16_000);
        let mut router = router(vec![line("привет", 1.0)]);
        let result = run(&config, &mut router, &ask()).expect("run");
        assert!(result.note_path.exists());
        // The artifact names what answered, not what was asked for; the pipeline adds the file and
        // the run time itself.
        assert_eq!(result.output["model"], serde_json::json!("fixed"));
        assert_eq!(result.output["language"], serde_json::json!("ru"));
        assert!(result.output["processing_time_s"].is_number());
        assert_eq!(
            result.output["binary_version"].as_str(),
            Some(env!("CARGO_PKG_VERSION"))
        );
        let note = std::fs::read_to_string(&result.note_path).expect("read");
        assert!(note.contains("[00:00] Unknown: привет"), "{note}");
        assert!(directory
            .path()
            .join("out/.audio-data/2026-01-01_demo-meeting.json")
            .exists());
    }
}
