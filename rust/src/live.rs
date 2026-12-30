//! Live dictation: cut the microphone stream at pauses and hand each utterance to the engine.
//!
//! The chunker is a port of the measured prototype in bb-plugin-thunder-forge `asr/live.py`
//! (24.11.2026): a pause ends an utterance only after 6 s of speech, a hard 15 s ceiling forces
//! the cut. That gave RTF 0.21, median ASR 2.2 s, no empty chunks and no loops, while a 4 s cut
//! gave RTF 0.52 and 36 s outliers. The engine, the queue and the writer live outside this module:
//! it only decides where a chunk ends and how two pieces of text join.
use std::path::Path;

use std::collections::VecDeque;

use crate::asr_whisper::WhisperEngine;
use crate::audio::{self, Audio};
use crate::source::Frame;

/// The rate the engine accepts, and the only rate a chunk can be: every source hands over 16 kHz
/// frames already resampled (#75).
pub const RATE: u32 = 16_000;
/// Chunker frame length, 0.1 s of audio at the settings' rate.
const FRAME_S: f64 = 0.1;
/// Samples in one frame at [`RATE`]: the length every source hands over.
pub const FRAME_SAMPLES: usize = RATE as usize / 10;

/// Block ceiling of a one-file import: measured, see [`Ceiling::Import`].
pub const IMPORT_CHUNK_S: f64 = 15.0;
/// Share of loud frames that makes quiet audio worth decoding instead of calling it silence.
pub const LOUD_SHARE: f64 = 0.02;
/// VAD weights live next to the ASR weights; without them pauses cut the blocks instead.
const VAD_MODEL_FILE: &str = "ggml-silero-v5.1.2.bin";
/// One warning about the missing VAD weights is enough for the whole process.
static VAD_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const PREROLL_FRAMES: usize = 3; // 0.3 s kept before speech starts
const SILENCE_RMS: f64 = 150.0; // measured room noise on MacBook Air is ~55
/// Where the adaptive noise floor starts. Starting it at `SILENCE_RMS` put the opening gate at 450
/// and a mic whose speech sits at 150-220 was read as silence until the floor decayed, which took
/// about half a minute: the first words of the session were never transcribed.
const ROOM_NOISE_RMS: f64 = 55.0;
const MIN_SPEECH_RMS: f64 = 120.0; // microphone gain decides this, not the room noise

/// RMS on the int16 scale, so the measured thresholds above apply unchanged.
pub fn frame_rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|sample| f64::from(*sample) * f64::from(*sample))
        .sum();
    (sum / samples.len() as f64).sqrt()
}

/// Chunker settings: a plain value, so two chunkers of one run share one description of the cut.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Speech needed before a pause is allowed to end the chunk.
    pub min_speech_s: f64,
    /// Pause length that counts as a break.
    pub silence_s: f64,
    /// Hard ceiling: cut here even mid-sentence.
    pub max_chunk_s: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            min_speech_s: 6.0,
            silence_s: 0.45,
            max_chunk_s: 15.0,
        }
    }
}

/// Two measured profiles: the draft must answer in seconds, the canon may take its time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// 6 s of speech before a pause ends a chunk, 15 s ceiling: RTF 0.21, median 2.2 s.
    Fast,
    /// 20 s minimum, 30 s ceiling: 543 words and 56.3 punctuation per 1000 against 425/47.0.
    Quality,
}

impl Mode {
    pub fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "fast" => Ok(Self::Fast),
            "quality" => Ok(Self::Quality),
            other => anyhow::bail!("unknown mode {other:?}; use fast or quality"),
        }
    }

    pub fn settings(self) -> Settings {
        match self {
            Self::Fast => Settings::default(),
            Self::Quality => Self::canon_settings(),
        }
    }

    /// Canon settings: cut at pauses like the production path, with a 30 s ceiling.
    pub fn canon_settings() -> Settings {
        Settings {
            min_speech_s: 20.0,
            silence_s: 0.45,
            max_chunk_s: CANON_CHUNK_S,
        }
    }
}

pub struct Chunk {
    pub samples: Vec<f32>,
    /// Speech inside the chunk; the noise guard uses it to drop chunks that are only noise.
    pub speech_s: f64,
    pub peak: f64,
    /// Where the chunk starts in the source audio, so a reply can be played back and the canon
    /// can be matched to the draft by timing rather than by order.
    pub start_s: f64,
}

pub struct Chunker {
    settings: Settings,
    preroll: VecDeque<Frame>,
    current: Vec<i16>,
    open_start: Option<f64>,
    silent_frames: usize,
    speech_frames: usize,
    noise: f64,
    silence_frames: usize,
    max_frames: usize,
    frame_samples: usize,
}

impl Chunker {
    pub fn new(settings: Settings) -> Self {
        // One frame length for every source and every plan (#75): the rate in `Settings` was a
        // second source of truth and would silently cut at 3-6x the ceiling for other audio.
        let frame_samples = FRAME_SAMPLES;
        let frames_per_s = 1.0 / FRAME_S;
        let silence_frames = (settings.silence_s * frames_per_s).round();
        let max_frames = (settings.max_chunk_s * frames_per_s).round();
        Self {
            settings,
            preroll: VecDeque::with_capacity(PREROLL_FRAMES),
            current: Vec::new(),
            open_start: None,
            silent_frames: 0,
            speech_frames: 0,
            noise: ROOM_NOISE_RMS,
            silence_frames: silence_frames.max(1.0) as usize,
            max_frames: max_frames.max(1.0) as usize,
            frame_samples,
        }
    }

    /// Feed exactly one 0.1 s frame; returns a chunk when the utterance closed.
    pub fn push(&mut self, frame: &Frame) -> Option<Chunk> {
        let level = frame_rms(&frame.samples);
        let gate = (self.noise * 3.0).max(MIN_SPEECH_RMS);
        let speaking = level >= gate;
        let mut closed = None;
        if speaking {
            if self.current.is_empty() {
                // The chunk starts with the kept preroll, not with this frame, and the position is
                // the first frame's own: it comes from the session scale, not from a frame counter.
                self.open_start = Some(self.preroll.front().map_or(frame.at_s, |kept| kept.at_s));
                for kept in self.preroll.drain(..) {
                    self.current.extend_from_slice(&kept.samples);
                }
            }
            self.current.extend_from_slice(&frame.samples);
            self.speech_frames += 1;
            self.silent_frames = 0;
        } else if !self.current.is_empty() {
            self.current.extend_from_slice(&frame.samples);
            self.silent_frames += 1;
            let speech_s = self.speech_seconds();
            // A pause only ends an utterance once there is enough context for punctuation.
            if self.silent_frames >= self.silence_frames && speech_s >= self.settings.min_speech_s {
                closed = self.take();
            }
        } else {
            if self.preroll.len() == PREROLL_FRAMES {
                self.preroll.pop_front();
            }
            self.preroll.push_back(Frame {
                samples: frame.samples.clone(),
                at_s: frame.at_s,
            });
            // Fast down, slow up: a quieter room is adopted in a few frames, a louder one takes a
            // while, so a single loud noise cannot lift the gate above the speech it should catch.
            let weight = if level < self.noise { 0.3 } else { 0.02 };
            self.noise = (self.noise * (1.0 - weight) + level * weight).min(SILENCE_RMS * 4.0);
        }
        if closed.is_none() && self.current.len() >= self.max_frames * self.frame_samples {
            self.preroll.clear();
            closed = self.take();
        }
        closed
    }

    /// Speech already collected in the open chunk; the window shows it while the chunk is open.
    pub fn pending_speech_s(&self) -> f64 {
        self.speech_seconds()
    }

    /// Close the open utterance: "stop" stops recording, it does not throw away what was said.
    pub fn flush(&mut self) -> Option<Chunk> {
        self.take()
    }

    fn speech_seconds(&self) -> f64 {
        self.speech_frames as f64 * FRAME_S
    }

    fn take(&mut self) -> Option<Chunk> {
        let samples = std::mem::take(&mut self.current);
        let speech_s = self.speech_seconds();
        let start_s = self.open_start.take().unwrap_or(0.0);
        self.speech_frames = 0;
        self.silent_frames = 0;
        if samples.is_empty() {
            return None;
        }
        // Only near-silence is thrown away. The old share rule (`speech < 25 % of the chunk`) also
        // dropped real short replies: three seconds said after a long pause became a 15 s chunk and
        // was discarded, which is how the opening of a session disappeared from its transcript.
        if speech_s < 0.4 {
            return None;
        }
        let peak = samples
            .chunks(self.frame_samples)
            .map(frame_rms)
            .fold(0.0_f64, f64::max);
        Some(Chunk {
            samples: samples
                .into_iter()
                .map(|sample| f32::from(sample) / 32768.0)
                .collect(),
            speech_s,
            peak,
            start_s,
        })
    }
}

/// Write a captured system track into the session directory as `system.wav`.
///
/// Both the window and the CLI end a two-track session here, so the file's rate, the reported
/// length and the peak come from one place. Returns the seconds on the session clock and the peak.
pub fn write_system_track(dir: &std::path::Path, samples: Vec<f32>) -> anyhow::Result<(f64, f32)> {
    let seconds = samples.len() as f64 / f64::from(RATE);
    let peak = samples
        .iter()
        .fold(0.0_f32, |acc, sample| acc.max(sample.abs()));
    let bytes = crate::audio::to_wav_s16(&crate::audio::Audio {
        samples,
        sample_rate: RATE,
    });
    std::fs::write(dir.join("system.wav"), &bytes)?;
    Ok((seconds, peak))
}

/// What one chunk produced. Invented and empty chunks are counted apart in the receipt.
pub enum ChunkText {
    Text(String),
    Invented(String),
    Empty,
}

/// Decoder nudging for the whisper path: the terms of this recording and the boost they get.
///
/// A named block instead of `false, 0.0` at four call sites: a swapped pair of blind literals
/// still compiles.
pub struct Hotwords<'a> {
    pub terms: &'a [String],
    pub boost: f32,
}

/// The local engine of the live path: GigaAM-v4 when its export is installed, whisper otherwise.
///
/// One type for the CLI and the window: the two used to keep their own copy of this choice, and the
/// copies drifted (one fell back to whisper, the other returned an error and an empty line).
pub enum LocalEngine {
    Giga(Box<crate::asr_gigaam::GigaAm>),
    GigaMl(Box<crate::asr_gigaam_ml::GigaAmMl>),
    Whisper(Box<WhisperEngine>),
}

impl LocalEngine {
    /// GigaAM first, whisper as the fallback — including the case where the export is installed
    /// but cannot be opened. The ggml weights are looked up only on the whisper path, so a machine
    /// that has just the ONNX export can still dictate.
    pub fn load(
        model: &str,
        explicit: Option<&Path>,
        params: &crate::asr::AsrParams,
        hotwords: Option<Hotwords<'_>>,
        prefer_gigaam: bool,
    ) -> anyhow::Result<Self> {
        if prefer_gigaam && crate::asr_gigaam_ml::is_installed() {
            let directory = crate::asr_gigaam_ml::model_dir();
            match crate::asr_gigaam_ml::GigaAmMl::load(&directory) {
                Ok(engine) => {
                    eprintln!(
                        "local engine: GigaAM Multilingual v2 ru+en из {}",
                        directory.display()
                    );
                    return Ok(LocalEngine::GigaMl(Box::new(engine)));
                }
                Err(error) => {
                    eprintln!("GigaAM Multilingual v2 не загрузилась ({error}); дальше fallback")
                }
            }
        }
        if prefer_gigaam && crate::asr_gigaam::is_installed() {
            let directory = crate::asr_gigaam::model_dir();
            match crate::asr_gigaam::GigaAm::load(&directory) {
                Ok(engine) => {
                    eprintln!("local engine: GigaAM-v4 из {}", directory.display());
                    let language = params.language.trim();
                    if !language.is_empty() && language != "ru" && language != "auto" {
                        eprintln!(
                            "GigaAM-v4 без подсказки языка: запрошен {language}, текст будет русским"
                        );
                    }
                    return Ok(LocalEngine::Giga(Box::new(engine)));
                }
                Err(error) => eprintln!("GigaAM-v4 не загрузилась ({error}); дальше whisper.cpp"),
            }
        }
        let path = crate::asr_whisper::resolve_model(model, explicit)?;
        eprintln!("local engine: whisper.cpp {}", path.display());
        let mut engine = WhisperEngine::load(&path, params.clone(), model)?;
        if let Some(hotwords) = hotwords {
            engine.enable_hotwords(hotwords.terms, hotwords.boost)?;
        }
        Ok(LocalEngine::Whisper(Box::new(engine)))
    }

    /// Recognise one block: the text the note receives, and the segments it came from.
    ///
    /// whisper answers with segments and words; GigaAM has neither, so the whole block is one
    /// segment — that is what its line in the note always was. Samples and their rate, not a
    /// `Chunk`: the router hands over audio, and building a chunk to take it apart again was the
    /// kind of ceremony the seam removes.
    pub fn decode_block(
        &mut self,
        samples: &[f32],
        rate: u32,
    ) -> anyhow::Result<(ChunkText, Vec<crate::asr_router::Segment>)> {
        match self {
            LocalEngine::Giga(engine) => {
                let text = engine.chunk_text(samples, rate)?;
                let seconds = samples.len() as f64 / f64::from(rate.max(1));
                let segments = match &text {
                    ChunkText::Text(text) => {
                        vec![crate::asr_router::Segment::whole_block(text, seconds)]
                    }
                    _ => Vec::new(),
                };
                Ok((text, segments))
            }
            LocalEngine::GigaMl(engine) => {
                let text = engine.chunk_text(samples, rate)?;
                let seconds = samples.len() as f64 / f64::from(rate.max(1));
                let segments = match &text {
                    ChunkText::Text(text) => {
                        vec![crate::asr_router::Segment::whole_block(text, seconds)]
                    }
                    _ => Vec::new(),
                };
                Ok((text, segments))
            }
            LocalEngine::Whisper(engine) => {
                let resampled = audio::resample(samples, rate, RATE)?;
                let buffer = Audio {
                    samples: resampled,
                    sample_rate: RATE,
                };
                let value = engine.decode_one(&buffer)?;
                let segments = crate::asr_router::segments_from_value(&value);
                let joined = segments
                    .iter()
                    .map(|segment| segment.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                Ok((guard_text(&joined, buffer.duration_s()), segments))
            }
        }
    }
}

/// Apply the invented-text guard to any backend's output.
pub fn guard_text(text: &str, audio_s: f64) -> ChunkText {
    let text = text.trim().to_string();
    if looks_invented(&text, audio_s) {
        return ChunkText::Invented(text);
    }
    if text.is_empty() {
        return ChunkText::Empty;
    }
    ChunkText::Text(text)
}

/// 16 kHz mono WAV of one chunk, for backends that take a file over the wire.
pub fn chunk_wav(samples: &[f32], rate: u32) -> anyhow::Result<Vec<u8>> {
    let samples = audio::resample(samples, rate, RATE)?;
    let buffer = Audio {
        samples,
        sample_rate: RATE,
    };
    Ok(audio::to_wav_s16(&buffer))
}

/// Offline pass over a saved session: independent 30 s blocks, the way the production path cuts.
///
/// Measured on a 300 s meeting slice: one long pass gave 41.9 punctuation per 1000, independent
/// 30 s blocks 55.6, the production VAD-30 path 61.1. Punctuation depends on the cut, not on the
/// weights, so the canon pass never feeds a whole meeting in one call.
pub const CANON_CHUNK_S: f64 = 30.0;

/// Pauses up to this long are one breath, not a turn: GigaAM's own VAD merges them, and a block
/// split there cuts a phrase in half.
pub const SPEECH_MERGE_GAP_S: f64 = 0.7;

/// Merge speech segments into blocks no longer than `max_s`, splitting an over-long block at its
/// **largest internal pause** instead of at the first segment past the ceiling.
///
/// The old rule started a new block whenever the next segment would overflow, which cut a phrase
/// wherever the ceiling happened to land. Cutting at the longest pause keeps whole sentences in
/// one decode, and the ceiling still protects the engine from hour-long inputs.
pub fn plan_blocks(segments: &[(f64, f64)], max_s: f64, gap: f64) -> Vec<(f64, f64)> {
    // Merge segments separated by less than `gap` into runs first: the run keeps the pauses
    // inside it, which is exactly what the split below chooses from.
    let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
    for segment in segments {
        match runs.last_mut() {
            Some(run) if segment.0 - run.last().map(|last| last.1).unwrap_or(f64::MIN) <= gap => {
                run.push(*segment);
            }
            _ => runs.push(vec![*segment]),
        }
    }
    let mut blocks: Vec<(f64, f64)> = Vec::new();
    let mut queue: Vec<Vec<(f64, f64)>> = runs.into_iter().rev().collect();
    while let Some(run) = queue.pop() {
        let start = run.first().map(|segment| segment.0).unwrap_or(0.0);
        let end = run.last().map(|segment| segment.1).unwrap_or(0.0);
        if end - start <= max_s || run.len() < 2 {
            blocks.push((start, end));
            continue;
        }
        // The widest pause inside the run is where a speaker would have breathed.
        let (index, widest) = run
            .windows(2)
            .enumerate()
            .map(|(index, pair)| (index, pair[1].0 - pair[0].1))
            .fold((0_usize, f64::MIN), |best, item| {
                if item.1 > best.1 {
                    item
                } else {
                    best
                }
            });
        if widest <= 0.0 {
            // No pause at all: the ceiling wins, there is nothing better to cut on.
            blocks.push((start, end));
            continue;
        }
        let (left, right) = run.split_at(index + 1);
        queue.push(right.to_vec());
        queue.push(left.to_vec());
    }
    blocks.sort_by(|a, b| a.0.total_cmp(&b.0));
    blocks
}

/// Ceiling of one block when a recording is fed to the engine in pieces.
///
/// Two measured profiles, not a knob: the import pass owes its punctuation to 15 s blocks, the
/// canon to 30 s ones, and every other difference between the paths was accidental (#73).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ceiling {
    /// One-file import: 15 s, the measured punctuation sweet spot.
    Import,
    /// Canon: 30 s blocks cut at pauses; the canon may take its time.
    Canon,
}

impl Ceiling {
    pub fn max_s(self) -> f64 {
        match self {
            Self::Import => IMPORT_CHUNK_S,
            Self::Canon => CANON_CHUNK_S,
        }
    }

    /// The pause gate used when no VAD weights are installed. Both profiles were measured, so they
    /// stay verbatim rather than being averaged into one.
    pub fn gate(self) -> Settings {
        match self {
            Self::Import => Settings {
                min_speech_s: 5.0,
                silence_s: 0.2,
                max_chunk_s: IMPORT_CHUNK_S,
            },
            Self::Canon => Mode::canon_settings(),
        }
    }
}

/// One block of a recording: where it starts and the samples it holds.
#[derive(Debug)]
pub struct Span {
    pub start_s: f64,
    pub audio: Audio,
}

impl Span {
    pub fn duration_s(&self) -> f64 {
        self.audio.duration_s()
    }

    pub fn into_chunk(self) -> Chunk {
        let speech_s = self.audio.duration_s();
        let peak = self
            .audio
            .samples
            .iter()
            .fold(0.0_f64, |best, sample| best.max(f64::from(sample.abs())));
        Chunk {
            samples: self.audio.samples,
            speech_s,
            peak,
            start_s: self.start_s,
        }
    }
}

/// One planner for every path that feeds the engine in pieces (#73).
///
/// Inside: speech regions from the Silero VAD whisper.cpp ships; failing that, the RMS pause gate
/// with the profile the ceiling names; failing that (quiet audio under the gate's floor), fixed
/// windows — because one long pass drifts into an unpunctuated run-on.
pub fn plan(audio: &Audio, ceiling: Ceiling) -> Vec<Span> {
    plan_with(audio, ceiling, ceiling.gate(), Vad::Default)
}

/// Which speech detector cuts the recording.
#[derive(Debug, Clone, Copy)]
pub enum Vad<'a> {
    /// The weights next to the ASR model, when they are installed.
    Default,
    /// An explicitly named model: the canon's `--vad`.
    Path(&'a std::path::Path),
    /// No VAD at all: the pause gate decides. The canon's measured profile is this one, so it stays
    /// the default there until a VAD-based canon is measured against the same reference (#73).
    Off,
}

/// The same plan with an explicit gate and speech detector: the canon exposes both as flags.
pub fn plan_with(audio: &Audio, ceiling: Ceiling, gate: Settings, vad: Vad<'_>) -> Vec<Span> {
    // Every caller loads 16 kHz mono (`audio::load_mono_16k`) and every source hands over the same
    // rate (#75): a frame is 0.1 s at RATE, so another rate would scale every position silently.
    debug_assert_eq!(
        audio.sample_rate, RATE,
        "plan expects the engine rate; resample before planning"
    );
    let rate = f64::from(audio.sample_rate);
    let ceiling_s = ceiling.max_s();
    let vad_path = match vad {
        Vad::Path(path) => Some(path.to_path_buf()),
        Vad::Default => {
            let path = crate::asr_whisper::default_model_dir().join(VAD_MODEL_FILE);
            if !path.is_file() && !VAD_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                // Say it once: the cut decides punctuation, and the operator should know which ran.
                eprintln!(
                    "VAD model is missing; blocks are cut at pauses instead, which costs punctuation"
                );
            }
            Some(path)
        }
        Vad::Off => None,
    };
    if let Some(vad_path) = vad_path.filter(|path| path.is_file()) {
        if let Ok(blocks) = vad_blocks(&audio.samples, audio.sample_rate, &vad_path, ceiling_s) {
            if !blocks.is_empty() {
                return blocks
                    .into_iter()
                    .map(|(from, to)| Span {
                        start_s: from as f64 / rate,
                        audio: Audio {
                            samples: audio.samples[from..to].to_vec(),
                            sample_rate: audio.sample_rate,
                        },
                    })
                    .collect();
            }
        }
    }
    let mut frames = Vec::new();
    {
        let pcm: Vec<i16> = audio
            .samples
            .iter()
            .map(|sample| (sample * 32_768.0).clamp(-32_768.0, 32_767.0) as i16)
            .collect();
        let mut chunker = Chunker::new(Settings {
            max_chunk_s: ceiling_s,
            ..gate
        });
        // The same emitter every source uses: one place decides how long a frame is and where it
        // sits, so the offline plan cannot drift from a live recording (#75). It is drained once a
        // second, or an hour of audio would wait in the channel as a second copy of itself.
        fn cut_ready(
            cut: &std::sync::mpsc::Receiver<Frame>,
            chunker: &mut Chunker,
            frames: &mut Vec<Chunk>,
        ) {
            while let Ok(frame) = cut.try_recv() {
                if let Some(chunk) = chunker.push(&frame) {
                    frames.push(chunk);
                }
            }
        }
        let (sink, cut) = std::sync::mpsc::channel();
        let mut emitter = crate::source::Emitter::new(sink);
        for block in pcm.chunks(RATE as usize) {
            let _ = emitter.push(block);
            cut_ready(&cut, &mut chunker, &mut frames);
        }
        let _ = emitter.finish();
        cut_ready(&cut, &mut chunker, &mut frames);
        if let Some(chunk) = chunker.flush() {
            frames.push(chunk);
        }
    }
    if frames.is_empty() && loud_frame_share(audio) >= LOUD_SHARE {
        return windows_of(audio, ceiling_s);
    }
    frames
        .into_iter()
        .map(|chunk| Span {
            start_s: chunk.start_s,
            audio: Audio {
                samples: chunk.samples,
                sample_rate: audio.sample_rate,
            },
        })
        .collect()
}

/// Share of 0.1 s frames whose peak clears the silence floor: a click is far below it.
fn loud_frame_share(audio: &Audio) -> f64 {
    let frame = ((f64::from(audio.sample_rate) * 0.1) as usize).max(1);
    let mut total = 0_u64;
    let mut loud = 0_u64;
    for slice in audio.samples.chunks(frame) {
        total += 1;
        if slice.iter().fold(0.0_f32, |acc, s| acc.max(s.abs())) >= crate::audio::SILENCE_THRESHOLD
        {
            loud += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    loud as f64 / total as f64
}

/// Hard-cut the recording into windows of `ceiling_s`, offsets included.
///
/// The last resort when no pause tells where speech ends: quiet speech is still transcribed, and
/// the ceiling that keeps punctuation alive is still honoured.
///
/// shortcut: every window is copied before the first one is decoded, so this path holds twice the
/// recording in memory; yield the windows lazily if hours-long quiet recordings ever matter.
fn windows_of(audio: &Audio, ceiling_s: f64) -> Vec<Span> {
    let window = (ceiling_s * f64::from(audio.sample_rate)) as usize;
    audio
        .samples
        .chunks(window.max(1))
        .enumerate()
        .map(|(index, slice)| Span {
            start_s: index as f64 * ceiling_s,
            audio: Audio {
                samples: slice.to_vec(),
                sample_rate: audio.sample_rate,
            },
        })
        .collect()
}

/// Speech blocks from the Silero VAD whisper.cpp ships, merged up to `max_s` like production does.
///
/// The RMS gate cannot see far-field meeting audio (median frame level 114 against a gate near
/// 450 on the measured slice), so segmentation by a speech model replaces it for the canon.
pub fn vad_blocks(
    samples: &[f32],
    rate: u32,
    model: &std::path::Path,
    max_s: f64,
) -> anyhow::Result<Vec<(usize, usize)>> {
    let mut context = whisper_rs::WhisperVadContext::new(
        model.to_str().unwrap_or_default(),
        whisper_rs::WhisperVadContextParams::default(),
    )
    .map_err(|error| anyhow::anyhow!("VAD model did not load: {error}"))?;
    // One call sees only the first ~28 s of a file, so it runs per window and offsets are added.
    let window_s = CANON_CHUNK_S;
    let window = (window_s * f64::from(rate)) as usize;
    let total_s = samples.len() as f64 / f64::from(rate);
    let mut segments_out: Vec<(f64, f64)> = Vec::new();
    for (index, slice) in samples.chunks(window.max(1)).enumerate() {
        let offset_s = index as f64 * window_s;
        let threshold = std::env::var("AUDIO_TRANSCRIBE_VAD_THRESHOLD")
            .ok()
            .and_then(|value| value.parse::<f32>().ok())
            .unwrap_or(0.5);
        let mut vad_params = whisper_rs::WhisperVadParams::default();
        vad_params.set_threshold(threshold);
        vad_params.set_min_silence_duration(300);
        // VAD blocks start exactly at speech onset and clip the first word; padding is the knob.
        let pad = std::env::var("AUDIO_TRANSCRIBE_VAD_PAD")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .unwrap_or(300); // measured: 30 ms → 48.0 punctuation, 300 ms → 53.3
        vad_params.set_speech_pad(pad);
        // The combined call reports speech for about a tenth of any input, so the two documented
        // steps run separately: probabilities over the whole window, then segments from them.
        context
            .detect_speech(slice)
            .map_err(|error| anyhow::anyhow!("VAD detect failed: {error}"))?;
        let segments = context
            .segments_from_probabilities(vad_params)
            .map_err(|error| anyhow::anyhow!("VAD segments failed: {error}"))?;
        let count = segments.num_segments().max(0) as usize;
        for number in 0..count {
            let (Some(start), Some(end)) = (
                segments.get_segment_start_timestamp(number as i32),
                segments.get_segment_end_timestamp(number as i32),
            ) else {
                continue;
            };
            // whisper.cpp timestamps are in 10 ms units, not milliseconds: a 300 s slice reported
            // 27769 as its last end, which is 277.7 s, not 27.8 s.
            let start = offset_s + f64::from(start) / 100.0;
            let end = offset_s + f64::from(end) / 100.0;
            if end <= start || start > total_s {
                continue;
            }
            segments_out.push((start, end));
        }
    }
    let gap = std::env::var("AUDIO_TRANSCRIBE_VAD_GAP")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(SPEECH_MERGE_GAP_S);
    let windows = plan_blocks(&segments_out, max_s, gap);
    if std::env::var_os("AUDIO_TRANSCRIBE_DEBUG_VAD").is_some() {
        eprintln!(
            "vad: {} блоков на {:.1} с, покрытие {:.1} с",
            windows.len(),
            total_s,
            windows.iter().map(|(a, b)| b - a).sum::<f64>()
        );
    }
    Ok(windows
        .into_iter()
        .map(|(start, end)| {
            let from = (start * f64::from(rate)) as usize;
            let to = ((end * f64::from(rate)) as usize).min(samples.len());
            (from.min(samples.len()), to)
        })
        .filter(|(from, to)| to > from)
        .collect())
}

/// Phrases whisper invents on silence. A real conversation does not say them, so this rule is safe
/// per line, whatever the line's duration.
pub fn has_invention_marker(text: &str) -> bool {
    let lowered = text.to_lowercase();
    [
        "субтитры сделал",
        "редактор субтитров",
        "dimatorzok",
        "продолжение следует",
    ]
    .iter()
    .any(|marker| lowered.contains(marker))
}

/// More characters per second than speech reaches; README quotes it as a rule.
///
/// Real Russian with technical terms measured 26.6 signs/s on a 2.9 s live chunk, so the old 25
/// dropped real speech. Whisper's silence loops run at hundreds of signs per second, so 40 still
/// separates them.
pub const MAX_CHARS_PER_SECOND: f64 = 40.0;

/// Density above [`MAX_CHARS_PER_SECOND`]. Calibrated on chunks of seconds, so it belongs to a whole
/// chunk: applied to a one-second line it deletes real speech.
pub fn too_dense(text: &str, audio_s: f64) -> bool {
    audio_s > 0.0 && text.chars().count() as f64 / audio_s > MAX_CHARS_PER_SECOND
}

/// Text whisper invents on silence or noise, by the two rules this crate knows: four fixed marker
/// phrases, and a characters-per-second ceiling. Outros outside the marker list ("Спасибо за
/// просмотр!") are not caught — the rule narrows hallucination, it does not remove it.
pub fn looks_invented(text: &str, audio_s: f64) -> bool {
    has_invention_marker(text) || too_dense(text, audio_s)
}

/// Files one live session leaves behind, so nothing the operator said is lost when the window closes.
///
/// The live session is its own artifact, not a pipeline run: `~/.audio-transcribe/live/<stamp>/`
/// holds the recording, the chunks with timings and the draft text. The offline pass reads the
/// recording and writes the canonical note, so the two never share a writer.
pub struct SessionFiles {
    dir: std::path::PathBuf,
    pcm: std::fs::File,
    chunks: std::fs::File,
    frames: u64,
}

impl SessionFiles {
    pub fn create() -> anyhow::Result<Self> {
        let stamp = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S");
        let dir = dirs_live_root().join(stamp.to_string());
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            pcm: std::fs::File::create(dir.join("audio.pcm"))?,
            chunks: std::fs::File::create(dir.join("chunks.jsonl"))?,
            dir,
            frames: 0,
        })
    }

    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// Append samples the source already delivers at [`RATE`]: every track hands over 16 kHz.
    pub fn write_frames(&mut self, samples: &[i16]) -> anyhow::Result<()> {
        use std::io::Write;
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        self.pcm.write_all(&bytes)?;
        self.frames += samples.len() as u64;
        Ok(())
    }

    pub fn write_chunk(
        &mut self,
        start_s: f64,
        audio_s: f64,
        asr_s: f64,
        source: &str,
        text: &str,
    ) -> anyhow::Result<()> {
        use std::io::Write;
        writeln!(
            self.chunks,
            "{}",
            serde_json::json!({
                "at_s": (start_s * 100.0).round() / 100.0,
                "audio_s": (audio_s * 100.0).round() / 100.0,
                "asr_s": (asr_s * 1000.0).round() / 1000.0,
                "source": source,
                "text": text,
            })
        )?;
        Ok(())
    }

    /// Rebuild a draft from the chunk log, in session-clock order.
    ///
    /// Two tracks answer in whatever order their ASR finishes, so appending text as it arrived
    /// interleaved the microphone and the system replies. The log carries each chunk's position,
    /// which is the order a reader expects.
    pub fn draft_from_chunks(dir: &std::path::Path) -> Option<String> {
        let log = std::fs::read_to_string(dir.join("chunks.jsonl")).ok()?;
        let mut rows: Vec<(f64, String)> = log
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter_map(|row| {
                let at = row.get("at_s")?.as_f64()?;
                let text = row.get("text")?.as_str()?.trim().to_string();
                (!text.is_empty()).then_some((at, text))
            })
            .collect();
        if rows.is_empty() {
            return None;
        }
        rows.sort_by(|left, right| left.0.total_cmp(&right.0));
        Some(
            rows.into_iter()
                .map(|(_, text)| text)
                .collect::<Vec<_>>()
                .join("\n\n"),
        )
    }

    /// Write the WAV header around the collected PCM and the draft text; returns the directory.
    pub fn finish(self, draft: &str) -> anyhow::Result<std::path::PathBuf> {
        use std::io::{Read, Write};
        let data_len = (self.frames * 2) as u32;
        let mut wav = std::fs::File::create(self.dir.join("audio.wav"))?;
        wav.write_all(b"RIFF")?;
        wav.write_all(&(36 + data_len).to_le_bytes())?;
        wav.write_all(b"WAVEfmt ")?;
        wav.write_all(&16_u32.to_le_bytes())?;
        wav.write_all(&1_u16.to_le_bytes())?;
        wav.write_all(&1_u16.to_le_bytes())?;
        wav.write_all(&RATE.to_le_bytes())?;
        wav.write_all(&(RATE * 2).to_le_bytes())?;
        wav.write_all(&2_u16.to_le_bytes())?;
        wav.write_all(&16_u16.to_le_bytes())?;
        wav.write_all(b"data")?;
        wav.write_all(&data_len.to_le_bytes())?;
        let mut pcm = std::fs::File::open(self.dir.join("audio.pcm"))?;
        let mut buffer = vec![0_u8; 1 << 20];
        loop {
            let read = pcm.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            wav.write_all(&buffer[..read])?;
        }
        let _ = std::fs::remove_file(self.dir.join("audio.pcm"));
        std::fs::write(self.dir.join("draft.md"), draft)?;
        Ok(self.dir.clone())
    }
}

fn dirs_live_root() -> std::path::PathBuf {
    match std::env::var_os("AUDIO_TRANSCRIBE_HOME") {
        Some(root) => std::path::PathBuf::from(root).join("live"),
        None => std::env::var_os("HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join(".audio-transcribe")
            .join("live"),
    }
}

/// The hint about text that has no audio behind it: where the last piece ends against the file.
///
/// The two are not independent by construction — the file is written from the frames the pieces are
/// cut from — so this fires only when a piece is placed past the end of the recording (#75).
pub fn clock_overrun(transcript_s: f64, audio_s: f64) -> Option<String> {
    let lost = transcript_s - audio_s;
    (lost > 0.5).then(|| {
        format!(
            "сеанс: транскрипт до {transcript_s:.1} с, запись {audio_s:.1} с — {lost:.1} с текста без аудио"
        )
    })
}

/// Join the new piece to the text already shown.
///
/// A chunk cut mid-sentence starts lowercase and carries whisper's trailing "…", which reads as a
/// broken sentence on a live join. Measured on 16 chunks of live dictation: zero ellipses instead
/// of nine, seams fixed, answer time unchanged.
pub fn join(shown: &str, piece: &str) -> String {
    let piece = strip_ellipsis(piece);
    let piece = piece.trim();
    if piece.is_empty() {
        return String::new();
    }
    let mut text = piece.to_string();
    let open = !shown.trim().is_empty() && !ends_sentence(shown);
    if open {
        let mut chars = text.chars();
        if let Some(first) = chars.next() {
            let lowered: String = first.to_lowercase().collect();
            text = lowered + chars.as_str();
        }
    } else if let Some(first) = text.chars().next() {
        let upper: String = first.to_uppercase().collect();
        text = upper + &text[first.len_utf8()..];
    }
    text
}

fn ends_sentence(text: &str) -> bool {
    let tail = text.trim_end();
    matches!(tail.chars().last(), Some('.') | Some('!') | Some('?'))
}

/// Whisper marks the cut with "…"; on a live join those dots are noise, not punctuation.
///
/// A run at the start is the cut marker and goes away; a single dot at the end stays, because it
/// may be the sentence the speaker finished.
fn strip_ellipsis(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut dots = 0;
    let mut started = false;
    for character in text.chars() {
        if character == '.' || character == '…' {
            dots += 1;
            continue;
        }
        if dots > 0 {
            if started {
                out.push('.');
            }
            dots = 0;
        }
        if !started && character.is_whitespace() {
            continue;
        }
        started = true;
        out.push(character);
    }
    if dots == 1 {
        out.push('.');
    }
    out
}

#[cfg(test)]
mod block_plan_tests {
    use super::*;

    #[test]
    fn a_short_pause_stays_inside_one_block() {
        // Two segments 0.3 s apart are one breath: splitting there cuts a phrase in half.
        let segments = [(0.0, 3.0), (3.3, 6.0)];
        let blocks = plan_blocks(&segments, 30.0, 0.7);
        assert_eq!(blocks, vec![(0.0, 6.0)]);
    }

    #[test]
    fn a_long_run_is_cut_at_its_widest_pause() {
        // 40 s of speech with pauses of 0.2, 2.0 and 0.2 s: the 2 s pause is the seam.
        let segments = [(0.0, 10.0), (10.2, 20.0), (22.0, 30.0), (30.2, 40.0)];
        let blocks = plan_blocks(&segments, 30.0, 0.7);
        assert_eq!(blocks.len(), 2, "{blocks:?}");
        assert_eq!(blocks[0], (0.0, 20.0));
        assert_eq!(blocks[1], (22.0, 40.0));
    }

    #[test]
    fn a_run_without_any_pause_keeps_the_ceiling() {
        let segments = [(0.0, 45.0)];
        assert_eq!(plan_blocks(&segments, 30.0, 0.7), vec![(0.0, 45.0)]);
    }

    #[test]
    fn blocks_come_out_in_recording_order() {
        let segments = [(0.0, 5.0), (6.0, 9.0), (30.0, 33.0)];
        let blocks = plan_blocks(&segments, 30.0, 0.7);
        assert!(
            blocks.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "{blocks:?}"
        );
    }
}

#[cfg(test)]
mod tests {
    /// The draft reads by session clock, not by the order the two tracks' ASR happened to answer.
    #[test]
    fn a_draft_comes_out_in_session_order() {
        let directory = tempfile::tempdir().expect("temp dir");
        let log = directory.path().join("chunks.jsonl");
        std::fs::write(
            &log,
            concat!(
                "{\"at_s\": 30.0, \"audio_s\": 2.0, \"asr_s\": 1.0, \"source\": \"система\", \"text\": \"третья\"}\n",
                "{\"at_s\": 2.0, \"audio_s\": 2.0, \"asr_s\": 1.0, \"source\": \"микрофон\", \"text\": \"первая\"}\n",
                "{\"at_s\": 12.5, \"audio_s\": 2.0, \"asr_s\": 1.0, \"source\": \"система\", \"text\": \"вторая\"}\n"
            ),
        )
        .expect("log");
        let draft = SessionFiles::draft_from_chunks(directory.path()).expect("draft");
        assert_eq!(draft, "первая\n\nвторая\n\nтретья");
    }

    use super::*;

    /// Points `AUDIO_TRANSCRIBE_HOME` at a temp directory and puts the old value back even when the
    /// test panics: a leaked variable sends the other tests into a directory that is already gone.
    struct HomeGuard {
        previous: Option<std::ffi::OsString>,
    }

    impl Drop for HomeGuard {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => std::env::set_var("AUDIO_TRANSCRIBE_HOME", value),
                None => std::env::remove_var("AUDIO_TRANSCRIBE_HOME"),
            }
        }
    }

    /// The session writer is where a wrong device rate turned 3 s into 9 s once. Pin the length.
    #[test]
    fn a_session_written_at_its_own_rate_keeps_its_length() {
        let _env = crate::env_lock();
        let directory = tempfile::tempdir().expect("tempdir");
        // The writer resolves its root from the environment at creation time.
        let home = HomeGuard {
            previous: std::env::var_os("AUDIO_TRANSCRIBE_HOME"),
        };
        std::env::set_var("AUDIO_TRANSCRIBE_HOME", directory.path());

        let rate = RATE;
        let seconds = 3.0_f64;
        let frames: Vec<i16> = (0..(f64::from(rate) * seconds) as usize)
            .map(|index| ((index as f32) * 0.05).sin() * 6000.0)
            .map(|sample| sample as i16)
            .collect();
        let mut files = SessionFiles::create().expect("session");
        for slice in frames.chunks(rate as usize * 10) {
            files.write_frames(slice).expect("write");
        }
        let dir = files.finish("системный звук").expect("finish");
        drop(home);

        let header = std::fs::read(dir.join("audio.wav")).expect("wav");
        let rate_in_file = u32::from_le_bytes(header[24..28].try_into().expect("rate"));
        let data = u32::from_le_bytes(header[40..44].try_into().expect("data"));
        assert_eq!(rate_in_file, rate, "the header states the session rate");
        let length = f64::from(data) / (f64::from(rate_in_file) * 2.0);
        assert!(
            (length - seconds).abs() < 0.01,
            "записано {length:.2} с вместо {seconds:.2}"
        );
    }

    /// Three bursts at known offsets, the shape of a real session: quiet mic, short replies.
    fn bursts(at: &[f64]) -> Vec<i16> {
        let rate = usize::try_from(RATE).expect("rate");
        let total = rate * 45;
        let mut samples = vec![0_i16; total];
        for start in at {
            let i = (*start * rate as f64) as usize;
            let len = rate * 3;
            for (n, sample) in samples[i..i + len].iter_mut().enumerate() {
                if n >= len - rate / 20 {
                    break; // a short gap inside the burst, like a comma
                }
                let phase = (n as f64) * 2.0 * std::f64::consts::PI * 180.0 / rate as f64;
                *sample = ((phase.sin() * 0.2) * 32_768.0) as i16;
            }
        }
        samples
    }

    #[test]
    fn short_replies_at_known_offsets_land_where_they_were_spoken() {
        // Ground truth: 5.0, 20.0, 35.0 s. Before the gate and share fixes this produced one chunk
        // at 34.7 s: the opening was read as silence and the two earlier replies were discarded.
        let mut chunker = Chunker::new(Mode::Fast.settings());
        let frame = FRAME_SAMPLES;
        let mut starts = Vec::new();
        for (index, block) in bursts(&[5.0, 20.0, 35.0]).chunks(frame).enumerate() {
            if let Some(chunk) = chunker.push(&frame_at(block.to_vec(), index)) {
                starts.push(chunk.start_s);
            }
        }
        if let Some(chunk) = chunker.flush() {
            starts.push(chunk.start_s);
        }
        assert_eq!(starts.len(), 3, "three replies, three chunks: {starts:?}");
        for (heard, spoken) in starts.iter().zip([5.0, 20.0, 35.0]) {
            // The chunk keeps 0.3 s of preroll before the speech starts.
            let expected = spoken - 0.3;
            assert!(
                (heard - expected).abs() < 0.25,
                "chunk at {heard:.2} s, expected {expected:.2} s"
            );
        }
    }

    #[test]
    fn a_transcript_longer_than_its_recording_is_reported() {
        assert!(
            clock_overrun(26.84, 36.54).is_none(),
            "audio longer is normal"
        );
        let line = clock_overrun(36.54, 26.84).expect("one line");
        assert!(line.contains("36.5"), "{line}");
        assert!(line.contains("26.8"), "{line}");
        assert!(
            clock_overrun(26.9, 26.84).is_none(),
            "rounding is not a loss"
        );
    }

    fn speech(scale: i16) -> Vec<i16> {
        (0..FRAME_SAMPLES)
            .map(|index| if index % 2 == 0 { scale } else { -scale })
            .collect()
    }

    fn silence() -> Vec<i16> {
        vec![0; FRAME_SAMPLES]
    }

    /// A frame on the session scale: the position comes from the source, not from the frame count.
    fn frame_at(samples: Vec<i16>, index: usize) -> Frame {
        Frame {
            samples,
            at_s: index as f64 * FRAME_S,
        }
    }

    #[test]
    fn a_pause_ends_the_utterance_only_after_six_seconds_of_speech() {
        let mut chunker = Chunker::new(Settings::default());
        let mut chunks = Vec::new();
        // 3 s of speech, then a pause: too short to cut.
        for index in 0..30 {
            chunks.extend(chunker.push(&frame_at(speech(4000), index)));
        }
        for index in 30..40 {
            chunks.extend(chunker.push(&frame_at(silence(), index)));
        }
        assert!(chunks.is_empty(), "a 3 s utterance must not be cut");
        // 4 s more speech and a pause: now there is enough context.
        for index in 40..80 {
            chunks.extend(chunker.push(&frame_at(speech(4000), index)));
        }
        for index in 80..90 {
            chunks.extend(chunker.push(&frame_at(silence(), index)));
        }
        assert_eq!(chunks.len(), 1);
        let chunk = &chunks[0];
        assert!(
            chunk.speech_s >= 6.0 && chunk.speech_s < 8.0,
            "{}",
            chunk.speech_s
        );
    }

    #[test]
    fn a_chunk_knows_where_it_starts_on_the_session_clock() {
        let mut chunker = Chunker::new(Settings::default());
        let mut chunks = Vec::new();
        // 2 s of silence, so the chunk cannot start at zero.
        for index in 0..20 {
            chunks.extend(chunker.push(&frame_at(silence(), index)));
        }
        for index in 20..90 {
            chunks.extend(chunker.push(&frame_at(speech(4000), index)));
        }
        for index in 90..100 {
            chunks.extend(chunker.push(&frame_at(silence(), index)));
        }
        assert_eq!(chunks.len(), 1);
        // The chunk starts where its kept preroll begins, not where the first speech frame landed.
        let expected = (20 - PREROLL_FRAMES) as f64 * FRAME_S;
        assert!(
            (chunks[0].start_s - expected).abs() < 1e-9,
            "{} against {expected}",
            chunks[0].start_s
        );
    }

    /// The ticket's criterion (#75): a session with pauses keeps the transcript clock and the
    /// recording together, so `clock_overrun` stays quiet. Its positive case is the one the operator
    /// saw before — 36,5 s of text on a 26,8 s file.
    #[test]
    fn a_pause_does_not_make_the_text_outrun_the_recording() {
        let (sink, frames) = std::sync::mpsc::channel();
        let mut emitter = crate::source::Emitter::new(sink);
        assert!(emitter.push(&vec![3_000_i16; RATE as usize]));
        // Four seconds where nothing was captured: on the clock they are a pause, not a shift.
        assert!(emitter.pad_to(5.0));
        assert!(emitter.push(&vec![3_000_i16; RATE as usize]));
        drop(emitter);

        let mut chunker = Chunker::new(Settings::default());
        let mut last_end = 0.0_f64;
        let mut close = |chunk: Chunk| {
            last_end = last_end.max(chunk.start_s + chunk.samples.len() as f64 / f64::from(RATE));
        };
        let mut recorded = 0.0_f64;
        for frame in frames {
            recorded = recorded.max(frame.at_s + frame.samples.len() as f64 / f64::from(RATE));
            if let Some(chunk) = chunker.push(&frame) {
                close(chunk);
            }
        }
        if let Some(chunk) = chunker.flush() {
            close(chunk);
        }
        assert!(
            (recorded - 6.0).abs() < 0.2,
            "the session is six seconds long, pause included: {recorded}"
        );
        assert!(
            last_end <= recorded + 0.1,
            "text ends at {last_end} on a {recorded} s recording"
        );
        assert_eq!(clock_overrun(last_end, recorded), None);
        // The hint still fires when the text really does run past the recording.
        assert!(clock_overrun(recorded + 2.0, recorded).is_some());
    }

    /// A gap between frames is time that passed, not text that moved: the piece after the gap opens
    /// where its own frame says, not where a frame counter would have counted (#75).
    #[test]
    fn a_gap_in_the_frames_does_not_push_the_text() {
        let mut chunker = Chunker::new(Settings {
            min_speech_s: 0.5,
            silence_s: 0.1,
            ..Settings::default()
        });
        let mut chunks = Vec::new();
        for index in 0..10 {
            chunks.extend(chunker.push(&frame_at(silence(), index)));
        }
        for index in 10..20 {
            chunks.extend(chunker.push(&frame_at(speech(4000), index)));
        }
        chunks.extend(chunker.push(&frame_at(silence(), 20)));
        assert_eq!(chunks.len(), 1, "the first utterance closed before the gap");
        // Two seconds of the source are missing: the next frame arrives at 3.0 s, not at 2.1 s.
        chunks.extend(chunker.push(&Frame {
            samples: silence(),
            at_s: 3.0,
        }));
        for index in 0..6 {
            chunks.extend(chunker.push(&Frame {
                samples: speech(4000),
                at_s: 3.1 + index as f64 * FRAME_S,
            }));
        }
        chunks.extend(chunker.push(&Frame {
            samples: silence(),
            at_s: 3.7,
        }));
        assert_eq!(chunks.len(), 2, "the second utterance is its own piece");
        assert!(
            (chunks[1].start_s - 3.0).abs() < 1e-9,
            "the piece after the gap starts at {}",
            chunks[1].start_s
        );
    }

    #[test]
    fn the_ceiling_cuts_even_without_a_pause() {
        let mut chunker = Chunker::new(Settings::default());
        let mut chunks = Vec::new();
        for index in 0..200 {
            chunks.extend(chunker.push(&frame_at(speech(4000), index)));
        }
        assert!(!chunks.is_empty(), "15 s ceiling must cut");
        assert!(chunks[0].speech_s >= 15.0);
    }

    #[test]
    fn flush_keeps_the_short_tail_and_drops_pure_noise() {
        let mut chunker = Chunker::new(Settings::default());
        for index in 0..20 {
            assert!(chunker.push(&frame_at(speech(4000), index)).is_none());
        }
        let tail = chunker.flush().expect("a 2 s tail must survive stop");
        assert!(tail.speech_s >= 1.9);

        let mut noisy = Chunker::new(Settings::default());
        for index in 0..20 {
            noisy.push(&frame_at(silence(), index));
        }
        assert!(noisy.flush().is_none(), "silence alone is not a chunk");
    }

    #[test]
    fn join_lowers_an_open_seam_and_strips_ellipsis() {
        assert_eq!(
            join("Мы обсудили план.", "…и решили начать"),
            "И решили начать"
        );
        assert_eq!(
            join("Мы обсудили план и", "… решили начать."),
            "решили начать."
        );
        assert_eq!(join("", "первая фраза"), "Первая фраза");
    }

    #[test]
    fn the_canon_ceiling_differs_from_the_import_one_only_in_the_ceiling() {
        // #73: one planner, two measured ceilings. The same recording must cover the same interval
        // and differ only in how long a block may be.
        let rate = crate::audio::TARGET_RATE;
        let mut samples = Vec::new();
        for _ in 0..12 {
            samples.extend(std::iter::repeat_n(0.2_f32, rate as usize * 3));
            samples.extend(std::iter::repeat_n(0.0_f32, rate as usize));
        }
        let audio = Audio {
            samples,
            sample_rate: rate,
        };
        let covered = |spans: &[Span]| -> f64 { spans.iter().map(Span::duration_s).sum() };
        let import = plan(&audio, Ceiling::Import);
        let canon = plan(&audio, Ceiling::Canon);
        assert!(!import.is_empty() && !canon.is_empty());
        assert!(
            import
                .iter()
                .all(|span| span.duration_s() <= IMPORT_CHUNK_S + 0.5),
            "an import block must respect 15 s"
        );
        assert!(
            canon
                .iter()
                .all(|span| span.duration_s() <= CANON_CHUNK_S + 0.5),
            "a canon block must respect 30 s"
        );
        // Coverage is not identical, and must not be: merging at a different ceiling places the
        // VAD padding on different edges, so the 30 s plan covers a few more padded seconds. What
        // matters is that neither plan drops a speakable region, hence the 10 % tolerance.
        let (shorter, longer) = if covered(&import) < covered(&canon) {
            (covered(&import), covered(&canon))
        } else {
            (covered(&canon), covered(&import))
        };
        assert!(
            longer - shorter <= longer * 0.10,
            "both ceilings must cover the same speech within padding: {shorter} against {longer}"
        );
    }
    #[test]
    fn blocks_stay_within_the_ceiling_and_keep_their_offset() {
        let rate = crate::audio::TARGET_RATE;
        let mut samples = Vec::new();
        for _ in 0..12 {
            samples.extend(std::iter::repeat_n(0.2_f32, rate as usize * 3));
            samples.extend(std::iter::repeat_n(0.0_f32, rate as usize));
        }
        let audio = Audio {
            samples,
            sample_rate: rate,
        };
        let blocks = plan(&audio, Ceiling::Import);
        assert!(blocks.len() > 1, "48 s must be split into blocks");
        let mut previous = -1.0_f64;
        for span in &blocks {
            assert!(span.start_s > previous, "offsets must increase");
            previous = span.start_s;
            assert!(
                span.duration_s() <= IMPORT_CHUNK_S + 0.5,
                "block of {:.1} s exceeds the ceiling",
                span.duration_s()
            );
            assert_eq!(span.audio.sample_rate, rate);
        }
    }

    #[test]
    fn quiet_audio_below_the_pause_gate_is_cut_into_windows() {
        let rate = crate::audio::TARGET_RATE;
        // Sparse spikes: the peak clears the silence floor, the RMS never clears the pause gate's
        // floor, so the pause chunker yields nothing and the fixed-window fallback must take over.
        // One long block here would undo the whole punctuation fix on a quiet hour-long recording.
        let second = rate as usize;
        let mut samples = vec![0.0_f32; second * 40];
        for sample in samples.iter_mut().step_by(second / 8) {
            *sample = 0.02;
        }
        let audio = Audio {
            samples,
            sample_rate: rate,
        };
        let windows = plan(&audio, Ceiling::Import);
        assert_eq!(windows.len(), 3, "40 s is three 15 s windows: {windows:?}");
        assert_eq!(windows[0].start_s, 0.0);
        assert!((windows[1].start_s - IMPORT_CHUNK_S).abs() < 1e-9);
        for span in &windows {
            assert!(span.duration_s() <= IMPORT_CHUNK_S);
        }
        // Whatever path the chunker takes, no block may exceed the ceiling.
        for span in plan(&audio, Ceiling::Import) {
            assert!(
                span.duration_s() <= IMPORT_CHUNK_S + 0.05,
                "block of {:.1} s exceeds the ceiling",
                span.duration_s()
            );
        }
    }

    #[test]
    fn a_lone_transient_is_not_speech() {
        let rate = crate::audio::TARGET_RATE;
        let seconds = rate as usize * 40;
        let mut samples = vec![0.0_f32; seconds];
        // One click in 40 s: 0.25 % of the 0.1 s frames, far below the loud-frame share.
        samples[seconds / 2] = 0.02;
        let audio = Audio {
            samples,
            sample_rate: rate,
        };
        assert!(
            plan(&audio, Ceiling::Import).is_empty(),
            "a click must not start a whole-file decode"
        );
    }

    #[test]
    fn loud_frame_share_separates_a_click_from_quiet_audio() {
        let rate = crate::audio::TARGET_RATE;
        let seconds = rate as usize * 40;
        let mut click = vec![0.0_f32; seconds];
        click[seconds / 2] = 0.02;
        let click = Audio {
            samples: click,
            sample_rate: rate,
        };
        assert!(
            loud_frame_share(&click) < LOUD_SHARE,
            "one click in 40 s is {:.4}, below {LOUD_SHARE}",
            loud_frame_share(&click)
        );

        let quiet = Audio {
            samples: std::iter::repeat_n(0.02_f32, seconds).collect(),
            sample_rate: rate,
        };
        assert!(
            loud_frame_share(&quiet) > LOUD_SHARE,
            "audio that is quiet everywhere is still audio"
        );
        assert!(
            !plan(&quiet, Ceiling::Import).is_empty(),
            "quiet audio is transcribed, not discarded"
        );
    }
}
