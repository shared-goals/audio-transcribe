//! ASR stage on whisper.cpp through `whisper-rs`.
//!
//! The measured configuration is fixed in [`crate::asr`]: ggml `large-v2` q5_0,
//! AH flags, a terminology prompt for that model only, and DTW word timings.
//! The model is loaded from a local directory — this stage never downloads.

use crate::util::round3;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use serde_json::{Map, Value};
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters,
};

use crate::asr::{AsrParams, ModelFamily};
use crate::audio::Audio;

/// Once a hint has fired, keep the log honest about the absence of a model file
/// instead of silently falling back to a smaller one.
static MODEL_WARNED: AtomicBool = AtomicBool::new(false);

/// Default local model directory, `~/.audio-transcribe/models`.
pub fn default_model_dir() -> PathBuf {
    crate::stats::state_dir().join("models")
}

/// Resolve the ggml model file for a measured model name.
pub fn resolve_model(model: &str, explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if !path.is_file() {
            anyhow::bail!("model file not found: {}", path.display());
        }
        return Ok(path.to_path_buf());
    }
    // Full-precision weights win when both are present: the operator asked for unquantised
    // weights, and the quantised files stay as the fallback for machines short on memory.
    let files: &[&str] = match ModelFamily::parse(model)? {
        ModelFamily::LargeV2 => &["ggml-large-v2.bin", "ggml-large-v2-q5_0.bin"],
        ModelFamily::LargeV3 => &["ggml-large-v3.bin", "ggml-large-v3-q5_0.bin"],
        ModelFamily::Turbo => &["ggml-large-v3-turbo.bin", "ggml-large-v3-turbo-q5_0.bin"],
    };
    for file in files {
        let candidate = default_model_dir().join(file);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let file = files[0];
    if !MODEL_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "model {file} is not in {}; ASR needs a local ggml file (no runtime downloads)",
            default_model_dir().display()
        );
    }
    anyhow::bail!(
        "model {} not found in {}",
        file,
        default_model_dir().display()
    )
}

/// A loaded whisper.cpp context plus the parameters this run uses.
pub struct WhisperEngine {
    /// Term nudging at the decoder; empty when no terms were given.
    hotwords: Option<Box<crate::hotwords::Hotwords>>,
    context: WhisperContext,
    params: AsrParams,
    n_threads: i32,
    model_name: String,
}

impl WhisperEngine {
    /// The name this engine was loaded under: the artifact records it, and a note must say the
    /// same model the run used.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn load(model_path: &Path, params: AsrParams, model_name: &str) -> Result<Self> {
        params.validate()?;
        let mut context_params = WhisperContextParameters::new();
        context_params.use_gpu(true);
        context_params.flash_attn(params.flash_attn);
        if params.dtw {
            let preset = match params.family {
                ModelFamily::LargeV2 => DtwModelPreset::LargeV2,
                ModelFamily::LargeV3 => DtwModelPreset::LargeV3,
                ModelFamily::Turbo => DtwModelPreset::LargeV3Turbo,
            };
            context_params.dtw_parameters(DtwParameters {
                mode: DtwMode::ModelPreset {
                    model_preset: preset,
                },
                dtw_mem_size: 1024 * 1024 * 128,
            });
        }
        let context = WhisperContext::new_with_params(
            model_path
                .to_str()
                .context("model path must be valid UTF-8")?,
            context_params,
        )
        .with_context(|| format!("load whisper.cpp model {}", model_path.display()))?;
        let n_threads = std::env::var("AUDIO_TRANSCRIBE_THREADS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|count| count.get())
                    .unwrap_or(4)
            })
            .min(i32::MAX as usize) as i32;
        Ok(Self {
            hotwords: None,
            context,
            params,
            n_threads,
            model_name: model_name.to_string(),
        })
    }

    /// The language this engine decodes in.
    pub fn language(&self) -> &str {
        &self.params.language
    }

    /// Decode in another language; the pipeline passes what the CLI asked for.
    pub fn set_language(&mut self, language: &str) {
        self.params.language = language.to_string();
    }

    /// Tokenise the terms and nudge their logits during decoding.
    pub fn enable_hotwords(&mut self, terms: &[String], boost: f32) -> Result<()> {
        let vocab = self.context.n_vocab() as usize;
        let mut sequences = Vec::new();
        for term in terms {
            let trimmed = term.trim();
            if trimmed.is_empty() {
                continue;
            }
            // In context a word follows a space, so it carries the leading-space token.
            let spaced = format!(" {trimmed}");
            match self.context.tokenize(&spaced, 64) {
                Ok(tokens) if tokens.len() >= 2 => sequences.push(tokens.into_iter().collect()),
                Ok(_) => {}
                Err(error) => eprintln!("term {trimmed:?} is not tokenisable: {error}"),
            }
        }
        let hotwords = crate::hotwords::Hotwords::new(sequences, vocab, boost);
        if !hotwords.is_empty() {
            eprintln!("hotwords: {} terms, logit boost {boost}", terms.len());
            self.hotwords = Some(Box::new(hotwords));
        }
        Ok(())
    }

    /// One block in, one `Value` out. The caller cuts the recording (#73), so this is the
    /// only entry an adapter needs.
    pub fn decode_one(&self, audio: &Audio) -> Result<Value> {
        self.decode_one_with(audio, None, None)
    }

    /// One block with a per-request language and prompt (the resident service path).
    ///
    /// An empty/`auto` language keeps the loaded default; a prompt reaches the decoder only for
    /// the model families that measured well with one (large-v2), the same rule as `AsrParams`.
    pub fn decode_one_with(
        &self,
        audio: &Audio,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<Value> {
        let spoken = language
            .map(str::trim)
            .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
            .unwrap_or(self.params.language.as_str());
        let prompt = if self.params.family.accepts_prompt() {
            prompt
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .or_else(|| self.params.effective_prompt())
        } else {
            None
        };
        let mut result = self.run_with(audio, spoken, prompt, self.params.n_max_text_ctx)?;
        if !looks_like_loop(&result) {
            return Ok(result);
        }
        if prompt.is_some() {
            eprintln!("ASR output repeated itself; retrying without the terminology prompt");
            result = self.run_with(audio, spoken, None, self.params.n_max_text_ctx)?;
            if !looks_like_loop(&result) {
                return Ok(result);
            }
        }
        if self.params.n_max_text_ctx != 128 {
            eprintln!("ASR still repeats itself; retrying with -mc 128");
            result = self.run_with(audio, spoken, None, 128)?;
            if !looks_like_loop(&result) {
                return Ok(result);
            }
        }
        eprintln!("ASR still repeats itself after every fallback; keeping the last pass");
        Ok(result)
    }

    fn run_with(
        &self,
        audio: &Audio,
        language: &str,
        prompt: Option<&str>,
        n_max_text_ctx: i32,
    ) -> Result<Value> {
        if audio.sample_rate != crate::audio::TARGET_RATE {
            anyhow::bail!("ASR expects 16 kHz mono, got {} Hz", audio.sample_rate);
        }
        let mut state = self.context.create_state()?;
        // whisper.cpp's own default is 5 candidates; with best_of=1 a silent,
        // noisy recording collapses into one repeated hallucination.
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        params.set_n_threads(self.n_threads);
        params.set_language(Some(language));
        params.set_translate(false);
        params.set_n_max_text_ctx(n_max_text_ctx);
        params.set_entropy_thold(self.params.entropy_thold);
        params.set_token_timestamps(self.params.word_timings);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        if let Some(hotwords) = &self.hotwords {
            unsafe {
                params.set_filter_logits_callback(Some(crate::hotwords::filter_logits));
                params.set_filter_logits_callback_user_data(hotwords.as_ref()
                    as *const crate::hotwords::Hotwords
                    as *mut std::ffi::c_void);
            }
        }
        if let Some(prompt) = prompt {
            params.set_initial_prompt(prompt);
        }
        state.full(params, &audio.samples)?;

        let mut segments = Vec::new();
        for segment in state.as_iter() {
            let text = segment.to_str_lossy()?.trim().to_string();
            let start = segment.start_timestamp() as f64 / 100.0;
            let end = segment.end_timestamp() as f64 / 100.0;
            let mut fields = Map::new();
            fields.insert("start".into(), Value::from(round3(start)));
            fields.insert("end".into(), Value::from(round3(end)));
            fields.insert("text".into(), Value::String(text));
            let words = self.words_of(&segment);
            if !words.is_empty() {
                fields.insert("words".into(), Value::Array(words));
            }
            segments.push(Value::Object(fields));
        }

        let mut result = Map::new();
        result.insert("language".into(), Value::String(language.to_string()));
        result.insert("model".into(), Value::String(self.model_name.clone()));
        result.insert("segments".into(), Value::Array(segments));
        Ok(Value::Object(result))
    }

    /// Group DTW-timed tokens into words; token text carries its own spacing.
    /// DTW gives one point timestamp per token, so a word ends where the next
    /// word starts and the last word ends with the segment.
    fn words_of(&self, segment: &whisper_rs::WhisperSegment<'_>) -> Vec<Value> {
        let mut starts: Vec<(String, f64)> = Vec::new();
        let mut current = String::new();
        let mut start: Option<f64> = None;

        let flush =
            |starts: &mut Vec<(String, f64)>, current: &mut String, start: &mut Option<f64>| {
                let word = current.trim().to_string();
                if let Some(from) = *start {
                    if !word.is_empty() {
                        starts.push((word, from));
                    }
                }
                current.clear();
                *start = None;
            };

        for index in 0..segment.n_tokens() {
            let Some(token) = segment.get_token(index) else {
                continue;
            };
            let Ok(raw) = token.to_str_lossy() else {
                continue;
            };
            // Token-timestamp mode leaves `[_TT_<n>]` markers inline.
            let text = strip_timestamp_markers(&raw);
            if text.is_empty() {
                continue;
            }
            let data = token.token_data();
            let timing = if data.t_dtw >= 0 {
                Some(data.t_dtw as f64 / 100.0)
            } else if data.t0 > 0 {
                Some(data.t0 as f64 / 100.0)
            } else {
                None
            };
            if text.starts_with(' ') || text.starts_with('\n') {
                flush(&mut starts, &mut current, &mut start);
            }
            current.push_str(&text);
            if let Some(timing) = timing {
                start.get_or_insert(timing);
            }
        }
        flush(&mut starts, &mut current, &mut start);

        let segment_end = segment.end_timestamp() as f64 / 100.0;
        let mut words = Vec::with_capacity(starts.len());
        for (index, (word, from)) in starts.iter().enumerate() {
            let to = starts
                .get(index + 1)
                .map(|(_, next)| *next)
                .unwrap_or(segment_end)
                .max(from + 0.02);
            let mut fields = Map::new();
            fields.insert("word".into(), Value::String(word.clone()));
            fields.insert("start".into(), Value::from(round3(*from)));
            fields.insert("end".into(), Value::from(round3(to)));
            words.push(Value::Object(fields));
        }
        words
    }
}

/// Loop check: a run of more than five identical segments or a six-word
/// sequence repeated more than five times means the decoder got stuck.
pub fn looks_like_loop(result: &Value) -> bool {
    let segments = result
        .get("segments")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut run = 1_usize;
    let mut longest = 1_usize;
    let mut previous = String::new();
    let mut grams: Vec<(Vec<String>, usize)> = Vec::new();
    let mut phrases: Vec<(String, usize)> = Vec::new();
    for segment in &segments {
        let text = segment
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        run = if !text.is_empty() && text == previous {
            run + 1
        } else {
            1
        };
        longest = longest.max(run);
        previous = text.clone();

        let words: Vec<String> = text
            .split_whitespace()
            .map(|word| {
                word.trim_matches(|character: char| !character.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|word| !word.is_empty())
            .collect();
        if words.len() >= 4 {
            let phrase = words.join(" ");
            match phrases.iter_mut().find(|(known, _)| *known == phrase) {
                Some((_, count)) => *count += 1,
                None => phrases.push((phrase, 1)),
            }
        }
        for window in words.windows(6) {
            match grams.iter_mut().find(|(gram, _)| *gram == window) {
                Some((_, count)) => *count += 1,
                None => grams.push((window.to_vec(), 1)),
            }
        }
    }
    let repeated_gram = grams.iter().map(|(_, count)| *count).max().unwrap_or(0);
    let repeated_phrase = phrases.iter().map(|(_, count)| *count).max().unwrap_or(0);
    longest > 5 || repeated_gram > 5 || repeated_phrase >= 3
}

/// Drop whisper.cpp's `[_TT_<n>]` token-timestamp markers from a token text.
fn strip_timestamp_markers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("[_TT_") {
        out.push_str(&rest[..at]);
        match rest[at..].find(']') {
            Some(end) => rest = &rest[at + end + 1..],
            None => {
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// The dictionary one recording carries: `--terms`, else `<stem>.terms.txt` beside the audio.
///
/// Deliberately no fallback to the global `~/.audio-transcribe/terms.txt`. A term from another
/// meeting's domain pulls the decoder towards the wrong word — the 61 note turned МФЦ into МТЦ and
/// ФОТ into «фонд облака», the 26.11.2026 note turned вакансия into «локация» — and only a list
/// written for this recording has a relevance anyone can vouch for. `--terms
/// ~/.audio-transcribe/terms.txt` restores the old whole-profile behaviour for one run.
pub fn recording_dictionary(audio: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    explicit.map(Path::to_path_buf).or_else(|| {
        let sidecar = audio.with_extension("terms.txt");
        sidecar.is_file().then_some(sidecar)
    })
}

/// The substitutions one recording carries: `--corrections`, else `<stem>.corrections.yaml`.
///
/// The global file stays the default: those pairs are reviewed by hand, so a pair that belongs
/// to every meeting may live there once instead of being copied into every sidecar.
pub fn recording_corrections(audio: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    explicit.map(Path::to_path_buf).or_else(|| {
        let sidecar = audio.with_extension("corrections.yaml");
        sidecar.is_file().then_some(sidecar)
    })
}

/// Dictionary part of the cache key: the terms, the nudge, and whether the nudge is on at all.
///
/// A sidecar keeps its path when its list is edited, so the digest covers the content: without it
/// a re-run with a fixed dictionary would hand back the cached text of the broken one. Empty when
/// there is no dictionary at all, so a run without one keeps the cache key it had before this
/// feature existed — otherwise every old recording pays for a two-hour re-transcribe.
pub fn terms_signature(terms: &[String], enabled: bool, boost: f32) -> String {
    if terms.is_empty() {
        return String::new();
    }
    if !enabled {
        return "|terms=off".to_string();
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for term in terms {
        for byte in term.trim().as_bytes() {
            hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    format!(
        "|terms={}+{}@{boost}",
        terms.len(),
        &format!("{hash:016x}")[..8]
    )
}

/// Prompt text from the project's terminology, never a hardcoded list.
/// `terms.txt` holds one term per line; blanks and `#` comments are skipped.
pub fn load_terms(explicit: Option<&Path>) -> Vec<String> {
    let path = explicit
        .map(Path::to_path_buf)
        .unwrap_or_else(|| crate::stats::default_state_dir().join("terms.txt"));
    if let Ok(text) = std::fs::read_to_string(&path) {
        let terms: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_string)
            .collect();
        if !terms.is_empty() {
            return terms;
        }
    }
    Vec::new()
}

/// Trim the recording's tail so whisper never invents a continuation out of
/// trailing silence. Only the edges change; segment times stay absolute.
pub fn trim_tail(audio: &Audio) -> Audio {
    let threshold = 0.017_782_794_f32;
    let keep = (0.3 * f64::from(audio.sample_rate)) as usize;
    match audio
        .samples
        .iter()
        .rposition(|sample| sample.abs() >= threshold)
    {
        Some(last) if last + keep < audio.samples.len() => Audio {
            samples: audio.samples[..last + keep].to_vec(),
            sample_rate: audio.sample_rate,
        },
        _ => audio.clone(),
    }
}

/// Blocks for a one-file ASR run: speech regions from silero VAD, at most 15 s each.
///
/// One long whisper.cpp pass drifts into lowercased run-ons on Russian meetings: 0 signs and
/// 0 capitals per 1000 words on a 4:36 recording against 249 signs and 48 capitals on the
/// production path, which decodes 30 s windows. A fresh decode per block restores both.
/// Block ceiling measured on the same references: 30 s → 124 signs/1000 on the 4:26 recording,
/// 20 s → 159, 15 s → 194, while words stayed within 10 % of production.
/// Block ceiling of the import pass, kept under its old name for the checkpoint fingerprint.
pub use crate::live::IMPORT_CHUNK_S as BLOCK_MAX_S;

/// Cut the loaded audio at the spans diarization asked for, keeping the same shape
/// `speech_blocks` returns so the callers do not care where the bounds came from.
pub(crate) fn slice_pieces(audio: &Audio, pieces: &[crate::diarize::Piece]) -> Vec<(f64, Audio)> {
    let rate = f64::from(audio.sample_rate);
    let total = audio.samples.len();
    pieces
        .iter()
        .filter_map(|piece| {
            let from = ((piece.start.max(0.0)) * rate) as usize;
            let to = ((piece.end * rate) as usize).min(total);
            (to > from).then(|| {
                (
                    piece.start.max(0.0),
                    Audio {
                        samples: audio.samples[from..to].to_vec(),
                        sample_rate: audio.sample_rate,
                    },
                )
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_silence_is_trimmed_with_a_short_tail() {
        let rate = crate::audio::TARGET_RATE;
        let mut samples = vec![0.0_f32; rate as usize];
        samples.extend(std::iter::repeat_n(0.5_f32, rate as usize));
        samples.extend(std::iter::repeat_n(0.0_f32, rate as usize * 3));
        let audio = Audio {
            samples,
            sample_rate: rate,
        };
        let trimmed = trim_tail(&audio);
        assert!(
            (trimmed.duration_s() - 2.3).abs() < 0.01,
            "{}",
            trimmed.duration_s()
        );
    }

    #[test]
    fn audio_without_tail_silence_is_untouched() {
        let audio = Audio {
            samples: vec![0.5; 10],
            sample_rate: crate::audio::TARGET_RATE,
        };
        assert_eq!(trim_tail(&audio).samples.len(), 10);
    }

    #[test]
    fn terms_come_from_the_project_files() {
        let directory = tempfile::tempdir().expect("tempdir");
        let terms_file = directory.path().join("terms.txt");
        std::fs::write(&terms_file, "# комментарий\nДФ\nПБС\n\n").expect("write");
        assert_eq!(
            load_terms(Some(&terms_file)),
            vec!["ДФ".to_string(), "ПБС".to_string()]
        );
        assert!(load_terms(Some(&directory.path().join("missing.txt"))).is_empty());
    }

    #[test]
    fn a_recording_reads_its_own_dictionaries() {
        let directory = tempfile::tempdir().expect("tempdir");
        let audio = directory.path().join("26.11.2026.MP3");
        std::fs::write(&audio, "").expect("write audio");
        let terms = directory.path().join("26.11.2026.terms.txt");
        std::fs::write(&terms, "МФЦ\nФОТ\n").expect("write terms");
        assert_eq!(recording_dictionary(&audio, None), Some(terms.clone()));
        assert_eq!(load_terms(Some(&terms)), vec!["МФЦ", "ФОТ"]); // the dotted stem survives
        let other = directory.path().join("61.m4a");
        std::fs::write(&other, "").expect("write audio");
        assert_eq!(recording_dictionary(&other, None), None); // no sidecar, no nudging
        let flag = directory.path().join("given.txt");
        std::fs::write(&flag, "ПБС\n").expect("write flag terms");
        assert_eq!(recording_dictionary(&audio, Some(&flag)), Some(flag));
        let fixes = directory.path().join("26.11.2026.corrections.yaml");
        std::fs::write(&fixes, "substitutions:\n  мтц: МФЦ\n").expect("write fixes");
        assert_eq!(recording_corrections(&audio, None), Some(fixes));
        assert_eq!(recording_corrections(&other, None), None);
    }

    #[test]
    fn an_edited_dictionary_changes_the_cache_key() {
        assert_eq!(terms_signature(&[], true, 2.0), ""); // no dictionary: the key predates this feature
        assert_eq!(terms_signature(&["МФЦ".into()], false, 2.0), "|terms=off");
        let before = terms_signature(&["МФЦ".into(), "ФОТ".into()], true, 2.0);
        let after = terms_signature(&["МФЦ".into(), "ППД".into()], true, 2.0);
        assert!(before.starts_with("|terms=2+"));
        assert_ne!(before, after);
        assert_ne!(
            before,
            terms_signature(&["МФЦ".into(), "ФОТ".into()], true, 3.0)
        );
    }

    #[test]
    fn repetition_check_flags_a_run_and_a_repeated_six_gram() {
        let looping = serde_json::json!({"segments": (0..7)
            .map(|index| serde_json::json!({"start": index, "end": index + 1, "text": "продолжение следует"}))
            .collect::<Vec<_>>()});
        assert!(looks_like_loop(&looping));

        let mut segments = Vec::new();
        for _ in 0..3 {
            segments.push(serde_json::json!({"start": 0, "end": 1, "text": "в следующий день он будет работать"}));
            segments.push(serde_json::json!({"start": 0, "end": 1, "text": "другая реплика"}));
        }
        assert!(looks_like_loop(&serde_json::json!({"segments": segments})));

        let healthy = serde_json::json!({"segments": [
            {"start": 0, "end": 1, "text": "первая реплика"},
            {"start": 1, "end": 2, "text": "вторая реплика"},
            {"start": 2, "end": 3, "text": "третья реплика"},
        ]});
        assert!(!looks_like_loop(&healthy));
    }

    #[test]
    fn fast_speech_with_terms_is_not_density() {
        // Measured on a live chunk: 77 signs over 2.9 s, which the old 25 signs/s dropped.
        let line = "Третья фраза добавляет терминов аудио-транскрибация, диализация, реставрация,";
        assert!(
            !crate::live::too_dense(line, 2.9),
            "real speech is not a loop"
        );
        assert!(
            crate::live::too_dense(line, 0.5),
            "but the same text in half a second is"
        );
    }

    #[test]
    fn markers_are_judged_per_line_and_density_per_block() {
        // A hallucinated line must not take real speech with it: markers are per line.
        assert!(crate::live::has_invention_marker("Продолжение следует…"));
        assert!(!crate::live::has_invention_marker(
            "ну да, тогда давай в два часа!"
        ));
        // Density stays on the block: 30 chars in half a second is impossible, in fifteen it is fine.
        assert!(crate::live::too_dense(
            "ну да, тогда давай в два часа!",
            0.5
        ));
        assert!(!crate::live::too_dense(
            "ну да, тогда давай в два часа!",
            15.0
        ));
        // A fifteen-second silent block that answers with a marker is still dropped.
        assert!(crate::live::looks_invented("Продолжение следует…", 15.0));
    }

    #[test]
    fn a_short_real_line_is_not_deleted_as_invented() {
        // A 0.4 s line of 30 characters is 75 chars/s, over the density limit, yet it is real
        // speech; the rule must be judged on the block, not on the whisper line.
        let text = "ну да, тогда давай в два часа!";
        assert_eq!(text.chars().count(), 30);
        assert!(
            crate::live::looks_invented(text, 0.4),
            "the density rule alone would drop this line"
        );
        assert!(
            !crate::live::looks_invented(text, 15.0),
            "inside a 15 s block the same text is plausible speech"
        );
    }

    #[test]
    fn pure_silence_has_no_blocks_at_all() {
        let rate = crate::audio::TARGET_RATE;
        let audio = Audio {
            samples: vec![0.0_f32; rate as usize * 5],
            sample_rate: rate,
        };
        assert!(
            crate::live::plan(&audio, crate::live::Ceiling::Import).is_empty(),
            "silence must not become a block, or the decoder is asked to invent text"
        );
    }

    #[test]
    fn missing_model_is_reported_not_downloaded() {
        let directory = tempfile::tempdir().expect("tempdir");
        let error = resolve_model("large-v2", Some(&directory.path().join("nope.bin")))
            .expect_err("missing");
        assert!(error.to_string().contains("model file not found"));
    }
}
