//! CTC forced alignment: word timings for an engine that does not return any.
//!
//! GigaAM's ONNX export carries the whole RNN-T decoding loop, so it hands back text without
//! frames — its head output is 320-dimensional (the encoder width) and the piece table has 1024
//! entries, so there are no per-frame logits to read. A small local wav2vec2 CTC export fills
//! that gap: the same audio and the text we already have go in, and every word comes back with
//! a start and an end. Nothing is downloaded at runtime; the weights sit next to the others.
//!
//! The model's conv strides multiply to 320 samples at 16 kHz, so one output frame is 20 ms.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::session::Session;

use crate::audio::Audio;

const MODEL: &str = "model_int8.onnx";
const VOCAB: &str = "vocab.json";
/// Samples per output frame: 5 × 2 × 2 × 2 × 2 × 2 × 2 at 16 kHz.
const FRAME_SAMPLES: f64 = 320.0;
/// The onset of a word is where CTC fires its first label; its tail is guessed this far past
/// the last one, because a label marks a sound, not the end of the syllable.
const TAIL_FRAMES: f64 = 3.0;

/// Where the aligner weights live, when they were installed.
pub fn model_dir() -> PathBuf {
    crate::stats::state_dir().join("models").join("aligner-ru")
}

/// Whether the export is on disk.
pub fn is_installed() -> bool {
    let dir = model_dir();
    dir.join(MODEL).is_file() && dir.join(VOCAB).is_file()
}

/// The process-wide ONNX Runtime environment.
///
/// `ort` refuses a second one. When GigaAM is installed its own runtime library is the one the
/// process loaded, so the aligner asks for that environment instead of building a new one.
fn environment() -> Result<&'static ort::environment::Environment> {
    let gigaam_runtime = crate::asr_gigaam::model_dir().join("libonnxruntime.dylib");
    if gigaam_runtime.is_file() {
        return crate::asr_gigaam::environment(&gigaam_runtime);
    }
    static FALLBACK: std::sync::OnceLock<ort::environment::Environment> =
        std::sync::OnceLock::new();
    if let Some(ready) = FALLBACK.get() {
        return Ok(ready);
    }
    let built = ort::init()
        .with_name("audio-transcribe")
        .build()
        .map_err(|error| anyhow::anyhow!("ONNX Runtime environment: {error:?}"))?;
    let _ = FALLBACK.set(built);
    Ok(FALLBACK.get().expect("environment was just set"))
}

pub struct Aligner {
    session: Session,
    /// Character behind each output index; `None` for the special tokens.
    vocab: Vec<Option<char>>,
    blank: usize,
}

impl Aligner {
    pub fn load(dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join(VOCAB))
            .with_context(|| format!("aligner vocabulary is not in {}", dir.display()))?;
        let parsed: std::collections::HashMap<String, usize> =
            serde_json::from_str(&raw).context("aligner vocabulary is not a table")?;
        let width = parsed.values().copied().max().unwrap_or(0) + 1;
        let mut vocab = vec![None; width];
        let mut blank = 0_usize;
        for (piece, index) in parsed {
            let mut chars = piece.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => vocab[index] = Some(ch),
                _ if piece == "<pad>" => blank = index,
                _ => {}
            }
        }
        if vocab.iter().all(Option::is_none) {
            anyhow::bail!("aligner vocabulary is empty");
        }
        let session = Session::builder(environment()?)?
            .commit_from_file(dir.join(MODEL))
            .with_context(|| format!("aligner model did not load from {}", dir.display()))?;
        Ok(Self {
            session,
            vocab,
            blank,
        })
    }

    /// Word timings for `text` spoken in `audio`, in seconds from the start of the slice.
    ///
    /// `None` when the text cannot fit the audio at all: the caller then keeps the segment as it
    /// is instead of inventing a split.
    pub fn align(&mut self, audio: &Audio, text: &str) -> Result<Option<Vec<(String, f64, f64)>>> {
        let samples = &audio.samples;
        if samples.is_empty() {
            return Ok(None);
        }
        let mean = samples.iter().sum::<f32>() / samples.len() as f32;
        let variance = samples
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f32>()
            / samples.len() as f32;
        let deviation = variance.sqrt().max(1e-7);
        let normalised: Vec<f32> = samples.iter().map(|v| (v - mean) / deviation).collect();

        let (words, tokens) = tokenize(&self.vocab, text);
        if tokens.is_empty() {
            return Ok(None);
        }
        let shape = vec![1_i64, normalised.len() as i64];
        let input = ort::value::Tensor::from_array((shape, normalised))?;
        let (dims, values): (Vec<usize>, Vec<f32>) = {
            let answer = self.session.run(ort::inputs!["input_values" => input])?;
            let logits = answer
                .get("logits")
                .context("aligner returned no logits")?
                .try_extract_tensor::<f32>()?;
            (
                logits.0.iter().map(|dim| *dim as usize).collect(),
                logits.1.to_vec(),
            )
        };
        if dims.len() != 3 {
            anyhow::bail!("aligner logits shape {dims:?} is not [batch, frames, vocab]");
        }
        let (frames, width) = (dims[1], dims[2]);
        if frames == 0 || width != self.vocab.len() {
            return Ok(None);
        }
        let Some(path) = viterbi(self.blank, &values, frames, width, &tokens) else {
            return Ok(None);
        };
        Ok(Some(words_with_times(
            &self.vocab,
            &words,
            &path,
            &tokens,
            frames,
        )))
    }
}

/// `"Коллега, привет!"` → the words as printed and the label indices to force-align.
fn tokenize(vocab: &[Option<char>], text: &str) -> (Vec<String>, Vec<usize>) {
    let pipe = vocab.iter().position(|slot| *slot == Some('|'));
    let mut words: Vec<String> = Vec::new();
    let mut tokens: Vec<usize> = Vec::new();
    for raw in text.split_whitespace() {
        let cleaned: Vec<usize> = raw.chars().filter_map(|ch| index_of(vocab, ch)).collect();
        if cleaned.is_empty() {
            continue;
        }
        if let (false, Some(pipe)) = (tokens.is_empty(), pipe) {
            tokens.push(pipe);
        }
        tokens.extend(cleaned);
        words.push(raw.to_string());
    }
    if let (Some(pipe), Some(last)) = (pipe, tokens.last()) {
        if *last == pipe {
            tokens.pop();
        }
    }
    (words, tokens)
}

/// The vocabulary index for a character, with case and `ё` folded to what the model knows.
fn index_of(vocab: &[Option<char>], ch: char) -> Option<usize> {
    let lower = ch.to_lowercase().next().unwrap_or(ch);
    let lower = if lower == 'е' { 'е' } else { lower };
    let folded = if ch.to_lowercase().next() == Some('ё') {
        'е'
    } else {
        lower
    };
    vocab.iter().position(|slot| *slot == Some(folded))
}

/// Viterbi over the CTC trellis. Returns, per frame, the extended-state index.
fn viterbi(
    blank: usize,
    values: &[f32],
    frames: usize,
    width: usize,
    tokens: &[usize],
) -> Option<Vec<usize>> {
    let mut extended: Vec<usize> = Vec::with_capacity(tokens.len() * 2 + 1);
    for token in tokens {
        if !extended.is_empty() {
            extended.push(blank);
        }
        extended.push(*token);
    }
    let states = extended.len();
    if frames < states {
        return None;
    }
    // Log-softmax per frame, so the trellis sums probabilities instead of raw scores.
    let mut logp = vec![0.0_f32; frames * width];
    for frame in 0..frames {
        let row = &values[frame * width..(frame + 1) * width];
        let max = row.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = row.iter().map(|value| (value - max).exp()).sum();
        let shift = max + sum.ln();
        for index in 0..width {
            logp[frame * width + index] = row[index] - shift;
        }
    }

    const NEG: f32 = -1e9;
    let mut score = vec![NEG; states];
    score[0] = logp[extended[0]];
    if states > 1 {
        score[1] = logp[extended[1]];
    }
    let mut back = vec![0_u8; frames * states];
    for frame in 1..frames {
        let mut next = vec![NEG; states];
        for state in 0..states {
            let mut best = score[state];
            let mut choice = 0_u8;
            if state >= 1 && score[state - 1] > best {
                best = score[state - 1];
                choice = 1;
            }
            // Skipping one state is allowed only over a blank between two different labels.
            if state >= 2
                && score[state - 2] > best
                && extended[state] != blank
                && extended[state] != extended[state - 2]
            {
                best = score[state - 2];
                choice = 2;
            }
            next[state] = best + logp[frame * width + extended[state]];
            back[frame * states + state] = choice;
        }
        score = next;
    }
    let last = states - 1;
    let mut state = if states > 1 && score[last - 1] > score[last] {
        last - 1
    } else {
        last
    };
    let mut path = vec![0_usize; frames];
    for frame in (0..frames).rev() {
        path[frame] = state;
        state = state.saturating_sub(back[frame * states + state] as usize);
    }
    Some(path)
}

/// First frame of every label, holes filled from the neighbours, then word spans.
fn words_with_times(
    vocab: &[Option<char>],
    words: &[String],
    path: &[usize],
    tokens: &[usize],
    frames: usize,
) -> Vec<(String, f64, f64)> {
    let mut first: Vec<Option<usize>> = vec![None; tokens.len()];
    for (frame, state) in path.iter().enumerate() {
        if state % 2 == 0 {
            let label = state / 2;
            if label < first.len() && first[label].is_none() {
                first[label] = Some(frame);
            }
        }
    }
    // CTC may start on the blank and never come back for the first label, so a hole takes the
    // frame between its timed neighbours: the word stays inside the audio either way.
    for index in 0..first.len() {
        if first[index].is_none() {
            let left = (0..index).rev().find_map(|back| first[back]);
            let right = (index + 1..first.len()).find_map(|ahead| first[ahead]);
            first[index] = match (left, right) {
                (Some(left), Some(right)) => Some(((left + right) / 2).max(left)),
                (Some(left), None) => Some(left),
                (None, Some(right)) => Some(right),
                (None, None) => Some(0),
            };
        }
    }

    // Every word covers a character range in the forced token sequence, separated by a `|`.
    // The word index rides along: a word of punctuation only has no range and must not shift
    // the others.
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(words.len());
    let mut cursor = 0_usize;
    for (index, word) in words.iter().enumerate() {
        let length = timed_length(vocab, word);
        if length == 0 {
            continue;
        }
        let last = tokens.len().saturating_sub(1);
        spans.push((
            index,
            (cursor + 1).min(last),
            (cursor + length - 1).min(last),
        ));
        cursor += length + 1;
    }

    let mut out = Vec::with_capacity(spans.len());
    for (position, (word, from, to)) in spans.iter().copied().enumerate() {
        let start_frame = first[from].unwrap_or(0);
        let next_start = spans
            .get(position + 1)
            .and_then(|(_, next, _)| first[*next]);
        let end_frame = match next_start {
            Some(next) if next > start_frame => next,
            _ => (first[to].unwrap_or(start_frame) as f64 + TAIL_FRAMES) as usize,
        };
        let start_s = start_frame as f64 * FRAME_SAMPLES / 16_000.0;
        let end_s = (end_frame.min(frames) as f64 * FRAME_SAMPLES / 16_000.0).max(start_s);
        out.push((words[word].clone(), start_s, end_s));
    }
    out
}

/// How many forced tokens a printed word contributes: its letters, punctuation dropped.
fn timed_length(vocab: &[Option<char>], word: &str) -> usize {
    word.chars()
        .filter(|ch| index_of(vocab, *ch).is_some())
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_vocab() -> Vec<Option<char>> {
        // 0 = blank, 1 = 'а', 2 = 'б', 3 = '|'
        vec![None, Some('а'), Some('б'), Some('|')]
    }

    #[test]
    fn the_words_pass_keeps_punctuation_and_folds_yo() {
        let (words, tokens) = tokenize(&tiny_vocab(), "Ёж, араб! б");
        // "Ёж," has no letter this tiny table knows, so it contributes no tokens and is
        // dropped from the alignment; the words that do are kept in order.
        assert_eq!(words, vec!["араб!", "б"]);
        // "араб" → а,а,б then a separator, then "б".
        assert_eq!(tokens, vec![1, 1, 2, 3, 2]);
    }

    #[test]
    fn viterbi_puts_each_label_on_the_frame_that_fires_it() {
        // Four frames, width 4, blank 0: frame 0 → 'а', 1 → blank, 2 → 'б', 3 → blank.
        let mut values = vec![0.0_f32; 4 * 4];
        let peaks = [(0, 1), (2, 2)];
        for (frame, label) in peaks {
            values[frame * 4 + label] = 10.0;
        }
        let path = viterbi(0, &values, 4, 4, &[1, 2]).expect("path");
        // Extended states: [а, blank, б] → label frames are 0 and 2.
        assert_eq!(path[0], 0);
        assert_eq!(path[2], 2);
    }

    #[test]
    fn a_text_that_cannot_fit_the_audio_gives_up_instead_of_guessing() {
        // Two labels need at least two frames; one frame cannot hold them.
        let values = vec![0.0_f32; 4];
        assert!(viterbi(0, &values, 1, 4, &[1, 2]).is_none());
    }

    #[test]
    fn the_export_is_optional() {
        assert!(!is_installed() || model_dir().join(MODEL).is_file());
    }

    #[test]
    fn the_installed_vocabulary_covers_russian_and_the_word_separator() {
        if !is_installed() {
            return;
        }
        let aligner = Aligner::load(&model_dir()).expect("load");
        let (_, tokens) = tokenize(&aligner.vocab, "привет ёж");
        assert_eq!(tokens.len(), 6 + 1 + 2);
    }
}
