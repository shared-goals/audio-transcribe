//! GigaAM-v4 as the pipeline's ASR: the model's own ONNX graphs, no Python at run time.
//!
//! The exported graphs carry the whole RNN-T decoding loop: `rnnt_encoder.onnx` takes the log-mel
//! bank (`audio_signal [1, 64, T]`) and returns the joint-ready features of both heads
//! (`head_outputs [2, 1, T/4, 320]`), and `rnnt_advance.onnx` turns them into token ids
//! (`tokens [steps, 2, 1]`). Head 0 is `e2e` (punctuation, digits), head 1 is `raw` (plain text),
//! so this module only needs the frontend, two sessions and the piece table.
//!
//! The frontend must match `torchaudio.transforms.MelSpectrogram` in the model's own
//! `FeatureExtractor`: htk mel scale, no normalization, `center=false`, power 2, then
//! `log(clamp(x, 1e-9, 1e9))`. Any deviation is fed to a network that never saw it.
//!
//! shortcut: the 320-point spectrum is a direct DFT with a precomputed table (~50k multiply-adds
//! per frame, about 5 % of the inference cost); switch to an FFT when the mel time starts to
//! matter on long recordings.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::session::Session;
use serde_json::Value;

use crate::asr_whisper::default_model_dir;
use crate::live::ChunkText;

/// Directory under the models root holding the exported graphs and the piece tables.
pub const MODEL_DIR: &str = "gigaam-v4";
const DYLIB: &str = "libonnxruntime.dylib";
const ENCODER: &str = "rnnt_encoder.onnx";
const ADVANCE: &str = "rnnt_advance.onnx";
const PIECES: &str = "pieces_e2e.json";

const RATE: u32 = 16_000;
const N_FFT: usize = 320;
const HOP: usize = 160;
const MEL_BINS: usize = 64;
const BINS: usize = N_FFT / 2 + 1;
const ENCODER_DIM: usize = 320;
/// `blank` id: the CTC/RNN-T blank sits right after the piece table.
const BLANK: i64 = 1024;
const UNK: i64 = 0;

/// The exported model directory, when it is installed.
pub fn model_dir() -> PathBuf {
    default_model_dir().join(MODEL_DIR)
}

/// Whether the ONNX export is installed, with the runtime next to it.
pub fn is_installed() -> bool {
    let dir = model_dir();
    dir.join(ENCODER).is_file()
        && dir.join(ADVANCE).is_file()
        && dir.join(PIECES).is_file()
        && dir.join(DYLIB).is_file()
}

/// The one ONNX Runtime environment of this process.
///
/// `ort` allows a single environment per process, so a second `init_from` fails — and the window
/// loads GigaAM twice (live worker, then import). The runtime library is fixed at the first call.
pub(crate) fn environment(dylib: &Path) -> Result<&'static ort::environment::Environment> {
    static ENVIRONMENT: std::sync::OnceLock<ort::environment::Environment> =
        std::sync::OnceLock::new();
    if let Some(ready) = ENVIRONMENT.get() {
        return Ok(ready);
    }
    // The window loads the model from two threads (live worker, then import). `ort` allows one
    // environment per process, so the initialisation is serialised: without the lock both threads
    // pass the `get()` above, the loser gets an error from `build()`, and it may read `None` back
    // because the winner has not stored its environment yet.
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = INIT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(ready) = ENVIRONMENT.get() {
        return Ok(ready);
    }
    match ort::init_from(dylib)
        .with_context(|| format!("не удалось загрузить {}", dylib.display()))?
        .build()
    {
        Ok(built) => {
            let _ = ENVIRONMENT.set(built);
        }
        Err(error) => {
            if ENVIRONMENT.get().is_none() {
                return Err(error).context("ONNX Runtime не запустился");
            }
        }
    }
    ENVIRONMENT.get().context("ONNX Runtime не запустился")
}

/// Identity of the installed export: every file the model actually reads, by size.
///
/// A cached transcript is keyed by this string, so a re-exported `rnnt_advance.onnx` or a fixed
/// piece table must invalidate the cache too — not only the encoder that carries the weights.
pub fn fingerprint(dir: &Path) -> String {
    let size = |name: &str| {
        std::fs::metadata(dir.join(name))
            .map(|meta| meta.len())
            .unwrap_or(0)
    };
    // The frontend constants decide the text as much as the weights do, and they are compiled in:
    // a new fbank or window must invalidate a cached transcript, so they are part of the key.
    format!(
        "gigaam-v4|onnx|{}|{}|{}|mel{MEL_BINS}x{N_FFT}/{HOP}/{RATE}",
        size(ENCODER),
        size(ADVANCE),
        size(PIECES)
    )
}

pub struct GigaAm {
    encoder: Session,
    advance: Session,
    pieces: Vec<String>,
    window: Vec<f64>,
    filters: Vec<f64>,
    /// `cos`/`sin` of every (bin, sample) pair: the direct DFT reads them instead of calling
    /// `sin` per multiply-add.
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl GigaAm {
    pub fn load(dir: &Path) -> Result<Self> {
        let dylib = dir.join(DYLIB);
        if !dylib.is_file() {
            anyhow::bail!(
                "нет ONNX Runtime: {} (положите библиотеку рядом с графами)",
                dylib.display()
            );
        }
        let environment = environment(&dylib)?;
        let threads = std::env::var("AUDIO_TRANSCRIBE_THREADS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| *value > 0);
        let mut encoder_builder = Session::builder(environment)?;
        let mut advance_builder = Session::builder(environment)?;
        if let Some(threads) = threads {
            encoder_builder = encoder_builder
                .with_intra_threads(threads)
                .map_err(|error| anyhow::anyhow!("не настроить потоки энкодера ORT: {error:?}"))?;
            encoder_builder = encoder_builder
                .with_inter_threads(1)
                .map_err(|error| anyhow::anyhow!("не настроить потоки энкодера ORT: {error:?}"))?;
            advance_builder = advance_builder
                .with_intra_threads(threads)
                .map_err(|error| anyhow::anyhow!("не настроить потоки декодера ORT: {error:?}"))?;
            advance_builder = advance_builder
                .with_inter_threads(1)
                .map_err(|error| anyhow::anyhow!("не настроить потоки декодера ORT: {error:?}"))?;
        }
        let encoder = encoder_builder
            .commit_from_file(dir.join(ENCODER))
            .context("не открылся граф энкодера GigaAM")?;
        let advance = advance_builder
            .commit_from_file(dir.join(ADVANCE))
            .context("не открылся граф декодера GigaAM")?;
        let raw = std::fs::read_to_string(dir.join(PIECES))
            .with_context(|| format!("нет таблицы кусков в {}", dir.display()))?;
        let pieces: Vec<String> = serde_json::from_str::<Value>(&raw)?
            .get("pieces")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|piece| piece.as_str().map(str::to_owned))
                    .collect()
            })
            .context("в таблице кусков нет поля `pieces`")?;

        let window = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos())
            .collect();
        let mut cos = vec![0.0; BINS * N_FFT];
        let mut sin = vec![0.0; BINS * N_FFT];
        for bin in 0..BINS {
            for sample in 0..N_FFT {
                let angle = 2.0 * std::f64::consts::PI * (bin * sample) as f64 / N_FFT as f64;
                cos[bin * N_FFT + sample] = angle.cos();
                sin[bin * N_FFT + sample] = angle.sin();
            }
        }
        Ok(Self {
            encoder,
            advance,
            pieces,
            window,
            filters: mel_filters(),
            cos,
            sin,
        })
    }

    /// Log-mel bank in the shape the encoder graph expects: `[64, frames]`, flattened row-major
    /// with `frames` outermost.
    fn features(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        if samples.len() < N_FFT {
            return (Vec::new(), 0);
        }
        let frames = (samples.len() - N_FFT) / HOP + 1;
        let mut out = vec![0.0_f32; MEL_BINS * frames];
        let mut power = vec![0.0_f64; BINS];
        for frame in 0..frames {
            let start = frame * HOP;
            for (bin, slot) in power.iter_mut().enumerate() {
                let row = bin * N_FFT;
                let (mut re, mut im) = (0.0, 0.0);
                for sample in 0..N_FFT {
                    let value = f64::from(samples[start + sample]) * self.window[sample];
                    re += value * self.cos[row + sample];
                    im -= value * self.sin[row + sample];
                }
                *slot = re * re + im * im;
            }
            for mel in 0..MEL_BINS {
                let row = mel * BINS;
                let energy: f64 = self.filters[row..row + BINS]
                    .iter()
                    .zip(power.iter())
                    .map(|(weight, value)| weight * value)
                    .sum();
                // torchaudio's SpecScaler: log(clamp(x, 1e-9, 1e9)).
                out[mel * frames + frame] = energy.clamp(1e-9, 1e9).ln() as f32;
            }
        }
        (out, frames)
    }

    /// Transcribe one 16 kHz mono buffer with the `e2e` head.
    pub fn decode(&mut self, samples: &[f32]) -> Result<String> {
        let (features, frames) = self.features(samples);
        if frames == 0 {
            return Ok(String::new());
        }
        let (projected, steps) = {
            let signal = ort::value::Tensor::from_array((
                vec![1_i64, MEL_BINS as i64, frames as i64],
                features,
            ))?;
            let length = ort::value::Tensor::from_array((vec![1_i64], vec![frames as i64]))?;
            let answer = self
                .encoder
                .run(ort::inputs!["audio_signal" => signal, "length" => length])?;
            let steps = answer
                .get("encoded_len")
                .context("энкодер не вернул encoded_len")?
                .try_extract_tensor::<i64>()?
                .1
                .first()
                .copied()
                .unwrap_or(0);
            let values = answer
                .get("head_outputs")
                .context("энкодер не вернул head_outputs")?
                .try_extract_tensor::<f32>()?
                .1
                .to_vec();
            (values, steps)
        };
        if steps <= 0 {
            return Ok(String::new());
        }
        let (ids, shape) = {
            let projected = ort::value::Tensor::from_array((
                vec![2_i64, 1, steps, ENCODER_DIM as i64],
                projected,
            ))?;
            let lengths = ort::value::Tensor::from_array((vec![1_i64], vec![steps]))?;
            let decoded = self
                .advance
                .run(ort::inputs!["projected" => projected, "lengths" => lengths])?;
            let tokens = decoded
                .get("tokens")
                .context("декодер не вернул токены")?
                .try_extract_tensor::<i64>()?;
            let shape: Vec<usize> = tokens.0.iter().map(|dim| *dim as usize).collect();
            (tokens.1.to_vec(), shape)
        };
        let ids = head_tokens(&ids, &shape)?;
        Ok(self.text(&ids))
    }

    /// Piece ids → text with this model's table.
    fn text(&self, ids: &[i64]) -> String {
        pieces_to_text(&self.pieces, ids)
    }
    /// One live chunk: resample, decode, and run the same invented-text guard the whisper path
    /// uses, so the two backends hand the session the same `ChunkText` shapes.
    ///
    /// The guard divides by the whole chunk, not by measured speech: on quiet audio the RMS gate
    /// counts a third of the speech, and real replies would be thrown away as "too dense".
    pub fn chunk_text(&mut self, samples: &[f32], rate: u32) -> Result<ChunkText> {
        let samples = crate::audio::resample(samples, rate, RATE)?;
        let text = self.decode(&samples)?;
        let seconds = samples.len() as f64 / f64::from(RATE);
        Ok(crate::live::guard_text(&text, seconds))
    }
}

/// Token ids of the `e2e` head: `tokens [steps, heads, batch]`, head 0, first batch entry.
///
/// Any other rank means the export changed shape under us; guessing would hand back the raw
/// head-1 plane as text, so the shape is checked instead of divided.
fn head_tokens(values: &[i64], shape: &[usize]) -> Result<Vec<i64>> {
    if shape.len() != 3 {
        anyhow::bail!(
            "декодер вернул тензор ранга {} (ожидался 3: шаги, головы, батч)",
            shape.len()
        );
    }
    let (steps, heads, batch) = (shape[0], shape[1], shape[2]);
    if heads < 2 || batch != 1 {
        anyhow::bail!("неожидаемая форма выхода декодера {shape:?} (нужно [шаги, 2, 1])");
    }
    if values.len() != steps * heads * batch {
        anyhow::bail!(
            "выход декодера {shape:?} не совпал с числом токенов {}",
            values.len()
        );
    }
    Ok((0..steps)
        .map(|step| values[step * heads * batch])
        .collect())
}

/// Triangular htk-scale mel filterbank over the 161 rFFT bins, `[MEL_BINS, BINS]`.
fn mel_filters() -> Vec<f64> {
    let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f64| 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);
    let low = hz_to_mel(0.0);
    let high = hz_to_mel(RATE as f64 / 2.0);
    let edges: Vec<f64> = (0..MEL_BINS + 2)
        .map(|index| mel_to_hz(low + (high - low) * index as f64 / (MEL_BINS + 1) as f64))
        .collect();
    let freqs: Vec<f64> = (0..BINS)
        .map(|bin| bin as f64 * RATE as f64 / N_FFT as f64)
        .collect();
    let mut filters = vec![0.0; MEL_BINS * BINS];
    for mel in 0..MEL_BINS {
        let (lower, center, upper) = (edges[mel], edges[mel + 1], edges[mel + 2]);
        for (bin, freq) in freqs.iter().enumerate() {
            let weight = if *freq > lower && *freq <= center {
                (freq - lower) / (center - lower)
            } else if *freq > center && *freq < upper {
                (upper - freq) / (upper - center)
            } else {
                0.0
            };
            filters[mel * BINS + bin] = weight;
        }
    }
    filters
}

/// Piece ids → text: sentencepiece marks a word start with `▁`, everything else is a suffix.
fn pieces_to_text(pieces: &[String], ids: &[i64]) -> String {
    let mut text = String::new();
    for id in ids {
        if *id <= UNK || *id >= BLANK {
            continue;
        }
        if let Some(piece) = pieces.get(*id as usize) {
            text.push_str(&piece.replace('\u{2581}', " "));
        }
    }
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mel_filter_peaks_near_its_own_centre() {
        let filters = mel_filters();
        assert_eq!(filters.len(), MEL_BINS * BINS);
        let mel_to_hz = |mel: f64| 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0);
        let high = 2595.0 * (1.0 + (RATE as f64 / 2.0) / 700.0).log10();
        let mut previous = 0.0;
        for mel in 0..MEL_BINS {
            let row = &filters[mel * BINS..(mel + 1) * BINS];
            let (peak_bin, peak) =
                row.iter()
                    .enumerate()
                    .fold((0, 0.0_f64), |best, (bin, weight)| {
                        if *weight > best.1 {
                            (bin, *weight)
                        } else {
                            best
                        }
                    });
            assert!(peak > 0.0, "mel {mel} is silent");
            // The triangular filter peaks at its centre: translate the centre to the FFT grid.
            let centre_hz = mel_to_hz(high * (mel as f64 + 1.0) / (MEL_BINS as f64 + 1.0));
            let centre_bin = (centre_hz * N_FFT as f64 / RATE as f64).round();
            assert!(
                (peak_bin as f64 - centre_bin).abs() <= 1.0,
                "mel {mel} peaks at bin {peak_bin}, centre is {centre_bin}"
            );
            assert!(centre_hz > previous, "centres must grow");
            previous = centre_hz;
        }
    }

    /// Manual check against the exported graphs: `GIGAAM_CHECK_WAV=/path/to/16k.wav cargo test --lib
    /// gigaam -- --ignored --nocapture`. The expected line came from the same model in Python.
    #[test]
    #[ignore]
    fn a_chunk_transcribes_the_same_as_the_python_reference() {
        let wav = std::env::var("GIGAAM_CHECK_WAV").expect("GIGAAM_CHECK_WAV is not set");
        let audio = crate::audio::load_mono_16k(Path::new(&wav)).expect("audio");
        let mut engine = GigaAm::load(&model_dir()).expect("model");
        let text = engine.decode(&audio.samples).expect("decode");
        println!("{text}");
        assert!(
            text.starts_with("Инженер инспектор второй категории цифровых консультант"),
            "{text}"
        );
    }

    #[test]
    fn the_e2e_head_is_read_from_the_first_plane_of_every_step() {
        // steps = 3, heads = 2, batch = 1 → the e2e plane of each step is index 0, 2, 4.
        let values = vec![11, 99, 12, 99, 13, 99];
        assert_eq!(
            head_tokens(&values, &[3, 2, 1]).expect("tokens"),
            vec![11, 12, 13]
        );
        assert!(head_tokens(&values, &[6]).is_err(), "flat rank is refused");
        assert!(
            head_tokens(&values, &[3, 1, 1]).is_err(),
            "one head is refused"
        );
    }

    #[test]
    fn pieces_become_words_and_specials_disappear() {
        let pieces = [
            "<unk>".to_string(),
            "\u{2581}при".to_string(),
            "вет".to_string(),
        ];
        assert_eq!(pieces_to_text(&pieces, &[1, 2]), "привет");
        assert_eq!(pieces_to_text(&pieces, &[0, 1, BLANK, 2]), "привет");
        assert_eq!(pieces_to_text(&pieces, &[1, 2, 2]), "приветвет");
    }
}
