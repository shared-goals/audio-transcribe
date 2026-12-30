//! Audio decoding and normalisation: any container → 16 kHz mono, plus the
//! leading-silence trim that the pipeline has always applied with ffmpeg.
//!
//! `silenceremove=start_periods=1:start_silence=0.3:start_threshold=-35dB:detection=peak`
//! keeps 0.3 s of the lead-in, so the removed offset is speech start minus that
//! window. Symphonia decodes everything ffmpeg would for our formats; when it
//! cannot probe the container, ffmpeg is used as a fallback decoder.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use rubato::{FftFixedIn, Resampler};
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const TARGET_RATE: u32 = 16_000;
/// One warning per process is enough: a missing ffmpeg does not need repeating per run.
static DENOISE_WARNED: AtomicBool = AtomicBool::new(false);
/// Same for the RNNoise weights: the weaker chain must not be used silently.
static RNNOISE_WARNED: AtomicBool = AtomicBool::new(false);
/// -35 dB as a 0..1 peak amplitude.
pub const SILENCE_THRESHOLD: f32 = 0.017_782_794;
/// ffmpeg keeps this much of the removed lead-in.
const KEEP_SILENCE_S: f64 = 0.3;
const MIN_WAV_BYTES: u64 = 1024;

/// Denoise chain for the engine's copy of a recording: rumble out, adaptive noise floor down.
///
/// Measured on a telephone-band meeting (4 kHz, SNR 9.5 dB): one slice read better with it, another
/// worse, so it is a flag — on by default because the operator asked for it, off with
/// `--denoise false` for an A/B against a hand-checked reference.
/// RNNoise weights for `arnndn`: a 293 KB file, BSD-3, no gate and no download at runtime.
pub const RNNOISE_MODEL: &str = "rnnoise/std.rnnn";
/// `loudnorm` is part of both chains, not decoration: the denoiser lowers the level, and without the
/// restore the speech detector then misses quiet replies — 23 segments against 44 on a measured slice.
const LOUDNORM: &str = "loudnorm=I=-20:TP=-2:LRA=11";

/// The denoise chain for the copy the engine hears.
///
/// Measured by running `process` itself on three three-minute slices of a telephone-band meeting
/// (4 kHz, SNR 9.5 dB), words and signs per 1000: raw 141/290.8, 292/277.4, 199/276.4; `afftdn`
/// 180/244.4, 349/277.9, 160/325.0; `arnndn` + loudnorm 197/319.8, 338/272.2, 212/353.8. RNNoise
/// finds more speech on every slice and never loses a fifth of the words the way `afftdn` did on the
/// third, so it leads; `afftdn` stays as the fallback for a machine without the weights.
pub fn denoise_filters() -> String {
    let model = crate::asr_whisper::default_model_dir().join(RNNOISE_MODEL);
    if !model.is_file() && !RNNOISE_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "весов RNNoise нет ({}): денойз деградирует к ffmpeg afftdn, он слабее",
            model.display()
        );
    }
    denoise_chain(&model)
}

/// The chain for a given weights path: RNNoise when the file is there, `afftdn` when it is not.
fn denoise_chain(model: &std::path::Path) -> String {
    if model.is_file() {
        format!("arnndn=m={},{LOUDNORM}", model.display())
    } else {
        format!("highpass=f=90,afftdn=nf=-25,{LOUDNORM}")
    }
}

/// Decoded mono audio at 16 kHz.
#[derive(Debug, Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }
}

/// Decode any supported file to 16 kHz mono.
pub fn load_mono_16k(path: &Path) -> Result<Audio> {
    match decode_with_symphonia(path) {
        Ok(audio) => Ok(audio),
        Err(error) => decode_with_filters(path, None)
            .with_context(|| format!("symphonia could not decode ({error})")),
    }
}

fn decode_with_symphonia(path: &Path) -> Result<Audio> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
        hint.with_extension(extension);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        stream,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|track| track.codec_params.codec != CODEC_TYPE_NULL)
        .context("no decodable audio track")?;
    let track_id = track.id;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut mono: Vec<f32> = Vec::new();
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(TARGET_RATE);
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(symphonia::core::errors::Error::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(symphonia::core::errors::Error::ResetRequired) => break,
            Err(error) => return Err(error.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                sample_rate = decoded.spec().rate;
                append_mono(&decoded, &mut mono);
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(error) => return Err(error.into()),
        }
    }
    if mono.is_empty() {
        anyhow::bail!("decoded no samples");
    }
    Ok(Audio {
        samples: resample(&mono, sample_rate, TARGET_RATE)?,
        sample_rate: TARGET_RATE,
    })
}

fn append_mono(decoded: &AudioBufferRef<'_>, mono: &mut Vec<f32>) {
    let channels = decoded.spec().channels.count().max(1);
    match decoded {
        AudioBufferRef::F32(buffer) => {
            for frame in 0..buffer.frames() {
                let mut sum = 0.0_f32;
                for channel in 0..channels {
                    sum += buffer.chan(channel)[frame];
                }
                mono.push(sum / channels as f32);
            }
        }
        AudioBufferRef::S16(buffer) => {
            for frame in 0..buffer.frames() {
                let mut sum = 0.0_f32;
                for channel in 0..channels {
                    sum += f32::from(buffer.chan(channel)[frame]) / 32768.0;
                }
                mono.push(sum / channels as f32);
            }
        }
        AudioBufferRef::S32(buffer) => {
            for frame in 0..buffer.frames() {
                let mut sum = 0.0_f32;
                for channel in 0..channels {
                    sum += buffer.chan(channel)[frame] as f32 / 2_147_483_648.0;
                }
                mono.push(sum / channels as f32);
            }
        }
        AudioBufferRef::U8(buffer) => {
            for frame in 0..buffer.frames() {
                let mut sum = 0.0_f32;
                for channel in 0..channels {
                    sum += (f32::from(buffer.chan(channel)[frame]) - 128.0) / 128.0;
                }
                mono.push(sum / channels as f32);
            }
        }
        other => {
            let mut converted = symphonia::core::audio::AudioBuffer::<f32>::new(
                other.frames() as u64,
                *other.spec(),
            );
            other.convert(&mut converted);
            for frame in 0..converted.frames() {
                let mut sum = 0.0_f32;
                for channel in 0..channels {
                    sum += converted.chan(channel)[frame];
                }
                mono.push(sum / channels as f32);
            }
        }
    }
}

/// FFT resample, used by decoding and by live chunks recorded at the device rate.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    if from == to || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let chunk = 1024;
    let mut resampler = FftFixedIn::<f32>::new(from as usize, to as usize, chunk, 2, 1)?;
    let mut output = Vec::with_capacity(samples.len() * to as usize / from as usize + chunk);
    for block in samples.chunks(chunk) {
        let mut frame = vec![block.to_vec()];
        if block.len() < chunk {
            frame[0].resize(chunk, 0.0);
        }
        let rendered = resampler.process(&frame, None)?;
        output.extend_from_slice(&rendered[0]);
    }
    let expected = (samples.len() as f64 * f64::from(to) / f64::from(from)).round() as usize;
    output.truncate(expected);
    Ok(output)
}

/// Decode any container to 16 kHz mono, optionally through an ffmpeg filter chain.
///
/// One decoder for both jobs: the plain fallback when symphonia cannot probe the container, and the
/// denoise pass the engine gets instead of the raw recording.
/// Distinguishes the ffmpeg temp files of concurrent calls in this process.
///
/// The window can import a file while a live session is denoising, and the two used to share
/// `audio-transcribe-ffmpeg-<pid>.wav`: one run read the other's half-written copy.
static TEMP_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn decode_with_filters(path: &Path, filters: Option<&str>) -> Result<Audio> {
    decode_with_filters_progress(path, filters, None)
}

/// Same decode, reporting `out_time_us` against the input duration inside `span`.
fn decode_with_filters_progress(
    path: &Path,
    filters: Option<&str>,
    progress: Option<(&crate::pipeline::ProgressSink, f64, f64)>,
) -> Result<Audio> {
    let temporary = std::env::temp_dir().join(format!(
        "audio-transcribe-ffmpeg-{}-{}.wav",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut command = Command::new("ffmpeg");
    command.args(["-y", "-loglevel", "error", "-i"]).arg(path);
    if let Some(filters) = filters {
        command.args(["-af", filters]);
    }
    let total_s = if progress.is_some() {
        probe_duration(path)
    } else {
        0.0
    };
    // One reap path for both cases: the progress pass streams stdout and can kill the child when
    // the operator stops the run, the plain pass just waits.
    let mut spawned: Option<std::process::Child> = None;
    let mut decoders: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>> = Vec::new();
    if progress.is_some() {
        command.args(["-progress", "pipe:1", "-nostats"]);
    }
    command
        .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(&temporary);
    if progress.is_some() {
        let mut child = command
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .context("ffmpeg is not installed")?;
        if let Some((sink, from, to)) = progress {
            if let Some(stdout) = child.stdout.take() {
                let sink = sink.clone();
                std::thread::spawn(move || {
                    use std::io::BufRead;
                    for line in std::io::BufReader::new(stdout)
                        .lines()
                        .map_while(Result::ok)
                    {
                        // `bitrate=`, `progress=continue` and friends carry no time: reporting them
                        // as zero would drop the window back to the start of the span.
                        let Some(share) = ffmpeg_fraction(&line, total_s) else {
                            continue;
                        };
                        crate::pipeline::report(
                            Some(&sink),
                            from + (to - from) * share,
                            "preprocess",
                        );
                    }
                });
            }
        }
        // Sigint the decode when the operator stops: waiting out a minutes-long denoise pass after
        // a click on "Остановить" is not a stop. The watchdog ends with the process, so it does not
        // outlive its decode.
        let pid = child.id() as i32;
        let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watched = finished.clone();
        std::thread::spawn(move || {
            while !watched.load(std::sync::atomic::Ordering::Relaxed) {
                if crate::pipeline::cancelled() {
                    unsafe {
                        libc::kill(pid, libc::SIGINT);
                    }
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
        decoders.push(finished);
        spawned = Some(child);
    }
    let output = match spawned.take() {
        Some(child) => child.wait_with_output().context("ffmpeg wait")?,
        None => command.output().context("ffmpeg is not installed")?,
    };
    for flag in &decoders {
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if crate::pipeline::cancelled() {
        let _ = std::fs::remove_file(&temporary);
        return Err(crate::pipeline::stopped());
    }
    if !output.status.success() {
        // Each call now has its own temp name, so a failure would leave one file per attempt.
        let _ = std::fs::remove_file(&temporary);
        anyhow::bail!("ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    let samples = decode_wav_s16(&temporary);
    let _ = std::fs::remove_file(&temporary);
    Ok(Audio {
        samples: samples?,
        sample_rate: TARGET_RATE,
    })
}

/// Share of the input ffmpeg has read, from one `-progress` line.
///
/// The line is `out_time_us=<micros>`; anything else (a section header, `progress=continue`) means
/// "no news", not "zero", so the caller keeps the previous share.
fn ffmpeg_fraction(line: &str, total_s: f64) -> Option<f64> {
    if total_s <= 0.0 {
        return None;
    }
    let micros = line
        .strip_prefix("out_time_us=")?
        .trim()
        .parse::<f64>()
        .ok()?;
    Some((micros / 1e6 / total_s).clamp(0.0, 1.0))
}

fn decode_wav_s16(path: &Path) -> Result<Vec<f32>> {
    use symphonia::core::audio::Channels;
    let file = std::fs::File::open(path)?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let probed = symphonia::default::get_probe().format(
        &Hint::new(),
        stream,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format.tracks().first().context("no track")?.clone();
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut samples = Vec::new();
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track.id {
            continue;
        }
        if let Ok(decoded) = decoder.decode(&packet) {
            let _ = Channels::FRONT_LEFT;
            append_mono(&decoded, &mut samples);
        }
    }
    Ok(samples)
}

/// Seconds removed from the start by the leading-silence trim.
pub fn measure_leading_trim(audio: &Audio) -> f64 {
    let rate = f64::from(audio.sample_rate);
    let start = audio
        .samples
        .iter()
        .position(|sample| sample.abs() >= SILENCE_THRESHOLD)
        .map(|index| index as f64 / rate)
        .unwrap_or(0.0);
    (start - KEEP_SILENCE_S).max(0.0)
}

/// Apply the leading-silence trim; returns the trimmed audio and removed offset.
pub fn trim_leading_silence(audio: &Audio) -> (Audio, f64) {
    let offset = measure_leading_trim(audio);
    if offset <= 0.0 {
        return (audio.clone(), 0.0);
    }
    let start = (offset * f64::from(audio.sample_rate)).round() as usize;
    let start = start.min(audio.samples.len());
    (
        Audio {
            samples: audio.samples[start..].to_vec(),
            sample_rate: audio.sample_rate,
        },
        offset,
    )
}

/// Standard 16-bit PCM WAV bytes.
pub fn to_wav_s16(audio: &Audio) -> Vec<u8> {
    let data_len = audio.samples.len() * 2;
    let mut bytes = Vec::with_capacity(44 + data_len);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&audio.sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(audio.sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data_len as u32).to_le_bytes());
    for sample in &audio.samples {
        let scaled = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&scaled.to_le_bytes());
    }
    bytes
}

/// Probe container duration when the platform can tell; 0.0 otherwise.
pub fn probe_duration(path: &Path) -> f64 {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output();
    match output {
        Ok(output) if output.status.success() => String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
            .map(|value| value.max(0.0))
            .unwrap_or(0.0),
        _ => 0.0,
    }
}

/// The day the container says the recording started, in local time; `None` for a container that
/// carries no creation stamp (MP3, WAV) and when ffprobe is unavailable.
pub fn probe_creation_date(path: &Path) -> Option<chrono::NaiveDate> {
    creation_date(&creation_stamp(path)?)
}

/// The `creation_time` container tag; `None` when the format has none or ffprobe fails.
fn creation_stamp(path: &Path) -> Option<String> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format_tags=creation_time",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stamp = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!stamp.is_empty()).then_some(stamp)
}

/// `2026-11-25T14:21:20.000000Z` → the local calendar day. A stamp written without an offset is
/// already local time, so its day is taken as it stands.
fn creation_date(stamp: &str) -> Option<chrono::NaiveDate> {
    if let Ok(at) = chrono::DateTime::parse_from_rfc3339(stamp) {
        return Some(at.with_timezone(&chrono::Local).date_naive());
    }
    chrono::NaiveDateTime::parse_from_str(stamp, "%Y-%m-%dT%H:%M:%S")
        .ok()
        .map(|at| at.date())
}

/// Normalise `input` to a 16 kHz mono WAV, trimming the leading silence.
/// Returns the written path and the removed offset in seconds.
pub fn preprocess(input: &Path, output: Option<&Path>, denoise: bool) -> Result<(PathBuf, f64)> {
    preprocess_with_progress(input, output, denoise, None)
}

/// Same pass, reporting how far the ffmpeg decode got inside `span` (a slice of the whole run).
///
/// The denoise pass on a 1.5-hour file takes minutes and used to report nothing: the window showed
/// "2 %" until it finished, which reads as a hang.
pub fn preprocess_with_progress(
    input: &Path,
    output: Option<&Path>,
    denoise: bool,
    progress: Option<(&crate::pipeline::ProgressSink, f64, f64)>,
) -> Result<(PathBuf, f64)> {
    if !input.exists() {
        anyhow::bail!("Not found: {}", input.display());
    }
    let output = match output {
        Some(path) => path.to_path_buf(),
        None => input.with_file_name(format!(
            "{}.16k.wav",
            input
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("audio")
        )),
    };
    let audio = if denoise {
        match decode_with_filters_progress(input, Some(&denoise_filters()), progress) {
            Ok(audio) => audio,
            // Without ffmpeg the meeting is still transcribed; say once why it sounds untouched.
            // A stop is not "ffmpeg is missing": propagating it keeps the cancelled run cancelled
            // instead of quietly re-decoding the file without denoise.
            Err(error) => {
                crate::pipeline::check_cancel()?;
                if !DENOISE_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("денойз пропущен, ffmpeg недоступен: {error}");
                }
                load_mono_16k(input)?
            }
        }
    } else {
        match progress {
            Some((sink, from, to)) => {
                crate::pipeline::report(Some(sink), from, "preprocess");
                let audio = load_mono_16k(input)?;
                crate::pipeline::report(Some(sink), to, "preprocess");
                audio
            }
            None => load_mono_16k(input)?,
        }
    };
    let (trimmed, offset) = trim_leading_silence(&audio);
    if trimmed.samples.is_empty() {
        anyhow::bail!("Preprocessed audio is empty - silence removal left no samples");
    }
    let bytes = to_wav_s16(&trimmed);
    if bytes.len() as u64 >= MIN_WAV_BYTES {
        std::fs::write(&output, bytes)?;
    } else {
        anyhow::bail!("Preprocessed audio is empty ({} bytes)", bytes.len());
    }
    Ok((output, offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_creation_stamp_becomes_the_local_day() {
        // The day is taken in the zone the note is read in, so the expectation runs the same
        // conversion: a late-Utc evening belongs to the next day east of Greenwich.
        let zulu = "2026-11-25T23:30:00.000000Z";
        assert_eq!(
            creation_date(zulu),
            Some(
                chrono::DateTime::parse_from_rfc3339(zulu)
                    .expect("rfc3339")
                    .with_timezone(&chrono::Local)
                    .date_naive()
            )
        );
        assert_eq!(
            creation_date("2026-11-26T09:05:00"),
            Some(chrono::NaiveDate::from_ymd_opt(2026, 11, 26).expect("date"))
        );
        assert_eq!(creation_date("N/A"), None);
    }

    #[test]
    fn the_probe_reads_a_stamp_the_container_carries_and_skips_the_one_that_has_none() {
        if Command::new("ffprobe").arg("-version").output().is_err()
            || Command::new("ffmpeg").arg("-version").output().is_err()
        {
            eprintln!("ffmpeg or ffprobe missing: creation_time probe test skipped");
            return;
        }
        let directory = tempfile::tempdir().expect("tempdir");
        let stamped = directory.path().join("stamped.m4a");
        let plain = directory.path().join("plain.wav");
        let with_stamp = Command::new("ffmpeg")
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
            .arg(&stamped)
            .status()
            .expect("ffmpeg m4a");
        assert!(with_stamp.success(), "the stamped fixture was not written");
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
            ])
            .arg(&plain)
            .status()
            .expect("ffmpeg wav");
        let want = chrono::DateTime::parse_from_rfc3339("2026-11-25T14:21:20Z")
            .expect("rfc3339")
            .with_timezone(&chrono::Local)
            .date_naive();
        assert_eq!(probe_creation_date(&stamped), Some(want));
        assert_eq!(probe_creation_date(&plain), None, "a wav carries no clock");
        assert_eq!(
            probe_creation_date(&directory.path().join("absent.m4a")),
            None
        );
    }

    /// Both branches are asserted on real paths, so a moved models directory cannot pass silently.
    #[test]
    fn the_denoise_chain_picks_rnnoise_when_the_weights_exist() {
        // With the RNNoise weights the chain leads with arnndn; without them it degrades to the
        // noise floor of ffmpeg's own afftdn, and either way loudness comes back.
        let directory = tempfile::tempdir().expect("tempdir");
        let weights = directory.path().join(RNNOISE_MODEL);
        std::fs::create_dir_all(weights.parent().expect("parent")).expect("dirs");

        let without = denoise_chain(&weights);
        assert!(without.contains("afftdn=nf=-25"), "{without}");
        assert!(without.contains("loudnorm"), "{without}");

        std::fs::write(&weights, b"weights").expect("weights");
        let with = denoise_chain(&weights);
        assert!(
            with.contains(&format!("arnndn=m={}", weights.display())),
            "{with}"
        );
        assert!(with.contains("loudnorm"), "{with}");
    }

    #[test]
    fn the_ffmpeg_progress_line_becomes_a_share_of_the_input() {
        // 30 s of a 120 s input: a quarter.
        assert_eq!(ffmpeg_fraction("out_time_us=30000000", 120.0), Some(0.25));
        // Section headers and the trailing `progress=continue` carry no time.
        assert_eq!(ffmpeg_fraction("progress=continue", 120.0), None);
        assert_eq!(ffmpeg_fraction("bitrate= 129.9kbits/s", 120.0), None);
        // Without a duration there is no share to report.
        assert_eq!(ffmpeg_fraction("out_time_us=30000000", 0.0), None);
        // ffmpeg can overshoot the probed duration by a frame.
        assert_eq!(ffmpeg_fraction("out_time_us=999000000", 120.0), Some(1.0));
    }

    #[test]
    fn denoise_changes_the_copy_and_keeps_the_canonical_recording_untouched() {
        // The chain reads the RNNoise weights from `AUDIO_TRANSCRIBE_HOME`, so this test pins that
        // variable to the real profile and keeps the session test that rewrites it at a distance.
        // Ambient environment must not decide whether the test runs: without the weights the chain
        // degrades to `afftdn` and the copy can come back unchanged.
        let _env = crate::env_lock();
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("ffmpeg missing: denoise test skipped");
            return;
        }
        let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
        let Some(home) = home.map(|home| home.join(".audio-transcribe")) else {
            eprintln!("HOME is not set: denoise test skipped");
            return;
        };
        if !home.join("models/rnnoise/std.rnnn").is_file() {
            eprintln!("RNNoise weights are not installed: denoise test skipped");
            return;
        }
        let previous_home = std::env::var_os("AUDIO_TRANSCRIBE_HOME");
        std::env::set_var("AUDIO_TRANSCRIBE_HOME", &home);
        struct RestoreHome(Option<std::ffi::OsString>);
        impl Drop for RestoreHome {
            fn drop(&mut self) {
                match self.0.take() {
                    Some(value) => std::env::set_var("AUDIO_TRANSCRIBE_HOME", value),
                    None => std::env::remove_var("AUDIO_TRANSCRIBE_HOME"),
                }
            }
        }
        let _restore = RestoreHome(previous_home);
        let directory = tempfile::tempdir().expect("tempdir");
        let input = directory.path().join("tone.wav");
        let rate = TARGET_RATE;
        let samples: Vec<f32> = (0..rate * 2)
            .map(|i| {
                let t = i as f32 / rate as f32;
                (2.0 * std::f32::consts::PI * 300.0 * t).sin() * 0.2
                    + (2.0 * std::f32::consts::PI * 50.0 * t).sin() * 0.2
            })
            .collect();
        std::fs::write(
            &input,
            to_wav_s16(&Audio {
                samples,
                sample_rate: rate,
            }),
        )
        .expect("wav");

        let plain = preprocess(&input, Some(&directory.path().join("plain.wav")), false)
            .expect("plain preprocess");
        let denoised = preprocess(&input, Some(&directory.path().join("denoised.wav")), true)
            .expect("denoised preprocess");
        let plain_bytes = std::fs::read(&plain.0).expect("read plain");
        let denoised_bytes = std::fs::read(&denoised.0).expect("read denoised");
        assert_ne!(
            plain_bytes, denoised_bytes,
            "the denoised copy must differ from the raw one"
        );
        assert_eq!(
            std::fs::read(&input).expect("input"),
            to_wav_s16(&Audio {
                samples: load_mono_16k(&input).expect("reload").samples,
                sample_rate: rate
            }),
            "the source file is never rewritten"
        );
    }

    fn tone(seconds: f64, amplitude: f32) -> Vec<f32> {
        let count = (seconds * f64::from(TARGET_RATE)) as usize;
        (0..count)
            .map(|index| amplitude * (index as f32 * 0.1).sin())
            .collect()
    }

    #[test]
    fn leading_silence_is_trimmed_but_a_window_is_kept() {
        let mut samples = vec![0.0_f32; TARGET_RATE as usize * 2];
        samples.extend(tone(1.0, 0.5));
        let audio = Audio {
            samples,
            sample_rate: TARGET_RATE,
        };
        let (trimmed, offset) = trim_leading_silence(&audio);
        assert!((offset - 1.7).abs() < 0.01, "offset {offset}");
        assert!(
            (trimmed.duration_s() - 1.3).abs() < 0.01,
            "kept {}",
            trimmed.duration_s()
        );
    }

    #[test]
    fn audio_without_leading_silence_is_untouched() {
        let audio = Audio {
            samples: tone(0.5, 0.5),
            sample_rate: TARGET_RATE,
        };
        let (trimmed, offset) = trim_leading_silence(&audio);
        assert_eq!(offset, 0.0);
        assert_eq!(trimmed.samples.len(), audio.samples.len());
    }

    #[test]
    fn wav_header_is_a_valid_16k_mono_pcm_container() {
        let audio = Audio {
            samples: vec![0.0; 1600],
            sample_rate: TARGET_RATE,
        };
        let bytes = to_wav_s16(&audio);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1);
        assert_eq!(
            u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            TARGET_RATE
        );
        assert_eq!(bytes.len(), 44 + 1600 * 2);
    }
}
