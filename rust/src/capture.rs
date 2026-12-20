//! Microphone capture for live dictation: device buffers in, mono int16 out at the device rate.
//!
//! Capture belongs to the core, not to a host: bb may be off, the extension may be absent, and
//! the recording must still happen. Devices rarely offer the engine's 16 kHz (the built-in
//! MacBook Air microphone offers 44.1/48/88.2/96 kHz), so the samples keep the device rate and
//! `source::microphone` resamples them to 16 kHz a second at a time before ASR and the files.

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

pub struct Capture {
    _stream: cpal::Stream,
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Input devices by name, so the operator can see what exists before granting a permission.
pub fn list_inputs() -> Result<Vec<String>> {
    let host = cpal::default_host();
    let devices = host.input_devices().context("no audio host")?;
    Ok(devices
        .filter_map(|device| device.description().ok().map(|d| d.name().to_string()))
        .collect())
}

/// Device buffers of any size in, mono out: channels averaged, the block length left to the caller.
///
/// The chunker's 0.1 s frames are cut once, in `source`; cutting them here too made the stream pass
/// two slicers in a row (#75).
struct Framer {
    sink: Sender<Vec<i16>>,
    channels: usize,
}

impl Framer {
    fn push(&mut self, samples: &[i16]) {
        let mono: Vec<i16> = if self.channels <= 1 {
            samples.to_vec()
        } else {
            samples
                .chunks(self.channels)
                .map(|frame| {
                    (frame.iter().map(|s| i32::from(*s)).sum::<i32>() / frame.len() as i32) as i16
                })
                .collect()
        };
        if !mono.is_empty() {
            let _ = self.sink.send(mono);
        }
    }
}

pub fn start(sink: Sender<Vec<i16>>) -> Result<Capture> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("no default input device (microphone permission?)")?;
    let name = device
        .description()
        .map(|description| description.name().to_string())
        .unwrap_or_else(|_| "unknown".into());

    let default = device
        .default_input_config()
        .with_context(|| format!("no default input config for {name:?}"))?;
    let mono = device
        .supported_input_configs()
        .ok()
        .and_then(|all| {
            all.into_iter()
                .find(|range| {
                    range.channels() == 1
                        && range.min_sample_rate() <= default.sample_rate()
                        && range.max_sample_rate() >= default.sample_rate()
                })
                .and_then(|range| range.try_with_sample_rate(default.sample_rate()))
        })
        .unwrap_or(default);
    let supported = mono;
    let sample_rate = supported.sample_rate();
    let channels = supported.channels();
    let format = supported.sample_format();
    let config = supported.config();

    let framer = Arc::new(Mutex::new(Framer {
        sink: sink.clone(),
        channels: usize::from(channels).max(1),
    }));
    let err_fn = move |error: cpal::Error| {
        let _ = sink.send(Vec::new());
        eprintln!("audio stream error: {error}");
    };

    // cpal hands one typed callback per sample format; mono conversion and framing are shared.
    let stream = match format {
        SampleFormat::F32 => {
            let framer = framer.clone();
            device.build_input_stream(
                config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<i16> = data.iter().map(|s| to_i16(*s)).collect();
                    framer.lock().unwrap().push(&mono);
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let framer = framer.clone();
            device.build_input_stream(
                config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    framer.lock().unwrap().push(data);
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let framer = framer.clone();
            device.build_input_stream(
                config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    let mono: Vec<i16> = data.iter().map(|s| (*s as i32 - 32_768) as i16).collect();
                    framer.lock().unwrap().push(&mono);
                },
                err_fn,
                None,
            )
        }
        other => anyhow::bail!("unsupported sample format {other:?}"),
    }
    .with_context(|| format!("cannot open {name:?} at {sample_rate} Hz"))?;

    stream.play().context("cannot start the input stream")?;
    Ok(Capture {
        _stream: stream,
        device: name,
        sample_rate,
        channels,
    })
}

/// f32 [-1, 1] to the int16 scale the measured thresholds use.
fn to_i16(sample: f32) -> i16 {
    (sample * 32_768.0).clamp(-32_768.0, 32_767.0) as i16
}

/// A block of f32 samples as the int16 the engine and the files take.
pub(crate) fn to_pcm(samples: &[f32]) -> Vec<i16> {
    samples.iter().copied().map(to_i16).collect()
}
