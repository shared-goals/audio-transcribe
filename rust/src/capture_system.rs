//! System audio as a capture source: Core Audio process taps, not ScreenCaptureKit.
//!
//! macOS only (14.4+). Measured 2026-11-25: 48 kHz stereo mix with a 0.98 peak on real playback,
//! no screen-recording permission asked, links against CommandLineTools. Other platforms get an
//! error instead of a silent empty track, so a Linux port stays an explicit decision.

use anyhow::{Context, Result};
use std::sync::mpsc::Sender;

use crate::source::{samples_at, Clock, Emitter, Frame};

/// Samples per second we hand to the caller: the engine rate, the same one `Emitter` counts on.
const TARGET_RATE: u32 = crate::live::RATE;

/// Session-clock buffer: every buffer lands at the position it actually arrived at, so pauses in
/// playback become silence instead of shifting everything left. Core Audio taps deliver nothing
/// while the output is idle, which is why accumulating frames cannot preserve the timeline.
pub struct Timeline {
    samples: Vec<f32>,
}

impl Timeline {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Fill the silence up to `position_s`: a session's tail is a pause as often as it is speech.
    fn pad_to(&mut self, position_s: f64) {
        self.grow(samples_at(position_s));
    }

    fn place(&mut self, position_s: f64, mono: &[f32]) {
        let position = samples_at(position_s);
        self.grow(position + mono.len());
        self.samples[position..position + mono.len()].copy_from_slice(mono);
    }

    /// Keep the buffer long enough for a sample at `end`.
    fn grow(&mut self, end: usize) {
        if self.samples.len() < end {
            self.samples.resize(end, 0.0);
        }
    }

    /// Take the samples out: a written session does not need a second copy of an hour of audio.
    pub fn take(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.samples)
    }
}

/// What the tap has delivered so far: the only way to tell "nothing is playing" from
/// "macOS never gave us audio", which look identical on a flat meter.
#[derive(Debug, Clone, Copy, Default)]
pub struct TapStats {
    pub buffers: u64,
    pub samples: u64,
    pub peak: f32,
}

pub struct SystemCapture {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stats: std::sync::Arc<TapCounters>,
    handle: Option<std::thread::JoinHandle<()>>,
    pub native_rate: u32,
    pub native_channels: u16,
    pub timeline: std::sync::Arc<std::sync::Mutex<Timeline>>,
}

/// Atomics behind [`TapStats`]: the reader thread writes, the window reads.
#[derive(Debug, Default)]
struct TapCounters {
    buffers: std::sync::atomic::AtomicU64,
    samples: std::sync::atomic::AtomicU64,
    /// Peak as `f32` bits, so one atomic carries it without a lock.
    peak: std::sync::atomic::AtomicU32,
}

impl TapCounters {
    fn record(&self, samples: usize, peak: f32) {
        use std::sync::atomic::Ordering;
        self.buffers.fetch_add(1, Ordering::Relaxed);
        self.samples.fetch_add(samples as u64, Ordering::Relaxed);
        let packed = peak.to_bits();
        let mut current = self.peak.load(Ordering::Relaxed);
        while packed > current {
            match self
                .peak
                .compare_exchange(current, packed, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(seen) => current = seen,
            }
        }
    }
}

impl SystemCapture {
    /// A standalone probe for a monitor thread: it outlives borrows of the capture itself.
    pub fn stats_handle(&self) -> std::sync::Arc<dyn Fn() -> TapStats + Send + Sync> {
        let counters = self.stats.clone();
        std::sync::Arc::new(move || {
            use std::sync::atomic::Ordering;
            TapStats {
                buffers: counters.buffers.load(Ordering::Relaxed),
                samples: counters.samples.load(Ordering::Relaxed),
                peak: f32::from_bits(counters.peak.load(Ordering::Relaxed)),
            }
        })
    }

    /// Buffers, samples and peak the tap delivered since it opened.
    pub fn stats(&self) -> TapStats {
        use std::sync::atomic::Ordering;
        TapStats {
            buffers: self.stats.buffers.load(Ordering::Relaxed),
            samples: self.stats.samples.load(Ordering::Relaxed),
            peak: f32::from_bits(self.stats.peak.load(Ordering::Relaxed)),
        }
    }

    /// Stop the tap and wait for the reader thread.
    pub fn stop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SystemCapture {
    /// A dropped capture used to leave its reader thread running: every failed attempt to open a
    /// session leaked one thread and one open tap.
    fn drop(&mut self) {
        self.stop();
    }
}

/// `keep_timeline` decides whether the samples are also kept on the session clock: a two-track
/// session needs them for `system.wav`, while a system-only one writes its file from the frames and
/// would otherwise hold a second hour of audio in memory.
#[cfg(target_os = "macos")]
pub fn start(
    sink: Sender<Frame>,
    clock: std::sync::Arc<Clock>,
    keep_timeline: bool,
) -> Result<SystemCapture> {
    use flexaudio_core::backend::{CaptureBackend, RawSink};
    use flexaudio_core::raw_ring;
    use flexaudio_os_macos::MacSystemBackend;

    let mut backend = MacSystemBackend::new(false, None);
    let (rate, channels) = backend.native_format();
    let capacity = (rate as usize * usize::from(channels) * 4).max(65_536);
    let (producer, mut consumer) = raw_ring(capacity);
    backend
        .start(RawSink::new(producer, rate, channels))
        .context("Core Audio tap did not start")?;

    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = stop.clone();
    let timeline = std::sync::Arc::new(std::sync::Mutex::new(Timeline::new()));
    let kept = timeline.clone();
    let counters = std::sync::Arc::new(TapCounters::default());
    let seen = counters.clone();
    let handle = std::thread::spawn(move || {
        let mut raw = vec![0.0_f32; 8192];
        let mut mono: Vec<f32> = Vec::new();
        let mut samples_seen = 0usize;
        // One place turns audio into frames with a place on the session clock, shared with the
        // microphone: a reply's timecode must name the sample the recording holds (#75).
        let mut emitter = Emitter::new(sink);
        while !flag.load(std::sync::atomic::Ordering::Relaxed) {
            let read = consumer.pop_slice(&mut raw);
            if read == 0 {
                std::thread::sleep(std::time::Duration::from_millis(20));
                continue;
            }
            // Interleaved stereo in, mono out.
            mono.clear();
            for frame in raw[..read].chunks(usize::from(channels).max(1)) {
                mono.push(frame.iter().sum::<f32>() / frame.len() as f32);
            }
            samples_seen += mono.len();
            let peak = mono
                .iter()
                .fold(0.0_f32, |best, value| best.max(value.abs()));
            seen.record(mono.len(), peak);
            // Before the session clock starts a frame has no place on the scale: it is dropped, not
            // shifted onto the start of the session, and no counter moves for it. The tap opens
            // before the session directory exists, so this is the lead-in — normally milliseconds,
            // and up to 15 s when the microphone never answers.
            let Some(position) = clock.position() else {
                continue;
            };
            let Ok(resampled) = crate::audio::resample(&mono, rate, TARGET_RATE) else {
                continue;
            };
            if keep_timeline {
                if let Ok(mut track) = kept.lock() {
                    track.place(position, &resampled);
                }
            }
            // A gap in playback becomes silence on the clock, so the frames stay on the scale of the
            // recording the timeline keeps.
            if !emitter.pad_to(position) {
                backend.stop();
                return;
            }
            let pcm = crate::capture::to_pcm(&resampled);
            if !emitter.push(&pcm) {
                backend.stop();
                return;
            }
        }
        // The tail of the session is a pause as often as it is speech: pad it before leaving, or the
        // recording ends at the last buffer instead of at the stop.
        let position = clock.position().unwrap_or(0.0);
        if keep_timeline {
            if let Ok(mut track) = kept.lock() {
                track.pad_to(position);
            }
        }
        let _ = emitter.pad_to(position);
        let _ = emitter.finish();
        backend.stop();
        eprintln!("system track: {samples_seen} native samples captured");
    });

    Ok(SystemCapture {
        stop,
        stats: counters.clone(),
        handle: Some(handle),
        timeline,
        native_rate: rate,
        native_channels: channels,
    })
}

#[cfg(not(target_os = "macos"))]
pub fn start(
    _sink: Sender<Frame>,
    _clock: std::sync::Arc<Clock>,
    _keep_timeline: bool,
) -> Result<SystemCapture> {
    anyhow::bail!("system audio capture is implemented for macOS only (Core Audio process taps)")
}
