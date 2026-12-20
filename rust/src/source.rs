//! One chunker frame: 0.1 s at the engine rate, and where it sits on the session clock.
//!
//! Tracks used to hand over `Vec<i16>` with no position, and every caller decided for itself what
//! rate that was and where those samples sat: `record::Track` carried `settings.rate` and
//! `lead_in_s`, `SessionFiles::write_frames` resampled by whole seconds after the cutting, and the
//! CLI raised a second `Chunker` for the tap (#75).

use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, OnceLock};

use anyhow::Result;

use crate::audio;
use crate::live;

use live::FRAME_SAMPLES;
/// Device samples are resampled a whole second at a time: the FFT resampler needs context, and a
/// per-frame call would cut a seam every 0.1 s.
const BLOCK_S: f64 = 1.0;

pub struct Frame {
    pub samples: Vec<i16>,
    pub at_s: f64,
}

/// How long a buffered source may take to hand over its tail after the stop.
///
/// The microphone resamples by whole seconds, so the block it holds when «Стоп» arrives comes late;
/// both live paths wait this long for it (#75).
pub const TAIL_WAIT: std::time::Duration = std::time::Duration::from_millis(500);

/// Where a position on the session clock falls among the samples handed over.
pub(crate) fn samples_at(position_s: f64) -> usize {
    (position_s.max(0.0) * f64::from(live::RATE)) as usize
}

/// Hands frames to the chunker with their place on the session clock.
///
/// The place of a frame is the samples already handed over — never a clock reading and never a
/// counter kept by the caller. That is the invariant `at_s` needs: a reply's timecode has to name
/// the sample the recording actually holds. Two adapters keeping their own arithmetic is how it
/// stopped doing that (#75), so both device adapters go through this one.
pub struct Emitter {
    sink: Sender<Frame>,
    /// Samples that do not make a whole frame yet; they open the next one.
    carry: Vec<i16>,
    sent: usize,
}

impl Emitter {
    pub fn new(sink: Sender<Frame>) -> Self {
        Self {
            sink,
            carry: Vec::new(),
            sent: 0,
        }
    }

    /// Where the next sample sits on the session clock.
    fn at_s(&self) -> f64 {
        self.sent as f64 / f64::from(live::RATE)
    }

    /// Hand over audio: whole 0.1 s frames leave now, the rest waits for the next call.
    pub(crate) fn push(&mut self, samples: &[i16]) -> bool {
        self.carry.extend_from_slice(samples);
        self.emit_ready()
    }

    /// Fill silence until the session clock reaches `position_s`.
    ///
    /// A gap in capture is a gap in the recording too: without this the file would end before the
    /// clock says and every later `at_s` would name a sample the recording does not have.
    pub(crate) fn pad_to(&mut self, position_s: f64) -> bool {
        let want = samples_at(position_s);
        let have = self.sent + self.carry.len();
        if want > have {
            self.carry.resize(self.carry.len() + (want - have), 0);
        }
        self.emit_ready()
    }

    /// Close the stream: a stream that stops mid-frame keeps that frame, padded with silence.
    ///
    /// The old file writer flushed the partial second on the way out ("or the length lies"), and a
    /// live recording must keep the last words the operator said before "Стоп" (#79).
    pub(crate) fn finish(&mut self) -> bool {
        let rem = self.carry.len() % FRAME_SAMPLES;
        if rem > 0 {
            self.carry
                .resize(self.carry.len() + (FRAME_SAMPLES - rem), 0);
        }
        self.emit_ready()
    }

    fn emit_ready(&mut self) -> bool {
        let ready = self.carry.len() / FRAME_SAMPLES * FRAME_SAMPLES;
        if ready == 0 {
            return true;
        }
        let rest = self.carry.split_off(ready);
        let frames = std::mem::replace(&mut self.carry, rest);
        for samples in frames.chunks(FRAME_SAMPLES) {
            let frame = Frame {
                samples: samples.to_vec(),
                at_s: self.at_s(),
            };
            if self.sink.send(frame).is_err() {
                return false;
            }
            self.sent += samples.len();
        }
        true
    }
}

/// One start instant per session, set when the session begins; before that nothing has a place.
pub struct Clock {
    start: OnceLock<std::time::Instant>,
}

impl Clock {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            start: OnceLock::new(),
        })
    }

    /// Set the start. A second call changes nothing: the first wins.
    pub fn start(&self) {
        let _ = self.start.set(std::time::Instant::now());
    }

    /// The position on the session clock; `None` until the start is set.
    pub fn position(&self) -> Option<f64> {
        self.start.get().map(|at| at.elapsed().as_secs_f64())
    }
}

/// Microphone: device frames (`capture::start`) → 16 kHz, 0.1 s each, with a position.
/// Returns the frames and the `Capture`, which has to be kept alive like before.
pub fn microphone(
    clock: Arc<Clock>,
    stop: Arc<std::sync::atomic::AtomicBool>,
) -> Result<(Receiver<Frame>, crate::capture::Capture)> {
    let (device_tx, device_rx) = std::sync::mpsc::channel::<Vec<i16>>();
    let capture = crate::capture::start(device_tx)?;
    let rate = capture.sample_rate;
    let (frame_tx, frames) = std::sync::mpsc::channel();
    let position = clock.clone();
    std::thread::spawn(move || {
        run_microphone(device_rx, rate, move || position.position(), stop, frame_tx)
    });
    Ok((frames, capture))
}

/// Tap: a thin wrapper over `capture_system::start`, which already hands over 16 kHz with the
/// pauses filled.
pub fn system_tap(
    clock: Arc<Clock>,
    keep_timeline: bool,
) -> Result<(Receiver<Frame>, crate::capture_system::SystemCapture)> {
    let (sink, frames) = std::sync::mpsc::channel();
    let capture = crate::capture_system::start(sink, clock.clone(), keep_timeline)?;
    Ok((frames, capture))
}

/// A file replay for `live --file`: the file is 16 kHz mono already, its place is its samples.
///
/// shortcut: the whole file is queued at once (~115 MB per hour of i16) while the engine works
/// through it. Fine for a replay tool; make the channel bounded when something longer drives it.
pub fn file(loaded: &audio::Audio) -> Receiver<Frame> {
    let (sink, frames) = std::sync::mpsc::channel();
    let pcm = crate::capture::to_pcm(&loaded.samples);
    std::thread::spawn(move || {
        let mut emitter = Emitter::new(sink);
        for samples in pcm.chunks(FRAME_SAMPLES) {
            if !emitter.push(samples) {
                return;
            }
        }
        emitter.finish();
    });
    frames
}

/// Device frames in, engine frames out: one block per second, one frame per 0.1 s.
///
/// `position` is the session clock. Until it starts there is no place on the scale, and pre-session
/// audio is dropped rather than shifted onto the start of the session.
fn run_microphone(
    device: Receiver<Vec<i16>>,
    rate: u32,
    mut position: impl FnMut() -> Option<f64>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    sink: Sender<Frame>,
) {
    let block = rate as usize;
    let mut pending: Vec<i16> = Vec::with_capacity(block);
    let mut emitter = Emitter::new(sink);
    while let Ok(arrived) = device.recv() {
        // "Стоп" is the session's last word too: what is in hand is flushed before leaving, or up to
        // a second of what the operator just said would never reach the recording or the note.
        if stop.load(std::sync::atomic::Ordering::SeqCst) {
            pending.extend_from_slice(&arrived);
            flush(&pending, rate, &mut emitter);
            emitter.finish();
            return;
        }
        // Before the session clock starts nothing has a place on the scale: the audio is dropped,
        // not shifted onto the start. `pending` is empty here by construction, so there is nothing
        // to clear.
        let Some(now) = position() else {
            continue;
        };
        pending.extend_from_slice(&arrived);
        while pending.len() >= block {
            let rest = pending.split_off(block);
            let ready = std::mem::replace(&mut pending, rest);
            // Where this block ends: the samples still waiting behind it arrived after it, so the
            // block ended that much before the clock reading. Assuming one block per call fabricates
            // silence whenever the adapter falls behind (a model load, swap) and shifts the rest of
            // the session.
            let ended = now - pending.len() as f64 / f64::from(rate);
            if !emitter.pad_to(ended - BLOCK_S) {
                return;
            }
            let float: Vec<f32> = ready
                .iter()
                .map(|sample| f32::from(*sample) / 32_768.0)
                .collect();
            let Ok(resampled) = audio::resample(&float, rate, live::RATE) else {
                continue;
            };
            let pcm = crate::capture::to_pcm(&resampled);
            if !emitter.push(&pcm) {
                return;
            }
        }
    }
    // The device stops mid-block as often as not: the leftover is still the operator's speech.
    flush(&pending, rate, &mut emitter);
    emitter.finish();
}

/// Hand over the device samples no block had room for, resampled like the rest: a stream that ends
/// mid-block still said something.
fn flush(pending: &[i16], rate: u32, emitter: &mut Emitter) {
    if pending.is_empty() {
        return;
    }
    let float: Vec<f32> = pending
        .iter()
        .map(|sample| f32::from(*sample) / 32_768.0)
        .collect();
    if let Ok(resampled) = audio::resample(&float, rate, live::RATE) {
        let _ = emitter.push(&crate::capture::to_pcm(&resampled));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Audio;

    /// A fake device: a tone at `rate` handed over as 0.1 s device frames, with the position the
    /// session clock reports when each of those frames arrives.
    fn replay(rate: u32, seconds: f64, positions: Vec<f64>) -> Vec<Frame> {
        replay_until(rate, seconds, positions, None)
    }

    /// `stop_before` sets the stop flag before that device frame is sent, the way «Стоп» lands in
    /// the middle of a block.
    fn replay_until(
        rate: u32,
        seconds: f64,
        positions: Vec<f64>,
        stop_before: Option<usize>,
    ) -> Vec<Frame> {
        let total = (f64::from(rate) * seconds) as usize;
        let pcm: Vec<i16> = (0..total)
            .map(|index| {
                let phase = index as f64 * 2.0 * std::f64::consts::PI * 180.0 / f64::from(rate);
                ((phase.sin() * 0.2) * 32_768.0) as i16
            })
            .collect();
        let (device_tx, device_rx) = std::sync::mpsc::channel::<Vec<i16>>();
        let (frame_tx, frames) = std::sync::mpsc::channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker = std::thread::spawn(move || {
            let mut index = 0_usize;
            // One reading per device frame, so the script is deterministic whatever the scheduling.
            let clock = move || {
                let at = positions.get(index).copied();
                index += 1;
                at
            };
            run_microphone(device_rx, rate, clock, worker_stop, frame_tx)
        });
        for (index, slice) in pcm.chunks(f64::from(rate) as usize / 10).enumerate() {
            if Some(index) == stop_before {
                stop.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            device_tx.send(slice.to_vec()).expect("device frame");
        }
        drop(device_tx);
        let frames: Vec<Frame> = frames.into_iter().collect();
        worker.join().expect("adapter thread");
        frames
    }

    /// «Стоп» arrives on a frame, not between frames: the block in hand is flushed with it, or the
    /// operator's last words never reach the recording (#79, #75).
    ///
    /// A single device frame that never fills a block, so no thread scheduling decides which frame
    /// the flag lands on: it is the only one. The rate is the engine's, so the samples are not
    /// resampled and the assertion is about the frame, not about the resampler's latency.
    #[test]
    fn the_frame_the_stop_arrives_on_is_kept() {
        let frames = replay_until(16_000, 0.1, vec![0.1], Some(0));

        assert_eq!(
            frames.len(),
            1,
            "the frame the stop arrived on is handed over"
        );
        assert!(
            frames[0].samples.iter().any(|sample| *sample != 0),
            "and it carries audio, not the silence a dropped block leaves"
        );
    }

    #[test]
    fn a_pause_in_the_device_becomes_silence_on_the_clock() {
        // Two seconds of the device stream lost after the third second: the clock says so.
        let positions = (0..60)
            .map(|index| (index + 1) as f64 * 0.1 + if index >= 30 { 2.0 } else { 0.0 })
            .collect();
        let frames = replay(16_000, 6.0, positions);

        assert_eq!(
            frames.len(),
            80,
            "six seconds of audio plus the two the device lost"
        );
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(frame.samples.len(), FRAME_SAMPLES, "frame {index}");
            assert!(
                (frame.at_s - index as f64 * 0.1).abs() < 1e-9,
                "frame {index} stands at {} instead of {}",
                frame.at_s,
                index as f64 * 0.1
            );
        }
        // The hole the device left is silence, and the audio resumes right after it.
        assert!(
            frames[30..50]
                .iter()
                .all(|frame| frame.samples.iter().all(|sample| *sample == 0)),
            "the lost two seconds are silence, not speech shifted left"
        );
        assert!(
            frames[50].samples.iter().any(|sample| *sample != 0),
            "the audio resumes at 5.0 s, on the clock"
        );
    }

    /// Before the session clock starts a frame has no place on the scale: it is dropped, not
    /// shifted onto the start of the session (Q3 of #75).
    #[test]
    fn nothing_is_handed_over_before_the_clock_starts() {
        let frames = replay_until(16_000, 0.5, Vec::new(), None);
        assert!(frames.is_empty(), "no clock, no place, no frame");
        assert!(
            Clock::new().position().is_none(),
            "a fresh clock has no position"
        );
    }

    /// A device that stops between blocks still said something: the leftover is not dropped
    /// (the file writer used to flush its partial second).
    #[test]
    fn a_device_that_stops_mid_block_keeps_its_tail() {
        let positions = (0..15).map(|index| (index + 1) as f64 * 0.1).collect();
        let frames = replay(48_000, 1.5, positions);
        let samples: usize = frames.iter().map(|frame| frame.samples.len()).sum();
        assert_eq!(
            frames.len(),
            15,
            "one and a half seconds are fifteen frames"
        );
        assert_eq!(samples, 24_000, "the half second at the end is kept");
        assert!((frames[14].at_s - 1.4).abs() < 1e-9);
    }

    /// A file whose length is not a whole number of frames keeps that last piece too.
    #[test]
    fn a_file_shorter_than_a_frame_boundary_keeps_its_tail() {
        let audio = Audio {
            samples: vec![0.1_f32; live::RATE as usize + 800],
            sample_rate: live::RATE,
        };
        let frames: Vec<Frame> = file(&audio).into_iter().collect();
        assert_eq!(frames.len(), 11, "ten whole frames and the padded last one");
        let samples: usize = frames.iter().map(|frame| frame.samples.len()).sum();
        assert!(
            samples >= live::RATE as usize + 800,
            "the last 800 samples are kept, not cut: {samples}"
        );
    }

    /// The invariant both adapters rely on: a padded gap moves the next frame, and never the audio
    /// already handed over.
    #[test]
    fn padding_moves_the_next_frame_and_not_the_audio() {
        let (sink, frames) = std::sync::mpsc::channel();
        let mut emitter = Emitter::new(sink);
        assert!(emitter.push(&[1_i16; FRAME_SAMPLES]));
        assert!(emitter.pad_to(2.0));
        assert!(emitter.push(&[2_i16; FRAME_SAMPLES]));
        drop(emitter);

        let frames: Vec<Frame> = frames.into_iter().collect();
        assert_eq!(
            frames.len(),
            21,
            "one frame, the hole of 1.9 s, one more frame"
        );
        assert!(frames[0].samples.iter().all(|sample| *sample == 1));
        assert!(
            frames[1..20]
                .iter()
                .all(|frame| frame.samples.iter().all(|sample| *sample == 0)),
            "the hole is silence"
        );
        assert!(
            (frames[20].at_s - 2.0).abs() < 1e-9,
            "the audio after the hole stands at {}",
            frames[20].at_s
        );
        assert!(frames[20].samples.iter().all(|sample| *sample == 2));
    }

    #[test]
    fn two_device_rates_give_the_same_frames() {
        let frames_at = |rate: u32| {
            let positions = (0..100).map(|index| (index + 1) as f64 * 0.1).collect();
            replay(rate, 10.0, positions)
        };
        let fast = frames_at(48_000);
        let slow = frames_at(44_100);
        for frames in [&fast, &slow] {
            assert!(!frames.is_empty(), "ten seconds are frames");
            assert!(
                frames
                    .iter()
                    .all(|frame| frame.samples.len() == FRAME_SAMPLES),
                "every frame is 0.1 s at the engine rate"
            );
            for pair in frames.windows(2) {
                let step = pair[1].at_s - pair[0].at_s;
                assert!((step - 0.1).abs() < 1e-6, "step of {step} s");
            }
        }
        let (longer, shorter) = (fast.len().max(slow.len()), fast.len().min(slow.len()));
        assert!(
            longer - shorter <= 1,
            "the two device rates differ by {} frames over ten seconds",
            longer - shorter
        );
    }

    #[test]
    fn the_file_source_walks_by_its_own_samples() {
        let audio = Audio {
            samples: vec![0.1_f32; live::RATE as usize],
            sample_rate: live::RATE,
        };
        let frames: Vec<Frame> = file(&audio).into_iter().collect();
        assert_eq!(frames.len(), 10, "a second is ten frames");
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(frame.samples.len(), FRAME_SAMPLES);
            assert!(
                (frame.at_s - index as f64 * 0.1).abs() < 1e-9,
                "frame {index} at {}",
                frame.at_s
            );
        }
    }
}
