//! One recording loop for a session, however many tracks it has.
//!
//! The window used to run two loops — "system only" and "microphone ± system" — and they drifted:
//! the tail drain, the silence padding, the tap lead-in and the meter join were spelled differently
//! in each. This module holds the single order: frames, tail, capture stop, tail again, flush.
//!
//! Nothing here knows about Tauri, the window or the sound device: tracks arrive as channels, and
//! everything that leaves the loop does so through [`Hooks`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::Duration;

use audio_transcribe::{live, source};

/// How long an idle loop waits on the first track before looking at the flags again.
const IDLE_WAIT: Duration = Duration::from_millis(20);

/// One source of frames for the session.
pub struct Track<'a> {
    /// The name a piece carries into the transcript: «микрофон» or «система».
    pub name: &'static str,
    /// The name the meter event carries: `mic` or `system`. The window routes bars by this key, so
    /// a piece's label must not travel in its place.
    pub event_source: &'static str,
    pub frames: Receiver<source::Frame>,
    /// The operator's tick: an unticked track holds the session clock with silence.
    pub live: &'a AtomicBool,
    /// This track is the one written to `audio.wav`.
    pub writes: bool,
    /// The microphone meter also says how much speech the chunker still holds.
    pub pending_speech: bool,
}

/// What the loop says to the rest of the window: the log, the meter, the ASR worker, the session.
pub struct Hooks<'a> {
    pub log: &'a mut dyn FnMut(String),
    /// event source (`mic`/`system`), dB, pending_s
    pub level: &'a mut dyn FnMut(&str, f64, Option<f64>),
    /// A finished piece, on its way to the ASR worker.
    pub hand: &'a mut dyn FnMut(live::Chunk, &'static str),
    /// Take whatever the worker has answered so far.
    pub absorb: &'a mut dyn FnMut(&mut Option<live::SessionFiles>),
    /// Stop the captures (`tap.stop()` and the system recording); called once, after the tail.
    pub stop_captures: &'a mut dyn FnMut(&mut Option<live::SessionFiles>),
}

/// Run one recording session over its tracks. Returns the session clock.
pub fn run(
    tracks: Vec<Track<'_>>,
    session: &mut Option<live::SessionFiles>,
    stop: &AtomicBool,
    hooks: &mut Hooks<'_>,
) -> f64 {
    let mut lanes: Vec<Lane<'_>> = tracks.into_iter().map(Lane::new).collect();
    while !stop.load(Ordering::SeqCst) && lanes.iter().any(|lane| !lane.closed) {
        let mut arrived = false;
        for lane in &mut lanes {
            arrived |= drain(lane, session, hooks);
        }
        if !arrived {
            // Wait on the first track that is still open, or an idle session spins the core.
            idle(&mut lanes, session, hooks);
        }
    }
    // "Stop" ends the loop, not the audio: frames handed over before the stop are still recognised.
    for lane in &mut lanes {
        drain(lane, session, hooks);
    }
    (hooks.log)("дописываю последнее высказывание…".into());
    (hooks.stop_captures)(session);
    // A tap pads its tail on the way out, and the microphone hands over the block it was holding, so
    // the channels hold frames after the stop. Wait briefly for them to close, or that last second
    // is left behind — `SessionFiles::finish` used to flush it, and #79 is the same rule (#75).
    let deadline = std::time::Instant::now() + source::TAIL_WAIT;
    while std::time::Instant::now() < deadline && lanes.iter().any(|lane| !lane.closed) {
        let mut arrived = false;
        for lane in &mut lanes {
            arrived |= drain(lane, session, hooks);
        }
        if !arrived {
            std::thread::sleep(IDLE_WAIT);
        }
    }
    for lane in &mut lanes {
        drain(lane, session, hooks);
    }
    for lane in &mut lanes {
        let closed = lane.chunker.flush();
        if let Some(chunk) = closed {
            lane.note_end(&chunk);
            (hooks.hand)(chunk, lane.name);
        }
    }
    // Where the last piece ends on the session clock: `clock_overrun` compares that with the file.
    // The file's own clock would be equal by construction — both count the same frames — and the
    // hint could never fire (#75).
    lanes.iter().map(|lane| lane.last_end).fold(0.0, f64::max)
}

/// Frame level in dBFS, the one place the meter's arithmetic lives.
pub fn level_db(frame: &[i16]) -> f64 {
    let rms = live::frame_rms(frame);
    20.0 * (rms / 32_768.0).max(1e-7).log10()
}

/// One track while the session runs: its channel, its gate and its chunker.
struct Lane<'a> {
    name: &'static str,
    event_source: &'static str,
    frames: Receiver<source::Frame>,
    live: &'a AtomicBool,
    writes: bool,
    pending_speech: bool,
    chunker: live::Chunker,
    /// End of the last piece handed over from this track, on the session clock.
    last_end: f64,
    /// The capture behind this channel closed, so no more frames are coming.
    closed: bool,
}

impl<'a> Lane<'a> {
    fn new(track: Track<'a>) -> Self {
        let Track {
            name,
            event_source,
            frames,
            live,
            writes,
            pending_speech,
        } = track;
        Self {
            name,
            event_source,
            frames,
            live,
            writes,
            pending_speech,
            chunker: live::Chunker::new(live::Settings::default()),
            last_end: 0.0,
            closed: false,
        }
    }

    /// Remember where this piece ends, for `clock_overrun`.
    fn note_end(&mut self, chunk: &live::Chunk) {
        let end = chunk.start_s + chunk.samples.len() as f64 / f64::from(live::RATE);
        self.last_end = self.last_end.max(end);
    }
}

/// Take everything this track has already delivered. Answers whether anything arrived.
fn drain(
    lane: &mut Lane<'_>,
    session: &mut Option<live::SessionFiles>,
    hooks: &mut Hooks<'_>,
) -> bool {
    let mut arrived = false;
    loop {
        match lane.frames.try_recv() {
            Ok(frame) => {
                arrived = true;
                deliver(lane, frame, session, hooks);
            }
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                lane.closed = true;
                break;
            }
        }
    }
    arrived
}

/// Nothing arrived: block briefly on the first open track instead of spinning.
fn idle(lanes: &mut [Lane<'_>], session: &mut Option<live::SessionFiles>, hooks: &mut Hooks<'_>) {
    let Some(lane) = lanes.iter_mut().find(|lane| !lane.closed) else {
        return;
    };
    match lane.frames.recv_timeout(IDLE_WAIT) {
        Ok(frame) => deliver(lane, frame, session, hooks),
        Err(RecvTimeoutError::Timeout) => {}
        Err(RecvTimeoutError::Disconnected) => lane.closed = true,
    }
}

/// One frame through the whole track: the session file, the meter, the chunker, the worker.
fn deliver(
    lane: &mut Lane<'_>,
    frame: source::Frame,
    session: &mut Option<live::SessionFiles>,
    hooks: &mut Hooks<'_>,
) {
    let ticking = lane.live.load(Ordering::SeqCst);
    // Silence of the same length, not fewer frames: a source switched off mid-session keeps the
    // clock, so later replies do not slide earlier by the seconds it was off. The position stays
    // the frame's own: it is on the session clock already.
    let mut frame = frame;
    if !ticking {
        frame.samples.fill(0);
    }
    if lane.writes {
        if let Some(files) = session.as_mut() {
            if let Err(error) = files.write_frames(&frame.samples) {
                (hooks.log)(format!("{}: кадр не записался: {error}", lane.name));
            }
        }
    }
    if ticking {
        let pending = lane.pending_speech.then(|| lane.chunker.pending_speech_s());
        (hooks.level)(lane.event_source, level_db(&frame.samples), pending);
    }
    // The frame reaches the chunker unticked as well: the session clock must not stall while a
    // source is off, and silence can only close the open utterance, never open one.
    if let Some(chunk) = lane.chunker.push(&frame) {
        lane.note_end(&chunk);
        (hooks.hand)(chunk, lane.name);
    }
    (hooks.absorb)(session);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// One 0.1 s frame at the engine rate.
    const FRAME: usize = 1_600;

    /// Frames with the position a continuous source gives them: 0.1 s apart.
    fn positioned(frames: Vec<Vec<i16>>) -> Vec<source::Frame> {
        frames
            .into_iter()
            .enumerate()
            .map(|(index, samples)| source::Frame {
                samples,
                at_s: index as f64 * 0.1,
            })
            .collect()
    }

    fn voiced(frames: usize) -> Vec<Vec<i16>> {
        vec![vec![3_000_i16; FRAME]; frames]
    }

    fn quiet(frames: usize) -> Vec<Vec<i16>> {
        vec![vec![0_i16; FRAME]; frames]
    }

    /// What one session answered.
    #[derive(Default)]
    struct Outcome {
        logs: Vec<String>,
        levels: Vec<(String, f64, Option<f64>)>,
        pieces: Vec<(live::Chunk, &'static str)>,
        absorbs: usize,
        stops: usize,
        clock_s: f64,
    }

    /// Drive one session. The frames must already be in the channels and the senders alive: with
    /// `stop_first` the flag is set before the loop, so every frame travels the tail path instead.
    fn drive(
        tracks: Vec<Track>,
        session: &mut Option<live::SessionFiles>,
        stop_first: bool,
    ) -> Outcome {
        let stop = AtomicBool::new(false);
        let mut logs = Vec::new();
        let mut levels = Vec::new();
        let mut pieces = Vec::new();
        let mut absorbs = 0_usize;
        let mut stops = 0_usize;
        let mut log_hook = |line: String| logs.push(line);
        let mut level_hook = |source: &str, db: f64, pending: Option<f64>| {
            levels.push((source.to_string(), db, pending));
        };
        let mut hand_hook = |chunk: live::Chunk, source: &'static str| pieces.push((chunk, source));
        let mut absorb_hook = |_session: &mut Option<live::SessionFiles>| absorbs += 1;
        let mut stop_hook = |_session: &mut Option<live::SessionFiles>| stops += 1;
        let mut hooks = Hooks {
            log: &mut log_hook,
            level: &mut level_hook,
            hand: &mut hand_hook,
            absorb: &mut absorb_hook,
            stop_captures: &mut stop_hook,
        };
        let clock_s = if stop_first {
            stop.store(true, Ordering::SeqCst);
            run(tracks, session, &stop, &mut hooks)
        } else {
            std::thread::scope(|scope| {
                // The frames are already in the channel, so the first pass drains them whatever
                // this delay is; it only has to be longer than one pass.
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(50));
                    stop.store(true, Ordering::SeqCst);
                });
                run(tracks, session, &stop, &mut hooks)
            })
        };
        Outcome {
            logs,
            levels,
            pieces,
            absorbs,
            stops,
            clock_s,
        }
    }

    /// One track carrying a single utterance: 0.1 s quiet, 1.2 s of speech, 0.1 s quiet.
    fn one_utterance() -> Vec<Vec<i16>> {
        [quiet(1), voiced(12), quiet(1)].concat()
    }

    /// The two configurations used to be two loops: the same frames must produce the same pieces
    /// whether one track carries them or two.
    #[test]
    fn the_same_frames_make_the_same_pieces_whether_one_track_feeds_them_or_two() {
        static SYSTEM_LIVE: AtomicBool = AtomicBool::new(true);
        static MIC_LIVE: AtomicBool = AtomicBool::new(true);
        static TAP_LIVE: AtomicBool = AtomicBool::new(true);

        let (tap_tx, tap_rx) = mpsc::channel();
        for frame in positioned(one_utterance()) {
            tap_tx.send(frame).expect("frame");
        }
        let single = drive(
            vec![Track {
                name: "система",
                event_source: "system",
                frames: tap_rx,
                live: &SYSTEM_LIVE,
                writes: true,
                pending_speech: false,
            }],
            &mut None,
            false,
        );

        let (mic_tx, mic_rx) = mpsc::channel();
        for frame in positioned(one_utterance()) {
            mic_tx.send(frame).expect("frame");
        }
        // The tap of a two-track session records nothing of its own: it only adds a silent track.
        let (silent_tx, silent_rx) = mpsc::channel::<source::Frame>();
        let two = drive(
            vec![
                Track {
                    name: "микрофон",
                    event_source: "mic",
                    frames: mic_rx,
                    live: &MIC_LIVE,
                    writes: true,
                    pending_speech: true,
                },
                Track {
                    name: "система",
                    event_source: "system",
                    frames: silent_rx,
                    live: &TAP_LIVE,
                    writes: false,
                    pending_speech: false,
                },
            ],
            &mut None,
            false,
        );
        // The senders stay alive to the end of the test; the tracks close on their own only then.
        let _ = (&tap_tx, &silent_tx);

        assert_eq!(single.pieces.len(), 1, "one utterance is one piece");
        assert_eq!(
            two.pieces.len(),
            1,
            "a second track must not cut a piece in two"
        );
        assert_eq!(single.pieces[0].1, "система", "a piece names its track");
        assert_eq!(two.pieces[0].1, "микрофон", "a piece names its track");
        assert_eq!(single.pieces[0].0.start_s, two.pieces[0].0.start_s);
        assert_eq!(single.pieces[0].0.speech_s, two.pieces[0].0.speech_s);
        assert_eq!(
            single.pieces[0].0.samples.len(),
            two.pieces[0].0.samples.len()
        );
        // The microphone meter also says how much speech the chunker still holds; the tap's does not.
        assert!(single
            .levels
            .iter()
            .all(|(_, _, pending)| pending.is_none()));
        assert!(two
            .levels
            .iter()
            .any(|(source, _, pending)| source == "mic" && pending.is_some()));
        // The meter key is `mic`/`system`: it routes the bars in the window, so a piece's Russian
        // label must not stand in for it, or the tap's level lights the microphone strip.
        assert!(two.levels.iter().all(|(source, _, _)| *source == "mic"));
        assert!(single
            .levels
            .iter()
            .all(|(source, _, _)| *source == "system"));
    }

    /// An unticked track must keep the session clock: writing fewer frames slid every later reply
    /// earlier by the seconds the track was off.
    #[test]
    fn an_unticked_track_writes_silence_and_holds_the_clock() {
        static ON: AtomicBool = AtomicBool::new(true);
        static OFF: AtomicBool = AtomicBool::new(false);
        let track = |frames, live: &'static AtomicBool| Track {
            name: "система",
            event_source: "system",
            frames,
            live,
            writes: true,
            pending_speech: false,
        };

        let (on_tx, on_rx) = mpsc::channel();
        for frame in positioned(one_utterance()) {
            on_tx.send(frame).expect("frame");
        }
        let on = drive(vec![track(on_rx, &ON)], &mut None, false);
        assert_eq!(on.pieces.len(), 1, "the ticked track is recognised");
        assert!(!on.levels.is_empty(), "the ticked track moves the meter");

        // `SessionFiles::create` writes under the live root, and the variable is process-wide: the
        // test points it at its own directory and puts the old value back when it is done.
        let home = tempfile::tempdir().expect("tempdir");
        let previous = std::env::var_os("AUDIO_TRANSCRIBE_HOME");
        std::env::set_var("AUDIO_TRANSCRIBE_HOME", home.path());
        let (off_tx, off_rx) = mpsc::channel();
        for frame in positioned(one_utterance()) {
            off_tx.send(frame).expect("frame");
        }
        let mut session = Some(live::SessionFiles::create().expect("session"));
        let off = drive(vec![track(off_rx, &OFF)], &mut session, false);
        let _ = off_tx;

        assert!(off.pieces.is_empty(), "silence must not open an utterance");
        assert!(
            off.levels.is_empty(),
            "a switched-off track does not move the meter"
        );
        // The clock the loop returns is where the last piece ends, so a switched-off track has no
        // piece; the recording length below is what proves the clock was held.
        assert_eq!(off.clock_s, 0.0, "a silent track hands over no piece");

        let files = session.take().expect("session");
        let dir = files.dir().to_path_buf();
        files.finish("").expect("audio.wav");
        let wav = std::fs::read(dir.join("audio.wav")).expect("audio.wav");
        match previous {
            Some(value) => std::env::set_var("AUDIO_TRANSCRIBE_HOME", value),
            None => std::env::remove_var("AUDIO_TRANSCRIBE_HOME"),
        }
        let pcm = &wav[44..];
        assert_eq!(
            pcm.len(),
            14 * FRAME * 2,
            "the recording keeps the clock, silence included"
        );
        assert!(
            pcm.iter().all(|byte| *byte == 0),
            "an unticked track writes silence, not fewer frames"
        );
    }

    /// A buffered source answers after the stop: the microphone resamples by whole seconds, so its
    /// last block arrives late. Dropping it is losing up to a second of the operator's speech (#75).
    #[test]
    fn a_buffered_source_hands_over_its_tail_after_the_stop() {
        static LIVE: AtomicBool = AtomicBool::new(true);
        let (tx, rx) = mpsc::channel();
        let track = Track {
            name: "микрофон",
            event_source: "mic",
            frames: rx,
            live: &LIVE,
            writes: true,
            pending_speech: false,
        };
        let sender = std::thread::spawn(move || {
            // `drive` sets the stop after 50 ms; a source holding a second answers later.
            std::thread::sleep(Duration::from_millis(200));
            for frame in positioned(one_utterance()) {
                tx.send(frame).expect("frame");
            }
        });
        let out = drive(vec![track], &mut None, false);
        sender.join().expect("sender");

        assert_eq!(
            out.pieces.len(),
            1,
            "the tail a source hands over after the stop is still the operator's speech"
        );
    }

    /// `clock_overrun` compares the end of the last piece with the file: a piece placed past the
    /// end of the recording is text without audio, and the hint says so (#75).
    #[test]
    fn a_piece_past_the_file_raises_the_hint() {
        static ON: AtomicBool = AtomicBool::new(true);
        let (short_tx, short_rx) = mpsc::channel();
        for frame in positioned(voiced(10)) {
            short_tx.send(frame).expect("frame");
        }
        // The silent track's piece sits ten seconds in, past a one-second recording.
        let (long_tx, long_rx) = mpsc::channel();
        for (index, samples) in voiced(30).into_iter().enumerate() {
            long_tx
                .send(source::Frame {
                    samples,
                    at_s: 10.0 + index as f64 * 0.1,
                })
                .expect("frame");
        }
        let out = drive(
            vec![
                Track {
                    name: "микрофон",
                    event_source: "mic",
                    frames: short_rx,
                    live: &ON,
                    writes: true,
                    pending_speech: false,
                },
                Track {
                    name: "система",
                    event_source: "system",
                    frames: long_rx,
                    live: &ON,
                    writes: false,
                    pending_speech: false,
                },
            ],
            &mut None,
            false,
        );
        let _ = (short_tx, long_tx);

        assert!(
            (out.clock_s - 13.0).abs() < 1e-6,
            "the last piece ends at {}, not at the file's length",
            out.clock_s
        );
        assert!(
            live::clock_overrun(out.clock_s, 1.0).is_some(),
            "text past the end of the recording must be reported"
        );
    }

    /// A piece stands where its own frame says: the position comes from the session clock, not from
    /// the loop's frame counter (#75).
    #[test]
    fn a_piece_opens_where_its_frame_says() {
        static LIVE: AtomicBool = AtomicBool::new(true);
        let (tx, rx) = mpsc::channel();
        let blocks = [
            (10.0, quiet(1)),
            (10.1, voiced(12)),
            (11.3, quiet(1)),
            (11.4, quiet(9)),
            (12.3, voiced(12)),
            (13.5, quiet(1)),
        ];
        for (start, block) in blocks {
            for (index, samples) in block.into_iter().enumerate() {
                let at_s = start + index as f64 * 0.1;
                tx.send(source::Frame { samples, at_s }).expect("frame");
            }
        }
        let out = drive(
            vec![Track {
                name: "система",
                event_source: "system",
                frames: rx,
                live: &LIVE,
                writes: false,
                pending_speech: false,
            }],
            &mut None,
            false,
        );
        let _ = tx;

        assert_eq!(out.pieces.len(), 1, "one utterance is one piece");
        // The piece starts at the first frame ten seconds into the session, not at zero where the
        // frame counter would have put it.
        assert!(
            (out.pieces[0].0.start_s - 10.0).abs() < 1e-9,
            "the piece starts at {}",
            out.pieces[0].0.start_s
        );
    }

    /// "Stop" ends the loop, not the audio: frames handed over before the stop are still recognised.
    #[test]
    fn frames_still_in_flight_when_stop_arrives_reach_the_pieces() {
        static LIVE: AtomicBool = AtomicBool::new(true);
        let (tx, rx) = mpsc::channel();
        for frame in positioned(one_utterance()) {
            tx.send(frame).expect("frame");
        }
        let out = drive(
            vec![Track {
                name: "система",
                event_source: "system",
                frames: rx,
                live: &LIVE,
                writes: false,
                pending_speech: false,
            }],
            &mut None,
            true,
        );
        let _ = tx;

        assert_eq!(out.pieces.len(), 1, "the tail is recognised after the stop");
        assert!(
            (out.clock_s - 1.4).abs() < 1e-9,
            "the tail counts on the session clock: {}",
            out.clock_s
        );
        assert_eq!(
            out.stops, 1,
            "the captures are stopped once, after the tail"
        );
        assert_eq!(out.absorbs, 14, "every frame asks for the worker's answers");
        assert!(out
            .logs
            .iter()
            .any(|line| line.contains("дописываю последнее высказывание")));
    }

    #[test]
    fn a_full_scale_frame_reads_as_zero_db_and_an_empty_one_as_the_floor() {
        // Half scale (−6 dBFS) is the case a broken divisor turns into +90 dBFS: the strip would
        // then always look full, and "nothing is coming in" would stop being visible.
        assert!((level_db(&[16_384; 1_600]) + 6.02).abs() < 0.1);
        assert!(level_db(&[]) < -130.0);
    }
}
