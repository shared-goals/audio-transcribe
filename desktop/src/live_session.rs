//! One live session: the counters it keeps, the metrics it measures and the draft it builds.
//!
//! This landed in the window as three functions with seven parameters each, and every one of them
//! held an `AppHandle` just to emit. Which chunk counts as what, where a piece lands on the clock
//! and what the receipt says are the session's rules, not the window's: they live here, and [`Sink`]
//! is the whole of the window's side. No Tauri, no `AppHandle`.

use std::sync::mpsc;

use audio_transcribe::live;

/// What the worker answered: the chunk back for its place on the clock, and the result.
pub struct AsrDone {
    pub chunk: live::Chunk,
    pub source: &'static str,
    pub produced: Result<live::ChunkText, String>,
    pub seconds: f64,
}

/// Counters and metrics of a session: exactly what the window sees in the `state` event.
#[derive(Default, Clone, Copy)]
pub struct Counts {
    pub chunks: usize,
    pub empty: usize,
    pub invented: usize,
    pub speech_s: f64,
    pub median_asr_s: f64,
    pub max_asr_s: f64,
    pub rtf: f64,
}

/// Where a session speaks. Everything that used to need an `AppHandle` arrives as these closures.
pub struct Sink<'a> {
    pub log: &'a mut dyn FnMut(String),
    /// Counters and metrics after a chunk — the `state` event.
    pub state: &'a mut dyn FnMut(Counts),
    /// A piece of text in the shape of the `chunk` event (`text`, `at_s`, `audio_s`, `asr_s`,
    /// `source`).
    pub chunk: &'a mut dyn FnMut(serde_json::Value),
    /// The first chunk whose script did not match the chosen language: a hint for the operator.
    pub language_mismatch: &'a mut dyn FnMut(&str),
}

/// What one live session accumulated: the draft, the replies' timings and the counters.
#[derive(Default)]
pub struct LiveSession {
    /// Text as it arrived, seams joined: what the window shows while recording.
    shown: String,
    /// Every piece accepted with its place on the session clock, for a draft in clock order.
    pieces: Vec<(f64, String)>,
    asr_times: Vec<f64>,
    counts: Counts,
}

impl LiveSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take one worker reply: counters, metrics, `state`, `chunk`, and the line in the log.
    pub fn absorb(
        &mut self,
        done: AsrDone,
        session: &mut Option<live::SessionFiles>,
        sink: &mut Sink<'_>,
    ) {
        self.asr_times.push(done.seconds);
        self.counts.speech_s += done.chunk.speech_s;
        match &done.produced {
            Ok(live::ChunkText::Text(_)) => self.counts.chunks += 1,
            Ok(live::ChunkText::Empty) => self.counts.empty += 1,
            Ok(live::ChunkText::Invented(text)) => {
                self.counts.invented += 1;
                (sink.log)(format!("выдуманный текст отброшен: {text}"));
            }
            Err(error) => (sink.log)(format!("ASR ошибка: {error}")),
        }
        self.settle();
        (sink.state)(self.counts);
        // Empty and invented replies are counted above and carry no text; an error says so in the
        // log. Nothing below moves the draft for any of them.
        let Ok(live::ChunkText::Text(text)) = done.produced else {
            return;
        };
        (sink.language_mismatch)(&text);
        let piece = live::join(&self.shown, &text);
        if piece.is_empty() {
            return;
        }
        self.shown.push(' ');
        self.shown.push_str(&piece);
        self.pieces.push((done.chunk.start_s, piece.clone()));
        if let Some(files) = session.as_mut() {
            if let Err(error) = files.write_chunk(
                done.chunk.start_s,
                done.chunk.speech_s,
                done.seconds,
                done.source,
                &piece,
            ) {
                (sink.log)(format!("чанк не записан: {error}"));
            }
        }
        (sink.chunk)(serde_json::json!({
            "text": piece,
            "at_s": done.chunk.start_s,
            "audio_s": done.chunk.speech_s,
            "asr_s": done.seconds,
            "source": done.source,
        }));
    }

    /// Take whatever the worker has already answered (the former `absorb_pending`).
    pub fn drain_ready(
        &mut self,
        done: &mpsc::Receiver<AsrDone>,
        session: &mut Option<live::SessionFiles>,
        sink: &mut Sink<'_>,
    ) {
        while let Ok(result) = done.try_recv() {
            self.absorb(result, session, sink);
        }
    }

    /// Wait for the worker and take the rest (the former `absorb_all`): the stop path must not lose
    /// the tail.
    pub fn drain_all(
        &mut self,
        done: &mpsc::Receiver<AsrDone>,
        session: &mut Option<live::SessionFiles>,
        sink: &mut Sink<'_>,
    ) {
        while let Ok(result) = done.recv() {
            self.absorb(result, session, sink);
        }
    }

    /// The draft so far, pieces in clock order.
    ///
    /// Two tracks answer in whatever order their ASR finished, so arrival order is not reading
    /// order: the pieces are sorted by their place on the session clock, the same order
    /// [`live::SessionFiles::draft_from_chunks`] rebuilds the note from `chunks.jsonl`.
    pub fn draft(&self) -> String {
        let mut pieces = self.pieces.clone();
        pieces.sort_by(|left, right| left.0.total_cmp(&right.0));
        pieces
            .into_iter()
            .map(|(_, text)| text)
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// The receipt `finish_session` needs: the text and the counters. Asking twice returns the same
    /// thing — nothing is consumed.
    pub fn report(&self) -> SessionReport {
        SessionReport {
            text: self.draft(),
            counts: self.counts,
        }
    }

    /// Timing metrics of the replies so far: median, maximum and real-time factor.
    fn settle(&mut self) {
        let total: f64 = self.asr_times.iter().sum();
        let mut sorted = self.asr_times.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        self.counts.median_asr_s = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        self.counts.max_asr_s = sorted.last().copied().unwrap_or(0.0);
        self.counts.rtf = if self.counts.speech_s > 0.0 {
            total / self.counts.speech_s
        } else {
            0.0
        };
    }
}

/// What a finished session has to say: the text it holds and what it counted.
#[derive(Default)]
pub struct SessionReport {
    pub text: String,
    pub counts: Counts,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a session told the window, recorded instead of emitted.
    #[derive(Default)]
    struct Window {
        logs: Vec<String>,
        states: Vec<Counts>,
        chunks: Vec<serde_json::Value>,
        hints: Vec<String>,
    }

    /// Run a step of a session against a sink that records what the window would have been told.
    fn record<T>(run: impl FnOnce(&mut Sink<'_>) -> T) -> (T, Window) {
        let mut window = Window::default();
        let result = {
            let mut log = |line: String| window.logs.push(line);
            let mut state = |counts: Counts| window.states.push(counts);
            let mut chunk = |event: serde_json::Value| window.chunks.push(event);
            let mut hint = |text: &str| window.hints.push(text.to_string());
            let mut sink = Sink {
                log: &mut log,
                state: &mut state,
                chunk: &mut chunk,
                language_mismatch: &mut hint,
            };
            run(&mut sink)
        };
        (result, window)
    }

    fn chunk(start_s: f64, speech_s: f64) -> live::Chunk {
        live::Chunk {
            samples: Vec::new(),
            speech_s,
            peak: 0.0,
            start_s,
        }
    }

    fn reply(start_s: f64, speech_s: f64, seconds: f64, text: &str) -> AsrDone {
        AsrDone {
            chunk: chunk(start_s, speech_s),
            source: "mic",
            produced: Ok(live::ChunkText::Text(text.to_string())),
            seconds,
        }
    }

    #[test]
    fn invented_text_is_counted_and_never_shown() {
        let mut live = LiveSession::new();
        let ((), window) = record(|sink| {
            live.absorb(
                AsrDone {
                    chunk: chunk(0.0, 3.0),
                    source: "mic",
                    produced: Ok(live::ChunkText::Invented("Спасибо за просмотр!".into())),
                    seconds: 1.5,
                },
                &mut None,
                sink,
            );
        });

        assert_eq!(live.draft(), "", "invented text must not reach the note");
        assert!(window.chunks.is_empty(), "and no chunk event for it");
        assert_eq!(
            window.logs,
            vec!["выдуманный текст отброшен: Спасибо за просмотр!".to_string()]
        );
        assert_eq!(window.states.len(), 1, "the window still hears the state");
        let counts = window.states[0];
        assert_eq!(counts.invented, 1);
        assert_eq!(counts.chunks, 0);
        assert_eq!(
            counts.speech_s, 3.0,
            "its audio was recognised all the same"
        );
    }

    #[test]
    fn an_empty_answer_counts_and_keeps_the_draft_still() {
        let mut live = LiveSession::new();
        let ((), _) = record(|sink| {
            live.absorb(reply(0.0, 4.0, 0.8, "Начало фразы."), &mut None, sink);
        });
        let before = live.draft();

        let ((), window) = record(|sink| {
            live.absorb(
                AsrDone {
                    chunk: chunk(6.0, 2.0),
                    source: "mic",
                    produced: Ok(live::ChunkText::Empty),
                    seconds: 0.4,
                },
                &mut None,
                sink,
            );
        });

        assert_eq!(live.draft(), before, "silence adds no text");
        assert!(window.chunks.is_empty());
        let counts = window.states[0];
        assert_eq!(counts.empty, 1);
        assert_eq!(counts.chunks, 1, "the counters are cumulative");
        assert_eq!(counts.speech_s, 6.0);
    }

    #[test]
    fn the_draft_follows_the_clock_not_the_arrival() {
        let mut live = LiveSession::new();
        let (tx, rx) = mpsc::channel();
        // The system track answers first, the microphone's earlier chunk last.
        tx.send(reply(30.0, 3.0, 1.0, "Третий.")).expect("send");
        tx.send(reply(5.0, 3.0, 1.0, "Первый.")).expect("send");
        tx.send(reply(12.0, 3.0, 1.0, "Второй.")).expect("send");
        let ((), _) = record(|sink| live.drain_ready(&rx, &mut None, sink));

        let directory = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            directory.path().join("chunks.jsonl"),
            concat!(
                "{\"at_s\":30.0,\"audio_s\":3.0,\"asr_s\":1.0,\"source\":\"mic\",\"text\":\"Третий.\"}\n",
                "{\"at_s\":5.0,\"audio_s\":3.0,\"asr_s\":1.0,\"source\":\"mic\",\"text\":\"Первый.\"}\n",
                "{\"at_s\":12.0,\"audio_s\":3.0,\"asr_s\":1.0,\"source\":\"mic\",\"text\":\"Второй.\"}\n",
            ),
        )
        .expect("chunks");
        let from_log = live::SessionFiles::draft_from_chunks(directory.path()).expect("draft");

        assert_eq!(
            live.draft(),
            from_log,
            "the draft reads in the order chunks.jsonl rebuilds"
        );
        assert_eq!(live.draft(), "Первый.\n\nВторой.\n\nТретий.");
    }

    #[test]
    fn the_metrics_are_the_ones_the_status_showed() {
        let mut live = LiveSession::new();
        let ((), window) = record(|sink| {
            // 2.0 s for 10 s of speech, 4.0 s for silence, 9.0 s for 20 s of speech.
            for (start_s, speech_s, seconds) in
                [(0.0, 10.0, 2.0), (10.0, 0.0, 4.0), (20.0, 20.0, 9.0)]
            {
                live.absorb(reply(start_s, speech_s, seconds, "слова"), &mut None, sink);
            }
        });

        let first = window.states[0];
        assert_eq!(first.median_asr_s, 2.0);
        assert_eq!(first.max_asr_s, 2.0);
        assert_eq!(first.rtf, 2.0 / 10.0);

        let last = window.states[2];
        let sorted = [2.0, 4.0, 9.0];
        assert_eq!(last.speech_s, 30.0);
        assert_eq!(last.median_asr_s, sorted[sorted.len() / 2]);
        assert_eq!(last.median_asr_s, 4.0);
        assert_eq!(last.max_asr_s, 9.0);
        assert_eq!(last.rtf, (2.0 + 4.0 + 9.0) / 30.0);

        // No speech measured yet: the factor is zero rather than infinite.
        let mut silent = LiveSession::new();
        let ((), window) = record(|sink| {
            silent.absorb(reply(0.0, 0.0, 1.0, "тишина"), &mut None, sink);
        });
        assert_eq!(window.states[0].rtf, 0.0);
    }

    #[test]
    fn the_report_after_draining_holds_every_piece_and_the_counters() {
        let mut live = LiveSession::new();
        let (tx, rx) = mpsc::channel();
        tx.send(reply(0.0, 5.0, 1.0, "Первое.")).expect("send");
        tx.send(reply(10.0, 6.0, 2.0, "Второе.")).expect("send");
        tx.send(reply(20.0, 7.0, 3.0, "Третье.")).expect("send");
        drop(tx);
        let ((), _) = record(|sink| live.drain_all(&rx, &mut None, sink));

        let report = live.report();
        assert_eq!(report.text, live.draft());
        assert_eq!(report.text, "Первое.\n\nВторое.\n\nТретье.");
        assert_eq!(report.counts.chunks, 3);
        assert_eq!(report.counts.speech_s, 18.0);
        assert_eq!(report.counts.max_asr_s, 3.0);

        let again = live.report();
        assert_eq!(again.text, report.text, "a second receipt loses nothing");
        assert_eq!(again.counts.chunks, report.counts.chunks);
        assert_eq!(again.counts.speech_s, report.counts.speech_s);
    }
}
