//! One live session: its stop token, its two gates, the place it writes and the language it hears.
//!
//! The window kept this as five statics (`STOP`, `MIC_LIVE`, `SYSTEM_LIVE`, `MIC_OPENED`,
//! `SYSTEM_OPENED`) with no single place to ask "is the session alive, and what does that mean for
//! this tick": the answer was assembled from three places and one race, and a flag outlived the
//! session that set it (#74). Everything the session owns lives here; the window only asks.
//!
//! No Tauri, no sound: a session is a value plus atomics, so it is tested as one.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Which track of a session a question is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Mic,
    System,
}

impl Source {
    /// The name the window sends over `set_source`; `None` for anything else.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "mic" => Some(Self::Mic),
            "system" => Some(Self::System),
            _ => None,
        }
    }

    /// The name a log line carries: «микрофон» или «система» (not the meter key).
    pub fn label(self) -> &'static str {
        match self {
            Self::Mic => "микрофон",
            Self::System => "система",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Mic => 0,
            Self::System => 1,
        }
    }
}

/// The window is opening this capture right now; its first frame will act on the tick.
const OPENING: u8 = 0;
const OPENED: u8 = 1;
/// No frame is coming: the device never opened, or the session is over.
const FAILED: u8 = 2;

/// A capture that already failed to open: the only refusal a live session gives.
pub struct NotOpened(Source);

impl std::fmt::Display for NotOpened {
    fn fmt(&self, form: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            form,
            "{}: захват для этого источника не открылся в этой сессии — проверьте разрешение macOS и начните запись заново",
            self.0.label()
        )
    }
}

impl std::fmt::Debug for NotOpened {
    fn fmt(&self, form: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, form)
    }
}

#[derive(Default)]
struct Place {
    dir: String,
    recorded_s: f64,
}

pub struct Session {
    stop: Arc<AtomicBool>,
    /// Set when the session is over, not when recording stops: a "Стоп" must not throw away the
    /// chunk the worker already holds (#79).
    abandon: Arc<AtomicBool>,
    live: [AtomicBool; 2],
    opened: [AtomicU8; 2],
    place: Mutex<Place>,
    language: String,
    warned: AtomicBool,
}

impl Session {
    /// A session as the start click leaves it: the gates follow the ticks, both captures are on
    /// their way.
    ///
    /// Both are `Opening` here because the window opens both on every session (#80) — the ticks
    /// only decide what feeds the note. There is no "this session will not open that source" state:
    /// a capture either answers (opened) or refuses (#74).
    pub fn new(mic: bool, system: bool, language: String) -> Arc<Self> {
        Arc::new(Self {
            stop: Arc::new(AtomicBool::new(false)),
            abandon: Arc::new(AtomicBool::new(false)),
            live: [AtomicBool::new(mic), AtomicBool::new(system)],
            opened: [AtomicU8::new(OPENING), AtomicU8::new(OPENING)],
            place: Mutex::new(Place::default()),
            language,
            warned: AtomicBool::new(false),
        })
    }

    /// The old `STOP`: the session thread, the capture loops and the tap prober read this one.
    pub fn stop_token(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    /// What the ASR worker asks before it starts a chunk: "is this work still wanted".
    ///
    /// Not the stop token: "Стоп" ends the recording, and the chunks it flushed are exactly the
    /// tail the operator wants transcribed (#79 measured 0 chunks in a system-only session whose
    /// canon holds 23 words).
    pub fn abandon_token(&self) -> Arc<AtomicBool> {
        self.abandon.clone()
    }

    /// What the recording loop reads on every frame: a tick takes effect on the next one.
    pub fn gate(&self, source: Source) -> &AtomicBool {
        &self.live[source.index()]
    }

    /// The readable answer to "is this track feeding the session"; the loop reads the gate itself.
    #[allow(dead_code)]
    pub fn live(&self, source: Source) -> bool {
        self.gate(source).load(Ordering::SeqCst)
    }

    /// One tick. Off always works; on only while the capture is opening or already open.
    pub fn set_live(&self, source: Source, on: bool) -> Result<(), NotOpened> {
        if !on {
            self.gate(source).store(false, Ordering::SeqCst);
            return Ok(());
        }
        match self.opened[source.index()].load(Ordering::SeqCst) {
            // A capture on its way, not a refusal: the gate is read on every frame, so the tick
            // lands on the first one. Calling this "не открылся" was the false refusal of #74 —
            // the operator saw it in the first seconds of a healthy session.
            OPENING | OPENED => {
                self.gate(source).store(true, Ordering::SeqCst);
                Ok(())
            }
            // A capture that failed to open, or a session that is over: the tick would promise
            // audio that never comes.
            _ => Err(NotOpened(source)),
        }
    }

    /// The capture for this source opened: later ticks are allowed.
    ///
    /// Only from `OPENING`: a capture that already failed cannot come back in this session, or a
    /// late answer from a device nobody reads would make a tick look honoured.
    pub fn opened(&self, source: Source) {
        let _ = self.opened[source.index()].compare_exchange(
            OPENING,
            OPENED,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
    }

    /// The capture for this source failed: ticks are refused in the old words.
    pub fn failed(&self, source: Source) {
        self.opened[source.index()].store(FAILED, Ordering::SeqCst);
    }

    /// Where the session writes; the window plays replies from `audio.wav` there.
    pub fn writes_to(&self, dir: &Path) {
        self.place().dir = dir.display().to_string();
    }

    /// Length of the written recording when the transcript clock has nothing to say.
    pub fn recorded(&self, seconds: f64) {
        self.place().recorded_s = seconds;
    }

    /// The two keys the `state` event carries from the session, not from the counters.
    pub fn fields(&self) -> serde_json::Value {
        let place = self.place();
        serde_json::json!({"session_dir": place.dir.clone(), "recorded_s": place.recorded_s})
    }

    pub fn language(&self) -> &str {
        &self.language
    }

    /// Say once when the transcript's script does not match the chosen language.
    ///
    /// A wrong language is worse than no language: whisper answers confidently and invents words in
    /// it.
    pub fn language_hint(&self, text: &str) -> Option<&'static str> {
        let cyrillic = text
            .chars()
            .filter(|c| ('\u{0400}'..='\u{04FF}').contains(c))
            .count();
        let latin = text.chars().filter(|c| c.is_ascii_alphabetic()).count();
        if cyrillic + latin < 20 {
            return None;
        }
        let mostly_latin = latin > cyrillic * 2;
        let mostly_cyrillic = cyrillic > latin * 2;
        let hint = match self.language() {
            "ru" if mostly_latin => {
                "Текст латиницей, а язык выбран русский. Похоже, звук на другом языке: включите «авто»."
            }
            "en" if mostly_cyrillic => {
                "Текст кириллицей, а язык выбран английский. Похоже, звук на другом языке: включите «авто»."
            }
            _ => return None,
        };
        // One hint per session: only the caller that wins the swap gets to say it.
        (!self.warned.swap(true, Ordering::SeqCst)).then_some(hint)
    }

    /// "The session is over" on the session's side of the window.
    pub fn end(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.abandon.store(true, Ordering::SeqCst);
        for live in &self.live {
            live.store(false, Ordering::SeqCst);
        }
        // A session that is over has no capture that will ever deliver again: ticks are refused.
        for opened in &self.opened {
            opened.store(FAILED, Ordering::SeqCst);
        }
        // `place` stays: the last `state` has to carry the directory and the length.
    }

    /// The place mutex outlives a session thread that dies, so it is always taken through poison.
    fn place(&self) -> MutexGuard<'_, Place> {
        self.place
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

/// The whole decision the window's `set_source` command makes, so it is tested without Tauri.
///
/// `Ok` carries the source the log line names. `None` is the dead session: no flags exist to
/// change any more, so the answer is a refusal instead of a tick that quietly does nothing.
pub fn switch(session: Option<&Session>, source: &str, on: bool) -> Result<Source, String> {
    let source = Source::parse(source).ok_or_else(|| format!("неизвестный источник: {source}"))?;
    let session =
        session.ok_or_else(|| "сеанс уже кончился: источник не переключён".to_string())?;
    session
        .set_live(source, on)
        .map_err(|refused| refused.to_string())?;
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sentence the operator saw before #74; it must not drift.
    const NOT_OPENED_SYSTEM: &str = "система: захват для этого источника не открылся в этой сессии — проверьте разрешение macOS и начните запись заново";
    const NOT_OPENED_MIC: &str = "микрофон: захват для этого источника не открылся в этой сессии — проверьте разрешение macOS и начните запись заново";

    // The case "this session never opens that capture" is gone with #80: both captures are opened
    // on every session, so a fresh session starts `Opening` on both. What refuses a tick is a
    // capture that answered with a failure (`a_capture_that_failed_to_open_refuses_in_the_old_words`)
    // or a session that is over (`the_place_survives_the_end`).

    /// A tick in the first seconds meets a capture that has not answered yet: it must switch on.
    #[test]
    fn a_tick_before_the_capture_answers_takes_effect() {
        let session = Session::new(true, false, "ru".into());
        assert!(session.set_live(Source::System, true).is_ok());
        assert!(
            session.live(Source::System),
            "the tick switched the gate on"
        );
        session.opened(Source::System);
        assert!(
            session.live(Source::System),
            "the capture answering later must not undo the tick"
        );
    }

    #[test]
    fn a_capture_that_failed_to_open_refuses_in_the_old_words() {
        let session = Session::new(true, false, "ru".into());
        session.failed(Source::System);
        let refused = session
            .set_live(Source::System, true)
            .expect_err("a failed capture cannot be switched on");
        assert_eq!(refused.to_string(), NOT_OPENED_SYSTEM);
        assert!(!session.live(Source::System), "the gate stayed off");

        let microphone = Session::new(false, true, "ru".into());
        microphone.failed(Source::Mic);
        let refused = microphone
            .set_live(Source::Mic, true)
            .expect_err("a failed capture cannot be switched on");
        assert_eq!(refused.to_string(), NOT_OPENED_MIC);
        assert!(!microphone.live(Source::Mic), "the gate stayed off");
    }

    /// One dead capture must not take the other track with it: a system session keeps recording
    /// when the microphone has no permission, and only the microphone's own tick refuses (#80).
    #[test]
    fn a_failed_capture_does_not_silence_the_other_track() {
        let session = Session::new(false, true, "ru".into());
        session.failed(Source::Mic);
        session.opened(Source::System);

        assert!(
            session.set_live(Source::System, true).is_ok(),
            "the working track still feeds the note"
        );
        assert!(session.live(Source::System));
        let refused = session
            .set_live(Source::Mic, true)
            .expect_err("the dead microphone refuses");
        assert_eq!(refused.to_string(), NOT_OPENED_MIC);
    }

    /// Both captures are opened on every session, so a fresh session ticks either source on
    /// without waiting for the device to answer (#80: a «только система» session refused the
    /// microphone, and the operator lost everything he said into it).
    #[test]
    fn a_fresh_session_can_switch_either_source_on() {
        let session = Session::new(false, true, "ru".into());
        assert!(
            session.set_live(Source::Mic, true).is_ok(),
            "the microphone"
        );
        assert!(session.set_live(Source::System, true).is_ok(), "the tap");
        assert!(session.live(Source::Mic) && session.live(Source::System));
    }

    #[test]
    fn an_unopened_source_can_always_be_switched_off() {
        let session = Session::new(true, true, "ru".into());
        session.failed(Source::Mic);
        assert!(session.set_live(Source::Mic, false).is_ok());
        assert!(!session.live(Source::Mic));
    }

    #[test]
    fn a_dead_session_refuses_instead_of_touching_a_flag() {
        let dead_on = switch(None, "mic", true).expect_err("no session, no tick");
        assert!(dead_on.contains("сеанс уже кончился"), "{dead_on}");
        let dead_off = switch(None, "mic", false).expect_err("no session, no tick");
        assert!(dead_off.contains("сеанс уже кончился"), "{dead_off}");
        let unknown = switch(None, "nope", true).expect_err("not a source");
        assert_eq!(unknown, "неизвестный источник: nope");

        let session = Session::new(true, false, "ru".into());
        assert_eq!(switch(Some(session.as_ref()), "mic", true), Ok(Source::Mic));
    }

    #[test]
    fn a_second_start_gives_the_same_initial_flags() {
        let first = Session::new(true, true, "en".into());
        let second = Session::new(true, true, "en".into());
        assert_eq!(first.fields(), second.fields());
        for source in [Source::Mic, Source::System] {
            assert!(first.live(source) && second.live(source));
            assert_eq!(
                first.gate(source).load(Ordering::SeqCst),
                second.gate(source).load(Ordering::SeqCst)
            );
        }
        assert!(!first.stop_token().load(Ordering::SeqCst));
        assert!(!second.stop_token().load(Ordering::SeqCst));
    }

    #[test]
    fn the_place_survives_the_end() {
        let session = Session::new(true, true, "ru".into());
        session.writes_to(Path::new("/tmp/x"));
        session.recorded(12.5);
        session.end();
        let fields = session.fields();
        assert_eq!(fields["session_dir"], serde_json::json!("/tmp/x"));
        assert_eq!(fields["recorded_s"], serde_json::json!(12.5));
        assert!(!session.live(Source::Mic) && !session.live(Source::System));
        assert!(
            session.stop_token().load(Ordering::SeqCst),
            "the token is set when the session ends"
        );
        // A session that is over owes no tick: nothing is capturing any more.
        assert!(
            session.set_live(Source::Mic, true).is_err(),
            "a finished session cannot switch a source on"
        );
    }

    /// The tail is the operator's speech: "Стоп" ends the recording, and only the end of the
    /// session may abandon a chunk the worker already holds (#79).
    #[test]
    fn a_stop_does_not_abandon_the_worker_but_the_end_does() {
        let session = Session::new(true, false, "ru".into());
        let abandon = session.abandon_token();
        session.stop_token().store(true, Ordering::SeqCst);
        assert!(
            !abandon.load(Ordering::SeqCst),
            "«Стоп» stops recording, not decoding"
        );
        session.end();
        assert!(
            abandon.load(Ordering::SeqCst),
            "the end of the session abandons the work"
        );
    }

    #[test]
    fn the_language_hint_is_said_once() {
        let session = Session::new(true, false, "ru".into());
        assert!(
            session.language_hint("да нет").is_none(),
            "a short piece says nothing about the language"
        );
        let latin = "this transcript is most definitely written in english";
        assert!(session.language_hint(latin).is_some(), "latin in «ru»");
        assert!(
            session.language_hint(latin).is_none(),
            "one hint per session is enough"
        );

        let english = Session::new(true, false, "en".into());
        let cyrillic = "эта запись совершенно точно говорит по-русски";
        assert!(
            english.language_hint(cyrillic).is_some(),
            "cyrillic in «en»"
        );
    }
}
