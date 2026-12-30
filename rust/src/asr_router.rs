//! One seam for recognition: audio in, `Decoded` out.
//!
//! Three engines used to keep their own call shape — a path and a JSON envelope here, a live chunk
//! and a `ChunkText` there, WAV bytes and a string for the service — and each caller carried its own
//! copy of "resident service first, the local engine on failure, then guard the text". The copies
//! drifted: the canon dropped the service for the rest of a run while the session retried it after a
//! minute (#70). The policy lives here once; the engines are adapters behind [`Adapter::decode`].
//!
//! What the seam promises, and what it does not:
//!
//! * the service is asked first while it is due, and the local engine takes over when it is not;
//! * a text the engine invented is dropped here, with the reason in [`Decoded::dropped`];
//! * language and terms travel in the request, so the same block is recognisable the same way from
//!   the session, the window and an import;
//! * timings are asked for in the request and reported as they actually came out — GigaAM and the
//!   service have none, and saying otherwise was how `--split words` used to lie;
//! * a stop flag is checked on entry: a call already inside ONNX or curl is not interruptible, and
//!   the seam does not pretend otherwise.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::asr_service::{self, Service};
use crate::audio::Audio;
use crate::live::{self, LocalEngine};

/// How much timing detail a caller wants, and how much an engine can give.
///
/// Ordered on purpose: `Words` satisfies a request for `Segments`, `None` satisfies nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Timings {
    None,
    Segments,
    Words,
}

/// What an engine can promise. A request is a wish; this decides what is honoured and what degrades.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    pub timings: Timings,
    pub prompt: bool,
    pub language: bool,
    pub streaming: bool,
}

/// Why a text was thrown away instead of written into the note.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    Empty,
    Invented,
}

/// One block of audio and what the caller wants from it.
pub struct Ask<'a> {
    pub language: &'a str,
    /// Terms of this recording, as a prompt for engines that take one.
    pub terms: Option<&'a str>,
    pub timings: Timings,
    /// Budget of one block. It belongs to the caller: a live reply waits seconds, an import a minute.
    pub timeout: Duration,
}

impl<'a> Ask<'a> {
    /// Dictation: a reply now, no timings, the service budget the live path has always used.
    pub fn dictation(language: &'a str, terms: Option<&'a str>, timeout: Duration) -> Self {
        Self {
            language,
            terms,
            timings: Timings::None,
            timeout,
        }
    }
}

/// One word with its place on the block's clock. whisper derives these from its tokens; engines
/// without token timings leave the vector empty and say so in [`Decoded::timings`].
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub word: String,
    pub start_s: f64,
    pub end_s: f64,
}

/// One recognised line with its place on the block's clock.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
    pub words: Vec<Word>,
}

impl Segment {
    /// The whole block as one line: what an engine without segment timings can honestly say.
    pub fn whole_block(text: &str, duration_s: f64) -> Self {
        Self {
            start_s: 0.0,
            end_s: duration_s,
            text: text.to_string(),
            words: Vec::new(),
        }
    }
}

/// Segments and words out of the `{segments: [...]}` envelope whisper answers with.
///
/// A pure function on purpose: the parsing is the part worth testing, and it needs no engine.
pub fn segments_from_value(value: &serde_json::Value) -> Vec<Segment> {
    let Some(segments) = value.get("segments").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    segments
        .iter()
        .map(|segment| {
            let number = |key: &str| segment.get(key).and_then(serde_json::Value::as_f64);
            let words = segment
                .get("words")
                .and_then(serde_json::Value::as_array)
                .map(|words| {
                    words
                        .iter()
                        .filter_map(|word| {
                            Some(Word {
                                word: word.get("word")?.as_str()?.to_string(),
                                start_s: word.get("start")?.as_f64()?,
                                end_s: word.get("end")?.as_f64()?,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Segment {
                start_s: number("start").unwrap_or(0.0),
                end_s: number("end").unwrap_or(0.0),
                text: segment
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string(),
                words,
            }
        })
        .filter(|segment| !segment.text.is_empty())
        .collect()
}

/// The service refused this block: the router moved to the local engine and will ask the service
/// again once the pause has passed.
#[derive(Debug, Clone)]
pub struct Fallback {
    pub model: String,
    pub reason: String,
}

/// What the seam answers. Every field says what actually happened, not what was requested.
#[derive(Debug)]
pub struct Decoded {
    pub text: String,
    pub segments: Vec<Segment>,
    pub model: String,
    pub language: Option<String>,
    pub timings: Timings,
    pub prompt_applied: bool,
    pub dropped: Option<DropReason>,
    pub fallback: Option<Fallback>,
}

impl Decoded {
    fn from_chunk_text(
        text: live::ChunkText,
        segments: Vec<Segment>,
        engine: &AdapterRef<'_>,
        prompt_applied: bool,
    ) -> Self {
        let (text, dropped) = match text {
            live::ChunkText::Text(text) => (text, None),
            live::ChunkText::Invented(text) => (text, Some(DropReason::Invented)),
            live::ChunkText::Empty => (String::new(), Some(DropReason::Empty)),
        };
        // A dropped text carries no segments: the note must not receive what the guard threw away.
        let segments = if dropped.is_some() {
            Vec::new()
        } else {
            segments
        };
        Self {
            text,
            segments,
            model: engine.model.to_string(),
            language: engine.language.map(str::to_string),
            timings: engine.capabilities.timings,
            prompt_applied,
            dropped,
            fallback: None,
        }
    }
}

/// Typed refusals, so callers choose the wording instead of parsing a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// No engine can run this block: nothing is configured, or the model is not installed.
    NoModel,
    /// The only engine the caller allowed is not available right now.
    Unavailable,
    /// An engine was there and failed.
    Failed,
    /// The caller's stop flag was already set when the block arrived.
    Cancelled,
}

#[derive(Debug)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// An engine behind the seam: what it can do, and how to recognise one block.
pub trait Adapter {
    fn capabilities(&self) -> Capabilities;
    fn model(&self) -> &str;
    fn decode(&mut self, audio: &Audio, ask: &Ask, cancel: &AtomicBool) -> Result<Decoded>;
}

/// Small view of an adapter used while building a [`Decoded`], so the three adapters do not repeat
/// the same six fields.
struct AdapterRef<'a> {
    model: &'a str,
    language: Option<&'a str>,
    capabilities: Capabilities,
}

/// The resident service on asr-host: WAV bytes over HTTP, text back, no timings by design.
pub struct ServiceAdapter {
    service: Service,
}

impl ServiceAdapter {
    pub fn new(service: Service) -> Self {
        Self { service }
    }
}

impl Adapter for ServiceAdapter {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            timings: Timings::None,
            prompt: true,
            language: true,
            streaming: false,
        }
    }

    fn model(&self) -> &str {
        &self.service.model
    }

    fn decode(&mut self, audio: &Audio, ask: &Ask, cancel: &AtomicBool) -> Result<Decoded> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::new(ErrorKind::Cancelled, "остановлено оператором"));
        }
        let wav = live::chunk_wav(&audio.samples, audio.sample_rate)
            .map_err(|error| Error::new(ErrorKind::Failed, error.to_string()))?;
        let text = self
            .service
            .transcribe_with_timeout(&wav, ask.language, ask.terms, ask.timeout)
            .map_err(|error| Error::new(ErrorKind::Failed, error.to_string()))?;
        let seen = AdapterRef {
            model: &self.service.model,
            language: spoken_language(ask.language),
            capabilities: self.capabilities(),
        };
        let text = live::guard_text(&text, audio.duration_s());
        let segments = match &text {
            live::ChunkText::Text(text) => {
                vec![Segment::whole_block(text, audio.duration_s())]
            }
            _ => Vec::new(),
        };
        Ok(Decoded::from_chunk_text(
            text,
            segments,
            &seen,
            ask.terms.is_some_and(|terms| !terms.trim().is_empty()),
        ))
    }
}

impl Adapter for LocalEngine {
    fn capabilities(&self) -> Capabilities {
        match self {
            // GigaAM takes neither a language hint nor a prompt, and has no timings at all.
            LocalEngine::Giga(_) => Capabilities {
                timings: Timings::None,
                prompt: false,
                language: false,
                streaming: false,
            },
            // whisper can derive word timings from its tokens, but this adapter answers with plain
            // chunk text — declaring `Words` here would promise what `Decoded` cannot carry.
            LocalEngine::GigaMl(_) => Capabilities {
                timings: Timings::None,
                prompt: false,
                language: false,
                streaming: false,
            },
            LocalEngine::Whisper(_) => Capabilities {
                timings: Timings::None,
                prompt: false,
                language: true,
                streaming: false,
            },
        }
    }

    fn model(&self) -> &str {
        match self {
            // The artifact keeps the names the notes already carry: a run must not rename the model
            // it used, or every note from before the seam looks like a different engine.
            LocalEngine::Giga(_) => "gigaam-v4",
            LocalEngine::GigaMl(_) => crate::asr_gigaam_ml::ENGINE_NAME,
            LocalEngine::Whisper(engine) => engine.model_name(),
        }
    }

    fn decode(&mut self, audio: &Audio, ask: &Ask, cancel: &AtomicBool) -> Result<Decoded> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::new(ErrorKind::Cancelled, "остановлено оператором"));
        }
        let (text, segments) = self
            .decode_block(&audio.samples, audio.sample_rate)
            .map_err(|error| Error::new(ErrorKind::Failed, error.to_string()))?;
        let seen = AdapterRef {
            model: self.model(),
            language: match self {
                LocalEngine::Whisper(_) => spoken_language(ask.language),
                LocalEngine::Giga(_) | LocalEngine::GigaMl(_) => Some("ru"),
            },
            capabilities: self.capabilities(),
        };
        // Terms reach the local engine when it is loaded (hotwords), not through the request, so
        // this adapter never claims the prompt was applied here.
        Ok(Decoded::from_chunk_text(text, segments, &seen, false))
    }
}

/// Which engines a caller allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// The service while it is due, the local engine when it is not.
    Auto,
    /// Only the service: an explicit `--asr service` must not silently become whisper.
    ServiceOnly,
    /// Only the local engine.
    LocalOnly,
}

/// The local engine, ready or not yet loaded. Loading costs seconds and gigabytes, and a healthy
/// service makes that pointless — but a machine without a service must still fail at start, not on
/// the first spoken word.
pub enum Local {
    Ready(Box<dyn Adapter>),
    Lazy(Box<dyn FnOnce() -> anyhow::Result<Box<dyn Adapter>>>),
}

/// The seam. Owns the adapters, the order and the pause after a service failure.
pub struct Router {
    service: Option<Box<dyn Adapter>>,
    local: Option<Local>,
    policy: Policy,
    down_since: Option<Instant>,
    retry_after: Duration,
}

impl Router {
    pub fn new(service: Option<Box<dyn Adapter>>, local: Option<Local>, policy: Policy) -> Self {
        Self {
            service,
            local,
            policy,
            down_since: None,
            retry_after: asr_service::RETRY_AFTER,
        }
    }

    /// Shorten the pause between service retries. Only tests need this.
    pub fn with_retry_after(mut self, pause: Duration) -> Self {
        self.retry_after = pause;
        self
    }

    /// Recognise one block. The service comes first while it is due; the local engine answers
    /// otherwise, and says in [`Decoded::fallback`] why it did.
    pub fn decode(&mut self, audio: &Audio, ask: &Ask, cancel: &AtomicBool) -> Result<Decoded> {
        if cancel.load(Ordering::SeqCst) {
            return Err(Error::new(ErrorKind::Cancelled, "остановлено оператором"));
        }
        let mut fallback = None;
        let due = self.service_due();
        if self.policy != Policy::LocalOnly {
            match self.service.as_mut() {
                Some(service) if due => match service.decode(audio, ask, cancel) {
                    Ok(decoded) => {
                        self.down_since = None;
                        return Ok(decoded);
                    }
                    Err(error) => {
                        self.down_since = Some(Instant::now());
                        fallback = Some(Fallback {
                            model: service.model().to_string(),
                            reason: error.message,
                        });
                    }
                },
                Some(service) => {
                    fallback = Some(Fallback {
                        model: service.model().to_string(),
                        reason: "ждёт повтора после отказа".to_string(),
                    });
                }
                None => {}
            }
        }
        if self.policy == Policy::ServiceOnly {
            return Err(Error::new(
                ErrorKind::Unavailable,
                fallback
                    .map(|fallback| fallback.reason)
                    .unwrap_or_else(|| "сервис не настроен".to_string()),
            ));
        }
        let mut decoded = self.local_adapter()?.decode(audio, ask, cancel)?;
        decoded.fallback = fallback;
        Ok(decoded)
    }

    fn service_due(&self) -> bool {
        self.down_since
            .is_none_or(|at| at.elapsed() >= self.retry_after)
    }

    fn local_adapter(&mut self) -> Result<&mut Box<dyn Adapter>> {
        if self.local.is_none() {
            return Err(Error::new(
                ErrorKind::NoModel,
                "локальный движок не настроен: нужен сервис или установленная модель",
            ));
        }
        if matches!(self.local, Some(Local::Lazy(_))) {
            let Some(Local::Lazy(load)) = self.local.take() else {
                unreachable!("checked above")
            };
            let adapter =
                load().map_err(|error| Error::new(ErrorKind::NoModel, error.to_string()))?;
            self.local = Some(Local::Ready(adapter));
        }
        match self.local.as_mut() {
            Some(Local::Ready(adapter)) => Ok(adapter),
            _ => unreachable!("a lazy local was just replaced with a ready one"),
        }
    }
}

/// A spoken language for the receipt: `auto` and an empty string mean "detected, not chosen".
fn spoken_language(language: &str) -> Option<&str> {
    let language = language.trim();
    (!language.is_empty() && language != "auto").then_some(language)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    fn audio(seconds: f32) -> Audio {
        Audio {
            samples: vec![0.1; (RATE as f32 * seconds) as usize],
            sample_rate: RATE,
        }
    }

    fn ask() -> Ask<'static> {
        Ask::dictation("ru", None, Duration::from_secs(1))
    }

    /// An engine that answers with a fixed text, and counts its calls.
    struct Fake {
        text: String,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        fails: bool,
    }

    impl Fake {
        fn answering(text: &str) -> (Self, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
            let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            (
                Self {
                    text: text.to_string(),
                    calls: calls.clone(),
                    fails: false,
                },
                calls,
            )
        }

        fn failing(calls: std::sync::Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self {
                text: String::new(),
                calls,
                fails: true,
            }
        }
    }

    impl Adapter for Fake {
        fn capabilities(&self) -> Capabilities {
            Capabilities {
                timings: Timings::None,
                prompt: false,
                language: true,
                streaming: false,
            }
        }

        fn model(&self) -> &str {
            "fake"
        }

        fn decode(&mut self, _audio: &Audio, _ask: &Ask, cancel: &AtomicBool) -> Result<Decoded> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if cancel.load(Ordering::SeqCst) {
                return Err(Error::new(ErrorKind::Cancelled, "остановлено оператором"));
            }
            if self.fails {
                return Err(Error::new(ErrorKind::Failed, "сервис отказал"));
            }
            Ok(Decoded {
                text: self.text.clone(),
                segments: vec![Segment::whole_block(&self.text, 1.0)],
                model: "fake".into(),
                language: Some("ru".into()),
                timings: Timings::None,
                prompt_applied: false,
                dropped: None,
                fallback: None,
            })
        }
    }

    struct LocalStub {
        text: &'static str,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Adapter for LocalStub {
        fn capabilities(&self) -> Capabilities {
            Capabilities {
                timings: Timings::None,
                prompt: false,
                language: false,
                streaming: false,
            }
        }

        fn model(&self) -> &str {
            "stub"
        }

        fn decode(&mut self, _audio: &Audio, _ask: &Ask, _cancel: &AtomicBool) -> Result<Decoded> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Decoded {
                text: self.text.to_string(),
                segments: vec![Segment::whole_block(self.text, 1.0)],
                model: "stub".into(),
                language: Some("ru".into()),
                timings: Timings::None,
                prompt_applied: false,
                dropped: None,
                fallback: None,
            })
        }
    }

    fn ready_local(
        text: &'static str,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> Local {
        Local::Ready(Box::new(LocalStub { text, calls }))
    }

    fn stop() -> AtomicBool {
        AtomicBool::new(false)
    }

    #[test]
    fn a_healthy_service_answers_and_no_pause_is_remembered() {
        let (service, service_calls) = Fake::answering("сервис");
        let local_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut router = Router::new(
            Some(Box::new(service)),
            Some(ready_local("локально", local_calls.clone())),
            Policy::Auto,
        );
        let decoded = router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        assert_eq!(decoded.text, "сервис");
        assert!(decoded.fallback.is_none());
        assert_eq!(service_calls.load(Ordering::SeqCst), 1);
        assert_eq!(local_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_failed_service_hands_the_block_to_the_local_engine_and_names_the_fallback() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let local_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut router = Router::new(
            Some(Box::new(Fake::failing(calls.clone()))),
            Some(ready_local("локально", local_calls.clone())),
            Policy::Auto,
        );
        let decoded = router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        assert_eq!(decoded.text, "локально");
        assert_eq!(local_calls.load(Ordering::SeqCst), 1);
        let fallback = decoded
            .fallback
            .expect("the reason must travel with the answer");
        assert_eq!(fallback.model, "fake");
        assert!(fallback.reason.contains("сервис отказал"));
    }

    #[test]
    fn the_service_is_not_asked_again_until_the_pause_passes() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let local_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut router = Router::new(
            Some(Box::new(Fake::failing(calls.clone()))),
            Some(ready_local("локально", local_calls.clone())),
            Policy::Auto,
        )
        .with_retry_after(Duration::from_secs(3600));
        router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        let second = router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "one attempt, then a pause");
        assert_eq!(second.text, "локально");
        assert!(second.fallback.is_some(), "the pause is still a fallback");
    }

    #[test]
    fn after_the_pause_the_service_is_tried_again() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let local_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut router = Router::new(
            Some(Box::new(Fake::failing(calls.clone()))),
            Some(ready_local("локально", local_calls.clone())),
            Policy::Auto,
        )
        .with_retry_after(Duration::ZERO);
        router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "the pause expired at once");
    }

    #[test]
    fn an_explicit_service_choice_never_falls_back_to_a_local_engine() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let local_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut router = Router::new(
            Some(Box::new(Fake::failing(calls))),
            Some(ready_local("локально", local_calls.clone())),
            Policy::ServiceOnly,
        );
        let error = router
            .decode(&audio(1.0), &ask(), &stop())
            .expect_err("no silent whisper");
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert_eq!(local_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn nothing_configured_is_a_no_model_refusal_not_a_panic() {
        let mut router = Router::new(None, None, Policy::Auto);
        let error = router
            .decode(&audio(1.0), &ask(), &stop())
            .expect_err("nothing can answer");
        assert_eq!(error.kind, ErrorKind::NoModel);
    }

    #[test]
    fn a_stop_flag_set_before_the_block_refuses_without_calling_an_engine() {
        let (service, service_calls) = Fake::answering("сервис");
        let mut router = Router::new(Some(Box::new(service)), None, Policy::Auto);
        let cancel = AtomicBool::new(true);
        let error = router
            .decode(&audio(1.0), &ask(), &cancel)
            .expect_err("stopped");
        assert_eq!(error.kind, ErrorKind::Cancelled);
        assert_eq!(service_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_lazy_local_engine_is_loaded_once_on_the_first_fallback() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let loads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let local_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let loads_for_closure = loads.clone();
        let local_calls_for_closure = local_calls.clone();
        let mut router = Router::new(
            Some(Box::new(Fake::failing(calls))),
            Some(Local::Lazy(Box::new(move || {
                loads_for_closure.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(LocalStub {
                    text: "локально",
                    calls: local_calls_for_closure,
                }) as Box<dyn Adapter>)
            }))),
            Policy::Auto,
        )
        .with_retry_after(Duration::from_secs(3600));
        router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        router
            .decode(&audio(1.0), &ask(), &stop())
            .expect("decoded");
        assert_eq!(loads.load(Ordering::SeqCst), 1, "one model, two blocks");
        assert_eq!(local_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn segments_and_words_come_out_of_the_whisper_envelope() {
        let value = serde_json::json!({"segments": [
            {"start": 0.5, "end": 1.5, "text": " первая реплика ",
             "words": [{"word": "первая", "start": 0.5, "end": 0.9},
                       {"word": "реплика", "start": 0.9, "end": 1.5}]},
            {"start": 1.5, "end": 2.0, "text": "вторая"},
            {"start": 2.0, "end": 2.1, "text": "   "}
        ]});
        let segments = segments_from_value(&value);
        assert_eq!(segments.len(), 2, "an empty line is not a segment");
        assert_eq!(segments[0].text, "первая реплика");
        assert_eq!(segments[0].words.len(), 2);
        assert_eq!(segments[0].words[1].word, "реплика");
        assert!((segments[0].words[1].end_s - 1.5).abs() < 1e-9);
        assert!(
            segments[1].words.is_empty(),
            "no words means an empty vector"
        );
    }

    #[test]
    fn an_answer_without_segments_is_an_empty_list_not_a_panic() {
        assert!(segments_from_value(&serde_json::json!({"text": "строка"})).is_empty());
    }

    #[test]
    fn a_dropped_text_carries_no_segments_into_the_note() {
        let engine = AdapterRef {
            model: "fake",
            language: Some("ru"),
            capabilities: Capabilities {
                timings: Timings::None,
                prompt: false,
                language: true,
                streaming: false,
            },
        };
        let decoded = Decoded::from_chunk_text(
            live::ChunkText::Invented("Продолжение следует".into()),
            vec![Segment::whole_block("Продолжение следует", 15.0)],
            &engine,
            false,
        );
        assert_eq!(decoded.dropped, Some(DropReason::Invented));
        assert!(
            decoded.segments.is_empty(),
            "what the guard threw away must not reach the note"
        );
    }

    #[test]
    fn timings_are_ordered_so_a_richer_engine_satisfies_a_poorer_request() {
        assert!(Timings::Words >= Timings::Segments);
        assert!(Timings::Segments >= Timings::Segments);
        assert!(Timings::None < Timings::Segments);
    }

    #[test]
    fn an_auto_language_is_reported_as_detected_not_chosen() {
        assert_eq!(spoken_language("auto"), None);
        assert_eq!(spoken_language("  "), None);
        assert_eq!(spoken_language("ru"), Some("ru"));
    }
}
