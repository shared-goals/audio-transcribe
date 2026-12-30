//! Window for the audio-transcribe core: recording indicator, live text, stop with progress, log,
//! plus the import of a finished recording (transcription and, on request, diarization).
//!
//! The window owns no transcription: it drives the same capture, chunker and engine the CLI uses,
//! so text in the window and text in the terminal cannot drift apart. Every session loads its own
//! engine (about two seconds) — shortcut: one engine per session, move it to a long-lived worker
//! when start/stop becomes frequent.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use artifact::Artifact;
use audio_transcribe::asr::AsrParams;
use audio_transcribe::asr_whisper;
use audio_transcribe::pipeline::{self, PipelineConfig};
use audio_transcribe::stats::default_state_dir;
use audio_transcribe::{asr_router, audio::Audio};
use audio_transcribe::{attribution, live, source, view};
use live_session::{AsrDone, Counts, LiveSession, SessionReport, Sink};
use serde_json::json;
use session::{Session, Source};
use tauri::{Emitter, Manager};

mod artifact;
mod live_session;
mod record;
mod session;

#[derive(Clone, Default)]
struct Status {
    running: bool,
    processing: bool,
    chunks: usize,
    speech_s: f64,
    empty: usize,
    invented: usize,
    median_asr_s: f64,
    max_asr_s: f64,
    rtf: f64,
}

impl Status {
    fn json(&self) -> serde_json::Value {
        json!({
            "running": self.running,
            "processing": self.processing,
            "chunks": self.chunks,
            "speech_s": self.speech_s,
            "empty": self.empty,
            "invented": self.invented,
            "median_asr_s": self.median_asr_s,
            "max_asr_s": self.max_asr_s,
            "rtf": self.rtf,
        })
    }

    /// Fill the counters and the metrics from what the session measured.
    fn apply(&mut self, counts: Counts) {
        self.chunks = counts.chunks;
        self.empty = counts.empty;
        self.invented = counts.invented;
        self.speech_s = counts.speech_s;
        self.median_asr_s = counts.median_asr_s;
        self.max_asr_s = counts.max_asr_s;
        self.rtf = counts.rtf;
    }
}

/// The window's own live state: the counters it paints and the session that owns the gates.
///
/// Separate from `Library` on purpose: a test can build one without a Vault, a trash directory or
/// the real state dir, which is what the "every end gives the same state" test needs.
#[derive(Default)]
struct Live {
    status: Mutex<Status>,
    session: Mutex<Option<Arc<Session>>>,
}

struct Shared {
    live: Live,
    library: Library,
}

/// The status mutex outlives a session thread that dies: a panic while holding it would poison the
/// lock and make every later session die in the same place, so it is always taken through poison.
fn status_lock(live: &Live) -> MutexGuard<'_, Status> {
    live.status
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

fn session_lock(live: &Live) -> MutexGuard<'_, Option<Arc<Session>>> {
    live.session
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

/// The `state` event: the counters from `Status` and the place from the session.
///
/// `Status` carries no `session_dir`/`recorded_s` any more, and the window still needs both keys;
/// this is the only place that joins them, so the event cannot lose a field.
fn state_json(live: &Live) -> serde_json::Value {
    let counters = status_lock(live).json();
    let fields = session_lock(live)
        .as_ref()
        .map(|session| session.fields())
        .unwrap_or_else(|| json!({"session_dir": "", "recorded_s": 0.0}));
    join_state(counters, fields)
}

/// One `state` payload out of the two halves that know it.
fn join_state(mut counters: serde_json::Value, fields: serde_json::Value) -> serde_json::Value {
    if let Some(object) = counters.as_object_mut() {
        for key in ["session_dir", "recorded_s"] {
            let value = fields.get(key).cloned().unwrap_or_default();
            object.insert(key.into(), value);
        }
    }
    counters
}

/// "The session is over": the one path for a normal end, a "Стоп" and a panicked thread.
///
/// Clears the gates, drops the run flags, applies the receipt when there is one, and returns the
/// `state` the window has to see. Nothing else may clear `running`/`processing`.
fn session_ended(live: &Live, session: &Session, counts: Option<Counts>) -> serde_json::Value {
    session.end();
    // Taken before the cell is cleared: the last state must still name the place and the length.
    let fields = session.fields();
    *session_lock(live) = None;
    let counters = {
        let mut status = status_lock(live);
        status.running = false;
        status.processing = false;
        if let Some(counts) = counts {
            status.apply(counts);
        }
        status.json()
    };
    join_state(counters, fields)
}

/// What the window can show: note roots, audio roots and the media tokens it serves.
///
/// The Vault is one root among others, not a requirement: without `vault` in
/// `~/.audio-transcribe/window.json` the window still lists imports and live sessions.
struct Library {
    roots: Vec<view::Root>,
    audio_roots: Vec<std::path::PathBuf>,
    media: view::Media,
    vault: Option<std::path::PathBuf>,
    /// Where a delete or a re-import parks the artifact; injectable so tests stay out of the real one.
    trash: std::path::PathBuf,
}

#[derive(Default, serde::Deserialize)]
struct WindowConfig {
    vault: Option<std::path::PathBuf>,
    #[serde(default)]
    audio_roots: Vec<std::path::PathBuf>,
}

fn window_config() -> WindowConfig {
    let path = default_state_dir().join("window.json");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

impl Library {
    fn load() -> Self {
        let state = default_state_dir();
        let config = window_config();
        let mut roots = vec![
            view::Root {
                dir: state.join("imports"),
                source: view::Source::Import,
            },
            view::Root {
                dir: state.join("live"),
                source: view::Source::Live,
            },
        ];
        let vault = config.vault.map(|dir| expand_home(&dir.to_string_lossy()));
        if let Some(vault) = vault.as_ref() {
            roots.push(view::Root {
                dir: vault.join("meetings"),
                source: view::Source::Vault,
            });
        }
        let mut audio_roots: Vec<std::path::PathBuf> = config
            .audio_roots
            .iter()
            .map(|dir| expand_home(&dir.to_string_lossy()))
            .collect();
        audio_roots.push(expand_home(RECORDINGS_DIR));
        Self {
            roots,
            audio_roots,
            media: view::Media::default(),
            vault,
            trash: state.join("trash"),
        }
    }

    fn scan(&self) -> Vec<view::Entry> {
        view::discover(&self.roots, &self.audio_roots)
    }

    fn find(&self, stem: &str) -> Option<view::Entry> {
        self.scan().into_iter().find(|entry| entry.stem == stem)
    }
}

impl Library {
    fn library_json(&self) -> Vec<serde_json::Value> {
        self.scan().iter().map(view::Entry::to_json).collect()
    }

    fn actors_json(&self) -> Vec<serde_json::Value> {
        match self.vault.as_ref() {
            Some(vault) => view::list_actors(&vault.join("actors"))
                .into_iter()
                .map(|(slug, name)| json!({ "slug": slug, "name": name }))
                .collect(),
            None => Vec::new(),
        }
    }

    /// Segments as the window renders them: playback padding is computed here, not in JS.
    fn segments_json(opened: &view::OpenRecording) -> Vec<serde_json::Value> {
        opened
            .segments
            .iter()
            .map(|segment| {
                let length = match segment.source.as_deref() {
                    Some("система") => opened.system_duration_s.unwrap_or(opened.duration_s),
                    _ => opened.duration_s,
                };
                let (play_start, play_end) = view::play_window(segment, length);
                let playable = play_end - play_start > MIN_PLAYABLE_S;
                let mut value = segment.to_json();
                if let Some(object) = value.as_object_mut() {
                    object.insert("play_start".into(), json!(play_start));
                    object.insert("play_end".into(), json!(play_end));
                    object.insert("playable".into(), json!(playable));
                }
                value
            })
            .collect()
    }

    /// What the window needs to know about its own workspace before it renders anything.
    fn info_json(&self) -> serde_json::Value {
        json!({
            "vault": self.vault.as_ref().map(|dir| dir.display().to_string()),
            "recordings_dir": RECORDINGS_DIR,
        })
    }

    /// Move one recording's artifact into `~/.audio-transcribe/trash/`, never delete it outright.
    ///
    /// A session directory moves whole — and a session's recording lives inside it, so it goes too.
    /// A note moves with its `.audio-data` and `.attribution` while the audio file it points at stays
    /// where it was: for an import the recording is not ours to touch, for a session it is.
    fn delete_recording(&self, stem: &str) -> Result<serde_json::Value, String> {
        let entry = self
            .find(stem)
            .ok_or_else(|| format!("запись {stem} не найдена"))?;
        if entry.source == view::Source::Vault {
            return Err(
                "встреча лежит в Vault: удалять её здесь нельзя, канон живёт в Vault".into(),
            );
        }
        let artifact = Artifact::of(&entry);
        artifact
            .park(&self.trash, "")?
            .ok_or_else(|| artifact.no_artifacts())
    }

    /// Copy one recording's artifact into the Vault, so the note reaches the canonical store.
    ///
    /// The import road writes to `~/.audio-transcribe/imports/` and stays fully offline; this is the
    /// explicit second step the operator takes when the recording belongs in the Vault.
    fn send_to_vault(&self, stem: &str) -> Result<serde_json::Value, String> {
        let vault = self
            .vault
            .as_ref()
            .ok_or("Vault не настроен: укажите его в ~/.audio-transcribe/window.json")?;
        let entry = self
            .find(stem)
            .ok_or_else(|| format!("запись {stem} не найдена"))?;
        if entry.source == view::Source::Vault {
            return Err("запись уже лежит в Vault".into());
        }
        Artifact::of(&entry).into_vault(vault, &self.trash)
    }

    fn open_json(&self, stem: &str) -> Result<serde_json::Value, String> {
        let entry = self
            .find(stem)
            .ok_or_else(|| format!("запись {stem} не найдена"))?;
        let opened = view::open(&entry).map_err(|error| error.to_string())?;
        let audio_file = entry.audio_path.clone();
        let audio_url = audio_file
            .as_ref()
            .map(|path| format!("media://localhost/{}", self.media.register(path.clone())));
        // The tap has its own file: a reply is played from the track it was recognised from.
        let system_url = entry
            .system_path
            .as_ref()
            .map(|path| format!("media://localhost/{}", self.media.register(path.clone())));
        let transcript_end_s = opened
            .segments
            .iter()
            .fold(0.0_f64, |end, segment| end.max(segment.end));
        Ok(json!({
            "entry": opened.entry.to_json(),
            "segments": Self::segments_json(&opened),
            "audio_url": audio_url,
            // The operator needs to know which file is playing, not only its name in the list.
            "audio_path": audio_file.map(|path| path.display().to_string()),
            // A reply is played from the file it was recognised from: the tap keeps its own here.
            "system_path": entry.system_path.as_ref().map(|path| path.display().to_string()),
            "system_url": system_url,
            "note_path": entry.note_path.display().to_string(),
            "duration_s": opened.duration_s,
            // A recording can end before the transcript does; the header says so instead of
            // showing two numbers that look like a bug.
            "transcript_end_s": (transcript_end_s > opened.duration_s + 0.5).then_some(transcript_end_s),
            "attribution_version": opened.attribution_version,
        }))
    }

    fn correct_json(&self, request: &CorrectRequest) -> Result<serde_json::Value, String> {
        let entry = self
            .find(&request.stem)
            .ok_or_else(|| format!("запись {} не найдена", request.stem))?;
        let opened = view::open(&entry).map_err(|error| error.to_string())?;
        let (index, scope) = match &request.scope {
            CorrectScope::Segment { index } => (*index, attribution::Scope::segment(*index as i64)),
            CorrectScope::Cluster { start, end } => (
                opened
                    .segments
                    .iter()
                    .position(|line| (line.start - start).abs() < 0.05)
                    .ok_or_else(|| format!("нет реплики, начинающейся с {start:.2} с"))?,
                attribution::Scope::cluster(Some(*start), Some(*end))
                    .map_err(|error| error.to_string())?,
            ),
        };
        let segment = opened
            .segments
            .get(index)
            .ok_or_else(|| format!("нет реплики {index}"))?;
        let speaker = request
            .speaker
            .clone()
            .unwrap_or_else(|| segment.speaker.clone());
        if speaker.trim().is_empty() {
            return Err("у реплики нет машинного спикера: правка некуда применить".into());
        }
        let applied = attribution::apply_correction(
            &entry.note_path,
            &scope,
            &speaker,
            request.label.as_deref(),
            None,
            "окно",
            "правка спикера из окна",
            request.base_version,
            None,
            None,
        )
        .map_err(|error| error.to_string())?;
        let reopened = view::open(&entry).map_err(|error| error.to_string())?;
        Ok(json!({
            "note_path": entry.note_path.display().to_string(),
            "version": applied.version.version,
            "segments": Self::segments_json(&reopened),
            "attribution_version": reopened.attribution_version,
        }))
    }
}

/// Every recording the window knows about, newest first.
/// Stop the running import at its next checkpoint.
#[tauri::command]
fn cancel_import() {
    audio_transcribe::pipeline::cancel();
}

#[tauri::command]
fn library(shared: tauri::State<'_, Arc<Shared>>) -> Vec<serde_json::Value> {
    shared.library.library_json()
}

/// The window's workspace: whether a Vault is configured and where recordings are looked for.
#[tauri::command]
fn window_info(shared: tauri::State<'_, Arc<Shared>>) -> serde_json::Value {
    shared.library.info_json()
}

/// Move one recording's artifact into the window's trash.
#[tauri::command(async)]
fn delete_recording(
    stem: String,
    shared: tauri::State<'_, Arc<Shared>>,
) -> Result<serde_json::Value, String> {
    shared.library.delete_recording(&stem)
}

/// Copy one recording into the Vault; the import road itself stays offline and local.
#[tauri::command]
fn send_to_vault(
    stem: String,
    shared: tauri::State<'_, Arc<Shared>>,
) -> Result<serde_json::Value, String> {
    shared.library.send_to_vault(&stem)
}

/// Speaker cards from the Vault; an empty list when no Vault is configured.
#[tauri::command]
fn actors(shared: tauri::State<'_, Arc<Shared>>) -> Vec<serde_json::Value> {
    shared.library.actors_json()
}

/// One recording with segments, playback windows and the URL the player loads.
#[tauri::command]
fn open(stem: String, shared: tauri::State<'_, Arc<Shared>>) -> Result<serde_json::Value, String> {
    shared.library.open_json(&stem)
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum CorrectScope {
    /// One reply, by its position in the list.
    Segment { index: usize },
    /// Every reply whose route touches this interval: the segment's own start and end.
    Cluster { start: f64, end: f64 },
}

#[derive(serde::Deserialize)]
struct CorrectRequest {
    stem: String,
    scope: CorrectScope,
    /// `SPEAKER_01`; when absent the reply's own cluster is used.
    speaker: Option<String>,
    /// `[[actors/…|Имя]]` or plain text; the note keeps it as the display label.
    label: Option<String>,
    /// The version the window saw; stale versions are refused instead of overwritten.
    #[serde(default)]
    base_version: Option<i64>,
}

/// Append a versioned speaker correction and return the re-read segments.
#[tauri::command]
fn correct(
    request: CorrectRequest,
    shared: tauri::State<'_, Arc<Shared>>,
) -> Result<serde_json::Value, String> {
    shared.library.correct_json(&request)
}

#[tauri::command]
fn status(shared: tauri::State<'_, Arc<Shared>>) -> serde_json::Value {
    state_json(&shared.live)
}

/// The canon `finish` wrote next to the draft, on the same timeline as `chunks.jsonl`.
#[tauri::command]
fn canon(session_dir: String) -> Result<Vec<serde_json::Value>, String> {
    Artifact::session(std::path::Path::new(&session_dir)).canon()
}

#[tauri::command]
fn start(
    app: tauri::AppHandle,
    shared: tauri::State<'_, Arc<Shared>>,
    mic: Option<bool>,
    system: Option<bool>,
    language: Option<String>,
    asr: Option<String>,
) -> Result<(), String> {
    let sources = Sources {
        mic: mic.unwrap_or(true),
        system: system.unwrap_or(false),
        language: language
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| "ru".into()),
        asr: AsrChoice::parse(asr.as_deref()),
    };
    {
        let mut status = status_lock(&shared.live);
        if status.running || status.processing {
            return Err("запись уже идёт".into());
        }
        *status = Status {
            running: true,
            ..Status::default()
        };
    }
    // Both captures are opened on every session (`run_session`), and the session starts with both
    // of them `Opening`: the ticks decide what feeds the note, never what gets opened (#80).
    let session = Session::new(sources.mic, sources.system, sources.language.clone());
    *session_lock(&shared.live) = Some(session.clone());
    // Answer the click before the model loads: the operator must see that recording started.
    let state = state_json(&shared.live);
    let _ = app.emit("state", state);
    let shared = shared.inner().clone();
    std::thread::spawn(move || {
        // A dead session thread used to leave the window saying "recording" with no way back, and no
        // trace anywhere: an app opened by launchd throws stderr away (#60).
        let session_app = app.clone();
        let session_shared = shared.clone();
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
            run_session(session_app, session_shared, sources, session.clone())
        })) {
            session_crashed(&app, &shared, &session, &payload);
        }
    });
    Ok(())
}

/// Say what killed the session thread and put the window back to "готово".
///
/// The payload is the panic message; the raw session directory stays on disk, unfinished — losing the
/// flags was worse, because the operator could not even start a new session.
fn session_crashed(
    app: &tauri::AppHandle,
    shared: &Arc<Shared>,
    session: &Session,
    payload: &(dyn std::any::Any + Send),
) {
    let reason = payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| {
            "причина неизвестна, подробности в ~/.audio-transcribe/panic.log".into()
        });
    let line = format!("сеанс оборвался: {reason}");
    let _ = app.emit("log", line.clone());
    let _ = app.emit("notice", json!({"text": line.clone()}));
    let state = session_ended(&shared.live, session, None);
    let _ = app.emit("state", state.clone());
    let _ = app.emit("done", state);
}

/// Turn one source on or off without restarting the session.
///
/// The capture itself is opened when the session starts; this decides whether its frames reach the
/// chunker and the note. A source that was never opened cannot be conjured mid-session, so the
/// answer says so instead of pretending.
#[tauri::command]
fn set_source(
    app: tauri::AppHandle,
    shared: tauri::State<'_, Arc<Shared>>,
    source: String,
    on: bool,
) -> Result<(), String> {
    let session = session_lock(&shared.live).clone();
    match session::switch(session.as_deref(), &source, on) {
        Ok(source) => {
            let _ = app.emit(
                "log",
                format!(
                    "{}: {}",
                    source.label(),
                    if on {
                        "включён"
                    } else {
                        "выключен"
                    }
                ),
            );
            Ok(())
        }
        // The banner shows this text now: the window has no wording of its own any more.
        Err(message) => {
            let _ = app.emit("log", message.clone());
            Err(message)
        }
    }
}

#[tauri::command]
fn stop(shared: tauri::State<'_, Arc<Shared>>) {
    // "Stop" stops recording, not processing: the open utterance is finished first. Nothing is
    // emitted here — the end of the session is the one place that reports the final state (Q3).
    if let Some(session) = session_lock(&shared.live).clone() {
        session.stop_token().store(true, Ordering::SeqCst);
    }
}

/// What is left of a run, from the share it has already covered.
///
/// The share is a fraction of the whole run, so `elapsed / share` is the whole run and the rest is
/// what remains. Below a couple of percent the share is noise and the answer is "unknown" (0).
fn eta_seconds(elapsed: f64, fraction: f64) -> f64 {
    // The denoise band is 0.02..0.05 of the run, so an estimate there is off by an order of
    // magnitude: it appears only once the ASR share (0.05 and up) is being reported.
    if fraction < 0.05 {
        return 0.0;
    }
    (elapsed / fraction - elapsed).max(0.0)
}

/// Where the recognition runs, as the window's selector says.
#[derive(Debug, Clone, Copy, PartialEq)]
enum AsrChoice {
    /// Measured default: the resident service first for dictation, GigaAM for a file.
    Auto,
    /// Only the resident service on `asr-host`.
    Service,
    /// Only the local GigaAM-v4 ONNX export.
    Giga,
    /// Only the local whisper.cpp weights.
    Whisper,
}

impl AsrChoice {
    fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("service") => Self::Service,
            Some("gigaam") => Self::Giga,
            Some("whisper") => Self::Whisper,
            _ => Self::Auto,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "авто",
            Self::Service => "сервис",
            Self::Giga => "GigaAM-v4",
            Self::Whisper => "whisper.cpp",
        }
    }
}

/// Which sources a session records: the microphone, the system tap, or both.
struct Sources {
    mic: bool,
    system: bool,
    /// `ru`, `en`, or `auto` for whisper's own detection.
    language: String,
    /// Where the live dictation runs its ASR.
    asr: AsrChoice,
}

fn run_session(
    app: tauri::AppHandle,
    shared: Arc<Shared>,
    sources: Sources,
    session: Arc<Session>,
) {
    let log = |line: String| {
        let _ = app.emit("log", line);
    };
    let stop = session.stop_token();
    // One clock for the session, started before any capture opens: a tap that delivers before the
    // session directory exists is padded from here, not dropped — a «только система» session with a
    // microphone that never answers used to lose its first seconds silently (#75).
    let clock = source::Clock::new();
    clock.start();

    // The system track is a separate Core Audio tap (#36), recorded and transcribed: its frames are
    // one more track of the session. Buffers land on the session clock, so a pause in playback
    // becomes silence instead of shifting the track left (#36 measured 28.82 s against 29.01 s that
    // way).
    let mut system_track: Option<audio_transcribe::capture_system::SystemCapture> = None;
    let mut system_frames: Option<mpsc::Receiver<source::Frame>> = None;
    // The tap is opened even when «система» is unticked: the operator can tick it mid-session, and a
    // Core Audio tap that already runs costs nothing, while a source that cannot be switched on is
    // exactly the complaint we are fixing (#57). Gating decides whether its audio reaches the note.
    let want_tap = sources.system || sources.mic;
    if want_tap {
        match source::system_tap(clock.clone(), sources.mic) {
            Ok((frames, capture)) => {
                log(format!(
                    "системная дорожка готова: {} Гц, {} канал(ов){}",
                    capture.native_rate,
                    capture.native_channels,
                    if sources.system {
                        ""
                    } else {
                        " (выключена, включится галочкой)"
                    }
                ));
                session.opened(Source::System);
                watch_tap(&app, capture.stats_handle(), stop.clone());
                system_frames = Some(frames);
                system_track = Some(capture);
            }
            Err(error) => {
                session.failed(Source::System);
                log(format!(
                    "системная дорожка не открылась ({error}); если это разрешение — включите «Аудио-захват» в настройках и начните запись заново"
                ))
            }
        }
    }
    // The priority the core settled on (#8): the resident service first, the local engine only as
    // the fallback. Loading large-v3 locally costs two seconds and 2.3 GB that a healthy service
    // makes pointless.
    let model = "large-v3";
    let terms_prompt = AsrParams::prompt_from_terms(&asr_whisper::load_terms(None));
    let mut params = match AsrParams::for_model(model, terms_prompt.clone()) {
        Ok(params) => params,
        Err(error) => {
            log(format!("параметры ASR не собрались: {error}"));
            finish_session(
                &app,
                &shared,
                None,
                &session,
                &SessionReport::default(),
                0.0,
            );
            return;
        }
    };
    // The operator picks the language; "auto" leaves the detection to whisper.cpp.
    params.language = sources.language.clone();
    let service = match sources.asr {
        AsrChoice::Giga | AsrChoice::Whisper => None,
        AsrChoice::Auto | AsrChoice::Service => {
            audio_transcribe::asr_service::Service::from_bb_config()
        }
    };
    log(format!("распознавание: {}", sources.asr.label()));
    match &service {
        Some(service) => log(format!(
            "ASR через сервис {} (локальный движок — запас)",
            service.url
        )),
        None => log("сервис не настроен: работаю локальным движком".into()),
    }
    log(format!("язык распознавания: {}", params.language));

    // Decoding used to run inside the capture loop, so every chunk froze the levels and the file
    // writing for as long as the model needed — thirteen seconds locally. The worker owns the ASR
    // state and answers with the text; capture keeps draining frames while it thinks.
    let (work_tx, work_rx) = mpsc::channel::<AsrWork>();
    let (done_tx, done_rx) = mpsc::channel::<AsrDone>();
    {
        let app = app.clone();
        let asr = sources.asr;
        // The worker is cancelled by the end of the session, not by «Стоп»: stopping the recording
        // must not throw away the tail it just flushed (#79).
        let worker_abandon = session.abandon_token();
        std::thread::spawn(move || {
            asr_worker(
                app,
                WorkerConfig {
                    model,
                    asr,
                    params,
                    terms_prompt,
                    service,
                },
                work_rx,
                done_tx,
                worker_abandon,
            )
        });
    }
    // The session keeps the draft and the counters; the window only hears what it says through
    // these closures, so no Tauri handle reaches the session's own rules.
    let mut live = LiveSession::new();
    let mut sink_log = |line: String| {
        let _ = app.emit("log", line);
    };
    let mut sink_state = |counts: Counts| {
        status_lock(&shared.live).apply(counts);
        let _ = app.emit("state", state_json(&shared.live));
    };
    let mut sink_chunk = |event: serde_json::Value| {
        let _ = app.emit("chunk", event);
    };
    let mut sink_language = |text: &str| {
        if let Some(hint) = session.language_hint(text) {
            let _ = app.emit("language", json!({"hint": hint}));
        }
    };

    if !sources.mic {
        // Recording without a microphone records the system tap *and* transcribes it: the tap hands
        // over the same 0.1 s frames at 16 kHz that the microphone path feeds the chunker.
        match system_track.as_ref() {
            Some(capture) => log(format!(
                "микрофон выключен: пишу и распознаю системную дорожку ({} Гц, {} канал(ов))",
                capture.native_rate, capture.native_channels
            )),
            None => {
                log("ни микрофона, ни системного звука: записывать нечего".into());
                finish_session(
                    &app,
                    &shared,
                    None,
                    &session,
                    &SessionReport::default(),
                    0.0,
                );
                return;
            }
        }
    }
    let mut mic_frames: Option<mpsc::Receiver<source::Frame>> = None;
    {
        let (info_tx, info_rx) =
            mpsc::channel::<Result<(mpsc::Receiver<source::Frame>, u32), String>>();
        // The stream belongs to the thread that opened it; frames travel over the channel.
        let capture_stop = stop.clone();
        let capture_session = session.clone();
        let capture_app = app.clone();
        let capture_clock = clock.clone();
        std::thread::spawn(
            move || match source::microphone(capture_clock, capture_stop.clone()) {
                Ok((frames, capture)) => {
                    // Origin of the timebase: no frame is queued before this answer, so the tick for a
                    // capture on its way lands on the first real one.
                    capture_session.opened(Source::Mic);
                    // The device rate is a log line now: the adapter hands over 16 kHz frames already.
                    let _ = info_tx.send(Ok((frames, capture.sample_rate)));
                    while !capture_stop.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
                Err(error) => {
                    capture_session.failed(Source::Mic);
                    // Nothing else tells the window why a tick for the microphone will be refused.
                    let _ = capture_app.emit("log", format!("микрофон не открылся: {error}"));
                    let _ = info_tx.send(Err(format!("захват не открылся: {error}")));
                }
            },
        );

        // The microphone is opened on every session, ticked or not, exactly like the tap above: the
        // operator starts a recording and decides later which track feeds the note (#80). The answer
        // is still needed first — the frames come with it, and whether the microphone exists at all
        // is what a tick has to be told.
        match info_rx.recv_timeout(Duration::from_secs(15)) {
            Ok(Ok((frames, rate))) => {
                log(format!(
                    "запись пошла, частота устройства {rate} Гц, качаю модель…"
                ));
                mic_frames = Some(frames);
            }
            // The microphone is the track that writes `audio.wav` only when it was ticked at the
            // start; without it that session has nothing to write, and it ends as before. A system
            // session keeps recording: only the microphone's own tick refuses from now on.
            Ok(Err(error)) if sources.mic => {
                log(error);
                finish_session(
                    &app,
                    &shared,
                    None,
                    &session,
                    &SessionReport::default(),
                    0.0,
                );
                return;
            }
            Ok(Err(error)) => log(format!("{error}: дорожка недоступна в этом сеансе")),
            Err(_) if sources.mic => {
                log("захват не ответил за 15 с".into());
                // The thread behind this channel may still open the device: stop it, or the
                // microphone stays open while the window says "готово".
                finish_session(
                    &app,
                    &shared,
                    None,
                    &session,
                    &SessionReport::default(),
                    0.0,
                );
                return;
            }
            Err(_) => {
                session.failed(Source::Mic);
                log("микрофон не ответил за 15 с: дорожка недоступна в этом сеансе".into());
            }
        }
    }
    // Which track writes `audio.wav` is decided by the ticks of the start, not by which captures
    // opened: both are open on every session now (#80), and a «только система» session must still
    // write the tap into `audio.wav`. Both tracks hand over 16 kHz frames on the session clock, so
    // the file has one rate whatever the device offers (#75).
    let two_track = sources.mic;
    let mut files = open_session(&app, &shared, &session);
    let mut tracks: Vec<record::Track> = Vec::new();
    if let Some(frames) = mic_frames {
        tracks.push(record::Track {
            name: "микрофон",
            event_source: "mic",
            frames,
            live: session.gate(Source::Mic),
            // The microphone writes `audio.wav` only when it was ticked at the start; opened for a
            // late tick, it feeds the note and nothing else (its audio has no file of its own yet).
            writes: sources.mic,
            pending_speech: true,
        });
    }
    if let Some(frames) = system_frames.take() {
        tracks.push(record::Track {
            name: "система",
            event_source: "system",
            frames,
            live: session.gate(Source::System),
            // A system-only session writes audio.wav from the tap; a two-track one writes the
            // microphone and keeps the tap for `system.wav`.
            writes: !two_track,
            pending_speech: false,
        });
    }

    // One loop for every configuration: the window decides nothing about the order of frames, the
    // tail or the meter, so the two recording modes cannot drift apart again.
    let transcript_s = {
        let mut log_hook = |line: String| {
            let _ = app.emit("log", line);
        };
        let mut level_hook = |source: &str, db: f64, pending: Option<f64>| {
            emit_level(&app, source, db, pending);
        };
        let mut hand_hook = |chunk: live::Chunk, source: &'static str| {
            hand(&app, &work_tx, Some(chunk), source);
        };
        let mut absorb_hook = |session: &mut Option<live::SessionFiles>| {
            let mut sink = Sink {
                log: &mut sink_log,
                state: &mut sink_state,
                chunk: &mut sink_chunk,
                language_mismatch: &mut sink_language,
            };
            live.drain_ready(&done_rx, session, &mut sink);
        };
        let mut stop_hook = |session: &mut Option<live::SessionFiles>| {
            let Some(mut capture) = system_track.take() else {
                return;
            };
            // Only a two-track session keeps the tap: that file is what the window plays a system
            // reply from. A system-only session already wrote every frame to audio.wav.
            let timeline = two_track.then(|| capture.timeline.clone());
            capture.stop();
            let Some(timeline) = timeline else {
                return;
            };
            let samples = timeline
                .lock()
                .map(|mut track| track.take())
                .unwrap_or_default();
            if let Some(files) = session.as_ref() {
                match live::write_system_track(files.dir(), samples) {
                    Ok((seconds, peak)) => {
                        let _ = app.emit(
                            "log",
                            format!(
                                "системная дорожка сохранена: {seconds:.2} с на шкале сеанса, пик {peak:.3}"
                            ),
                        );
                    }
                    Err(error) => {
                        let _ = app.emit("log", format!("системная дорожка не сохранена: {error}"));
                    }
                }
            }
        };
        let mut hooks = record::Hooks {
            log: &mut log_hook,
            level: &mut level_hook,
            hand: &mut hand_hook,
            absorb: &mut absorb_hook,
            stop_captures: &mut stop_hook,
        };
        record::run(tracks, &mut files, &stop, &mut hooks)
    };
    // The hook above borrows the sender; the worker exits only once every clone is gone.
    drop(work_tx);
    let mut sink = Sink {
        log: &mut sink_log,
        state: &mut sink_state,
        chunk: &mut sink_chunk,
        language_mismatch: &mut sink_language,
    };
    live.drain_all(&done_rx, &mut files, &mut sink);
    let report = live.report();
    finish_session(&app, &shared, files.take(), &session, &report, transcript_s);
}

/// Report one frame's level; the microphone also says how much speech the chunker still holds.
fn emit_level(app: &tauri::AppHandle, source: &str, db: f64, pending_s: Option<f64>) {
    let mut event = json!({"source": source, "db": db});
    if let Some(pending) = pending_s {
        event["pending_s"] = json!(pending);
    }
    let _ = app.emit("level", event);
}

/// Report every five seconds how the tap is doing: a flat meter cannot tell "quiet" from "no audio",
/// and only the tap's own counters separate them.
fn watch_tap(
    app: &tauri::AppHandle,
    probe: Arc<dyn Fn() -> audio_transcribe::capture_system::TapStats + Send + Sync>,
    stop: Arc<AtomicBool>,
) {
    let app = app.clone();
    std::thread::spawn(move || {
        let mut last = 0_u64;
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_secs(5));
            let stats = probe();
            let peak = if stats.peak > 0.0 {
                20.0 * (stats.peak as f64).log10()
            } else {
                -120.0
            };
            if stats.buffers == last {
                // Silence in the tap is either a pause in playback or a tap that never delivered;
                // only the running total tells them apart, so the window says which it is instead of
                // calling every pause a broken source (#58 asked for these counters).
                let verdict = if stats.buffers == 0 {
                    "звук не приходит"
                } else {
                    "пауза воспроизведения или тишина"
                };
                let _ = app.emit(
                    "log",
                    format!(
                        "система: за 5 с ни одного буфера (всего {} буферов, пик {peak:.1} dBFS) — {verdict}",
                        stats.buffers
                    ),
                );
            } else {
                let _ = app.emit(
                    "log",
                    format!(
                        "система: {} буферов (+{}), сэмплов {}, пик {peak:.1} dBFS",
                        stats.buffers,
                        stats.buffers - last,
                        stats.samples
                    ),
                );
            }
            last = stats.buffers;
        }
    });
}

/// Open the session directory and report it; both recording modes spell this the same way.
fn open_session(
    app: &tauri::AppHandle,
    _shared: &Arc<Shared>,
    session: &Session,
) -> Option<live::SessionFiles> {
    match live::SessionFiles::create() {
        Ok(files) => {
            let _ = app.emit("log", format!("сеанс пишется в {}", files.dir().display()));
            session.writes_to(files.dir());
            Some(files)
        }
        Err(error) => {
            let _ = app.emit("log", format!("сеанс не сохраняется: {error}"));
            None
        }
    }
}

/// One chunk handed to the ASR worker.
struct AsrWork {
    chunk: live::Chunk,
    source: &'static str,
}

/// Hand a finished chunk to the worker; `None` (the chunker kept the audio) sends nothing.
///
/// A dead worker takes every later chunk with it, so the first failure says so instead of leaving an
/// empty transcript that looks like silence.
fn hand(
    app: &tauri::AppHandle,
    work: &mpsc::Sender<AsrWork>,
    chunk: Option<live::Chunk>,
    source: &'static str,
) {
    if let Some(chunk) = chunk {
        if work.send(AsrWork { chunk, source }).is_err() {
            static REPORTED: std::sync::Once = std::sync::Once::new();
            REPORTED.call_once(|| {
                let _ = app.emit(
                    "log",
                    "распознавание остановилось: воркер ASR не принимает куски".to_string(),
                );
            });
        }
    }
}

/// Decode chunks away from the capture loop and answer over a channel.
struct WorkerConfig<'a> {
    model: &'a str,
    asr: AsrChoice,
    params: AsrParams,
    terms_prompt: Option<String>,
    service: Option<audio_transcribe::asr_service::Service>,
}

fn asr_worker(
    app: tauri::AppHandle,
    config: WorkerConfig<'_>,
    work: mpsc::Receiver<AsrWork>,
    done: mpsc::Sender<AsrDone>,
    abandon: Arc<AtomicBool>,
) {
    let WorkerConfig {
        model,
        asr,
        params,
        terms_prompt,
        service,
    } = config;
    // Which engines this session allows. An explicit local choice must not reach for the service,
    // and an explicit service choice must not quietly become whisper (#70 Q16).
    let policy = match asr {
        AsrChoice::Auto => asr_router::Policy::Auto,
        AsrChoice::Service => asr_router::Policy::ServiceOnly,
        AsrChoice::Giga | AsrChoice::Whisper => asr_router::Policy::LocalOnly,
    };
    let prefer_gigaam = matches!(asr, AsrChoice::Auto | AsrChoice::Giga);
    let service_timeout = service.as_ref().map_or(Duration::from_secs(10), |service| {
        Duration::from_secs(service.timeout_s)
    });
    let mut router = {
        let service = service
            .filter(|_| policy != asr_router::Policy::LocalOnly)
            .map(|service| {
                Box::new(asr_router::ServiceAdapter::new(service)) as Box<dyn asr_router::Adapter>
            });
        let local_model = model.to_string();
        let local_params = params.clone();
        let local = (policy != asr_router::Policy::ServiceOnly).then(|| {
            asr_router::Local::Lazy(Box::new(move || {
                // The window does not nudge the decoder; the terms live in the CLI only.
                Ok(Box::new(live::LocalEngine::load(
                    &local_model,
                    None,
                    &local_params,
                    None,
                    prefer_gigaam,
                )?) as Box<dyn asr_router::Adapter>)
            }))
        });
        asr_router::Router::new(service, local, policy)
    };
    let ask_language = params.language.clone();
    let ask_terms = terms_prompt.clone();
    // A failed load must not be retried on every chunk: each attempt reloads 953 MB of graphs and
    // floods the log, so the worker remembers the failure and answers empty until a restart.
    let mut model_failed = false;
    // The banner is raised once per outage, not once per chunk.
    let mut service_out = false;
    while let Ok(AsrWork { chunk, source }) = work.recv() {
        let started = std::time::Instant::now();
        let live::Chunk {
            samples,
            start_s,
            speech_s,
            peak,
        } = chunk;
        let audio = Audio {
            samples,
            sample_rate: live::RATE,
        };
        let ask = asr_router::Ask::dictation(&ask_language, ask_terms.as_deref(), service_timeout);
        let decoded = router.decode(&audio, &ask, &abandon);
        // The samples travel back with the answer: the session clock needs the whole chunk.
        let chunk = live::Chunk {
            samples: audio.samples,
            start_s,
            speech_s,
            peak,
        };
        let seconds = started.elapsed().as_secs_f64();
        let produced = match decoded {
            Ok(decoded) => {
                if let Some(fallback) = &decoded.fallback {
                    if !service_out {
                        service_out = true;
                        let _ = app.emit(
                            "service",
                            json!({"state": "down", "fallback": true, "detail": fallback.reason}),
                        );
                        let _ = app.emit(
                            "log",
                            format!(
                                "сервис отказал ({}); дальше локальный движок",
                                fallback.reason
                            ),
                        );
                        let _ = app.emit("service", json!({"state": "fallback"}));
                    }
                } else if service_out {
                    service_out = false;
                    let _ = app.emit("service", json!({"state": "ok"}));
                    let _ = app.emit("log", "сервис снова отвечает".to_string());
                }
                Ok(chunk_text(decoded))
            }
            // A model that is not there is not a per-chunk event: say it once and answer empty, the
            // session still records audio and the note stays honest about missing text.
            Err(error) if error.kind == asr_router::ErrorKind::NoModel => {
                if !model_failed {
                    model_failed = true;
                    let _ = app.emit(
                        "log",
                        format!("модель не загрузилась, текста не будет: {}", error.message),
                    );
                }
                Ok(live::ChunkText::Empty)
            }
            Err(error) => Err(error.message),
        };
        if done
            .send(AsrDone {
                chunk,
                source,
                produced,
                seconds,
            })
            .is_err()
        {
            break;
        }
    }
}

/// What the seam answered, in the shape the absorber already speaks.
fn chunk_text(decoded: asr_router::Decoded) -> live::ChunkText {
    match decoded.dropped {
        Some(asr_router::DropReason::Invented) => live::ChunkText::Invented(decoded.text),
        Some(asr_router::DropReason::Empty) => live::ChunkText::Empty,
        None => live::ChunkText::Text(decoded.text),
    }
}

/// Close a session, report what landed, and tell the window the work is over.
///
/// Both recording modes end here: the mic path and the system-only path used to spell this out
/// twice, and the copies had already drifted.
fn finish_session(
    app: &tauri::AppHandle,
    shared: &Arc<Shared>,
    files: Option<live::SessionFiles>,
    session: &Session,
    report: &SessionReport,
    transcript_s: f64,
) {
    if let Some(files) = files {
        // Both tracks answer in whatever order their ASR finished; the log knows where each reply
        // belongs on the session clock, so the draft is rebuilt from it.
        let ordered = live::SessionFiles::draft_from_chunks(files.dir())
            .unwrap_or_else(|| report.text.clone());
        match files.finish(&ordered) {
            Ok(dir) => {
                let recorded = view::wav_seconds(&dir.join("audio.wav")).unwrap_or(0.0);
                session.recorded(recorded);
                if let Some(line) = live::clock_overrun(transcript_s, recorded) {
                    let _ = app.emit("log", line);
                }
                if recorded < 0.5 {
                    let _ = app.emit("log", "звука не было: запись пустая".to_string());
                }
                // A two-track session keeps the tap in its own file: the feed needs its URL to play
                // a system reply, and only the session's end knows the file exists.
                let tap = dir.join("system.wav");
                if tap.is_file() {
                    // `Library` lives inside `Shared`, so `app.state::<Library>()` panicked here on
                    // every two-track stop: Tauri only manages `Arc<Shared>` (#68).
                    let url = format!("media://localhost/{}", shared.library.media.register(tap));
                    let _ = app.emit("system", json!({"url": url}));
                }
                let _ = app.emit("log", format!("сеанс сохранён: {}", dir.display()));
            }
            Err(error) => {
                let _ = app.emit("log", format!("сеанс не сохранён: {error}"));
            }
        }
    }
    let state = session_ended(&shared.live, session, Some(report.counts));
    let _ = app.emit("state", state.clone());
    let _ = app.emit("done", state);
}

/// Containers the pipeline decodes; the import list shows exactly these.
const AUDIO_EXTENSIONS: [&str; 9] = [
    "m4a", "mp3", "wav", "opus", "ogg", "flac", "webm", "mp4", "mov",
];

/// A window shorter than this cannot be heard, so the reply has no audio behind it.
const MIN_PLAYABLE_S: f64 = 0.05;

/// Largest slice of a recording served in one response; the player asks for the next one itself.
const MEDIA_CHUNK: u64 = 8 * 1024 * 1024;

/// Where the operator's recordings live by default; the import list and the audio roots agree.
const RECORDINGS_DIR: &str = "~/Movies";

/// Expand the leading `~` the way a shell would; the window passes the folder as typed.
fn expand_home(dir: &str) -> std::path::PathBuf {
    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    match dir.strip_prefix("~/") {
        Some(rest) => home.join(rest),
        None => std::path::PathBuf::from(dir),
    }
}

/// Recordings the operator can pick from: audio containers in `dir`, newest first.
#[tauri::command]
fn recordings(dir: Option<String>) -> Result<Vec<serde_json::Value>, String> {
    let dir = dir
        .filter(|value| !value.trim().is_empty())
        .map(|value| expand_home(value.trim()))
        .unwrap_or_else(|| expand_home(RECORDINGS_DIR));
    let entries = std::fs::read_dir(&dir)
        .map_err(|error| format!("папка {} не читается: {error}", dir.display()))?;
    let mut files: Vec<(u64, serde_json::Value)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(extension) = path.extension().and_then(|value| value.to_str()) else {
            continue;
        };
        if !AUDIO_EXTENSIONS.contains(&extension.to_lowercase().as_str()) {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let modified = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|time| time.as_secs())
            .unwrap_or(0);
        files.push((
            modified,
            json!({
                "name": path.file_name().and_then(|value| value.to_str()).unwrap_or_default(),
                "path": path.display().to_string(),
                "size_mb": (metadata.len() as f64 / 1_048_576.0 * 10.0).round() / 10.0,
                "modified": modified,
            }),
        ));
    }
    files.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    Ok(files.into_iter().map(|(_, value)| value).collect())
}

/// The local engine behind the seam for one import attempt, loaded up front: an import has no
/// service to wait for, so a lazy load would never be triggered.
fn local_adapter(model: &str, params: &AsrParams) -> Result<Box<dyn asr_router::Adapter>, String> {
    Ok(Box::new(
        live::LocalEngine::load(model, None, params, None, false)
            .map_err(|error| format!("модель не загрузилась: {error}"))?,
    ))
}

/// Transcribe one recording offline: local whisper.cpp weights, diarization only on request.
///
/// No service, no Hugging Face token and no runtime download: the model file comes from
/// `~/.audio-transcribe/models/`, and the note lands in `~/.audio-transcribe/imports/`.
///
/// `(async)` is not cosmetic: without it Tauri runs the body on the window's main thread, and the
/// minutes of ASR freeze the whole window — a spinning cursor and an app that ignores clicks.
#[tauri::command(async)]
fn import_audio(
    app: tauri::AppHandle,
    path: String,
    diarize: Option<bool>,
    speakers: Option<i64>,
    force: Option<bool>,
    asr: Option<String>,
) -> Result<serde_json::Value, String> {
    let audio_file = std::path::PathBuf::from(&path);
    if !audio_file.is_file() {
        return Err(format!("файл не найден: {path}"));
    }
    let state_dir = default_state_dir();
    let output_dir = state_dir.join("imports");
    std::fs::create_dir_all(&output_dir)
        .map_err(|error| format!("папка {} не создалась: {error}", output_dir.display()))?;
    let stem = audio_file
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("audio")
        .to_string();
    // Where the recognition runs is the operator's call: the resident service, the local GigaAM
    // export, or whisper.cpp. `auto` keeps the measured default: GigaAM when it is installed.
    // The window cannot see the run, so the run reports its share and the estimate is computed
    // from the wall clock: elapsed / share is the whole run, the rest is what is left.
    audio_transcribe::pipeline::reset_cancel();
    let (progress_tx, progress_rx) = mpsc::channel::<audio_transcribe::pipeline::Progress>();
    {
        let app = app.clone();
        let started = std::time::Instant::now();
        std::thread::spawn(move || {
            for step in progress_rx {
                let elapsed = started.elapsed().as_secs_f64();
                let left = eta_seconds(elapsed, step.fraction);
                let _ = app.emit(
                    "import-progress",
                    json!({"fraction": step.fraction, "stage": step.stage, "eta_s": left}),
                );
            }
        });
    }
    let sink = Some(progress_tx);
    let choice = AsrChoice::parse(asr.as_deref());
    let installed = audio_transcribe::asr_gigaam::is_installed();
    let (backend, model) = match choice {
        AsrChoice::Service => ("service", "large-v3"),
        AsrChoice::Whisper => ("whisper-cpp", "large-v3"),
        AsrChoice::Giga if installed => ("gigaam", "gigaam-v4"),
        AsrChoice::Auto if installed => ("gigaam", "gigaam-v4"),
        AsrChoice::Giga => {
            return Err("GigaAM-v4 не установлена: нет каталога models/gigaam-v4".into())
        }
        AsrChoice::Auto => ("whisper-cpp", "large-v3"),
    };
    let fingerprint = match backend {
        "gigaam" => Some(audio_transcribe::asr_gigaam::fingerprint(
            &audio_transcribe::asr_gigaam::model_dir(),
        )),
        _ => {
            let path =
                asr_whisper::resolve_model(model, None).map_err(|error| error.to_string())?;
            let params = AsrParams::for_model(model, None).map_err(|error| error.to_string())?;
            Some(params.fingerprint(&path))
        }
    };
    // Which engines this run allows, by the window's selector (#70): an explicit local choice must
    // not reach for the service, and an explicit service choice must not quietly become whisper.
    let policy = match choice {
        AsrChoice::Auto => asr_router::Policy::Auto,
        AsrChoice::Service => asr_router::Policy::ServiceOnly,
        AsrChoice::Giga | AsrChoice::Whisper => asr_router::Policy::LocalOnly,
    };
    // An import reads a file and can wait; live dictation cannot. A chunk on chez takes 2–15 s warm
    // and up to 42 s while the worker loads its model, while the service itself gives up at 60 s —
    // 45 s leaves the slow first chunk in the service and still keeps the client from hanging past
    // the server's own limit.
    const BLOCK_BUDGET_S: u64 = 45;
    // A service that is not configured cannot start the run either, so it refuses before the park
    // like the model checks do — a refusal must not cost the operator the previous note (#87).
    let mut service = if policy == asr_router::Policy::ServiceOnly {
        let mut service = audio_transcribe::asr_service::Service::from_bb_config()
            .ok_or_else(|| "резидентный сервис не настроен (asr-service.json)".to_string())?;
        service.timeout_s = BLOCK_BUDGET_S;
        Some(service)
    } else {
        None
    };
    // Parked last: every check that can refuse outside the run sits above (#87), and a parked
    // artifact forces the run to rebuild instead of handing back cached text.
    let artifact = Artifact::import(&stem, &output_dir);
    let parked = artifact.park(&state_dir.join("trash"), "reimport")?;
    let config = PipelineConfig {
        audio_file: audio_file.clone(),
        language: "ru".into(),
        model: model.to_string(),
        backend: backend.to_string(),
        min_speakers: 2,
        max_speakers: 6,
        num_speakers: speakers.filter(|count| *count > 0),
        progress: sink.clone(),
        expected_speakers: None,
        // No align stage exists in the Rust pipeline; the flag is kept to mirror the Python config.
        skip_align: true,
        skip_diarize: !diarize.unwrap_or(false),
        // The window keeps the measured layout: one block, one line.
        split: audio_transcribe::pipeline::Split::Blocks,
        diarize_model_dir: None,
        diarizer: audio_transcribe::diarize::DiarizerBackend::default(),
        output_dir,
        transcript: None,
        corrections_path: asr_whisper::recording_corrections(&audio_file, None),
        resume: true,
        // Without force a second run silently reuses the cached transcript, which looks like the
        // button doing nothing. A parked artifact is always rebuilt from scratch.
        force: force.unwrap_or(false) || parked.is_some(),
        restart_from: None,
        keep_workdir: false,
        state_dir,
        stats_path: None,
        // Import denoises by default, like the CLI: the operator can A/B with `--denoise false`.
        denoise: true,
        // The cleaned copy is what the operator asked to be able to listen to.
        save_clean: true,
        asr_fingerprint: fingerprint,
    };
    // A chosen backend that cannot start must not cost the operator the import: whisper takes over
    // and the answer says so, instead of the note quietly naming a model that never ran.
    let mut fallback_note: Option<String> = None;
    // The local engine the note may fall back to when GigaAM was the pick and would not open.
    let whisper_model = if backend == "gigaam" {
        "large-v3"
    } else {
        model
    };
    // The service is taken once: this closure runs once, and a second call would look configured
    // with no service behind it.
    let mut attempt = || -> Result<pipeline::PipelineResult, String> {
        // An import brings no terms of its own: the window has no dictionary, so the request
        // carries none and the local engine keeps the parameters it was loaded with.
        let params = AsrParams::for_model(whisper_model, None).map_err(|e| e.to_string())?;
        let mut run_config = config.clone();
        let local = if policy == asr_router::Policy::ServiceOnly {
            None
        } else if backend == "gigaam" {
            match audio_transcribe::asr_gigaam::GigaAm::load(
                &audio_transcribe::asr_gigaam::model_dir(),
            ) {
                Ok(engine) => Some(asr_router::Local::Ready(Box::new(live::LocalEngine::Giga(
                    Box::new(engine),
                ))
                    as Box<dyn asr_router::Adapter>)),
                Err(error) => {
                    // A GigaAM export that is installed but unusable must not cost the operator the
                    // import: whisper counts, and the note names the engine that really ran.
                    fallback_note = Some(format!(
                        "GigaAM-v4 не загрузилась ({error}); считал whisper.cpp"
                    ));
                    run_config.backend = "whisper-cpp".into();
                    run_config.model = whisper_model.into();
                    Some(asr_router::Local::Ready(local_adapter(
                        whisper_model,
                        &params,
                    )?))
                }
            }
        } else {
            Some(asr_router::Local::Ready(local_adapter(
                whisper_model,
                &params,
            )?))
        };
        let mut router = asr_router::Router::new(
            service.take().map(|service| {
                Box::new(asr_router::ServiceAdapter::new(service)) as Box<dyn asr_router::Adapter>
            }),
            local,
            policy,
        );
        let ask = asr_router::Ask::dictation(
            &run_config.language,
            None,
            Duration::from_secs(BLOCK_BUDGET_S),
        );
        pipeline::run(&run_config, &mut router, &ask).map_err(|error| {
            if policy == asr_router::Policy::ServiceOnly {
                // The log alone was missed: the window has no other way to say the service
                // is unreachable, and an import dies with it instead of falling back.
                let _ = app.emit(
                    "service",
                    json!({"state": "down", "fallback": false, "detail": error.to_string()}),
                );
            }
            error.to_string()
        })
    };
    let result = attempt();
    let result = match result {
        Ok(result) => result,
        Err(error) => {
            // The previous note is already in the trash: putting it back keeps the library as the
            // operator left it — whatever stopped the run, not just a stop. A run that did write
            // its own note is not undone: the old copy stays in the trash and the new one, which is
            // what the operator asked for, survives a failure in the bookkeeping after it (#89).
            // A restore that failed is the only thing between the operator and a lost note, so it
            // has to reach the banner: the trash path is where they would look next.
            let (lost, kept) = artifact.undo_failed(parked.as_ref());
            // The stop already reads in the prefix; the inner error only adds news when it is not
            // the same sentence (a disk or model failure during the same run).
            let inner = error.trim();
            let mut message = if audio_transcribe::pipeline::cancelled() {
                if inner.is_empty() || inner.contains("остановлен") {
                    "остановлено оператором".to_string()
                } else {
                    format!("остановлено оператором; {inner}")
                }
            } else {
                error
            };
            if !lost.is_empty() {
                // `lost` names where a file was supposed to go, not where it is: say both.
                let trash = parked
                    .as_ref()
                    .and_then(|parked| parked.get("trash"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("корзина");
                message.push_str(&format!(
                    " · не вернулось из корзины {trash}: {}",
                    lost.join("; ")
                ));
            } else if let Some(trash) = kept {
                // The run's own note stays, so the previous copy is in the trash and the message
                // says where (#89).
                message.push_str(&format!(" · прежняя заметка в корзине: {trash}"));
            }
            return Err(message);
        }
    };
    Ok(json!({
        "note_path": result.note_path.display().to_string(),
        // The chain a fresh run would use: the window cannot see stderr, and a silent fallback to a
        // weaker chain would be a lie. A cached preprocess keeps the copy it already produced.
        "denoise_chain": config.denoise.then(audio_transcribe::audio::denoise_filters),
        // Where the previous transcript of this recording went, when there was one.
        "parked": parked,
        // Why whisper counted instead of GigaAM, when the export was installed but unusable.
        "asr_fallback": fallback_note,
    }))
}

/// Every panic leaves a line in `~/.audio-transcribe/panic.log`: the window is opened by launchd,
/// so stderr goes nowhere and a dead worker, tap or session thread used to disappear without a
/// trace (#60, #68). The line names the thread, the message and the place.
fn install_panic_log() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let text = info
            .payload()
            .downcast_ref::<&str>()
            .map(|text| (*text).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "паника без текста".to_string());
        let at = info
            .location()
            .map(|place| format!("{}:{}", place.file(), place.line()))
            .unwrap_or_else(|| "место неизвестно".to_string());
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("поток без имени");
        let line = format!(
            "{} {name}: {text} ({at})",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S")
        );
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(default_state_dir().join("panic.log"))
        {
            use std::io::Write;
            let _ = writeln!(file, "{line}");
        }
        previous(info);
    }));
}

fn main() {
    install_panic_log();
    tauri::Builder::default()
        .register_uri_scheme_protocol("media", |context, request| {
            serve_media(context.app_handle(), request)
        })
        .manage(Arc::new(Shared {
            live: Live::default(),
            library: Library::load(),
        }))
        .invoke_handler(tauri::generate_handler![
            start,
            stop,
            status,
            canon,
            recordings,
            import_audio,
            library,
            window_info,
            cancel_import,
            set_source,
            send_to_vault,
            delete_recording,
            actors,
            open,
            correct
        ])
        .run(tauri::generate_context!())
        .expect("window failed");
}

/// Serve one recording over `media://localhost/<token>` with byte ranges, so a one-hour file
/// starts playing without being read whole and the webview never needs a file-system scope.
/// The bytes one media response carries, always a partial answer.
///
/// A browser opens media with `Range: bytes=0-`, which without a cap would put the whole file in
/// memory — a two-hour recording is hundreds of megabytes. Capping keeps one answer small; the
/// player asks for the next range itself.
fn range_of(requested: Option<&str>, len: u64) -> Option<(u64, u64)> {
    view::byte_range(requested, len).map(|(from, to)| {
        let last = to.min(from.saturating_add(MEDIA_CHUNK - 1));
        (from, last)
    })
}

fn serve_media(
    app: &tauri::AppHandle,
    request: tauri::http::Request<Vec<u8>>,
) -> tauri::http::Response<std::borrow::Cow<'static, [u8]>> {
    use std::borrow::Cow;
    use std::io::{Read, Seek, SeekFrom};

    fn reply(
        status: tauri::http::StatusCode,
        body: &'static [u8],
    ) -> tauri::http::Response<Cow<'static, [u8]>> {
        tauri::http::Response::builder()
            .status(status)
            .body(Cow::Borrowed(body))
            .expect("response")
    }

    let shared = app.state::<Arc<Shared>>();
    let token = request.uri().path().trim_start_matches('/').to_string();
    let Some(path) = shared.library.media.lookup(&token) else {
        return reply(tauri::http::StatusCode::NOT_FOUND, b"no such recording");
    };
    let Ok(metadata) = std::fs::metadata(&path) else {
        return reply(tauri::http::StatusCode::NOT_FOUND, b"audio file is gone");
    };
    let len = metadata.len();
    if len == 0 {
        return reply(tauri::http::StatusCode::NO_CONTENT, b"");
    }
    let requested = request
        .headers()
        .get("range")
        .and_then(|value| value.to_str().ok());
    // One range rule for both cases, and one way to refuse an unsatisfiable one.
    let Some((from, to)) = range_of(requested, len) else {
        return tauri::http::Response::builder()
            .status(tauri::http::StatusCode::RANGE_NOT_SATISFIABLE)
            .header("content-range", format!("bytes */{len}"))
            .body(Cow::Borrowed(b"range not satisfiable".as_slice()))
            .expect("response");
    };
    let mut bytes = vec![0_u8; (to - from + 1) as usize];
    let read = std::fs::File::open(&path).and_then(|mut file| {
        file.seek(SeekFrom::Start(from))?;
        file.read_exact(&mut bytes)
    });
    if read.is_err() {
        return reply(
            tauri::http::StatusCode::INTERNAL_SERVER_ERROR,
            b"audio read failed",
        );
    }
    let mime = match path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_lowercase)
        .as_deref()
    {
        Some("mp3") => "audio/mpeg",
        Some("m4a") | Some("mp4") => "audio/mp4",
        Some("ogg") | Some("opus") => "audio/ogg",
        Some("flac") => "audio/flac",
        Some("webm") => "audio/webm",
        _ => "audio/wav",
    };
    tauri::http::Response::builder()
        .status(tauri::http::StatusCode::PARTIAL_CONTENT)
        .header("content-type", mime)
        .header("accept-ranges", "bytes")
        .header("content-range", format!("bytes {from}-{to}/{len}"))
        .header("content-length", (to - from + 1).to_string())
        .body(Cow::Owned(bytes))
        .expect("response")
}

#[cfg(test)]
mod tests {
    /// The window broke once because a handler looked up ids the markup no longer had: every
    /// `$("id")` in `ui/app.js` must name an element in `ui/index.html`.
    #[test]
    fn every_id_the_script_looks_up_exists_in_the_markup() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/ui");
        let markup = std::fs::read_to_string(format!("{root}/index.html")).expect("markup");
        let script = std::fs::read_to_string(format!("{root}/app.js")).expect("script");
        // `id="` with the space in front, so a `data-id="x"` is not mistaken for a declared id.
        let ids = |text: &str, pattern: &str| -> Vec<String> {
            text.split(pattern)
                .skip(1)
                .filter_map(|rest| rest.split('"').next().map(str::to_string))
                .collect()
        };
        let declared = ids(&markup, " id=\"");
        let used = ids(&script, "$(\"");
        let missing: Vec<&str> = used
            .iter()
            .filter(|id| !declared.contains(id))
            .map(String::as_str)
            .collect();
        assert!(
            missing.is_empty(),
            "ids the script looks up but the markup lacks: {missing:?}"
        );
    }

    use super::*;

    /// The window's own flags are gone: the session owns them, and this test fails if anyone puts a
    /// `static` back instead of asking the session (#74).
    #[test]
    fn the_window_keeps_no_session_flags_of_its_own() {
        let source = include_str!("main.rs");
        // The names are built here, or this test would find its own text.
        for flag in [
            concat!("MIC", "_LIVE"),
            concat!("SYSTEM", "_LIVE"),
            concat!("MIC", "_OPENED"),
            concat!("SYSTEM", "_OPENED"),
            concat!("ST", "OP"),
        ] {
            assert!(
                !source.contains(flag),
                "{flag} belongs to the session now, not to the window"
            );
        }
        assert!(
            source.contains("Session::new"),
            "the window must still create the session it asks about"
        );
    }

    /// «Стоп» ends the recording, and the tail it flushed is the operator's speech: the worker is
    /// cancelled by the session's end, never by the stop token (#79: a system-only session showed
    /// 0 chunks while its own `audio.wav` canonised into 23 words).
    #[test]
    fn the_worker_is_cancelled_by_the_end_not_by_the_stop() {
        let source = include_str!("main.rs");
        // Built here, or the test would find the literal in its own text.
        let hands_abandon = ["session.", "abandon_token()"].concat();
        let decodes_by_abandon = ["&ask, ", "&abandon)"].concat();
        assert!(
            source.contains(&hands_abandon),
            "the worker needs the session's abandon token"
        );
        assert!(
            source.contains(&decodes_by_abandon),
            "the seam is asked with that token"
        );
    }

    /// The previous artifact is parked only when the run will really start: every check that can
    /// refuse (the engine choice, the model, the fingerprint) sits before the park, and nothing
    /// between the park and the run can return on its own. A missing model used to leave the note
    /// in the trash while the import never ran (#87).
    #[test]
    fn the_previous_note_is_parked_only_after_the_engine_is_known() {
        let source = include_str!("main.rs");
        // The body only: a slice to the end of the file would also hold this test's own names.
        let body = source
            .split("fn import_audio(")
            .nth(1)
            .and_then(|rest| rest.split("\nfn ").next())
            .expect("import_audio");
        // Built here, or the test would find the literal in its own text.
        let park_call = [".", "park("].concat();
        let park_at = body.find(&park_call).expect("the park is gone");
        for check in [
            "resolve_model(",
            "AsrParams::for_model(",
            "AsrChoice::Giga =>",
            "Service::from_bb_config()",
        ] {
            let at = body
                .find(check)
                .unwrap_or_else(|| panic!("{check} is gone from the import"));
            assert!(
                at < park_at,
                "{check} must refuse before anything is parked"
            );
        }
        // The run is the only thing after the park that can fail, and its error branch restores.
        let run_call = ["let mut attempt", " = ||"].concat();
        let run_at = body.find(&run_call).expect("the attempt closure is gone");
        let after_park = park_at + body[park_at..].find(';').expect("the park statement ends") + 1;
        assert!(run_at > after_park, "the park must stay outside the run");
        let between = &body[after_park..run_at];
        // Comments are not code: a "why?" in one must not turn this guard red. A line that carries
        // code must not carry an inline `//` either, or the filter below would hide it.
        assert!(
            between
                .lines()
                .all(|line| !line.contains("//") || line.trim_start().starts_with("//")),
            "an inline // between the park and the run would hide code from this guard"
        );
        let code: String = between
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default())
            .collect();
        assert!(
            !code.contains('?') && !code.contains("return"),
            "nothing but the run may fail or leave after the park: {between}"
        );
        // The run's own error branch is what puts the note back; the parked artifact forces a fresh
        // run, or the checkpoints would hand back the old text.
        let undo_call = ["undo_", "failed("].concat();
        assert!(
            body[run_at..].contains(&undo_call),
            "the run's error branch must put the parked artifact back"
        );
        let force = body[after_park..]
            .split("force: ")
            .nth(1)
            .and_then(|rest| rest.split(',').next())
            .expect("the force field is gone");
        assert!(
            force.contains("parked.is_some()"),
            "the parked artifact must force a fresh run: {force}"
        );
    }

    /// A normal end, a "Стоп" and a crash leave the window in one and the same state.
    #[test]
    fn the_state_after_a_normal_end_a_stop_and_a_crash_is_the_same() {
        let ended = [
            // (a) a normal end with a receipt.
            Some(Counts {
                chunks: 3,
                ..Counts::default()
            }),
            // (b) the operator pressed "Стоп", then the thread finished.
            None,
            // (c) the session thread panicked, so there is no receipt at all.
            None,
        ];
        for (index, counts) in ended.iter().enumerate() {
            let live = Live::default();
            let session = Session::new(true, false, "ru".into());
            session.writes_to(std::path::Path::new("/tmp/x"));
            *session_lock(&live) = Some(session.clone());
            *status_lock(&live) = Status {
                running: true,
                processing: true,
                ..Status::default()
            };
            if index == 1 {
                session.stop_token().store(true, Ordering::SeqCst);
            }

            let state = session_ended(&live, &session, *counts);

            let status = status_lock(&live);
            assert!(!status.running, "case {index}: recording is over");
            assert!(!status.processing, "case {index}: nothing is finishing");
            drop(status);
            assert!(
                state.get("session_dir").is_some() && state.get("recorded_s").is_some(),
                "case {index}: the window still needs both keys: {state}"
            );
            assert!(
                session_lock(&live).is_none(),
                "case {index}: the dead session must leave the cell"
            );
            assert!(
                session::switch(None, "mic", true).is_err(),
                "case {index}: nothing is left to switch"
            );
            let chunks = match counts {
                Some(counts) => counts.chunks,
                None => 0,
            };
            assert_eq!(state["chunks"], serde_json::json!(chunks), "case {index}");
        }
    }

    /// `Status` is the counters; the place comes from the session, and the event joins them.
    #[test]
    fn status_carries_no_place_and_the_state_event_does() {
        let counters = Status::default().json();
        assert!(counters.get("session_dir").is_none(), "{counters}");
        assert!(counters.get("recorded_s").is_none(), "{counters}");

        let empty = state_json(&Live::default());
        assert_eq!(empty["session_dir"], serde_json::json!(""));
        assert_eq!(empty["recorded_s"], serde_json::json!(0.0));

        let live = Live::default();
        let session = Session::new(true, true, "ru".into());
        session.writes_to(std::path::Path::new("/tmp/live-session"));
        session.recorded(7.25);
        *session_lock(&live) = Some(session);
        let state = state_json(&live);
        assert_eq!(state["session_dir"], serde_json::json!("/tmp/live-session"));
        assert_eq!(state["recorded_s"], serde_json::json!(7.25));
    }

    #[test]
    fn a_stopped_run_puts_the_parked_note_back() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        let trash = directory.path().join("trash/2026-12-01-reimport1");
        std::fs::create_dir_all(&imports).expect("imports");
        std::fs::create_dir_all(&trash).expect("trash");
        let note = imports.join("61.md");
        std::fs::write(&note, "старая заметка").expect("note");
        let parked = Artifact::import("61", &imports)
            .park(&directory.path().join("trash"), "reimport")
            .expect("park")
            .expect("parked");
        assert!(
            !note.exists(),
            "the note must leave the library before the run"
        );

        let folder = std::path::Path::new(parked["trash"].as_str().expect("trash")).to_path_buf();
        Artifact::restore(&parked);

        assert_eq!(
            std::fs::read_to_string(imports.join("61.md")).expect("restored"),
            "старая заметка",
            "a stopped run must not leave the operator without the previous transcript"
        );
        assert!(
            !folder.exists(),
            "an empty folder named after the recording must not stay in the trash"
        );
    }

    /// A restore that could not put a file back must leave it in the trash, not tidy the folder away:
    /// the folder is the only copy of a reviewed note at that moment.
    #[test]
    fn a_restore_that_fails_keeps_the_artifact_in_the_trash() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        let trash = directory.path().join("trash");
        std::fs::create_dir_all(imports.join(".audio-data")).expect("dirs");
        std::fs::write(imports.join("61.md"), "старая заметка").expect("note");
        std::fs::write(imports.join(".audio-data/61.json"), "{}").expect("artifact");

        let artifact = Artifact::import("61", &imports);
        let parked = artifact
            .park(&trash, "reimport")
            .expect("park")
            .expect("parked");
        let folder = std::path::Path::new(parked["trash"].as_str().expect("trash")).to_path_buf();
        // The artifact's parent becomes a file, so putting the artifact back has to fail.
        std::fs::remove_dir(imports.join(".audio-data")).expect("empty dir");
        std::fs::write(imports.join(".audio-data"), "не каталог").expect("blocker");

        let failed = Artifact::restore(&parked);

        assert!(!failed.is_empty(), "the restore must report the failure");
        assert!(
            folder.join("61.json").is_file(),
            "the artifact stays in the trash when it could not go back"
        );
        assert!(
            folder.is_dir(),
            "a failed restore must not tidy the folder away"
        );
        assert_eq!(
            std::fs::read_to_string(imports.join("61.md")).expect("restored"),
            "старая заметка",
            "the note itself still comes back"
        );
    }

    /// A failed run that wrote its own note keeps it; the same call without a fresh note restores
    /// the parked artifact (#89).
    #[test]
    fn a_run_that_wrote_its_note_keeps_it_instead_of_the_parked_one() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        let trash = directory.path().join("trash");
        std::fs::create_dir_all(&imports).expect("imports");
        std::fs::write(imports.join("61.md"), "старая заметка").expect("note");
        let artifact = Artifact::import("61", &imports);
        let parked = artifact
            .park(&trash, "reimport")
            .expect("park")
            .expect("parked");
        let folder = std::path::Path::new(parked["trash"].as_str().expect("trash")).to_path_buf();

        // The run wrote its own note and only its bookkeeping failed.
        std::fs::write(imports.join("61.md"), "новая заметка").expect("fresh note");
        let (lost, kept) = artifact.undo_failed(Some(&parked));
        assert!(lost.is_empty(), "nothing had to be put back: {lost:?}");
        assert_eq!(
            kept.as_deref(),
            Some(folder.to_str().expect("path")),
            "the message needs the folder the previous note stayed in"
        );
        assert_eq!(
            std::fs::read_to_string(imports.join("61.md")).expect("fresh"),
            "новая заметка",
            "the run's own note must not be overwritten by the parked one"
        );
        assert!(
            folder.join("61.md").is_file(),
            "the previous note waits in the trash"
        );

        // Without a note of its own the same call puts the artifact back.
        std::fs::remove_file(imports.join("61.md")).expect("remove the fresh note");
        let (lost, kept) = artifact.undo_failed(Some(&parked));
        assert!(
            lost.is_empty(),
            "the restore itself must not fail: {lost:?}"
        );
        assert!(
            kept.is_none(),
            "a restored note is not in the trash any more"
        );
        assert_eq!(
            std::fs::read_to_string(imports.join("61.md")).expect("restored"),
            "старая заметка"
        );
    }

    #[test]
    fn the_estimate_grows_into_the_remaining_work() {
        // A quarter done after ten seconds means about thirty seconds left.
        assert!((eta_seconds(10.0, 0.25) - 30.0).abs() < 0.01);
        // Half done after a minute: a minute left.
        assert!((eta_seconds(60.0, 0.5) - 60.0).abs() < 0.01);
        // Below the ASR share the estimate is meaningless: the denoise band is a guess.
        assert_eq!(eta_seconds(30.0, 0.01), 0.0);
        assert_eq!(eta_seconds(30.0, 0.04), 0.0);
        // A finished run leaves nothing.
        assert_eq!(eta_seconds(120.0, 1.0), 0.0);
    }

    #[test]
    fn the_selector_value_becomes_a_choice() {
        assert_eq!(AsrChoice::parse(Some("service")), AsrChoice::Service);
        assert_eq!(AsrChoice::parse(Some("gigaam")), AsrChoice::Giga);
        assert_eq!(AsrChoice::parse(Some("whisper")), AsrChoice::Whisper);
        // An unknown or missing value must not fall into "service": the default is measured.
        assert_eq!(AsrChoice::parse(Some("nonsense")), AsrChoice::Auto);
        assert_eq!(AsrChoice::parse(None), AsrChoice::Auto);
    }

    #[test]
    fn a_whole_file_request_is_capped_and_a_small_range_is_not() {
        let hour = 115 * 1024 * 1024_u64; // one hour of 16 kHz mono s16
        assert_eq!(
            range_of(Some("bytes=0-"), hour),
            Some((0, MEDIA_CHUNK - 1)),
            "the browser's opening request must not pull the whole file"
        );
        assert_eq!(
            range_of(Some("bytes=100000-200000"), hour),
            Some((100_000, 200_000)),
            "a small range is served as asked"
        );
        assert_eq!(
            range_of(Some("bytes=-1000"), hour),
            Some((hour - 1000, hour - 1)),
            "a suffix range stays at the end of the file"
        );
        assert_eq!(range_of(None, hour), Some((0, MEDIA_CHUNK - 1)));
        assert_eq!(range_of(Some("bytes=999999999-"), hour), None);
    }

    #[test]
    fn home_shorthand_expands_and_plain_paths_stay() {
        let home = std::env::var("HOME").expect("HOME");
        assert_eq!(
            expand_home(RECORDINGS_DIR),
            std::path::PathBuf::from(&home).join("Movies")
        );
        assert_eq!(
            expand_home("/tmp/audio"),
            std::path::PathBuf::from("/tmp/audio")
        );
    }

    #[test]
    fn recordings_lists_only_audio_newest_first() {
        let directory = tempfile::tempdir().expect("tempdir");
        for name in ["b.m4a", "a.mp3", "notes.txt", "cover.png", "c.WAV"] {
            std::fs::write(directory.path().join(name), b"x").expect("write");
        }
        let files = recordings(Some(directory.path().display().to_string())).expect("list");
        let names: Vec<&str> = files
            .iter()
            .filter_map(|file| file["name"].as_str())
            .collect();
        assert_eq!(names.len(), 3, "text and images are not audio: {names:?}");
        assert!(names.contains(&"c.WAV"), "extension case is not a filter");
        assert!(!names.contains(&"notes.txt"));
    }

    #[test]
    fn missing_folder_is_reported_with_its_name() {
        let error = recordings(Some("/nonexistent/audio".into())).expect_err("must fail");
        assert!(error.contains("/nonexistent/audio"), "{error}");
    }

    /// One real artifact from the parity fixtures, as an import would leave it.
    fn imported_fixture(directory: &std::path::Path) -> Library {
        const STEM: &str = "2026-01-01_demo-meeting";
        let fixtures =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../rust/tests/fixtures/parity");
        std::fs::create_dir_all(directory.join(".audio-data")).expect("data dir");
        std::fs::copy(
            fixtures.join(format!("{STEM}.expected.md")),
            directory.join(format!("{STEM}.md")),
        )
        .expect("note");
        std::fs::copy(
            fixtures.join(format!("{STEM}.json")),
            directory.join(format!(".audio-data/{STEM}.json")),
        )
        .expect("segments");
        Library {
            roots: vec![view::Root {
                dir: directory.to_path_buf(),
                source: view::Source::Import,
            }],
            audio_roots: Vec::new(),
            media: view::Media::default(),
            vault: None,
            trash: directory.with_file_name("trash"),
        }
    }

    #[test]
    fn library_lists_an_import_and_open_carries_playback_windows() {
        let directory = tempfile::tempdir().expect("tempdir");
        let library = imported_fixture(directory.path());
        let rows = library.library_json();
        assert_eq!(rows.len(), 1, "one note, one row: {rows:?}");
        assert_eq!(rows[0]["source"], serde_json::json!("import"));
        assert_eq!(rows[0]["has_audio"], serde_json::json!(false));

        let opened = library
            .open_json("2026-01-01_demo-meeting")
            .expect("open");
        assert!(
            opened["audio_url"].is_null(),
            "no audio file next to the note"
        );
        let segments = opened["segments"].as_array().expect("segments");
        assert!(segments.len() > 10, "fixture has many replies");
        for segment in segments {
            let start = segment["start"].as_f64().expect("start");
            let end = segment["end"].as_f64().expect("end");
            let play_start = segment["play_start"].as_f64().expect("play_start");
            let play_end = segment["play_end"].as_f64().expect("play_end");
            assert!(
                play_start <= start,
                "padding never starts after the segment"
            );
            assert!(play_end >= end, "padding never ends before the segment");
        }
    }

    #[test]
    fn sending_an_import_to_the_vault_copies_the_artifact_and_never_overwrites() {
        let directory = tempfile::tempdir().expect("tempdir");
        let vault = directory.path().join("vault");
        let imports = directory.path().join("imports");
        std::fs::create_dir_all(&imports).expect("imports");
        let mut library = imported_fixture(&imports);
        library.vault = Some(vault.clone());
        library.trash = directory.path().join("trash");
        const STEM: &str = "2026-01-01_demo-meeting";

        let result = library.send_to_vault(STEM).expect("copy");
        let copied = result["copied"].as_array().expect("copied").len();
        assert_eq!(copied, 2, "note and segments travel together: {result}");
        assert!(vault.join(format!("meetings/{STEM}.md")).is_file());
        assert!(vault
            .join(format!("meetings/.audio-data/{STEM}.json"))
            .is_file());

        // One home per note: the import copy is gone, the Vault copy stays.
        assert!(
            !imports.join(format!("{STEM}.md")).exists(),
            "the import copy must not linger next to its Vault twin"
        );
        assert_eq!(result["moved"].as_array().expect("moved").len(), 2);

        // A second send finds no import entry and no Vault twin to overwrite.
        let second = library.send_to_vault(STEM).expect_err("must refuse");
        assert!(
            second.contains("не найдена") || second.contains("уже есть"),
            "{second}"
        );
    }

    /// The Vault copy takes the note out of `imports/`, leaves exactly one note in the Vault and
    /// refuses a second copy: one home per note.
    #[test]
    fn into_vault_moves_the_note_out_of_imports_and_never_overwrites() {
        const STEM: &str = "2026-01-01_demo-meeting";
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        let vault = directory.path().join("vault");
        let trash = directory.path().join("trash");
        imported_fixture(&imports);
        let artifact = Artifact::import(STEM, &imports);

        let result = artifact.into_vault(&vault, &trash).expect("copy");
        assert!(
            !imports.join(format!("{STEM}.md")).exists(),
            "the import copy must not linger next to its Vault twin"
        );
        let meetings = vault.join("meetings");
        let notes = std::fs::read_dir(&meetings)
            .expect("meetings")
            .flatten()
            .filter(|entry| entry.path().extension().and_then(|value| value.to_str()) == Some("md"))
            .count();
        assert_eq!(notes, 1, "exactly one note in the Vault: {result}");
        assert_eq!(
            result["vault"],
            serde_json::json!(vault.display().to_string())
        );

        // The second copy is refused with the text the window already shows.
        let second = artifact
            .into_vault(&vault, &trash)
            .expect_err("must refuse");
        assert_eq!(
            second,
            format!("в Vault уже есть {STEM}.md: правки в Vault не перезаписываю")
        );
    }

    /// A delete and a Vault copy park one and the same set: whatever a recording owns travels whole,
    /// and neither path keeps a list of its own.
    #[test]
    fn a_delete_and_a_vault_copy_park_the_same_set() {
        const STEM: &str = "2026-01-01_demo-meeting";
        // The names the trash got, flat: they are the files the recording was made of.
        let parked_names = |parked: &serde_json::Value| -> std::collections::BTreeSet<String> {
            parked["moved"]
                .as_array()
                .expect("moved")
                .iter()
                .map(|path| {
                    std::path::Path::new(path.as_str().expect("path"))
                        .file_name()
                        .expect("name")
                        .to_string_lossy()
                        .to_string()
                })
                .collect()
        };

        let deleted = tempfile::tempdir().expect("tempdir");
        let imports = deleted.path().join("imports");
        std::fs::create_dir_all(imports.join(".attribution")).expect("dirs");
        let library = imported_fixture(&imports);
        std::fs::write(imports.join(format!(".attribution/{STEM}.jsonl")), "").expect("log");
        std::fs::write(imports.join(format!("{STEM}.clean.wav")), b"RIFF").expect("clean");
        let by_delete = parked_names(&library.delete_recording(STEM).expect("delete"));

        let copied = tempfile::tempdir().expect("tempdir");
        let imports = copied.path().join("imports");
        std::fs::create_dir_all(imports.join(".attribution")).expect("dirs");
        imported_fixture(&imports);
        std::fs::write(imports.join(format!(".attribution/{STEM}.jsonl")), "").expect("log");
        std::fs::write(imports.join(format!("{STEM}.clean.wav")), b"RIFF").expect("clean");
        let by_vault = parked_names(
            &Artifact::import(STEM, &imports)
                .into_vault(&copied.path().join("vault"), &copied.path().join("trash"))
                .expect("copy"),
        );

        assert_eq!(by_delete, by_vault, "one recording, one set of files");
        assert_eq!(
            by_delete.len(),
            4,
            "note, data, log and the cleaned copy: {by_delete:?}"
        );
    }

    #[test]
    fn deleting_moves_the_artifact_to_trash_and_leaves_the_audio_alone() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        std::fs::create_dir_all(&imports).expect("imports");
        let library = imported_fixture(&imports);
        const STEM: &str = "2026-01-01_demo-meeting";
        let note = imports.join(format!("{STEM}.md"));
        let audio = imports.join("original.mp3");
        std::fs::write(&audio, b"audio").expect("audio");

        let result = library.delete_recording(STEM).expect("delete");
        assert!(!note.exists(), "the note left the library");
        assert!(audio.exists(), "the recording itself is not ours to delete");
        let moved = result["moved"].as_array().expect("moved");
        assert_eq!(moved.len(), 2, "note and segments: {result}");
        for path in moved {
            assert!(std::path::Path::new(path.as_str().expect("path")).exists());
        }
        assert!(result["trash"].as_str().expect("trash").contains("trash"));
        assert!(
            library.delete_recording(STEM).is_err(),
            "nothing left to delete"
        );
    }

    #[test]
    fn a_delete_that_moves_nothing_says_so_and_keeps_the_note() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        std::fs::create_dir_all(&imports).expect("imports");
        let library = imported_fixture(&imports);
        const STEM: &str = "2026-01-01_demo-meeting";
        let note = imports.join(format!("{STEM}.md"));

        // A read-only directory refuses the rename, so every artifact fails and nothing moves.
        std::fs::set_permissions(&imports, std::fs::Permissions::from_mode(0o500)).expect("chmod");
        let result = library.delete_recording(STEM);
        std::fs::set_permissions(&imports, std::fs::Permissions::from_mode(0o700)).expect("chmod");

        let error = result.expect_err("must refuse");
        assert!(error.contains("ничего не переместилось"), "{error}");
        assert!(note.is_file(), "the note stays where it was");
    }

    #[test]
    fn a_second_import_of_one_stem_parks_the_previous_artifact() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        std::fs::create_dir_all(imports.join(".audio-data")).expect("dirs");
        std::fs::create_dir_all(imports.join(".attribution")).expect("dirs");
        const STEM: &str = "2026-01-01_demo-meeting";
        std::fs::write(imports.join(format!("{STEM}.md")), "заметка").expect("note");
        std::fs::write(imports.join(format!(".audio-data/{STEM}.json")), "{}").expect("artifact");
        std::fs::write(imports.join(format!(".attribution/{STEM}.jsonl")), "").expect("log");
        std::fs::write(imports.join(format!("{STEM}.clean.wav")), b"RIFF").expect("clean");
        let trash = directory.path().join("trash");

        let artifact = Artifact::import(STEM, &imports);
        let parked = artifact
            .park(&trash, "reimport")
            .expect("park")
            .expect("something was parked");
        assert!(!imports.join(format!("{STEM}.md")).exists());
        let dir = std::path::Path::new(parked["trash"].as_str().expect("trash"));
        // The whole set the recording owns, taken from the artifact: note, data, log, cleaned copy.
        assert_eq!(
            artifact.files().len(),
            4,
            "a note brings its data, its log and the cleaned copy"
        );
        assert_eq!(
            parked["moved"].as_array().expect("moved").len(),
            artifact.files().len(),
            "every file of the recording travels: {parked}"
        );
        // The trash keeps the files flat: their names already carry the stem.
        for from in artifact.files() {
            let name = from.file_name().expect("name");
            assert!(
                dir.join(name).is_file(),
                "{} must travel with the note",
                name.to_string_lossy()
            );
            assert!(!from.exists(), "{} left the library", from.display());
        }

        // Nothing left in the library to park a second time.
        assert!(artifact
            .park(&trash, "reimport")
            .expect("second call")
            .is_none());

        // The same set comes back, and the folder it left in does not linger.
        assert!(
            Artifact::restore(&parked).is_empty(),
            "the restore itself must not fail"
        );
        for from in artifact.files() {
            assert!(from.is_file(), "{} is back", from.display());
        }
        assert!(
            !dir.exists(),
            "an empty folder named after the recording must not stay in the trash"
        );
    }

    #[test]
    fn deleting_a_session_moves_the_whole_directory_recording_included() {
        let directory = tempfile::tempdir().expect("tempdir");
        let live = directory.path().join("live");
        let session = live.join("2026-11-25_09-00-00");
        std::fs::create_dir_all(&session).expect("session");
        std::fs::write(
            session.join("chunks.jsonl"),
            "{\"at_s\":0,\"audio_s\":1,\"text\":\"да\"}\n",
        )
        .expect("chunks");
        std::fs::write(session.join("draft.md"), "черновик").expect("draft");
        std::fs::write(session.join("audio.wav"), silent_wav(1.0)).expect("audio");
        let library = Library {
            roots: vec![view::Root {
                dir: live.clone(),
                source: view::Source::Live,
            }],
            audio_roots: Vec::new(),
            media: view::Media::default(),
            vault: None,
            trash: directory.path().join("trash"),
        };

        let result = library
            .delete_recording("2026-11-25_09-00-00")
            .expect("delete session");
        assert!(!session.exists(), "the session left the library");
        let moved = result["moved"].as_array().expect("moved");
        assert_eq!(moved.len(), 1, "one directory, not its files: {result}");
        let trashed = std::path::Path::new(moved[0].as_str().expect("path"));
        assert!(
            trashed.join("audio.wav").is_file(),
            "the recording travels with it"
        );
        assert!(trashed.join("chunks.jsonl").is_file());
    }

    #[test]
    fn a_vault_meeting_is_refused_instead_of_moved_out_of_the_vault() {
        let directory = tempfile::tempdir().expect("tempdir");
        let vault = directory.path().join("vault");
        let meetings = vault.join("meetings");
        std::fs::create_dir_all(&meetings).expect("meetings");
        let mut library = imported_fixture(&meetings);
        library.vault = Some(vault.clone());
        library.roots = vec![view::Root {
            dir: meetings.clone(),
            source: view::Source::Vault,
        }];
        let error = library
            .delete_recording("2026-01-01_demo-meeting")
            .expect_err("must refuse");
        assert!(error.contains("Vault"), "{error}");
        assert!(
            meetings
                .join("2026-01-01_demo-meeting.md")
                .exists(),
            "the canonical note stays where it was"
        );
    }

    #[test]
    fn a_window_without_a_vault_says_so_instead_of_failing_silently() {
        let directory = tempfile::tempdir().expect("tempdir");
        let library = imported_fixture(directory.path());
        let info = library.info_json();
        assert!(info["vault"].is_null(), "no vault is configured: {info}");
        let error = library
            .send_to_vault("2026-01-01_demo-meeting")
            .expect_err("must refuse");
        assert!(error.contains("window.json"), "{error}");
    }

    /// One 44-byte WAV of silence, exactly what the recorder writes.
    fn silent_wav(seconds: f64) -> Vec<u8> {
        let rate = 16_000_u32;
        let data = (seconds * f64::from(rate) * 2.0) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2_u16.to_le_bytes());
        out.extend_from_slice(&16_u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data.to_le_bytes());
        out.extend(std::iter::repeat_n(0_u8, data as usize));
        out
    }

    #[test]
    fn a_reply_past_the_recording_is_marked_unplayable_for_the_window() {
        // The screenshot case: the transcript runs to 36.5 s over a 26.8 s recording. The window
        // reads `playable`, so this asserts the payload it acts on, not just the clamp.
        let directory = tempfile::tempdir().expect("tempdir");
        const STEM: &str = "2026-01-05_08-44-36_late-tale";
        let fixtures =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../rust/tests/fixtures/parity");
        std::fs::create_dir_all(directory.path().join(".audio-data")).expect("dirs");
        std::fs::copy(
            fixtures.join("2026-01-01_demo-meeting.expected.md"),
            directory.path().join(format!("{STEM}.md")),
        )
        .expect("note");
        // Two replies inside the recording and one far past its end.
        let artifact = serde_json::json!({
            "audio_file": "/Users/demo/Movies/demo.mp3",
            "segments": [
                { "start": 1.0, "end": 3.0, "text": "первая реплика", "speaker": "SPEAKER_00" },
                { "start": 5.0, "end": 7.0, "text": "вторая реплика", "speaker": "SPEAKER_01" },
                { "start": 29.74, "end": 36.54, "text": "реплика без аудио", "speaker": "SPEAKER_00" }
            ]
        });
        std::fs::write(
            directory.path().join(format!(".audio-data/{STEM}.json")),
            serde_json::to_vec(&artifact).expect("json"),
        )
        .expect("artifact");
        std::fs::write(directory.path().join("audio.wav"), silent_wav(8.0)).expect("wav");

        let library = Library {
            roots: vec![view::Root {
                dir: directory.path().to_path_buf(),
                source: view::Source::Import,
            }],
            audio_roots: Vec::new(),
            media: view::Media::default(),
            vault: None,
            trash: directory.path().join("trash"),
        };
        let opened = library.open_json(STEM).expect("open");
        assert!(
            (opened["duration_s"].as_f64().expect("duration") - 8.0).abs() < 0.01,
            "the recording decides the length, not the transcript"
        );
        assert_eq!(opened["transcript_end_s"].as_f64().unwrap_or(0.0), 36.54);
        let segments = opened["segments"].as_array().expect("segments");
        assert_eq!(segments[0]["playable"], serde_json::json!(true));
        assert_eq!(segments[2]["playable"], serde_json::json!(false));
    }

    #[test]
    fn correction_appends_a_version_and_relabels_the_note() {
        let directory = tempfile::tempdir().expect("tempdir");
        let library = imported_fixture(directory.path());
        const STEM: &str = "2026-01-01_demo-meeting";
        let result = library
            .correct_json(&CorrectRequest {
                stem: STEM.into(),
                scope: CorrectScope::Segment { index: 1 },
                speaker: None,
                label: Some("[[actors/test-actor|Тестовый Спикер]]".into()),
                base_version: None,
            })
            .expect("correction applies");
        assert_eq!(result["version"], serde_json::json!(1));
        assert_eq!(result["attribution_version"], serde_json::json!(1));
        let note =
            std::fs::read_to_string(directory.path().join(format!("{STEM}.md"))).expect("note");
        assert!(
            note.contains("[[actors/test-actor|Тестовый Спикер]]"),
            "the note keeps the manual label"
        );
        assert!(
            directory
                .path()
                .join(format!(".attribution/{STEM}.jsonl"))
                .is_file(),
            "the version log is written next to the note"
        );
    }

    /// The canon is the file `finish` writes next to the draft: a session reads it block by block,
    /// and a missing canon neither invents one nor touches the draft it was written from.
    #[test]
    fn a_session_canon_is_read_off_its_blocks_file_and_never_touches_the_draft() {
        let directory = tempfile::tempdir().expect("tempdir");
        let session = directory.path().join("2026-11-25_09-00-00");
        std::fs::create_dir_all(&session).expect("session");
        std::fs::write(session.join("draft.md"), "черновик").expect("draft");
        let artifact = Artifact::session(&session);

        let missing = artifact.canon().expect_err("must refuse");
        assert!(missing.contains("канон не готов"), "{missing}");
        assert!(
            missing.contains(&session.join("canon_blocks.jsonl").display().to_string()),
            "the answer names the file that is missing: {missing}"
        );
        assert_eq!(
            std::fs::read_to_string(session.join("draft.md")).expect("draft"),
            "черновик",
            "a missing canon must not touch the draft"
        );
        // A note is not a session: the same refusal, whatever sits in its directory.
        assert!(Artifact::import("61", directory.path()).canon().is_err());

        std::fs::write(
            session.join("canon_blocks.jsonl"),
            "{\"start_s\":0,\"text\":\"да\"}\n\n{\"start_s\":1,\"text\":\"нет\"}\n",
        )
        .expect("canon");
        let blocks = artifact.canon().expect("canon");
        assert_eq!(
            blocks.len(),
            2,
            "one block per line, blanks skipped: {blocks:?}"
        );
        assert_eq!(blocks[0]["text"], serde_json::json!("да"));
        assert_eq!(blocks[1]["text"], serde_json::json!("нет"));
    }
}
