//! Resident Rust ASR worker for the HTTP front in `service/` (issue #107).
//!
//! Speaks the same Unix-socket JSON-lines protocol as the Python worker in
//! `audio_transcribe/asr_worker.py`: one request per line with `id`, `audio`, `language`,
//! `prompt`, and one reply with `id`, `ok`, `text`, `timings_ms`. The engines are the crate's
//! own GigaAM Multilingual v2 ru+en (`transcribe-cpp`), GigaAM-v4 ONNX and whisper.cpp paths,
//! loaded once and kept warm.
//!
//! Degraded path: there is no T-one fallback in Rust (#106). `--engine auto` / `gigaam` uses
//! GigaAM Multilingual v2 when installed, then GigaAM-v4 ONNX, and (`auto`) whisper.cpp,
//! saying which engine answered in every reply;
//! when neither engine can load the worker exits and the service logs `worker_start_failed`.
//! A failed decode is returned as `ok:false`; the service reports it and never substitutes
//! another engine silently.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::asr::{AsrParams, ModelFamily};
use crate::asr_gigaam::GigaAm;
use crate::asr_gigaam_ml::{GigaAmMl, ENGINE_NAME as GIGA_ML_ENGINE_NAME};
use crate::asr_whisper::WhisperEngine;
use crate::audio::{self, Audio};
use crate::live::Ceiling;

/// One warm engine behind a common seam.
pub trait Recognizer: Send {
    fn name(&self) -> &str;
    fn recognize(
        &mut self,
        audio: &Audio,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<String>;
}

enum Engine {
    GigaMl(Box<GigaAmMl>),
    Giga(Box<GigaAm>),
    Whisper(Box<WhisperEngine>),
}

impl Recognizer for Engine {
    fn name(&self) -> &str {
        match self {
            Engine::GigaMl(_) => GIGA_ML_ENGINE_NAME,
            Engine::Giga(_) => "gigaam-v4",
            Engine::Whisper(engine) => engine.model_name(),
        }
    }

    fn recognize(
        &mut self,
        audio: &Audio,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<String> {
        if let Engine::GigaMl(engine) = self {
            // Multilingual v2 windows long input internally (overlapping windows): one call
            // avoids the VAD-block cuts and 15 s seam stutter seen with per-block decoding.
            // A single invention marker in the joined text must not wipe the whole recording:
            // only then fall back to per-span decode where guard_text runs on each span alone.
            let text = engine.decode(&audio.samples)?;
            match clean_whole_text(&text, audio.duration_s()) {
                Some(clean) => return Ok(clean),
                None => eprintln!(
                    "GigaAM Multilingual v2 whole-buffer guard flagged text; retry per span"
                ),
            }
        }
        // Same planner as the canon: pauses merged, 30 s ceiling, Silero VAD when installed.
        // The Python worker's mlx-vad path splits short requests into <=30 s speech chunks too.
        let spans = crate::live::plan(audio, Ceiling::Canon);
        let mut parts = Vec::new();
        for span in spans {
            let text = match self {
                Engine::GigaMl(engine) => engine.decode(&span.audio.samples)?,
                Engine::Giga(engine) => engine.decode(&span.audio.samples)?,
                Engine::Whisper(engine) => {
                    let value = engine.decode_one_with(&span.audio, language, prompt)?;
                    crate::asr_router::segments_from_value(&value)
                        .into_iter()
                        .map(|segment| segment.text)
                        .collect::<Vec<_>>()
                        .join(" ")
                }
            };
            // whisper invents credits on noise; the same two rules as the live path keep them out.
            if let crate::live::ChunkText::Text(clean) =
                crate::live::guard_text(&text, span.audio.duration_s())
            {
                parts.push(clean);
            }
        }
        Ok(parts.join(" "))
    }
}

/// Whole-buffer result when final, or `None` when one invention marker requires a per-span retry.
fn clean_whole_text(text: &str, seconds: f64) -> Option<String> {
    match crate::live::guard_text(text, seconds) {
        crate::live::ChunkText::Text(clean) => Some(clean),
        crate::live::ChunkText::Empty => Some(String::new()),
        crate::live::ChunkText::Invented(_) => None,
    }
}

/// Which engine the worker was asked to load.
pub fn load_engine(choice: &str, whisper_model: &str) -> Result<Box<dyn Recognizer>> {
    match choice.trim() {
        "gigaam-ml" => load_giga_ml(),
        "gigaam-v4" => load_gigaam_v4(),
        "gigaam" => {
            if crate::asr_gigaam_ml::is_installed() {
                match load_giga_ml() {
                    Ok(engine) => return Ok(engine),
                    Err(error) => {
                        eprintln!("GigaAM Multilingual v2 не загрузилась ({error}); fallback на GigaAM-v4")
                    }
                }
            }
            load_gigaam_v4()
        }
        "whisper" => load_whisper(whisper_model),
        "auto" | "" => match load_engine("gigaam", whisper_model) {
            Ok(engine) => Ok(engine),
            Err(error) => {
                eprintln!("GigaAM недоступна ({error}); worker uses whisper.cpp instead");
                load_whisper(whisper_model)
            }
        },
        other => {
            anyhow::bail!("unknown worker engine {other:?}; use auto, gigaam, gigaam-ml, gigaam-v4 or whisper")
        }
    }
}

fn load_giga_ml() -> Result<Box<dyn Recognizer>> {
    if !crate::asr_gigaam_ml::is_installed() {
        anyhow::bail!(
            "GigaAM Multilingual v2 ru+en не установлена в {}; запустите scripts/install-gigaam-ml-model.sh",
            crate::asr_gigaam_ml::model_dir().display()
        );
    }
    let directory = crate::asr_gigaam_ml::model_dir();
    let engine = GigaAmMl::load(&directory)?;
    eprintln!(
        "ASR worker engine: GigaAM Multilingual v2 ru+en из {}",
        directory.display()
    );
    Ok(Box::new(Engine::GigaMl(Box::new(engine))))
}

fn load_gigaam_v4() -> Result<Box<dyn Recognizer>> {
    if !crate::asr_gigaam::is_installed() {
        anyhow::bail!(
            "GigaAM-v4 ONNX не установлена в {}",
            crate::asr_gigaam::model_dir().display()
        );
    }
    let directory = crate::asr_gigaam::model_dir();
    let engine = GigaAm::load(&directory)?;
    eprintln!("ASR worker engine: GigaAM-v4 из {}", directory.display());
    Ok(Box::new(Engine::Giga(Box::new(engine))))
}

fn load_whisper(whisper_model: &str) -> Result<Box<dyn Recognizer>> {
    let path = crate::asr_whisper::resolve_model(whisper_model, None)?;
    let mut params = AsrParams::for_model(whisper_model, None)?;
    // The service returns text only, like the Python worker with word_timestamps=False.
    params.word_timings = false;
    params.dtw = false;
    params.validate()?;
    let engine = WhisperEngine::load(&path, params, whisper_model)?;
    eprintln!("ASR worker engine: whisper.cpp {}", path.display());
    Ok(Box::new(Engine::Whisper(Box::new(engine))))
}

/// One serialized worker: the service owns the queue, the lock is the second line of defence.
pub struct Worker {
    engine: Box<dyn Recognizer>,
}

impl Worker {
    pub fn new(engine: Box<dyn Recognizer>) -> Self {
        Self { engine }
    }

    fn handle(&mut self, request: &Value) -> Value {
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let started = Instant::now();
        let Some(audio_path) = request.get("audio").and_then(Value::as_str) else {
            return json!({"id": id, "ok": false, "error": "missing audio path"});
        };
        if !Path::new(audio_path).is_file() {
            return json!({
                "id": id,
                "ok": false,
                "error": format!("audio file not found: {audio_path:?}"),
            });
        }
        let prepare_started = Instant::now();
        let audio = match audio::load_mono_16k(Path::new(audio_path)) {
            Ok(audio) => audio,
            Err(error) => {
                return json!({
                    "id": id,
                    "ok": false,
                    "error": format!("audio decode failed: {error}"),
                });
            }
        };
        let prepare_ms = prepare_started.elapsed().as_millis() as u64;
        let language = request
            .get("language")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let prompt = request
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let engine_name = self.engine.name().to_string();
        let engine_started = Instant::now();
        let decoded = self.engine.recognize(&audio, language, prompt);
        let engine_ms = engine_started.elapsed().as_millis() as u64;
        match decoded {
            Ok(text) => {
                let total_ms = started.elapsed().as_millis() as u64;
                json!({
                    "id": id,
                    "ok": true,
                    "text": text,
                    "engine": engine_name,
                    "timings_ms": {
                        "prepare": prepare_ms,
                        "engine": engine_ms,
                        "total": total_ms,
                    },
                })
            }
            Err(error) => json!({
                "id": id,
                "ok": false,
                "error": format!("{error:#}"),
                "engine": engine_name,
                "timings_ms": {"prepare": prepare_ms, "engine": engine_ms, "total": started.elapsed().as_millis() as u64},
            }),
        }
    }
}

fn handle_connection(stream: UnixStream, worker: Arc<Mutex<Worker>>) {
    let reader_stream = match stream.try_clone() {
        Ok(stream) => stream,
        Err(error) => {
            eprintln!("ASR worker connection clone failed: {error}");
            return;
        }
    };
    let mut writer = stream;
    for line in BufReader::new(reader_stream).lines() {
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                eprintln!("ASR worker read failed: {error}");
                return;
            }
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(line) {
            Ok(request) => match worker.lock() {
                Ok(mut worker) => worker.handle(&request),
                Err(poisoned) => poisoned.into_inner().handle(&request),
            },
            Err(error) => {
                json!({"id": null, "ok": false, "error": format!("invalid json: {error}")})
            }
        };
        let line = format!("{response}\n");
        if let Err(error) = writer
            .write_all(line.as_bytes())
            .and_then(|_| writer.flush())
        {
            eprintln!("ASR worker write failed: {error}");
            return;
        }
    }
}

/// Serve the JSON-lines protocol on `socket` until the process is stopped.
pub fn serve(socket: &Path, engine: Box<dyn Recognizer>) -> Result<()> {
    if let Some(parent) = socket.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    if socket.exists() {
        std::fs::remove_file(socket)
            .with_context(|| format!("remove stale socket {}", socket.display()))?;
    }
    let listener = UnixListener::bind(socket)
        .with_context(|| format!("bind worker socket {}", socket.display()))?;
    let worker = Arc::new(Mutex::new(Worker::new(engine)));
    eprintln!(
        "asr worker listening on {} (engine {})",
        socket.display(),
        worker
            .lock()
            .map(|worker| worker.engine.name().to_string())
            .unwrap_or_default()
    );
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let worker = worker.clone();
                std::thread::spawn(move || handle_connection(stream, worker));
            }
            Err(error) => eprintln!("ASR worker accept failed: {error}"),
        }
    }
    Ok(())
}

/// Whether `lib` model family is accepted; kept here so the worker's prompt rule is testable.
pub fn whisper_accepts_prompt(whisper_model: &str) -> bool {
    ModelFamily::parse(whisper_model)
        .map(|family| family.accepts_prompt())
        .unwrap_or(false)
}

/// Path helper kept public for the CLI wiring and tests.
pub fn worker_socket(socket: &str) -> PathBuf {
    PathBuf::from(socket)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo;

    impl Recognizer for Echo {
        fn name(&self) -> &str {
            "echo"
        }

        fn recognize(
            &mut self,
            audio: &Audio,
            language: Option<&str>,
            prompt: Option<&str>,
        ) -> Result<String> {
            Ok(format!(
                "{}s {:?} {:?}",
                audio.duration_s().round(),
                language,
                prompt
            ))
        }
    }

    #[test]
    fn unknown_engine_is_a_clean_error() {
        let error = load_engine("nope", "large-v3").err().expect("must fail");
        assert!(error.to_string().contains("unknown worker engine"));
    }

    #[test]
    fn prompt_rule_matches_the_measured_models() {
        assert!(!whisper_accepts_prompt("large-v3"));
        assert!(whisper_accepts_prompt("large-v2"));
    }

    #[test]
    fn the_socket_answers_in_order_and_survives_a_bad_request() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("worker.sock");
        let audio_path = directory.path().join("a.wav");
        let samples = vec![0.1_f32; 16_000];
        std::fs::write(
            &audio_path,
            audio::to_wav_s16(&Audio {
                samples,
                sample_rate: 16_000,
            }),
        )
        .unwrap();
        let listener_path = socket.clone();
        let engine = load_or_fake();
        std::thread::spawn(move || {
            let _ = serve(&listener_path, engine);
        });
        // Wait for the socket to appear.
        for _ in 0..100 {
            if socket.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let mut stream = UnixStream::connect(&socket).unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let requests = [
            json!({"id": 1, "audio": audio_path.display().to_string(), "language": "ru", "prompt": "x"}),
            json!({"id": 2, "audio": "/nope/missing.wav"}),
            json!({"id": 3, "audio": audio_path.display().to_string()}),
        ];
        for request in requests {
            stream
                .write_all(format!("{}\n", request).as_bytes())
                .unwrap();
            stream.flush().unwrap();
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let response: Value = serde_json::from_str(&line).unwrap();
            if request["id"] == 2 {
                assert_eq!(response["ok"], false);
            } else {
                assert_eq!(response["ok"], true, "{response}");
                assert_eq!(response["engine"], "echo");
                assert!(response["text"].as_str().unwrap().contains("1s"));
            }
        }
    }

    fn load_or_fake() -> Box<dyn Recognizer> {
        Box::new(Echo)
    }

    #[test]
    fn whole_text_guard_retries_per_span_only_on_invention() {
        assert_eq!(
            clean_whole_text("Обычная фраза с пунктуацией.", 10.0),
            Some("Обычная фраза с пунктуацией.".to_string())
        );
        assert_eq!(clean_whole_text("   ", 3.0), Some(String::new()));
        assert_eq!(clean_whole_text("Привет. Продолжение следует.", 5.0), None);
    }
}
