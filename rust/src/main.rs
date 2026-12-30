//! `audio-transcribe` CLI: the same command surface as the Python entry point
//! for the commands this slice owns — process, retime, stats, learn.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use audio_transcribe::attribution::{apply_correction, load_audio_data, log_path, Scope};
use audio_transcribe::corrections::{learn_corrections, save_learned};
use audio_transcribe::markdown::parse_meeting;
use audio_transcribe::note_diarize::{diarize_meeting, DiarizeMeetingOptions};
use audio_transcribe::pipeline::{run, PipelineConfig};
use audio_transcribe::retime::{
    current_offset, data_offset as artifact_offset, retime_document, with_offset_marker,
};
use audio_transcribe::stats::{default_state_dir, format_table, StatsStore};
use audio_transcribe::util::atomic_write_text;
use audio_transcribe::{
    asr::AsrParams, asr_gigaam, asr_router, asr_whisper, asr_worker, capture, live,
};
use clap::{Parser, Subcommand};
use regex::Regex;

#[derive(Parser)]
#[command(name = "audio-transcribe", version = audio_transcribe::VERSION, about = "Local meeting transcription")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fast pass: transcribe + align → meeting note. Use --full to include diarization.
    Process(ProcessArgs),
    /// Add the removed leading silence back to an existing note's timestamps.
    Retime(RetimeArgs),
    /// View historical run statistics.
    Stats(StatsArgs),
    /// Learn corrections from an edited transcript.
    Learn(LearnArgs),
    /// Versioned speaker attribution: append a correction and update the note.
    Attribute(AttributeArgs),
    /// Add speaker diarization to an existing meeting note.
    Diarize(DiarizeArgs),
    /// Live dictation: microphone → chunks at pauses → local ASR → text as it arrives.
    Live(LiveArgs),
    /// Offline pass over a saved live session: 30 s blocks, `canon.md` next to the draft.
    Finish(FinishArgs),
    /// Resident ASR worker for the HTTP service: JSON lines over a Unix socket.
    AsrWorker(AsrWorkerArgs),
}

#[derive(clap::Args)]
struct AsrWorkerArgs {
    /// Unix socket the HTTP service connects to.
    #[arg(long)]
    socket: PathBuf,
    /// Engine: `auto` / `gigaam` (Multilingual v2, fallback v4 / whisper), `gigaam-ml`, `gigaam-v4`, `whisper`.
    #[arg(long, default_value = "auto")]
    engine: String,
    /// whisper.cpp model name used when the whisper path is chosen.
    #[arg(long, default_value = "large-v3")]
    whisper_model: String,
}

#[derive(clap::Args)]
struct LiveArgs {
    #[arg(short, long)]
    model: Option<String>,
    /// Local ggml model file; defaults to ~/.audio-transcribe/models/<model>.bin.
    #[arg(long)]
    model_path: Option<PathBuf>,
    /// Language of the recording; `auto` lets the engine decide.
    #[arg(short = 'l', long)]
    language: Option<String>,
    /// Draft profile: `fast` answers in seconds, `quality` gives the canon better text.
    #[arg(long, default_value = "fast")]
    mode: String,
    /// Speech needed before a pause ends the utterance (default follows --mode).
    #[arg(long)]
    min_speech: Option<f64>,
    /// Pause that ends an utterance.
    #[arg(long, default_value_t = 0.45)]
    silence: f64,
    /// Hard cut, even mid-sentence (default follows --mode).
    #[arg(long)]
    max_chunk: Option<f64>,
    /// Also record the system audio track (macOS Core Audio taps) into the session directory.
    #[arg(long)]
    system: bool,
    /// List input devices and exit.
    #[arg(long)]
    list_devices: bool,
    /// Where to recognise: `auto` (сервис, затем локально), `service`, `gigaam`, `whisper`.
    #[arg(long)]
    asr: Option<String>,
    /// Replay a recorded file through the same chunker instead of the microphone.
    #[arg(long)]
    file: Option<PathBuf>,
    /// Seconds to wait for the ASR service before falling back to the local engine.
    #[arg(long, default_value_t = 10)]
    service_timeout: u64,
    /// Term list for the prompt; defaults to ~/.audio-transcribe/terms.txt.
    #[arg(long)]
    terms: Option<PathBuf>,
    /// Bearer token file for the ASR service.
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Resident ASR service URL; defaults to the bb plugin's configured service, empty disables it.
    #[arg(long)]
    service: Option<String>,
    /// Local engine is the fallback when the service fails; load it lazily.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    local_fallback: bool,
    /// Diagnostic: override the pinned entropy threshold (whisper.cpp default is 2.4).
    #[arg(long)]
    entropy_thold: Option<f32>,
    /// Decode without token timestamps and DTW: live text needs neither, and both cost punctuation.
    #[arg(long)]
    no_timings: bool,
    /// Nudge terms at the decoder instead of a prompt; same list as --terms.
    #[arg(long)]
    hotwords: bool,
    #[arg(long, default_value_t = 2.0)]
    hotword_boost: f32,
}

#[derive(clap::Args)]
struct ProcessArgs {
    /// Input audio file (WAV, M4A, MP3).
    audio_file: PathBuf,
    #[arg(short, long)]
    language: Option<String>,
    #[arg(short, long)]
    model: Option<String>,
    /// gigaam (GigaAM Multilingual v2 ru+en, затем v4 ONNX) | whisper-cpp (Metal)
    #[arg(long)]
    backend: Option<String>,
    #[arg(long, default_value_t = 2)]
    min_speakers: i64,
    #[arg(long, default_value_t = 6)]
    max_speakers: i64,
    /// Exact number of speakers when known; overrides min/max.
    #[arg(long)]
    speakers: Option<i64>,

    /// Where a note line ends: `blocks` (the engine's speech blocks), `turns` (one diarized
    /// speaker turn per line) or `words` (a cut at each speaker change inside a block).
    #[arg(long, default_value = "blocks")]
    split: String,
    /// Planned participant count; only warns on a mismatch, never forces it.
    #[arg(long)]
    expected_speakers: Option<i64>,
    /// Diarizer backend: `sherpa` (default, exact --speakers) or `polyvoice` (fallback).
    /// Also set by AUDIO_TRANSCRIBE_DIARIZER.
    #[arg(long, value_name = "BACKEND")]
    diarizer: Option<String>,
    #[arg(long)]
    no_align: bool,
    #[arg(long)]
    no_diarize: bool,
    #[arg(long)]
    full: bool,
    /// Output directory for meeting notes.
    #[arg(short, long, default_value = ".")]
    output: PathBuf,
    #[arg(long)]
    transcript: Option<PathBuf>,
    /// Resume matching interrupted runs.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,
    #[arg(long)]
    force: bool,
    #[arg(long)]
    restart_from: Option<String>,
    #[arg(long)]
    keep_workdir: bool,
    /// Local ggml model file; defaults to ~/.audio-transcribe/models/<model>.bin.
    #[arg(long)]
    model_path: Option<PathBuf>,
    /// Term list for this recording: the large-v2 prompt plus decoder nudging. Defaults to
    /// `<audio stem>.terms.txt` beside the file; without either, nothing is nudged.
    #[arg(long)]
    terms: Option<PathBuf>,
    /// Substitutions for this recording. Defaults to `<audio stem>.corrections.yaml` beside the
    /// file; without either, the global ~/.audio-transcribe/corrections.yaml applies.
    #[arg(long)]
    corrections: Option<PathBuf>,
    /// Nudge the recording's terms at the decoder instead of only in the prompt.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    hotwords: bool,
    #[arg(long, default_value_t = 2.0)]
    hotword_boost: f32,
    /// Denoise the copy sent to ASR (ffmpeg `arnndn`); `--denoise false` for an A/B against a reference.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    denoise: bool,
    /// Also keep the denoised copy next to the note as `<stem>.clean.wav`.
    #[arg(long)]
    save_clean: bool,
}

#[derive(clap::Args)]
struct DiarizeArgs {
    /// Meeting note to label.
    meeting: PathBuf,
    /// Audio file override; defaults to frontmatter `audio_file`.
    #[arg(long)]
    audio_file: Option<PathBuf>,
    #[arg(long, default_value_t = 2)]
    min_speakers: i64,
    #[arg(long, default_value_t = 6)]
    max_speakers: i64,
    /// Exact number of speakers when known; overrides min/max.
    #[arg(long)]
    speakers: Option<i64>,
    /// Planned participant count; only warns on a mismatch (по приглашению), never forces it.
    #[arg(long)]
    expected_speakers: Option<i64>,
    /// Diarizer backend: `sherpa` (default, exact --speakers) or `polyvoice` (fallback).
    /// Also set by AUDIO_TRANSCRIBE_DIARIZER.
    #[arg(long, value_name = "BACKEND")]
    diarizer: Option<String>,
    /// Re-diarize even if the note already has a Speakers section.
    #[arg(long)]
    force: bool,
    /// ISO timestamp override, used by tests and replays.
    #[arg(long)]
    at: Option<String>,
}

#[derive(clap::Args)]
struct RetimeArgs {
    /// Meeting note whose timings must be restored.
    meeting: Option<PathBuf>,
    #[arg(long)]
    audio_file: Option<PathBuf>,
    /// Retime every note in the directory that needs it.
    #[arg(long)]
    all: bool,
    #[arg(long, default_value = "meetings")]
    meetings_dir: PathBuf,
    /// Rewrite stamps from the artifact without shifting.
    #[arg(long)]
    restamp: bool,
    #[arg(long)]
    force: bool,
    #[arg(long)]
    dry_run: bool,
}

#[derive(clap::Args)]
struct StatsArgs {
    #[arg(short = 'n', long, default_value_t = 10)]
    last: usize,
    #[arg(long)]
    clear: bool,
}

#[derive(clap::Args)]
struct LearnArgs {
    /// Corrected Markdown transcript.
    corrected_md: PathBuf,
    #[arg(long)]
    original: Option<PathBuf>,
}

#[derive(clap::Args)]
struct AttributeArgs {
    /// Meeting note to correct.
    meeting: PathBuf,
    #[arg(long, value_parser = ["segment", "range", "cluster"], default_value = "cluster")]
    scope: String,
    #[arg(long)]
    index: Option<i64>,
    #[arg(long)]
    start: Option<f64>,
    #[arg(long)]
    end: Option<f64>,
    #[arg(long)]
    speaker: String,
    #[arg(long)]
    label: Option<String>,
    #[arg(long)]
    target_speaker: Option<String>,
    #[arg(long, default_value = "operator")]
    author: String,
    #[arg(long, default_value = "")]
    reason: String,
    #[arg(long)]
    base_version: Option<i64>,
    /// ISO timestamp override, used by tests and replays.
    #[arg(long)]
    at: Option<String>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Process(args) => process(args),
        Command::Retime(args) => retime(args),
        Command::Stats(args) => stats(args),
        Command::Learn(args) => learn(args),
        Command::Attribute(args) => attribute(args),
        Command::Diarize(args) => diarize(args),
        Command::Live(args) => live_mode(args),
        Command::Finish(args) => finish_mode(args),
        Command::AsrWorker(args) => asr_worker_mode(args),
    }
}

/// What one block may take when an import asks the resident service, as the window's import does.
/// `process` never asks it — `--backend` names a local engine — so this is only the seam's field.
const IMPORT_BLOCK_BUDGET_S: u64 = 45;

fn process(args: ProcessArgs) -> Result<()> {
    if !args.audio_file.exists() {
        anyhow::bail!("file not found: {}", args.audio_file.display());
    }
    // Keep the resident ASR service responsive: a batch job takes a bounded slot, lowers its
    // CPU priority and caps its engine threads unless AUDIO_TRANSCRIBE_SCHEDULER=legacy.
    let _batch_lease = audio_transcribe::batch::BatchLease::acquire(&args.audio_file)?;
    let mut config = PipelineConfig {
        audio_file: args.audio_file.clone(),
        language: args.language.unwrap_or_else(|| "ru".into()),
        model: args.model.unwrap_or_else(|| "large-v3".into()),
        backend: args.backend.unwrap_or_else(|| {
            if asr_gigaam::is_installed() || audio_transcribe::asr_gigaam_ml::is_installed() {
                "gigaam".into()
            } else {
                "whisper-cpp".into()
            }
        }),
        min_speakers: args.min_speakers,
        max_speakers: args.max_speakers,
        num_speakers: args.speakers,
        progress: None,
        expected_speakers: args.expected_speakers,
        skip_align: args.no_align,
        skip_diarize: args.no_diarize || !args.full,
        split: audio_transcribe::pipeline::Split::parse(Some(args.split.as_str())),
        diarize_model_dir: None,
        diarizer: audio_transcribe::diarize::DiarizerBackend::resolve(args.diarizer.as_deref())?,
        output_dir: args.output,
        transcript: args.transcript,
        corrections_path: asr_whisper::recording_corrections(
            &args.audio_file,
            args.corrections.as_deref(),
        ),
        resume: args.resume,
        force: args.force,
        restart_from: args.restart_from,
        keep_workdir: args.keep_workdir,
        state_dir: default_state_dir(),
        stats_path: None,
        denoise: args.denoise,
        save_clean: args.save_clean,
        asr_fingerprint: None,
    };
    match config.backend.as_str() {
        "whisper-cpp" | "gigaam" => {}
        other => anyhow::bail!(
            "backend {other:?} is not in the Rust binary; whisper-cpp and gigaam are implemented"
        ),
    }
    let dictionary = asr_whisper::recording_dictionary(&args.audio_file, args.terms.as_deref());
    let terms = dictionary
        .as_ref()
        .map(|path| asr_whisper::load_terms(Some(path)))
        .unwrap_or_default();
    let prompt = AsrParams::prompt_from_terms(&terms);
    // `process` has no service flag: `--backend` names the one local engine, so the seam allows
    // nothing else and the request's budget is never spent on the network.
    let budget = std::time::Duration::from_secs(IMPORT_BLOCK_BUDGET_S);
    if config.backend == "gigaam" {
        // GigaAM owns its own punctuation and casing, so the whisper prompt and hotword machinery
        // does not apply to it at all. Multilingual v2 ru+en is the default (#116); GigaAM-v4 ONNX
        // and then whisper are the fallbacks when a model is missing or fails to load.
        if audio_transcribe::asr_gigaam_ml::is_installed() {
            let ml_dir = audio_transcribe::asr_gigaam_ml::model_dir();
            match audio_transcribe::asr_gigaam_ml::GigaAmMl::load(&ml_dir) {
                Ok(engine) => {
                    eprintln!("ASR: GigaAM Multilingual v2 ru+en из {}", ml_dir.display());
                    config.model = audio_transcribe::asr_gigaam_ml::ENGINE_NAME.to_string();
                    config.asr_fingerprint =
                        Some(audio_transcribe::asr_gigaam_ml::fingerprint(&ml_dir));
                    let local = asr_router::Local::Ready(Box::new(live::LocalEngine::GigaMl(
                        Box::new(engine),
                    )));
                    let mut router =
                        asr_router::Router::new(None, Some(local), asr_router::Policy::LocalOnly);
                    let ask =
                        asr_router::Ask::dictation(&config.language, prompt.as_deref(), budget);
                    let result = run(&config, &mut router, &ask)?;
                    println!("Meeting note: {}", result.note_path.display());
                    return Ok(());
                }
                Err(error) => {
                    eprintln!(
                        "GigaAM Multilingual v2 не загрузилась ({error}); fallback на v4/whisper"
                    )
                }
            }
        }
        let directory = asr_gigaam::model_dir();
        config.asr_fingerprint = Some(asr_gigaam::fingerprint(&directory));
        match asr_gigaam::GigaAm::load(&directory) {
            Ok(engine) => {
                eprintln!("ASR: GigaAM-v4 (ONNX) из {}", directory.display());
                config.model = "gigaam-v4".to_string();
                let local =
                    asr_router::Local::Ready(Box::new(live::LocalEngine::Giga(Box::new(engine))));
                let mut router =
                    asr_router::Router::new(None, Some(local), asr_router::Policy::LocalOnly);
                let ask = asr_router::Ask::dictation(&config.language, prompt.as_deref(), budget);
                let result = run(&config, &mut router, &ask)?;
                println!("Meeting note: {}", result.note_path.display());
                return Ok(());
            }
            Err(error) => {
                eprintln!(
                    "GigaAM-v4 не загрузилась ({error}); дальше whisper.cpp на {}",
                    config.model
                );
                config.backend = "whisper-cpp".to_string();
            }
        }
    }
    let mut params = AsrParams::for_model(&config.model, prompt.clone())?;
    // `-l` reaches the local whisper through its own parameters, not through the request: the
    // request's language is what the engines that take a hint decode in.
    params.language = config.language.clone();
    let model_path = asr_whisper::resolve_model(&config.model, args.model_path.as_deref())?;
    config.asr_fingerprint = Some(format!(
        "{}{}",
        params.fingerprint(&model_path),
        asr_whisper::terms_signature(&terms, args.hotwords, args.hotword_boost)
    ));
    match (args.hotwords, dictionary.as_deref()) {
        (true, Some(path)) if !terms.is_empty() => eprintln!(
            "dictionary {}: {} terms nudged at the decoder (boost {})",
            path.display(),
            terms.len(),
            args.hotword_boost
        ),
        _ => eprintln!("decoder nudging: off"),
    }
    // One local engine behind the seam, built the way the live session and the canon build theirs.
    let local = asr_router::Local::Ready(load_local(
        &config.model,
        Some(&model_path),
        &params,
        &terms,
        args.hotwords,
        args.hotword_boost,
        false,
    )?);
    let mut router = asr_router::Router::new(None, Some(local), asr_router::Policy::LocalOnly);
    let ask = asr_router::Ask::dictation(&params.language, prompt.as_deref(), budget);
    let result = run(&config, &mut router, &ask)?;
    println!("Meeting note: {}", result.note_path.display());
    Ok(())
}

fn retime(args: RetimeArgs) -> Result<()> {
    if args.all {
        let mut notes: Vec<PathBuf> = std::fs::read_dir(&args.meetings_dir)
            .with_context(|| format!("read {}", args.meetings_dir.display()))?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.extension().and_then(|extension| extension.to_str()) == Some("md"))
            .collect();
        notes.sort();
        if notes.is_empty() {
            anyhow::bail!("В {} нет заметок", args.meetings_dir.display());
        }
        let mut changed = 0;
        for note in &notes {
            let status = retime_note(note, None, args.force, args.dry_run, args.restamp)?;
            println!("{status}");
            if status.contains("будет сдвинуто")
                || (status.contains("сдвинуто на") && !status.contains("уже"))
            {
                changed += 1;
            }
        }
        println!(
            "{}: {changed} из {}",
            if args.dry_run {
                "Будет изменено"
            } else {
                "Изменено"
            },
            notes.len()
        );
        return Ok(());
    }
    let meeting = args
        .meeting
        .context("Нужна заметка или --all --meetings-dir")?;
    let status = retime_note(
        &meeting,
        args.audio_file.as_deref(),
        args.force,
        args.dry_run,
        args.restamp,
    )?;
    println!("{status}");
    if status.contains("нет артефакта") || status.contains("аудио недоступно")
    {
        std::process::exit(2);
    }
    if status.contains("нужен --force") || status.contains("не удалось") {
        std::process::exit(1);
    }
    Ok(())
}

/// Measure and apply the offset for one note. Returns a one-line status.
fn retime_note(
    meeting: &Path,
    audio_file: Option<&Path>,
    force: bool,
    dry_run: bool,
    restamp: bool,
) -> Result<String> {
    let name = meeting
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("note");
    let text = std::fs::read_to_string(meeting)?;
    let doc = parse_meeting(&text)?;
    let data = match load_audio_data(meeting, &doc) {
        Ok(data) => data,
        Err(error) => return Ok(format!("{name}: нет артефакта сегментов ({error})")),
    };
    let source = audio_file
        .map(Path::to_path_buf)
        .or_else(|| {
            doc.frontmatter_value("audio_file")
                .and_then(audio_transcribe::yaml::Node::as_str)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_default();

    if restamp {
        let (updated, shifted, lines) = retime_document(&text, &data, 0.0)?;
        if updated == text {
            return Ok(format!("{name}: штампы уже совпадают с артефактом"));
        }
        if dry_run {
            return Ok(format!("{name}: будет пересчитано штампов {lines}"));
        }
        write_retimed(meeting, &doc, &updated, &shifted)?;
        return Ok(format!("{name}: пересчитано штампов {lines}"));
    }

    if source.as_os_str().is_empty() || !source.is_file() {
        return Ok(format!("{name}: исходное аудио недоступно"));
    }
    let measured = match audio_transcribe::audio::load_mono_16k(&source)
        .map(|audio| audio_transcribe::audio::measure_leading_trim(&audio))
    {
        Ok(measured) => measured,
        Err(error) => return Ok(format!("{name}: не удалось измерить сдвиг ({error})")),
    };

    let already = current_offset(&text).max(artifact_offset(&data));
    if measured <= 0.05 {
        return Ok(format!(
            "{name}: ведущая тишина не удалялась — без изменений"
        ));
    }
    let delta = measured - already;
    if delta <= 0.05 {
        return Ok(format!(
            "{name}: уже сдвинуто на {already:.3} с — без изменений"
        ));
    }
    if already > 0.0 && !force {
        return Ok(format!(
            "{name}: уже есть timing_offset_s={already:.3} — нужен --force"
        ));
    }

    let (mut updated, shifted, lines) = retime_document(&text, &data, delta)?;
    if delta > 0.0 {
        updated = with_offset_marker(&updated, delta);
    }
    if dry_run {
        return Ok(format!(
            "{name}: будет сдвинуто на {delta:.3} с, реплик {lines}"
        ));
    }
    write_retimed(meeting, &doc, &updated, &shifted)?;
    Ok(format!("{name}: сдвинуто на {delta:.3} с, реплик {lines}"))
}

fn write_retimed(
    meeting: &Path,
    doc: &audio_transcribe::markdown::MeetingDoc,
    text: &str,
    data: &serde_json::Value,
) -> Result<()> {
    let relative = doc
        .frontmatter_value("audio_data")
        .and_then(audio_transcribe::yaml::Node::as_str)
        .unwrap_or_default();
    let artifact = meeting
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(relative);
    atomic_write_text(&artifact, &serde_json::to_string_pretty(data)?)?;
    atomic_write_text(meeting, text)
}

fn stats(args: StatsArgs) -> Result<()> {
    let store = StatsStore::open(audio_transcribe::stats::default_path());
    if args.clear {
        store.clear()?;
        println!("History cleared.");
        return Ok(());
    }
    let records = store.last(args.last)?;
    if records.is_empty() {
        println!("No history yet. Run 'audio-transcribe process' on an audio file first.");
        return Ok(());
    }
    println!("{}", format_table(&records));
    Ok(())
}

fn learn(args: LearnArgs) -> Result<()> {
    if !args.corrected_md.exists() {
        anyhow::bail!("file not found: {}", args.corrected_md.display());
    }
    let text = std::fs::read_to_string(&args.corrected_md)?;
    let line_regex =
        Regex::new(r"^\[\d+:\d+(?::\d+)?\]\s+[^:]+:\s+(.+)$").expect("valid line regex");
    let corrected: Vec<String> = text
        .lines()
        .filter_map(|line| {
            line_regex
                .captures(line)
                .map(|found| found[1].trim().to_string())
        })
        .collect();
    if corrected.is_empty() {
        anyhow::bail!("No transcript lines found in the Markdown file.");
    }

    let original_path = match args.original {
        Some(path) => path,
        None => {
            let candidate = args.corrected_md.with_extension("json");
            if !candidate.exists() {
                anyhow::bail!("Could not find original JSON. Pass --original path/to/result.json");
            }
            candidate
        }
    };
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&original_path)?)?;
    let original: Vec<String> = data
        .get("segments")
        .and_then(serde_json::Value::as_array)
        .map(|segments| {
            segments
                .iter()
                .map(|segment| {
                    segment
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default()
                        .trim()
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_default();

    let learned = learn_corrections(&original, &corrected);
    if learned.is_empty() {
        println!("No corrections found — transcripts appear identical.");
        return Ok(());
    }
    println!("\nFound {} correction(s):", learned.len());
    for (wrong, correct) in &learned {
        println!("  {wrong:30?} → {correct:?}");
    }
    let path = default_state_dir().join("corrections.yaml");
    save_learned(&path, &learned)?;
    println!("Saved to {}", path.display());
    Ok(())
}

fn attribute(args: AttributeArgs) -> Result<()> {
    let scope = match args.scope.as_str() {
        "segment" => Scope::segment(args.index.context("segment scope requires --index")?),
        "range" => Scope::range(
            args.start.context("range scope requires --start")?,
            args.end.context("range scope requires --end")?,
        )?,
        _ => Scope::cluster(args.start, args.end)?,
    };
    let applied = apply_correction(
        &args.meeting,
        &scope,
        &args.speaker,
        args.label.as_deref(),
        args.target_speaker.as_deref(),
        &args.author,
        &args.reason,
        args.base_version,
        args.at.as_deref(),
        None,
    )?;
    println!(
        "{}: версия {}, реплик {}, версия лога {}",
        args.meeting.display(),
        applied.version.version,
        applied
            .version
            .operations
            .first()
            .and_then(|operation| operation.get("segments"))
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0),
        log_path(&args.meeting).display(),
    );
    Ok(())
}

fn diarize(args: DiarizeArgs) -> Result<()> {
    let result = diarize_meeting(
        &args.meeting,
        &DiarizeMeetingOptions {
            audio_file: args.audio_file,
            min_speakers: args.min_speakers,
            max_speakers: args.max_speakers,
            num_speakers: args.speakers,
            expected_speakers: args.expected_speakers,
            diarizer: audio_transcribe::diarize::DiarizerBackend::resolve(
                args.diarizer.as_deref(),
            )?,
            force: args.force,
            at: args.at,
        },
    )?;
    println!(
        "Diarized: {} (reanalyze: true; segments: {}, clusters: {})",
        args.meeting.display(),
        result.segments,
        result.clusters
    );
    Ok(())
}

static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_sigint(_: libc::c_int) {
    // "Stop" stops recording, not processing: the open utterance is still finished.
    STOP.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[derive(clap::Args)]
struct FinishArgs {
    /// Where to recognise: `auto` (сервис, затем локально), `service`, `gigaam`, `whisper`.
    #[arg(long)]
    asr: Option<String>,
    /// Directory a live session wrote (`~/.audio-transcribe/live/<stamp>`).
    session: PathBuf,
    #[arg(short, long)]
    model: Option<String>,
    /// Local ggml model file; defaults to ~/.audio-transcribe/models/<model>.bin.
    #[arg(long)]
    model_path: Option<PathBuf>,
    /// Resident ASR service URL; empty disables it.
    #[arg(long)]
    service: Option<String>,
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Seconds to wait for the service before falling back to the local engine.
    #[arg(long, default_value_t = 60)]
    service_timeout: u64,
    /// Term list for the prompt; defaults to ~/.audio-transcribe/terms.txt.
    #[arg(long)]
    terms: Option<PathBuf>,
    /// Silero VAD model; when set, the canon cuts on speech segments instead of the RMS gate.
    #[arg(long)]
    vad: Option<PathBuf>,
    /// `quality` is the default here: the canon may take its time.
    #[arg(long, default_value = "quality")]
    mode: String,
    #[arg(long)]
    min_speech: Option<f64>,
    #[arg(long)]
    max_chunk: Option<f64>,
}

fn finish_mode(args: FinishArgs) -> Result<()> {
    let audio_file = args.session.join("audio.wav");
    let buffer = audio_transcribe::audio::load_mono_16k(&audio_file)
        .with_context(|| format!("нет записи {}", audio_file.display()))?;
    let model = args.model.unwrap_or_else(|| "large-v3".into());
    let terms_prompt =
        AsrParams::prompt_from_terms(&asr_whisper::load_terms(args.terms.as_deref()));
    let params = AsrParams::for_model(&model, terms_prompt.clone())?;
    let asr_choice = args.asr.as_deref().map(str::trim).unwrap_or("auto");
    let allow_service = !matches!(asr_choice, "gigaam" | "whisper");
    let service = if allow_service {
        audio_transcribe::asr_service::Service::resolve(
            args.service.as_deref(),
            args.token_file.as_deref(),
            &model,
            args.service_timeout,
        )?
    } else {
        None
    };
    // The canon must finish even when the service is down, so the local engine is the fallback.
    // The order, the pause and the guard live in the seam now (#70), so the canon cannot quietly
    // run a different engine than the draft did.
    let policy = match asr_choice {
        "service" => asr_router::Policy::ServiceOnly,
        "gigaam" | "whisper" => asr_router::Policy::LocalOnly,
        _ => asr_router::Policy::Auto,
    };
    let prefer_gigaam = !matches!(asr_choice, "whisper");
    let service = service.filter(|_| policy != asr_router::Policy::LocalOnly);
    let local = if policy == asr_router::Policy::ServiceOnly {
        None
    } else if service.is_none() {
        Some(asr_router::Local::Ready(load_local(
            &model,
            args.model_path.as_deref(),
            &params,
            &asr_whisper::load_terms(args.terms.as_deref()),
            false,
            0.0,
            prefer_gigaam,
        )?))
    } else {
        let (ready_model, ready_path) = (model.clone(), args.model_path.clone());
        let (ready_params, ready_terms) = (
            params.clone(),
            asr_whisper::load_terms(args.terms.as_deref()),
        );
        Some(asr_router::Local::Lazy(Box::new(move || {
            load_local(
                &ready_model,
                ready_path.as_deref(),
                &ready_params,
                &ready_terms,
                false,
                0.0,
                prefer_gigaam,
            )
        })))
    };
    let mut router = asr_router::Router::new(
        service.map(|service| {
            Box::new(asr_router::ServiceAdapter::new(service)) as Box<dyn asr_router::Adapter>
        }),
        local,
        policy,
    );
    let canon_ask = asr_router::Ask::dictation(
        &params.language,
        terms_prompt.as_deref(),
        std::time::Duration::from_secs(args.service_timeout),
    );

    let mut settings = live::Mode::parse(&args.mode)?.settings();
    settings.min_speech_s = args.min_speech.unwrap_or(settings.min_speech_s);
    settings.max_chunk_s = args.max_chunk.unwrap_or(settings.max_chunk_s);
    eprintln!(
        "канон, режим {}: минимум речи {:.0} с, потолок {:.0} с",
        args.mode, settings.min_speech_s, settings.max_chunk_s
    );
    // The canon cuts with the same planner as an import; the ceiling and the pause gate are the
    // only difference (#73). `--vad` still names an explicit model, the default one is implicit.
    let collected = {
        let vad = match args.vad.as_deref() {
            Some(path) => live::Vad::Path(path),
            // The canon's measured profile is the pause gate; VAD is opt-in until a VAD canon is
            // measured against the same reference (#73).
            None => live::Vad::Off,
        };
        let spans = live::plan_with(&buffer, live::Ceiling::Canon, settings, vad);
        if args.vad.is_some() {
            eprintln!("VAD: {} речевых блоков", spans.len());
        }
        spans
            .into_iter()
            .map(live::Span::into_chunk)
            .collect::<Vec<_>>()
    };

    let mut pieces: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut asr_s = 0.0;
    let mut speech_s = 0.0;
    for chunk in &collected {
        let started = std::time::Instant::now();
        speech_s += chunk.speech_s;
        let audio = audio_transcribe::audio::Audio {
            samples: chunk.samples.clone(),
            sample_rate: live::RATE,
        };
        let mut text: Option<String> = None;
        let decoded = match router.decode(&audio, &canon_ask, &STOP) {
            Ok(decoded) => decoded,
            // One bad chunk is not worth the whole recording: say so and keep the session.
            Err(error) if error.kind == asr_router::ErrorKind::Failed => {
                eprintln!("кусок пропущен: движок ответил ошибкой ({})", error.message);
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(fallback) = &decoded.fallback {
            eprintln!(
                "сервис отказал ({}); дальше локальный движок",
                fallback.reason
            );
        }
        if decoded.dropped.is_none() {
            text = Some(decoded.text);
        }
        asr_s += started.elapsed().as_secs_f64();
        if let Some(text) = text {
            let piece = live::join(pieces.last().map(String::as_str).unwrap_or(""), &text);
            if !piece.is_empty() {
                // The canon keeps the keys the window swaps it in by: `at_s` and `audio_s`.
                lines.push(format!(
                    "{}",
                    serde_json::json!({
                        "at_s": (chunk.start_s * 100.0).round() / 100.0,
                        "audio_s": (chunk.samples.len() as f64 / f64::from(live::RATE) * 100.0)
                            .round()
                            / 100.0,
                        "text": piece,
                    })
                ));
                pieces.push(piece);
            }
        }
    }

    let canon = pieces.join(" ");
    std::fs::write(args.session.join("canon.md"), format!("{canon}\n"))?;
    std::fs::write(args.session.join("canon_blocks.jsonl"), lines.join("\n"))?;
    let letters = canon.chars().filter(|c| !c.is_whitespace()).count();
    let punct = canon
        .chars()
        .filter(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '—' | '-'))
        .count();
    eprintln!(
        "канон: слов {} · кусков {} · asr {:.1} с · rtf {:.3} · пунктуации/1000 {:.1}",
        canon.split_whitespace().count(),
        collected.len(),
        asr_s,
        if speech_s > 0.0 {
            asr_s / speech_s
        } else {
            0.0
        },
        if letters > 0 {
            punct as f64 / letters as f64 * 1000.0
        } else {
            0.0
        }
    );
    Ok(())
}

/// Load the local engine behind the seam: GigaAM when its export is installed, whisper otherwise.
///
/// A free function rather than a closure: the router needs it eagerly (a machine without a service
/// must fail at start) and lazily (a healthy service makes two seconds and 2.3 GB pointless).
fn load_local(
    model: &str,
    explicit: Option<&Path>,
    params: &AsrParams,
    terms: &[String],
    hotwords: bool,
    boost: f32,
    prefer_gigaam: bool,
) -> Result<Box<dyn asr_router::Adapter>> {
    Ok(Box::new(live::LocalEngine::load(
        model,
        explicit,
        params,
        hotwords.then_some(live::Hotwords { terms, boost }),
        prefer_gigaam,
    )?))
}

fn asr_worker_mode(args: AsrWorkerArgs) -> Result<()> {
    // Measured on two noisy meeting fragments (issue #107): 0.25 widens Silero VAD speech
    // coverage from 48.7 s to 71.5 s of 120 s and recovers text without touching the CLI default.
    if std::env::var_os("AUDIO_TRANSCRIBE_VAD_THRESHOLD").is_none() {
        std::env::set_var("AUDIO_TRANSCRIBE_VAD_THRESHOLD", "0.25");
    }
    let engine = asr_worker::load_engine(&args.engine, &args.whisper_model)?;
    asr_worker::serve(&args.socket, engine)
}

fn live_mode(args: LiveArgs) -> Result<()> {
    if args.list_devices {
        for (index, name) in capture::list_inputs()?.iter().enumerate() {
            println!("{index}: {name}");
        }
        return Ok(());
    }
    let model = args.model.unwrap_or_else(|| "large-v3".into());
    let terms = asr_whisper::load_terms(args.terms.as_deref());
    let terms_prompt = AsrParams::prompt_from_terms(&terms);
    let mut params = AsrParams::for_model(&model, terms_prompt.clone())?;
    let language = args
        .language
        .clone()
        .unwrap_or_else(|| params.language.clone());
    params.language = language.clone();
    if args.no_timings {
        params.word_timings = false;
        params.dtw = false;
        eprintln!("decoding without token timestamps and DTW");
    }
    if let Some(entropy) = args.entropy_thold {
        std::env::set_var("AUDIO_TRANSCRIBE_DIAGNOSTIC", "1");
        params.entropy_thold = entropy;
        eprintln!("entropy threshold overridden to {entropy}");
    } else {
        params.validate()?;
    }
    // The ggml weights are looked up only when the whisper path is actually chosen: a machine that
    // has just the ONNX export must still be able to dictate.
    // Which engines this run allows. An explicit choice means exactly that engine: `--asr service`
    // must not quietly become whisper, and `--asr gigaam` must not reach for the service (#70 Q16).
    let policy = match args.asr.as_deref().map(str::trim) {
        Some("service") => asr_router::Policy::ServiceOnly,
        Some("gigaam") | Some("whisper") => asr_router::Policy::LocalOnly,
        _ => asr_router::Policy::Auto,
    };
    let prefer_gigaam = !matches!(args.asr.as_deref().map(str::trim), Some("whisper"));
    let service = if policy == asr_router::Policy::LocalOnly {
        None
    } else {
        audio_transcribe::asr_service::Service::resolve(
            args.service.as_deref(),
            args.token_file.as_deref(),
            &model,
            args.service_timeout,
        )?
    };
    if policy == asr_router::Policy::ServiceOnly && service.is_none() {
        anyhow::bail!(
            "ASR service URL не настроен: передайте --service URL, THUNDER_FORGE_ASR_URL или настройте {} / bb plugin config",
            "~/.local/share/bb-thunder-forge/asr-service.json"
        );
    }
    if let Some(service) = &service {
        eprintln!("ASR via service {} (local engine as fallback)", service.url);
        if let Some(prompt) = terms_prompt.as_deref() {
            eprintln!("terms prompt: {prompt}");
        }
    }
    // The local engine is only needed when there is no service or the service fails. GigaAM owns
    // the same live chunks as the import path, so the dictation follows the same choice.
    let local = if policy == asr_router::Policy::ServiceOnly {
        None
    } else if service.is_none() {
        // Fail at start, not on the first spoken word: a machine without a service must know now.
        Some(asr_router::Local::Ready(load_local(
            &model,
            args.model_path.as_deref(),
            &params,
            &terms,
            args.hotwords,
            args.hotword_boost,
            prefer_gigaam,
        )?))
    } else {
        let (ready_model, ready_path) = (model.clone(), args.model_path.clone());
        let (ready_params, ready_terms) = (params.clone(), terms.clone());
        let (hotwords, boost) = (args.hotwords, args.hotword_boost);
        Some(asr_router::Local::Lazy(Box::new(move || {
            load_local(
                &ready_model,
                ready_path.as_deref(),
                &ready_params,
                &ready_terms,
                hotwords,
                boost,
                prefer_gigaam,
            )
        })))
    };
    let mut router = asr_router::Router::new(
        service.map(|service| {
            Box::new(asr_router::ServiceAdapter::new(service)) as Box<dyn asr_router::Adapter>
        }),
        local,
        policy,
    );

    unsafe {
        libc::signal(
            libc::SIGINT,
            on_sigint as extern "C" fn(libc::c_int) as libc::sighandler_t,
        );
    }
    // One clock, one chunker, one rate for the whole run: every source hands over 16 kHz frames with
    // their position on the session scale, so nothing downstream knows which track they came from
    // (#75).
    let clock = audio_transcribe::source::Clock::new();
    // The adapter flushes its last second when it sees the stop; the signal handler still writes the
    // static, so the loop mirrors it here.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    // A file replay exercises the same chunker and engine without a microphone permission.
    let (rx, device) = match args.file.as_deref() {
        Some(path) => {
            let audio = audio_transcribe::audio::load_mono_16k(path)?;
            eprintln!(
                "replaying {} ({:.1}s at {} Hz)",
                path.display(),
                audio.duration_s(),
                audio.sample_rate
            );
            (audio_transcribe::source::file(&audio), None)
        }
        None => {
            let (frames, device) =
                audio_transcribe::source::microphone(clock.clone(), stop.clone())?;
            eprintln!(
                "recording from {:?} at {} Hz, {} channel(s); Ctrl+C to stop",
                device.device, device.sample_rate, device.channels
            );
            (frames, Some(device))
        }
    };

    let mut settings = live::Mode::parse(&args.mode)?.settings();
    settings.min_speech_s = args.min_speech.unwrap_or(settings.min_speech_s);
    settings.silence_s = args.silence;
    settings.max_chunk_s = args.max_chunk.unwrap_or(settings.max_chunk_s);
    eprintln!(
        "mode {}: минимум речи {:.0} с, потолок {:.0} с",
        args.mode, settings.min_speech_s, settings.max_chunk_s
    );
    let mut chunker = live::Chunker::new(settings);
    // The session clock starts with the session, before the first frame has a place on it.
    clock.start();
    let mut session = live::SessionFiles::create()?;
    let mut system_frames: Option<std::sync::mpsc::Receiver<audio_transcribe::source::Frame>> =
        None;
    // One chunker per source, not one for both: two tracks share a rate now (#75), not a chunker —
    // frames of two sources in one chunker would split every utterance between them and count the
    // clock twice. The desktop keeps the same rule per lane (`record::Lane`).
    let mut system_chunker: Option<live::Chunker> = None;
    let mut system_track: Option<audio_transcribe::capture_system::SystemCapture> = None;
    if args.system {
        let (frames, capture) = audio_transcribe::source::system_tap(clock.clone(), true)?;
        eprintln!(
            "system track: {} Hz, {} channel(s)",
            capture.native_rate, capture.native_channels
        );
        system_frames = Some(frames);
        system_chunker = Some(live::Chunker::new(settings));
        system_track = Some(capture);
    }

    eprintln!("saving the session to {}", session.dir().display());
    let mut shown = String::new();
    let mut audio_s = 0.0;
    let mut asr_times: Vec<f64> = Vec::new();
    let mut empty = 0usize;
    let mut invented = 0usize;

    // One seam for every engine (#70): the order, the pause after a service failure and the
    // invented-text guard live in the router, so the session cannot drift from the window or canon.
    let (ask_language, ask_terms) = (language.clone(), terms_prompt.clone());
    let ask_timeout = std::time::Duration::from_secs(args.service_timeout);
    // A failed chunk must not cost the recording: the session file is only finalised on the way
    // out, so an `ort` hiccup on minute 80 used to leave an hour of audio with no header.
    let mut handle =
        |chunk: live::Chunk, session: &mut live::SessionFiles, source: &str| -> Result<()> {
            let live::Chunk {
                samples,
                start_s,
                speech_s,
                peak,
            } = chunk;
            let audio = audio_transcribe::audio::Audio {
                samples,
                sample_rate: live::RATE,
            };
            let ask = asr_router::Ask::dictation(&ask_language, ask_terms.as_deref(), ask_timeout);
            let started = std::time::Instant::now();
            let decoded = router.decode(&audio, &ask, &STOP)?;
            let seconds = started.elapsed().as_secs_f64();
            // The seam says what happened; the terminal says it in its own voice (#70 Q21).
            if let Some(fallback) = &decoded.fallback {
                eprintln!(
                    "service failed ({}); falling back to the local engine",
                    fallback.reason
                );
            }
            audio_s += speech_s;
            asr_times.push(seconds);
            match decoded.dropped {
                Some(asr_router::DropReason::Invented) => {
                    invented += 1;
                    eprintln!(
                        "[{speech_s:.1}s audio / {seconds:.1}s asr] invented text dropped: {}",
                        decoded.text
                    );
                    return Ok(());
                }
                Some(asr_router::DropReason::Empty) => {
                    empty += 1;
                    eprintln!("[{speech_s:.1}s audio / {seconds:.1}s asr] no text");
                    return Ok(());
                }
                None => {}
            }
            let piece = live::join(&shown, &decoded.text);
            if piece.is_empty() {
                return Ok(());
            }
            shown.push(' ');
            shown.push_str(&piece);
            session.write_chunk(start_s, speech_s, seconds, source, &piece)?;
            eprintln!("[{source} {speech_s:.1}s audio / {seconds:.1}s asr / peak {peak:.0}]");
            if source == "система" {
                println!("[система] {piece}");
            } else {
                println!("{piece}");
            }
            Ok(())
        };

    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(frame) => feed(
                frame,
                &mut chunker,
                &mut session,
                &mut handle,
                "микрофон",
                true,
            )?,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        // The tap keeps its own stream: a microphone that dies must not take its audio with it.
        if let (Some(receiver), Some(tap)) = (system_frames.as_ref(), system_chunker.as_mut()) {
            while let Ok(frame) = receiver.try_recv() {
                feed(frame, tap, &mut session, &mut handle, "система", false)?;
            }
        }
        if STOP.load(std::sync::atomic::Ordering::SeqCst) {
            stop.store(true, std::sync::atomic::Ordering::SeqCst);
            break;
        }
    }
    // Both sources hand over what they were holding when they saw the stop — the microphone its
    // block, the tap its padded tail — so the channels are read out before the last chunk closes.
    // Stopping the tap first makes it pad to the clock and close; the microphone flushes by itself.
    if let Some(capture) = system_track.as_mut() {
        capture.stop();
    }
    drop(device);
    // A replay has nothing buffered: its frames are all in the channel already, and reading them
    // after Ctrl+C would finish a file the operator just stopped.
    let deadline = if args.file.is_some() {
        std::time::Instant::now()
    } else {
        std::time::Instant::now() + audio_transcribe::source::TAIL_WAIT
    };
    while std::time::Instant::now() < deadline {
        let mut arrived = false;
        match rx.recv_timeout(std::time::Duration::from_millis(20)) {
            Ok(frame) => {
                arrived = true;
                feed(
                    frame,
                    &mut chunker,
                    &mut session,
                    &mut handle,
                    "микрофон",
                    true,
                )?;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if let (Some(receiver), Some(tap)) = (system_frames.as_ref(), system_chunker.as_mut()) {
            while let Ok(frame) = receiver.try_recv() {
                arrived = true;
                feed(frame, tap, &mut session, &mut handle, "система", false)?;
            }
        }
        if !arrived {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
    if let Some(chunk) = chunker.flush() {
        eprintln!("finishing the last utterance…");
        if let Err(error) = handle(chunk, &mut session, "микрофон") {
            eprintln!("кусок не обработан: {error}");
        }
    }
    if let Some(tap) = system_chunker.as_mut() {
        if let Some(chunk) = tap.flush() {
            if let Err(error) = handle(chunk, &mut session, "система") {
                eprintln!("кусок не обработан: {error}");
            }
        }
    }
    if let Some(mut capture) = system_track {
        let timeline = capture.timeline.clone();
        capture.stop();
        // Take, not clone: an hour of the track is ~230 MB and nothing reads it afterwards.
        let track = timeline.lock().map(|mut track| track.take());
        let samples = track.unwrap_or_default();
        let (seconds, peak) = live::write_system_track(session.dir(), samples)?;
        eprintln!("system track: {seconds:.2} s on the session clock, peak {peak:.3}");
    }
    let draft = live::SessionFiles::draft_from_chunks(session.dir())
        .unwrap_or_else(|| shown.trim().to_string());
    let saved = session.finish(&draft)?;
    eprintln!("saved {}", saved.display());
    report(&asr_times, audio_s, empty, invented);
    Ok(())
}

/// One frame through both of a session's sides: the file, the chunker, the engine.
///
/// A chunk the engine could not decode is logged, not fatal: the session file still needs its header
/// and draft, so one lost reply beats a lost recording.
fn feed(
    frame: audio_transcribe::source::Frame,
    chunker: &mut live::Chunker,
    session: &mut live::SessionFiles,
    handle: &mut dyn FnMut(live::Chunk, &mut live::SessionFiles, &str) -> Result<()>,
    source: &str,
    writes: bool,
) -> Result<()> {
    // One track owns `audio.wav`; the other is recognised and kept in its own file (`system.wav`
    // from the tap's timeline). Writing both into one file interleaved two streams (#75).
    if writes {
        session.write_frames(&frame.samples)?;
    }
    if let Some(chunk) = chunker.push(&frame) {
        if let Err(error) = handle(chunk, session, source) {
            eprintln!("кусок не обработан: {error}");
        }
    }
    Ok(())
}

fn report(asr_times: &[f64], audio_s: f64, empty: usize, invented: usize) {
    let total: f64 = asr_times.iter().sum();
    let mut sorted = asr_times.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    eprintln!(
        "chunks {} · speech {:.1}s · asr {:.1}s · rtf {:.3} · median {:.1}s · max {:.1}s · empty {empty} · invented {invented}",
        asr_times.len(),
        audio_s,
        total,
        if audio_s > 0.0 { total / audio_s } else { 0.0 },
        median,
        sorted.last().copied().unwrap_or(0.0),
    );
}
