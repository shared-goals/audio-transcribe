# audio-transcribe

Local audio transcription pipeline that processes recorded meetings into structured Obsidian notes. Runs entirely on macOS with no cloud APIs.

## Pipeline

```
Audio (WAV/M4A/MP3)
  → preprocess (ffmpeg: 16kHz mono WAV)
  → transcribe (WhisperX / MLX)
  → align (wav2vec2)
  → diarize (pyannote, optional)
  → format (Markdown meeting note)
```

## Install

```zsh
curl -fsSL https://raw.githubusercontent.com/shared-goals/audio-transcribe/main/install.sh | zsh
```

The installer handles Homebrew, ffmpeg, uv, the Python package, PATH setup, and HuggingFace token configuration.

The installer uses the latest supported tagged release (`0.25.0`) and installs the complete optional ML stack. For a lightweight CLI-only development environment, use `uv sync`. Backend-specific development installs use `uv sync --extra mlx`, `--extra whisperx`, or `--extra diarization`; `--extra ml` installs everything.

### Requirements

- macOS (Apple Silicon)
- HuggingFace token with accepted pyannote licenses ([speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1), [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0))

## Usage

### Transcribe a meeting

```zsh
# Fast pass (default): transcribe + align → meeting note
audio-transcribe process recording.m4a

# Save output to a specific directory
audio-transcribe process recording.m4a -o meetings/

# Full pass: includes speaker diarization (slower)
audio-transcribe process recording.m4a -o meetings/ --full

# Also generate a plain transcript
audio-transcribe process recording.m4a -o meetings/ --transcript transcript.md
```

### Choose a backend

Three transcription backends are available:

```zsh
# mlx-vad (default) — Apple Silicon GPU with VAD chunking, fastest
audio-transcribe process recording.m4a --backend mlx-vad

# mlx — Apple Silicon GPU, single-pass
audio-transcribe process recording.m4a --backend mlx

# whisperx — CPU via ctranslate2, slowest but most compatible
audio-transcribe process recording.m4a --backend whisperx
```

### Language and model

```zsh
# Set language (default: ru)
audio-transcribe process recording.m4a -l en

# Set Whisper model (default: large-v3)
audio-transcribe process recording.m4a -m medium
```

### Skip stages

```zsh
# Skip alignment
audio-transcribe process recording.m4a --no-align

# Skip diarization (already skipped in fast pass)
audio-transcribe process recording.m4a --full --no-diarize
```

### Post-process existing meeting notes

```zsh
# Add speaker diarization to an existing note
audio-transcribe diarize meetings/2026-03-01-standup.md

# Rust CLI: offline sherpa-onnx diarization (exact cluster count with --speakers)
scripts/install-sherpa-diar-models.sh
audio-transcribe diarize meetings/2026-03-01-standup.md --speakers 2 --diarizer sherpa --force
# polyvoice VBx fallback: --diarizer polyvoice (or AUDIO_TRANSCRIBE_DIARIZER=polyvoice)

# Auto-identify speakers using voice database
audio-transcribe identify meetings/2026-03-01-standup.md

# Apply speaker mapping from frontmatter
audio-transcribe update meetings/2026-03-01-standup.md
```

### Speaker management

```zsh
audio-transcribe speakers list
audio-transcribe speakers forget "Name"
```

### Statistics and recommendations

```zsh
# View historical run stats
audio-transcribe stats --last 5

# Get backend recommendation for a file
audio-transcribe recommend recording.m4a

# Learn corrections from an edited transcript
audio-transcribe learn corrected-transcript.md
```

### Machine-readable output

```zsh
# JSON-lines output (no TUI, for scripting)
audio-transcribe process recording.m4a --json
```

### Private ASR and diarization benchmarks

Benchmark inputs and outputs stay in an explicitly selected private dataset directory. `prepare` imports the current note only as an editable draft and creates a draft vocabulary. Before running candidates, accept the transcript as `reference-transcript.md`, set `reference_status` and `reference_sha256`, review `vocabulary.txt`, set `vocabulary_status` and `vocabulary_sha256`, and add explicit `models.baseline` and `models.russian` definitions to `benchmark.json`.

```zsh
audio-transcribe benchmark prepare recording.mp3 --current-note current-note.md --dataset private-benchmark
audio-transcribe benchmark run-asr --dataset private-benchmark --candidate baseline
audio-transcribe benchmark run-asr --dataset private-benchmark --candidate vocabulary
audio-transcribe benchmark run-asr --dataset private-benchmark --candidate russian
audio-transcribe benchmark evaluate-asr --dataset private-benchmark
audio-transcribe benchmark report --dataset private-benchmark
audio-transcribe benchmark run-asr --dataset private-benchmark --candidate winner-context
audio-transcribe benchmark run-diarization --dataset private-benchmark --candidate pyannote-3.1
audio-transcribe benchmark run-diarization --dataset private-benchmark --candidate community-1
audio-transcribe benchmark run-diarization --dataset private-benchmark --candidate community-1-exclusive
audio-transcribe benchmark evaluate-diarization --dataset private-benchmark
audio-transcribe benchmark report --dataset private-benchmark
```

The four ASR candidates are the generic baseline, the baseline with reviewed `vocabulary.txt` passed as Whisper's `initial_prompt`, the explicitly configured Russian model, and the initial winner retested with previous-text context. Diarization requires an accepted `reference-speakers.json` and the frozen winning aligned-ASR checksum, then compares pyannote 3.1, Community-1, and Community-1 exclusive word assignment. Every ASR and diarization evaluation is bound to the exact candidate `result.json` checksum in addition to the accepted audio, transcript, vocabulary, aligned ASR, and speaker-reference checksums; rerunning either kind of candidate invalidates its previous evaluation before artifact replacement begins, so even a partial write cannot leave trusted stale evidence, while a payload that cannot be serialized leaves the previous artifacts and evaluation untouched. Legacy unbound evaluations must be regenerated. The combined report recomputes the ASR winner from current checksum-validated runs, rejects an aligned result from any other candidate, validates all diarization metrics before ranking, and ranks safety-eligible candidates by DER, confusion, word-speaker accuracy, fragmentation, and total ASR+alignment+diarization runtime, with 30/60/120-minute forecasts and a 2× gate against the original ASR+alignment+pyannote 3.1 baseline. Failed gated-model access is retained without deleting successful sibling runs. These commands do not change the production model or backend defaults.

### Profiles, resume, and templates

Interrupted runs resume automatically from `~/.audio-transcribe/runs/`. Use `--force` for a clean run, `--restart-from align` to invalidate one stage and everything after it, or `--keep-workdir` to retain normalized audio.

Profiles live in `~/.config/audio-transcribe/config.toml`:

```toml
[profiles.fast]
language = "ru"
model = "large-v3"
backend = "mlx-vad"
no_diarize = true

[profiles.full]
backend = "mlx-vad"
no_diarize = false
template = "~/templates/meeting.md"
```

Templates may use `{{title}}`, `{{meeting_note}}`, and `{{transcript}}`; at least one content placeholder is required.

```zsh
audio-transcribe process recording.m4a --profile fast
```

### Unattended worker

```zsh
audio-transcribe doctor
audio-transcribe worker enqueue recording.m4a -o meetings/
audio-transcribe worker run --once
audio-transcribe worker run --watch incoming/ -o meetings/
audio-transcribe worker status --json
audio-transcribe worker retry 42
```

The queue is SQLite-backed and survives restarts. Failed jobs retry with exponential backoff and move to a visible dead-letter state after their attempt limit.

For launchd, copy `scripts/com.demo.audio-transcribe-worker.plist.template`, replace its four placeholders, and point `__WORKER_SCRIPT__` at the executable `scripts/audio-transcribe-worker.sh`. `audio-transcribe worker status --json` is the health check; a running LaunchAgent alone is not considered healthy.

### ASR service for short requests

`audio-transcribe process` loads the model on every call (9 s for a 7 s recording), which is too slow for voice input in an agent composer. The service keeps the model warm:

```zsh
# build once, on the same architecture as the target host
cargo build --release --manifest-path service/Cargo.toml

# the Rust front owns HTTP, the queue and timeouts; the Python worker owns ASR
python -m audio_transcribe.asr_worker --socket ~/.audio-transcribe/asr.sock

ASR_WORKER_CMD="$PWD/.venv/bin/python -m audio_transcribe.asr_worker" \
ASR_TOKEN_FILE=~/asr-token ASR_BIND=127.0.0.1:8765 \
  ./service/target/release/audio-transcribe-service

curl -H "Authorization: Bearer $(cat ~/asr-token)" \
  -F file=@voice.webm -F language=ru http://127.0.0.1:8765/v1/audio/transcriptions
curl http://127.0.0.1:8765/health
```

`POST /v1/audio/transcriptions` accepts the OpenAI-compatible multipart fields `file`, `model`, `language`, `prompt` and `response_format` (`json` by default, `text` for plain output). The production Python worker returns the `mlx-vad` path with `mlx-whisper large-v3`, so punctuation and casing match `process`. There is no T-one fallback: a failed final pass is returned as `ok:false` / HTTP 502, so the client sees an error instead of silently receiving unpunctuated text.

#### Rust worker (GigaAM Multilingual v2 ru+en / GigaAM-v4 / whisper.cpp)

The CLI binary also owns a resident Rust worker speaking the same Unix-socket JSON-lines protocol, so the HTTP front stays unchanged:

```zsh
scripts/install-gigaam-ml-model.sh   # pinned GGUF Q8_0 + sha256 into ~/.audio-transcribe/models/gigaam-multilingual-v2-ruen/

ASR_WORKER_CMD="$PWD/rust/target/release/audio-transcribe asr-worker --engine gigaam" \
ASR_TOKEN_FILE=~/asr-token ASR_BIND=127.0.0.1:8765 \
  ./service/target/release/audio-transcribe-service
```

Default `--engine auto` / `--engine gigaam` loads **GigaAM Multilingual v2 ru+en** (`transcribe-cpp` GGUF Q8_0, Metal) from `~/.audio-transcribe/models/gigaam-multilingual-v2-ruen/` when installed. Pass `language: "ru"` — in this GGUF slot `"ru"` holds the averaged `(E_ru + E_en)/2` embedding (`None`/`"auto"` would pick slot 0). Fallback order: GigaAM Multilingual v2 → GigaAM-v4 ONNX (`~/.audio-transcribe/models/gigaam-v4`) → (`auto` only) whisper.cpp. Explicit pins: `--engine gigaam-ml` (Multilingual v2 only), `gigaam-v4` (old ONNX), `whisper`. Multilingual v2 decodes the whole request in one `session.run` (internal overlapping long-form windows, no VAD hard cuts) and passes the same `live::guard_text` filter; v4 and whisper use `live::plan` speech blocks (Silero VAD, 30 s ceiling). The worker returns `{"text": ..., "engine": "gigaam-ml-v2-ruen" | "gigaam-v4" | "<whisper-model>"}`. `GET /health` reports `version`, `worker_kind` (`rust`/`python`), `worker_cmd` and the last `engine`; every `transcribe` event logs `engine`. T-one was removed from both workers: when no engine can load, the worker exits and the service logs `worker_start_failed`; a decode failure is returned as `ok:false`/HTTP 502, never a silent substitution.

**Benchmark gate 2026-12-31 on Mac Studio M5 (issue #116/#107 re-evaluation; 13 clips: 5 Handy dictations with reference text + 5 meeting phrases + three 120 s noisy meeting fragments; warm latencies, Multilingual v2 via `transcribe-cpp` Q8_0 `full` internal windowing, GigaAM-v4 via Rust `asr-worker` with `live::plan`, Python/MLX via `POST /v1/audio/transcriptions` `large-v3`; automatic metrics only, no human-checked gold transcripts — manual acceptance deferred by session decision):**

| clip group | engine | warm time (RTF) | chars | punct / 1000 | notes |
|---|---|---|---|---|---|
| noisy 120 s A/B/C (3 clips total) | Python/MLX large-v3 | 8.66–10.49 s (~0.09) | 2897 | 21–42 | repeat-stable |
| noisy 120 s A/B/C | Rust GigaAM-v4 | 2.21–3.06 s (~0.022) | 3139 | — | relWER vs MLX 26.8 % |
| noisy 120 s A/B/C | Rust Multilingual v2 | **0.40–0.47 s (0.0033–0.0039)** | **3233** | **36–61** | relWER vs MLX 26.8 %; repeat_stable 100 %; RSS ~234–250 MB (mapped weights excluded) |
| 5 short Handy phrases | Python/MLX | 0.61–1.76 s | — | — | — |
| 5 short Handy phrases | Rust GigaAM-v4 | 0.10–0.34 s | — | — | WER vs Handy history text: mean 6.96 % |
| 5 short Handy phrases | Rust Multilingual v2 | **0.033–0.061 s** | — | — | WER vs Handy history text: mean 9.62 % (brand/product names `Chez`/`Pi`/`NoS Research` weaker on 1 phrase); corpus WER on 100 ref words 9.0 % in M4 Air probe |

Multilingual v2 on the noisy meeting fragments is **not worse than Python/MLX by automatic metrics** (more speech characters/words retained, equal or better punctuation density, ~20–25× faster warm decode, smaller resident footprint), and passes the repeat-stability check. Perceived trade-off: English brand/product names get phonetically transliterated. System LaunchDaemon switch requires root edit of `/Library/LaunchDaemons/com.demo.audio-transcribe-asr.plist` (`ASR_WORKER_CMD` → `/Users/demo/bin/audio-transcribe asr-worker --engine gigaam`); Python worker and `large-v3` remain installed as rollback. For reference, the historical 2026-12-16/17 gate of GigaAM-v4-only worker is preserved below.

**Benchmark gate 2026-12-16/17 (Mac Studio M5, 6 clips, 13 requests per engine, no accepted WER reference yet — #22/#23; worker uses Silero VAD threshold 0.25 and the live invented-text guard):**

| clip | engine | warm s (RTF) | cold s | peak RSS | chars / words | punct per 1000 | repeat stable |
|---|---|---|---|---|---|---|---|
| 9 s | python/MLX | 0.46 (0.052) | 3.99 | 3.9 GB | 47 / 7 | 97.6 | yes |
| 9 s | Rust GigaAM | **0.15 (0.016)** | 7.61* | **1.8 GB** | 47 / 7 | 97.6 | yes |
| 9 s | Rust whisper | 0.49 (0.055) | **1.32** | 3.4 GB | 49 / 8 | 95.2 | yes |
| 27 s | python/MLX | 1.27 (0.047) | — | 4.3 GB | 125 / 24 | 0.0 | yes |
| 27 s | Rust GigaAM | **0.62 (0.023)** | — | 3.0 GB | 245 / 46 | **89.1** | yes |
| 27 s | Rust whisper | 1.56 (0.058) | — | 3.9 GB | 189 / 35 | 38.7 | yes |
| 63 s | python/MLX | 3.76 (0.060) | — | 4.4 GB | 449 / 79 | 72.6 | yes |
| 63 s | Rust GigaAM | **1.57 (0.025)** | — | 6.9 GB | 561 / 102 | **95.0** | yes |
| 63 s | Rust whisper | 2.75 (0.044) | — | 3.5 GB | 515 / 90 | 84.3 | yes |
| 150 s | python/MLX | 10.21 (0.068) | — | 4.4 GB | 1890 / 320 | **63.4** | yes |
| 150 s | Rust GigaAM | **3.98 (0.027)** | — | 7.0 GB | 1921 / 330 | 51.4 | yes |
| 150 s | Rust whisper | 7.14 (0.048) | — | 3.5 GB | 1823 / 309 | 50.0 | yes |
| meeting 120 s A | python/MLX | 8.37 (0.070) | — | 4.4 GB | **862 / 166** | 107.4 | yes |
| meeting 120 s A | Rust GigaAM | **2.33 (0.019)** | — | 4.7 GB | 249 / 47 | 88.7 | yes |
| meeting 120 s A | Rust whisper | 7.05 (0.059) | — | 4.0 GB | 433 / 79 | 84.5 | yes |
| meeting 120 s B | python/MLX | 7.66 (0.064) | — | 4.1 GB | 641 / 106 | **67.2** | yes |
| meeting 120 s B | Rust GigaAM | **2.48 (0.021)** | — | 5.0 GB | 447 / 70 | 55.7 | yes |
| meeting 120 s B | Rust whisper | 7.27 (0.061) | — | 4.0 GB | 839 / 135 | 65.2 | yes |

\* Cold GigaAM was 2.77 s in the first run and 7.61 s in the second (machine load); warm latencies did not change. Texts on 9 s match; on 27/63/150 s Rust GigaAM produces full punctuation/case and more coherent text than MLX (`relWER` against the MLX baseline 129%/57%/14% — the baseline is the shorter unpunctuated output, not a gold reference). On the two real noisy meeting fragments GigaAM is much faster but drops most speech (meeting A: Silero VAD threshold 0.25 widened coverage from 48.7 s to 71.5 s of 120 s and recovered 187→249 chars, still far below MLX 862; whisper 433/839 vs 862/641 — closer, but still not parity on A), and whisper.cpp still emits invented tails on noise that the live guard now drops. **Verdict: the gate does not pass for a production default switch; the production M5 service stays on the Python/MLX worker as rollback.** The Rust worker is delivered and verified behind the existing HTTP contract on a temporary M5 port (401 without/wrong token, abort/parallel requests, `bb voice transcribe`, `/health` showing `gigaam-v4`), and can be selected with `ASR_WORKER_CMD` after the gate is green.

Measured 2026-11-12 on a Mac mini M4 (`asr-host`) for the production path: first call 7.2 s (model load), then 1.8 s for a 9 s recording; 27 s of audio takes 13.6 s and 63 s takes 31.8 s, so the service targets short requests, not meetings.

For launchd, copy `scripts/com.demo.audio-transcribe-asr.plist.template`, replace the placeholders, and keep `ASR_BIND` on loopback unless the client reaches the host over the overlay network; `ASR_TOKEN_FILE` must stay `0600`. The worker is a child of the service and is killed with it, so stopping the service leaves no orphan process.

Configuration is read from the environment: `ASR_BIND`, `ASR_SOCKET`, `ASR_TOKEN_FILE`, `ASR_WORKER_CMD`, `ASR_WHISPER_MODEL`, `ASR_LANGUAGE` (default `ru`), `ASR_TIMEOUT_S` (default 60). The priority scheduler adds `ASR_LIVE_WORKERS` (default 2 independent Unix-socket workers), `ASR_QUEUE_MAX` (default 8 waiting requests), `ASR_QUEUE_WAIT_MS` (default 8000, early HTTP 429 with `Retry-After: 1` when the live queue wait expires), and `AUDIO_TRANSCRIBE_LEASE_DIR` (default `$HOME/.audio-transcribe/leases`). `AUDIO_TRANSCRIBE_SCHEDULER=legacy` restores the old single-worker blocking behavior. Each `transcribe` event includes `scheduler` (`mode`, `priority`, `workers`, `queue_depth`, `queue_wait_ms`, `batch`, `decision`); rejected requests also write `queue_reject`.

Batch `audio-transcribe process` in the default priority mode takes a bounded slot (`AUDIO_BATCH_MAX_CONCURRENT=1`, `AUDIO_BATCH_QUEUE_WAIT_S`), lowers its nice (`AUDIO_BATCH_NICE=10`), caps ORT/whisper threads to `cores - max(2, cores/4)` (`AUDIO_BATCH_THREADS`, `AUDIO_BATCH_RESERVE_CORES`), and writes a lease JSON visible to the service. Combine with `AUDIO_TRANSCRIBE_SCHEDULER=legacy` to restore the previous unmanaged run.

### Service logs

The service appends one JSON line per request and lifecycle event to `ASR_LOG_FILE` (`service_start`, `worker_start`, `worker_dropped`, `transcribe`, `unauthorized`) and rotates that file by size: `ASR_LOG_MAX_BYTES` (default 4 MiB) with `ASR_LOG_KEEP` rotations (default 5), so the log is bounded at 24 MiB and never needs a cleanup job. Per-request worker output does not go to launchd's stdio files, which therefore only carry startup lines.

```zsh
scripts/asr_log_review.py --hours 24          # human summary
scripts/asr_log_review.py --hours 24 --json   # machine summary
scripts/asr_log_review.py --hours 24 --only-anomalies   # silent when clean (cron)
scripts/asr_log_review.py --hours 24 --fail-on-anomaly  # exit 2 on findings
```

The review flags error rate above 5 %, p95 above 15 s, worker restarts, token rejections, broken lines and an empty window — coarse thresholds meant to catch a broken service, not to grade latency.

## Updates

Updates are explicit and always select the latest stable release tag. The CLI never mutates its own environment during an unrelated command:

```zsh
audio-transcribe self-update
```

`self-update` reads tags from the public GitHub mirror (`shared-goals/audio-transcribe`), which is a release-only sanitized snapshot: it carries no `.github` workflows or Dependabot config, so CI checks and dependency-update PRs live in the private repository and never appear there.

## Output

Each run produces a Markdown meeting note with YAML frontmatter (speakers, audio data path, timestamps) and a Transcript section. Optional downstream LLM post-processing can add sections such as Summary, Key Points, Decisions, and Action Items. This analysis step is outside `audio-transcribe` and may use any local or hosted model or provider.

## Development

```zsh
uv sync
uv sync --extra ml        # required for real transcription
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run pytest
```

Run the real Apple Silicon smoke test after changing the ML stack:

```zsh
AUDIO_TRANSCRIBE_SMOKE_AUDIO=/path/to/short-trusted.wav uv run --extra ml pytest -m ml_smoke
```

## License

[MIT](LICENSE)
