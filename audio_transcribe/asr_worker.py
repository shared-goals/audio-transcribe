"""Resident ASR worker for the short-request service (issue #4).

One process holds the ``mlx-whisper large-v3`` model warm and answers JSON-lines
requests over a Unix socket; the Rust HTTP front in ``service/`` owns queueing,
timeouts and the worker lifecycle.

There is one pass: the production VAD + ``mlx-whisper`` final text. A failed
final pass is reported as ``ok: false``; the service returns an error and the
client decides what to do instead of silently degrading to unpunctuated text.

Run as ``python -m audio_transcribe.asr_worker --socket <path>``.
"""

from __future__ import annotations

import argparse
import json
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from audio_transcribe.stages.preprocess import preprocess
from audio_transcribe.stages.transcribe import MlxVadOptions, transcribe_mlx_vad

DEFAULT_WHISPER_MODEL = "large-v3"


def _prepare_audio(path: str) -> str:
    """Convert any recorded container to 16 kHz mono WAV next to the source."""
    output = str(Path(path).with_suffix("")) + ".16k.wav"
    return preprocess(path, output, remove_silence=False)


class WhisperEngine:
    """Production VAD + ``mlx-whisper`` final pass, model kept warm."""

    def __init__(self, model: str = DEFAULT_WHISPER_MODEL) -> None:
        self.model = model

    def __call__(self, audio_16k: str, language: str | None, prompt: str) -> str:
        result, _audio = transcribe_mlx_vad(
            audio_16k,
            self.model,
            language or "",
            MlxVadOptions(initial_prompt=prompt or None),
            keep_model=True,
        )
        segments = result.get("segments") or []
        return " ".join(str(seg.get("text", "")).strip() for seg in segments).strip()


class Worker:
    """Executes one transcription request; the engine is injectable for tests."""

    def __init__(
        self,
        whisper: Callable[[str, str | None, str], str],
        prepare: Callable[[str], str] = _prepare_audio,
    ) -> None:
        self.whisper = whisper
        self.prepare = prepare
        self.lock = threading.Lock()

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = request.get("id")
        audio = request.get("audio")
        if not isinstance(audio, str) or not Path(audio).is_file():
            return {"id": request_id, "ok": False, "error": f"audio file not found: {audio!r}"}
        language = request.get("language") or None
        prompt = str(request.get("prompt") or "")
        started = time.monotonic()
        # shortcut: requests are serialized because the engine is stateful and
        # the model host has 16 GB; raise this only with a measured memory budget.
        with self.lock:
            prepared = self.prepare(audio)
            whisper_started = time.monotonic()
            try:
                text = self.whisper(prepared, language, prompt)
            except Exception as exc:
                return {
                    "id": request_id,
                    "ok": False,
                    "error": f"final pass failed: {type(exc).__name__}: {exc}",
                    "timings_ms": {"total": round((time.monotonic() - started) * 1000)},
                }
            whisper_ms = round((time.monotonic() - whisper_started) * 1000)
        return {
            "id": request_id,
            "ok": True,
            "text": text,
            "timings_ms": {
                "whisper": whisper_ms,
                "total": round((time.monotonic() - started) * 1000),
            },
        }


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        worker: Worker = self.server.worker  # type: ignore[attr-defined]
        for line in self.rfile:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                response = {"id": None, "ok": False, "error": f"invalid json: {exc}"}
            else:
                # One broken request must not kill the connection for the next one.
                try:
                    response = worker.handle(request)
                except Exception as exc:
                    response = {"id": request.get("id"), "ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.wfile.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, socket_path: str, worker: Worker) -> None:
        self.worker = worker
        super().__init__(socket_path, _Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resident ASR worker for the audio-transcribe service.")
    parser.add_argument("--socket", required=True, help="Unix socket path to listen on")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    # Accepted for one-hop compatibility with existing plists; T-one was removed.
    parser.add_argument("--tone-model-dir", help=argparse.SUPPRESS)
    parser.add_argument("--tone-prompt", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.tone_model_dir or args.tone_prompt:
        print("T-one fallback removed; ignoring --tone-model-dir/--tone-prompt", file=sys.stderr, flush=True)

    socket_path = Path(args.socket)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        socket_path.unlink()

    worker = Worker(WhisperEngine(args.whisper_model))
    server = _Server(str(socket_path), worker)
    print(f"asr worker listening on {socket_path}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if socket_path.exists():
            socket_path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
