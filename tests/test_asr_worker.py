import json
import os
import shutil
import socket
import tempfile
import threading

from audio_transcribe import asr_worker


def _call(worker, request):
    """Serve one request through the real socket loop, return the parsed response."""
    # AF_UNIX paths are capped at ~104 bytes, so not pytest's tmp_path.
    short_dir = tempfile.mkdtemp(prefix="asr-t-")
    socket_path = os.path.join(short_dir, "s.sock")
    server = asr_worker._Server(socket_path, worker)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(socket_path)
    client.sendall((json.dumps(request) + "\n").encode())
    chunks = b""
    while not chunks.endswith(b"\n"):
        data = client.recv(65536)
        if not data:
            break
        chunks += data
    client.close()
    thread.join(timeout=5)
    server.server_close()
    shutil.rmtree(short_dir, ignore_errors=True)
    return json.loads(chunks.decode())


def _worker(tmp_path, whisper, prepare=None):
    audio = tmp_path / "voice.webm"
    audio.write_bytes(b"audio")
    engine = asr_worker.Worker(
        whisper,
        prepare=prepare or (lambda path: path),
    )
    return engine, audio


def test_final_pass_is_the_answer(tmp_path):
    seen = {}

    def whisper(path, language, prompt):
        seen["prompt"] = prompt
        seen["language"] = language
        return "Раз, два, три."

    worker, audio = _worker(tmp_path, whisper)
    response = _call(worker, {"id": 7, "audio": str(audio), "language": "ru", "prompt": "Thunder Forge"})

    assert response["ok"] is True
    assert response["text"] == "Раз, два, три."
    assert seen["prompt"] == "Thunder Forge"
    assert seen["language"] == "ru"
    assert "tone_text" not in response


def test_failed_final_pass_is_an_error_without_degraded_text(tmp_path):
    def whisper(path, language, prompt):
        raise RuntimeError("mlx is unavailable")

    worker, audio = _worker(tmp_path, whisper)
    response = _call(worker, {"id": 5, "audio": str(audio)})

    assert response["ok"] is False
    assert response["id"] == 5
    assert "mlx is unavailable" in response["error"]
    assert "text" not in response


def test_missing_audio_is_a_clean_error(tmp_path):
    worker, _audio = _worker(tmp_path, lambda p, lang, prompt: "текст")
    response = _call(worker, {"id": 3, "audio": "/nope/missing.wav"})

    assert response["ok"] is False
    assert response["id"] == 3
    assert "audio file not found" in response["error"]


def test_a_broken_request_does_not_kill_the_connection(tmp_path):
    def whisper(path, language, prompt):
        raise RuntimeError("boom")

    def prepare(path):
        raise FileNotFoundError("ffmpeg")

    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"audio")
    worker = asr_worker.Worker(whisper, prepare=prepare)
    response = _call(worker, {"id": 11, "audio": str(audio)})

    assert response["ok"] is False
    assert response["id"] == 11
