"""Tests for the diarize subcommand logic."""

import json
import textwrap
from unittest.mock import patch

import pytest

from audio_transcribe.stages.diarize_update import diarize_and_update


def test_diarize_update_adds_speakers(tmp_path):
    """Diarize updates transcript with speaker labels and adds speaker legend."""
    md_content = textwrap.dedent("""\
        ---
        title: 2026-02-28 meeting
        date: '2026-02-28'
        reanalyze: false
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Привет
        [00:05] Здравствуйте
    """)
    meeting_md = tmp_path / "meetings" / "meeting.md"
    meeting_md.parent.mkdir(parents=True)
    meeting_md.write_text(md_content)

    stored_json = {
        "audio_file": "meeting.wav",
        "language": "ru",
        "model": "large-v3",
        "processing_time_s": 10.0,
        "segments": [
            {"start": 0.0, "end": 2.5, "text": "Привет"},
            {"start": 5.0, "end": 7.5, "text": "Здравствуйте"},
        ],
    }
    audio_data_dir = tmp_path / "meetings" / ".audio-data"
    audio_data_dir.mkdir(parents=True)
    (audio_data_dir / "meeting.json").write_text(json.dumps(stored_json))

    diarized_segments = [
        {"start": 0.0, "end": 2.5, "text": "Привет", "speaker": "SPEAKER_00"},
        {"start": 5.0, "end": 7.5, "text": "Здравствуйте", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized_segments):
        diarize_and_update(meeting_md)

    result = meeting_md.read_text()
    assert "Speaker A" in result
    assert "Speaker B" in result
    assert "SPEAKER_00" in result
    assert "reanalyze: true" in result
    assert "## Speakers" in result


def test_diarize_update_stores_diarized_json(tmp_path):
    """Diarize updates the stored JSON with speaker labels."""
    md_content = textwrap.dedent("""\
        ---
        title: Test
        audio_file: test.wav
        audio_data: .audio-data/test.json
        ---

        ## Transcript

        [00:00] Hello
    """)
    meeting_md = tmp_path / "test.md"
    meeting_md.write_text(md_content)

    stored = {
        "audio_file": "test.wav",
        "language": "ru",
        "model": "large-v3",
        "processing_time_s": 5.0,
        "segments": [{"start": 0.0, "end": 1.0, "text": "Hello"}],
    }
    data_dir = tmp_path / ".audio-data"
    data_dir.mkdir()
    json_path = data_dir / "test.json"
    json_path.write_text(json.dumps(stored))

    diarized = [{"start": 0.0, "end": 1.0, "text": "Hello", "speaker": "SPEAKER_00"}]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized):
        diarize_and_update(meeting_md)

    updated_json = json.loads(json_path.read_text())
    assert updated_json["segments"][0]["speaker"] == "SPEAKER_00"


def test_diarize_refuses_if_already_diarized(tmp_path):
    """Diarize refuses if Speakers section exists unless force=True."""
    md_content = textwrap.dedent("""\
        ---
        title: Test
        audio_file: test.wav
        audio_data: .audio-data/test.json
        ---

        ## Speakers

        - **Speaker A**: SPEAKER_00

        ## Transcript

        [00:00] Speaker A: Hello
    """)
    meeting_md = tmp_path / "meeting.md"
    meeting_md.write_text(md_content)

    with pytest.raises(RuntimeError, match="already diarized"):
        diarize_and_update(meeting_md)


def test_diarize_preserves_user_text_edits(tmp_path):
    """Diarize adds speaker labels but preserves user-edited transcript text."""
    md_content = textwrap.dedent("""\
        ---
        title: Test
        audio_file: test.wav
        audio_data: .audio-data/test.json
        ---

        ## Transcript

        [00:00] Привет, коллеги!
        [00:05] Добрый день всем
    """)
    meeting_md = tmp_path / "meeting.md"
    meeting_md.write_text(md_content)

    stored = {
        "audio_file": "test.wav",
        "segments": [
            {"start": 0.0, "end": 2.5, "text": "Привет коллеги"},
            {"start": 5.0, "end": 7.5, "text": "Добрый день"},
        ],
    }
    data_dir = tmp_path / ".audio-data"
    data_dir.mkdir()
    (data_dir / "test.json").write_text(json.dumps(stored))

    diarized = [
        {"start": 0.0, "end": 2.5, "text": "Привет коллеги", "speaker": "SPEAKER_00"},
        {"start": 5.0, "end": 7.5, "text": "Добрый день", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized):
        diarize_and_update(meeting_md)

    result = meeting_md.read_text()
    assert "Привет, коллеги!" in result
    assert "Добрый день всем" in result
    assert "Speaker A:" in result
    assert "Speaker B:" in result


def test_diarize_creates_backup(tmp_path):
    """Diarize should create .bak backup of meeting note before overwriting."""
    md_content = textwrap.dedent("""\
        ---
        title: test
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Original text
    """)
    meeting_md = tmp_path / "meetings" / "meeting.md"
    meeting_md.parent.mkdir(parents=True)
    meeting_md.write_text(md_content)

    stored_json = {"audio_file": "meeting.wav", "segments": [{"start": 0.0, "end": 2.0, "text": "Original text"}]}
    audio_data_dir = tmp_path / "meetings" / ".audio-data"
    audio_data_dir.mkdir(parents=True)
    (audio_data_dir / "meeting.json").write_text(json.dumps(stored_json))

    diarized = [{"start": 0.0, "end": 2.0, "text": "Original text", "speaker": "SPEAKER_00"}]
    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized):
        diarize_and_update(meeting_md, force=True)

    bak = meeting_md.with_suffix(".md.bak")
    assert bak.exists()
    assert "Original text" in bak.read_text()


def test_diarize_timestamp_collision(tmp_path):
    """Segments within the same second should get correct speaker labels."""
    md_content = textwrap.dedent("""\
        ---
        title: 2026-03-05 meeting
        date: '2026-03-05'
        reanalyze: false
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [01:40] First utterance
        [01:40] Second utterance
    """)
    meeting_md = tmp_path / "meetings" / "meeting.md"
    meeting_md.parent.mkdir(parents=True)
    meeting_md.write_text(md_content)

    stored_json = {
        "audio_file": "meeting.wav",
        "segments": [
            {"start": 100.0, "end": 100.4, "text": "First utterance"},
            {"start": 100.5, "end": 101.0, "text": "Second utterance"},
        ],
    }
    audio_data_dir = tmp_path / "meetings" / ".audio-data"
    audio_data_dir.mkdir(parents=True)
    (audio_data_dir / "meeting.json").write_text(json.dumps(stored_json))

    diarized_segments = [
        {"start": 100.0, "end": 100.4, "text": "First utterance", "speaker": "SPEAKER_00"},
        {"start": 100.5, "end": 101.0, "text": "Second utterance", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized_segments):
        diarize_and_update(meeting_md, force=True)

    result = meeting_md.read_text()
    assert "Speaker A: First utterance" in result
    assert "Speaker B: Second utterance" in result


def test_diarize_forwards_exact_speaker_count(tmp_path):
    """`diarize --speakers N` must reach the diarization stage, not fall back to the range."""
    meeting_md = tmp_path / "meeting.md"
    meeting_md.write_text(
        textwrap.dedent("""\
        ---
        title: test
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Первый
        [03:20] Второй
        """)
    )
    stored = {
        "audio_file": "meeting.wav",
        "segments": [
            {"start": 0.0, "end": 200.0, "text": "Первый"},
            {"start": 200.0, "end": 350.0, "text": "Второй"},
        ],
    }
    data_dir = tmp_path / ".audio-data"
    data_dir.mkdir()
    stored_path = data_dir / "meeting.json"
    stored_path.write_text(json.dumps(stored))

    diarized = [
        {"start": 0.0, "end": 200.0, "text": "Первый", "speaker": "SPEAKER_00"},
        {"start": 200.0, "end": 350.0, "text": "Второй", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized) as run:
        diarize_and_update(meeting_md, force=True, num_speakers=2, expected_speakers=2)

    assert run.call_args.kwargs["num_speakers"] == 2


def test_diarize_writes_report_and_merges_a_tiny_cluster(tmp_path):
    """A re-diarized note reports clusters like `process` does, artefact included."""
    meeting_md = tmp_path / "meeting.md"
    meeting_md.write_text(
        textwrap.dedent("""\
        ---
        title: test
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Первый
        [03:20] Второй
        [05:50] Фрагмент
        """)
    )
    stored = {
        "audio_file": "meeting.wav",
        "segments": [
            {"start": 0.0, "end": 200.0, "text": "Первый"},
            {"start": 200.0, "end": 350.0, "text": "Второй"},
            {"start": 350.0, "end": 358.0, "text": "Фрагмент"},
        ],
    }
    data_dir = tmp_path / ".audio-data"
    data_dir.mkdir()
    stored_path = data_dir / "meeting.json"
    stored_path.write_text(json.dumps(stored))

    diarized = [
        {"start": 0.0, "end": 200.0, "text": "Первый", "speaker": "SPEAKER_00"},
        {"start": 200.0, "end": 350.0, "text": "Второй", "speaker": "SPEAKER_01"},
        {"start": 350.0, "end": 358.0, "text": "Фрагмент", "speaker": "SPEAKER_02"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized):
        diarize_and_update(meeting_md, force=True, expected_speakers=2)

    written = json.loads(stored_path.read_text())
    report = written["diarization"]
    assert [c["speaker"] for c in report["clusters"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert report["planned_speakers"] == 2
    assert report["warnings"] == []
    speakers = [s["speaker"] for s in written["segments"]]
    assert speakers == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"]
    assert "SPEAKER_02" not in meeting_md.read_text()


def test_diarize_update_keeps_exact_speakers_small_cluster(tmp_path):
    """Regression #117: with --speakers 2 hygiene must not dissolve the smaller cluster."""
    md_content = textwrap.dedent("""\
        ---
        title: Exact speakers meeting
        date: '2026-12-30'
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Первая
        [11:00] Вторая
    """)
    meeting_md = tmp_path / "meetings" / "meeting.md"
    meeting_md.parent.mkdir(parents=True)
    meeting_md.write_text(md_content)
    audio_data_dir = tmp_path / "meetings" / ".audio-data"
    audio_data_dir.mkdir(parents=True)
    (audio_data_dir / "meeting.json").write_text(
        json.dumps(
            {
                "audio_file": "meeting.wav",
                "segments": [
                    {"start": 0.0, "end": 400.0, "text": "Первая"},
                    {"start": 400.0, "end": 680.0, "text": "Продолжение"},
                    {"start": 680.0, "end": 692.0, "text": "Вторая"},
                ],
            }
        )
    )
    diarized_segments = [
        {"start": 0.0, "end": 400.0, "text": "Первая", "speaker": "SPEAKER_00"},
        {"start": 400.0, "end": 680.0, "text": "Продолжение", "speaker": "SPEAKER_00"},
        {"start": 680.0, "end": 692.0, "text": "Вторая", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized_segments):
        diarize_and_update(meeting_md, num_speakers=2)

    stored = json.loads((audio_data_dir / "meeting.json").read_text())
    assert len(stored["diarization"]["clusters"]) == 2
    assert not any("ожидалось" in warning for warning in stored["diarization"]["warnings"])


def test_diarize_update_without_exact_count_merges_small_cluster(tmp_path):
    """Without num_speakers the small-cluster hygiene still runs."""
    md_content = textwrap.dedent("""\
        ---
        title: Auto speakers meeting
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Первая
    """)
    meeting_md = tmp_path / "meetings" / "meeting.md"
    meeting_md.parent.mkdir(parents=True)
    meeting_md.write_text(md_content)
    audio_data_dir = tmp_path / "meetings" / ".audio-data"
    audio_data_dir.mkdir(parents=True)
    (audio_data_dir / "meeting.json").write_text(
        json.dumps({"audio_file": "meeting.wav", "segments": [{"start": 0.0, "end": 700.0, "text": "Первая"}]})
    )
    diarized_segments = [
        {"start": 0.0, "end": 400.0, "text": "Первая", "speaker": "SPEAKER_00"},
        {"start": 400.0, "end": 690.0, "text": "Продолжение", "speaker": "SPEAKER_00"},
        {"start": 690.0, "end": 702.0, "text": "Вторая", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized_segments):
        diarize_and_update(meeting_md)

    stored = json.loads((audio_data_dir / "meeting.json").read_text())
    assert len(stored["diarization"]["clusters"]) == 1


def test_diarize_update_planned_speakers_warns_as_invitation_not_exact(tmp_path):
    """Regression #114: expected_speakers is a plan, not exact num_speakers."""
    md_content = textwrap.dedent("""\
        ---
        title: Planned speakers meeting
        audio_file: meeting.wav
        audio_data: .audio-data/meeting.json
        ---

        ## Transcript

        [00:00] Привет
    """)
    meeting_md = tmp_path / "meetings" / "meeting.md"
    meeting_md.parent.mkdir(parents=True)
    meeting_md.write_text(md_content)
    audio_data_dir = tmp_path / "meetings" / ".audio-data"
    audio_data_dir.mkdir(parents=True)
    (audio_data_dir / "meeting.json").write_text(
        json.dumps({"audio_file": "meeting.wav", "segments": [{"start": 0.0, "end": 70.0, "text": "Привет"}]})
    )
    diarized_segments = [
        {"start": 0.0, "end": 35.0, "text": "Первая", "speaker": "SPEAKER_00"},
        {"start": 35.0, "end": 70.0, "text": "Вторая", "speaker": "SPEAKER_01"},
    ]

    with patch("audio_transcribe.stages.diarize_update.run_diarization", return_value=diarized_segments):
        diarize_and_update(meeting_md, expected_speakers=4)

    stored = json.loads((audio_data_dir / "meeting.json").read_text())
    warnings = stored["diarization"]["warnings"]
    assert any("по приглашению 4" in warning for warning in warnings)
    assert not any("ожидалось" in warning for warning in warnings)
