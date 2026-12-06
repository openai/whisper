import sys

import pytest

import whisper

transcribe_module = sys.modules["whisper.transcribe"]


def run_cli(monkeypatch, tmp_path, extra_args):
    calls = []

    def fake_transcribe(model, audio_path, **kwargs):
        calls.append(kwargs)
        return {"text": "", "segments": [], "language": "en"}

    monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(transcribe_module, "transcribe", fake_transcribe)
    monkeypatch.setattr(
        sys,
        "argv",
        ["whisper", "audio.wav", "--model", "tiny", "--output_dir", str(tmp_path)]
        + ["--output_format", "txt"]
        + extra_args,
    )
    transcribe_module.cli()
    return calls


def test_hallucination_silence_threshold_requires_word_timestamps(
    monkeypatch, tmp_path, capsys
):
    with pytest.raises(SystemExit) as exc_info:
        run_cli(monkeypatch, tmp_path, ["--hallucination_silence_threshold", "2"])

    assert exc_info.value.code == 2
    assert (
        "--hallucination_silence_threshold requires --word_timestamps True"
        in capsys.readouterr().err
    )


def test_hallucination_silence_threshold_with_word_timestamps(monkeypatch, tmp_path):
    calls = run_cli(
        monkeypatch,
        tmp_path,
        ["--hallucination_silence_threshold", "2", "--word_timestamps", "True"],
    )

    assert len(calls) == 1
    assert calls[0]["hallucination_silence_threshold"] == 2.0
    assert calls[0]["word_timestamps"] is True
