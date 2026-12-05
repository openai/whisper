import sys

import pytest

import whisper

transcribe_module = sys.modules["whisper.transcribe"]


@pytest.mark.parametrize(
    "language_args, expected",
    [([], None), (["--language", "None"], None), (["--language", "en"], "en")],
)
def test_cli_language_option(monkeypatch, tmp_path, language_args, expected):
    calls = []

    def fake_transcribe(model, audio_path, **kwargs):
        calls.append(kwargs["language"])
        return {"text": "", "segments": [], "language": "en"}

    monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(transcribe_module, "transcribe", fake_transcribe)
    monkeypatch.setattr(
        sys,
        "argv",
        ["whisper", "audio.wav", "--model", "tiny", "--output_dir", str(tmp_path)]
        + ["--output_format", "txt"]
        + language_args,
    )

    transcribe_module.cli()

    assert calls == [expected]
