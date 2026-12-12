import sys

import pytest

import whisper
from whisper.transcribe import cli


@pytest.mark.parametrize("second_name", ["speech.wav", "speech.flac"])
def test_cli_rejects_colliding_output_names(monkeypatch, capsys, tmp_path, second_name):
    first = tmp_path / "first" / "speech.wav"
    second = tmp_path / "second" / second_name
    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        sys, "argv", ["whisper", str(first), str(second), "-o", str(output_dir)]
    )
    monkeypatch.setattr(
        whisper, "load_model", lambda *args, **kwargs: pytest.fail("model was loaded")
    )

    with pytest.raises(SystemExit) as exc_info:
        cli()

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert repr(str(first)) in error
    assert repr(str(second)) in error
    assert "same output name" in error
    assert not output_dir.exists()
