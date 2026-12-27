import sys

import pytest
import torch

import whisper

cli_module = sys.modules["whisper.transcribe"]


@pytest.mark.parametrize("threads, expected_calls", [("None", []), ("2", [2])])
def test_cli_threads(monkeypatch, tmp_path, threads, expected_calls):
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli_module, "transcribe", lambda *args, **kwargs: {"text": "", "segments": []}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "whisper",
            "audio.wav",
            "--model=tiny",
            f"--output_dir={tmp_path}",
            "--output_format=txt",
            f"--threads={threads}",
        ],
    )

    cli_module.cli()

    assert calls == expected_calls
    assert (tmp_path / "audio.txt").exists()
