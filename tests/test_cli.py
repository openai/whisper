import os
import sys
from types import SimpleNamespace

import pytest
import torch

import whisper
from whisper.tokenizer import get_tokenizer
from whisper.transcribe import cli


@pytest.mark.parametrize(
    "temperature, expected_attempts",
    [("0.8", [0.8, 1.0]), ("1.0", [1.0]), ("1.2", [1.2])],
)
def test_cli_temperature_fallback(
    monkeypatch, tmp_path, temperature, expected_attempts
):
    attempts = []
    tokenizer = get_tokenizer(multilingual=False)

    def decode(mel, options):
        attempts.append(options.temperature)
        return whisper.DecodingResult(
            audio_features=mel,
            language="en",
            tokens=tokenizer.encode(" Hello"),
            avg_logprob=-2.0 if len(attempts) < len(expected_attempts) else -0.1,
            no_speech_prob=0.0,
            temperature=options.temperature,
            compression_ratio=1.0,
        )

    model = SimpleNamespace(
        device=torch.device("cpu"),
        dims=SimpleNamespace(n_mels=80, n_audio_ctx=1500, n_text_ctx=448),
        is_multilingual=False,
        num_languages=99,
        decode=decode,
    )
    monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: model)
    audio_path = os.path.join(os.path.dirname(__file__), "jfk.flac")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "whisper",
            audio_path,
            "--model",
            "tiny.en",
            "--temperature",
            temperature,
            "--fp16",
            "False",
            "--verbose",
            "False",
            "--output_format",
            "txt",
            "--output_dir",
            str(tmp_path),
        ],
    )

    cli()

    assert attempts == pytest.approx(expected_attempts)
    assert (tmp_path / "jfk.txt").read_text(encoding="utf-8").strip() == "Hello"
