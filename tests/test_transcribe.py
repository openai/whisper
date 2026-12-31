import os
import sys
from unittest.mock import patch

import pytest
import torch

import whisper
from whisper.tokenizer import get_tokenizer
from whisper.transcribe import cli


@pytest.mark.parametrize("increment", ["0", "-0.2", "nan", "inf", "-inf"])
@pytest.mark.parametrize("start", [[], ["--temperature", "1.2"]])
def test_cli_rejects_invalid_fallback_increment(monkeypatch, capsys, increment, start):
    option = f"--temperature_increment_on_fallback={increment}"
    monkeypatch.setattr(sys, "argv", ["whisper", "audio.wav", *start, option])

    with patch(
        "whisper.load_model", side_effect=AssertionError("unexpected model load")
    ):
        with pytest.raises(SystemExit) as exc:
            cli()

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--temperature_increment_on_fallback must be" in error
    assert "positive finite number or None" in error


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        (["--temperature_increment_on_fallback", "0.5"], [0.0, 0.5, 1.0]),
        (["--temperature_increment_on_fallback", "None"], [0.0]),
    ],
)
def test_cli_fallback_schedule(monkeypatch, args, expected):
    monkeypatch.setattr(sys, "argv", ["whisper", "audio.wav", *args])

    with patch("whisper.load_model"), patch("whisper.transcribe.get_writer"):
        with patch("whisper.transcribe.transcribe") as transcribe:
            cli()

    assert transcribe.call_args.kwargs["temperature"] == pytest.approx(expected)


@pytest.mark.parametrize("model_name", whisper.available_models())
def test_transcribe(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name).to(device)
    audio_path = os.path.join(os.path.dirname(__file__), "jfk.flac")

    language = "en" if model_name.endswith(".en") else None
    result = model.transcribe(
        audio_path, language=language, temperature=0.0, word_timestamps=True
    )
    assert result["language"] == "en"
    assert result["text"] == "".join([s["text"] for s in result["segments"]])

    transcription = result["text"].lower()
    assert "my fellow americans" in transcription
    assert "your country" in transcription
    assert "do for you" in transcription

    tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages)
    all_tokens = [t for s in result["segments"] for t in s["tokens"]]
    assert tokenizer.decode(all_tokens) == result["text"]
    assert tokenizer.decode_with_timestamps(all_tokens).startswith("<|0.00|>")

    timing_checked = False
    for segment in result["segments"]:
        for timing in segment["words"]:
            assert timing["start"] < timing["end"]
            if timing["word"].strip(" ,") == "Americans":
                assert timing["start"] <= 1.8
                assert timing["end"] >= 1.8
                timing_checked = True

    assert timing_checked
