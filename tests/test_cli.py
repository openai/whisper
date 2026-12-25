import importlib
import sys
import wave

import pytest

import whisper
from whisper.audio import load_audio

transcribe_module = importlib.import_module("whisper.transcribe")


@pytest.mark.parametrize(
    ("inputs", "exit_code"),
    [
        (("good",), 0),
        (("bad",), 1),
        (("bad", "also_bad"), 1),
        (("bad", "good"), 0),
        (("good", "bad"), 0),
        (("unwritable",), 1),
        (("unwritable", "good"), 0),
    ],
)
def test_cli_exits_nonzero_only_when_no_input_finishes(
    tmp_path, monkeypatch, capsys, inputs, exit_code
):
    out = tmp_path / "out"
    out.mkdir()
    paths = []
    for stem in inputs:
        path = tmp_path / (stem + ".wav")
        paths.append(str(path))
        if stem in {"good", "unwritable"}:
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(bytes(3200))
        else:
            path.write_bytes(b"not audio")
    if "unwritable" in inputs:
        (out / "unwritable.txt").mkdir()

    def transcribe(model, path, **kwargs):
        # Exercise the normal FFmpeg decoder without downloading model weights.
        assert load_audio(path).shape == (1600,)
        return {"segments": [{"text": "decoded"}]}

    monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(transcribe_module, "transcribe", transcribe)
    monkeypatch.setattr(
        sys, "argv", ["whisper", *paths, "-o", str(out), "-f", "txt", "--device", "cpu"]
    )

    if exit_code:
        with pytest.raises(SystemExit) as raised:
            transcribe_module.cli()
        assert raised.value.code == exit_code
    else:
        assert transcribe_module.cli() is None

    stdout = capsys.readouterr().out
    for stem, path in zip(inputs, paths):
        assert (f"Skipping {path}" in stdout) == (stem != "good")
    if "good" in inputs:
        assert (out / "good.txt").read_text(encoding="utf-8") == "decoded\n"
    else:
        assert not any(path.is_file() for path in out.iterdir())


@pytest.mark.parametrize(
    ("inputs", "exit_code"),
    [(("partial",), 1), (("partial", "good"), 0), (("good", "partial"), 0)],
)
def test_cli_counts_only_inputs_completing_all_output_formats(
    tmp_path, monkeypatch, capsys, inputs, exit_code
):
    out = tmp_path / "out"
    out.mkdir()
    paths = []
    for stem in inputs:
        path = tmp_path / (stem + ".wav")
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(3200))
        paths.append(str(path))

    # The all-formats writer creates TXT, VTT, SRT and TSV before JSON.
    # A partially written input must not count as a completed input.
    (out / "partial.json").mkdir()

    def transcribe(model, path, **kwargs):
        assert load_audio(path).shape == (1600,)
        return {
            "text": "decoded",
            "segments": [{"start": 0.0, "end": 0.1, "text": "decoded"}],
            "language": "en",
        }

    monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(transcribe_module, "transcribe", transcribe)
    monkeypatch.setattr(
        sys,
        "argv",
        ["whisper", *paths, "-o", str(out), "-f", "all", "--device", "cpu"],
    )

    if exit_code:
        with pytest.raises(SystemExit) as raised:
            transcribe_module.cli()
        assert raised.value.code == exit_code
    else:
        assert transcribe_module.cli() is None

    stdout = capsys.readouterr().out
    for stem, path in zip(inputs, paths):
        assert (f"Skipping {path}" in stdout) == (stem == "partial")
    for extension in ("txt", "vtt", "srt", "tsv"):
        assert (out / f"partial.{extension}").stat().st_size > 0
    assert (out / "partial.json").is_dir()
    assert not (out / "partial.jsonl").exists()
    if "good" in inputs:
        for extension in ("txt", "vtt", "srt", "tsv", "json", "jsonl"):
            assert (out / f"good.{extension}").stat().st_size > 0
