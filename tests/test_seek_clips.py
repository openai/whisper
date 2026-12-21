from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from whisper import transcribe
from whisper.audio import SAMPLE_RATE, load_audio
from whisper.tokenizer import get_tokenizer

AUDIO = str(Path(__file__).with_name("jfk.flac"))


def test_seek_decodes_requested_samples():
    full = load_audio(AUDIO)
    clip = load_audio(AUDIO, start=1.5, duration=0.5)
    np.testing.assert_array_equal(clip, full[SAMPLE_RATE * 3 // 2 : SAMPLE_RATE * 2])


def test_submillisecond_seek():
    start_sample = SAMPLE_RATE * 3 // 2 + 1
    samples = load_audio(AUDIO, start=start_sample / SAMPLE_RATE, duration=0.5)
    assert len(samples) == SAMPLE_RATE // 2

    # Rounding to milliseconds starts the clip one sample early at the same length.
    # Resampling can change sample values, so compare the three adjacent alignments.
    full = load_audio(AUDIO)
    window = full[start_sample - 1 : start_sample + len(samples) + 1]
    assert np.correlate(window, samples, mode="valid").argmax() == 1


class RecordingModel:
    device = torch.device("cpu")
    dims = SimpleNamespace(n_mels=80, n_audio_ctx=1500, n_text_ctx=448)
    is_multilingual = False
    num_languages = 99

    def __init__(self, tokens=None):
        self.windows = []
        self.tokens = tokens

    def decode(self, mel, options):
        self.windows.append(mel)
        tokenizer = get_tokenizer(False)
        return SimpleNamespace(
            tokens=self.tokens or tokenizer.encode(" hello"),
            temperature=0,
            avg_logprob=0,
            no_speech_prob=0,
            compression_ratio=1,
        )


def test_disjoint_clips_preserve_source_times():
    model = RecordingModel()
    result = transcribe(
        model, AUDIO, seek_clips=True, clip_timestamps="1.5,2,7,8", fp16=False
    )
    assert [(s["seek"], s["start"], s["end"]) for s in result["segments"]] == [
        (150, 1.5, 2.0),
        (700, 7.0, 8.0),
    ]
    first, second = model.windows
    assert first[:, :50].any() and not first[:, 50:].any()
    assert second[:, :100].any() and not second[:, 100:].any()
    assert not torch.equal(first[:, :50], second[:, :50])


@pytest.mark.parametrize("consecutive", [False, True])
def test_clip_excludes_timestamps_in_padding(consecutive):
    tokenizer = get_tokenizer(False)
    start = tokenizer.timestamp_begin
    tokens = [start, *tokenizer.encode(" hello"), start + 75]
    if consecutive:
        tokens.extend([start + 75, *tokenizer.encode(" padded"), start + 100])

    result = transcribe(
        RecordingModel(tokens),
        AUDIO,
        seek_clips=True,
        clip_timestamps=[2, 3],
        fp16=False,
    )
    assert result["text"] == " hello"
    assert [(s["start"], s["end"]) for s in result["segments"]] == [(2, 3)]


@pytest.mark.parametrize("word_timestamps", [False, True])
def test_clip_ignores_speech_starting_in_padding(monkeypatch, word_timestamps):
    def check_alignment(*, segments, **kwargs):
        assert not segments

    monkeypatch.setattr(
        import_module("whisper.transcribe"), "add_word_timestamps", check_alignment
    )
    tokenizer = get_tokenizer(False)
    start = tokenizer.timestamp_begin
    tokens = [start + 30, *tokenizer.encode(" padded"), start + 40]
    result = transcribe(
        RecordingModel(tokens),
        AUDIO,
        seek_clips=True,
        clip_timestamps=[2, 2.5],
        fp16=False,
        word_timestamps=word_timestamps,
    )
    assert result["text"] == ""
    assert result["segments"] == []


def test_clip_trims_padded_words_from_text_and_prompt(monkeypatch):
    def align(*, segments, **kwargs):
        segments[0]["words"] = [
            {"start": 2.4, "end": 3.1, "word": " hello"},
            {"start": 3.1, "end": 3.4, "word": " padded"},
        ]

    monkeypatch.setattr(
        import_module("whisper.transcribe"), "add_word_timestamps", align
    )
    tokenizer = get_tokenizer(False)
    result = transcribe(
        RecordingModel(tokenizer.encode(" hello padded")),
        AUDIO,
        seek_clips=True,
        clip_timestamps=[2, 3],
        fp16=False,
        word_timestamps=True,
    )
    segment = result["segments"][0]
    assert segment["words"] == [{"start": 2.4, "end": 3, "word": " hello"}]
    assert segment["text"] == result["text"] == " hello"
    assert tokenizer.decode(segment["tokens"]) == result["text"]


@pytest.mark.parametrize("end", [0.01, 0.02, 0.03])
def test_unalignable_window_skips_only_that_clip(end, monkeypatch):
    def align(*, segments, **kwargs):
        for segment in segments:
            segment["words"] = []

    monkeypatch.setattr(
        import_module("whisper.transcribe"), "add_word_timestamps", align
    )
    model = RecordingModel()
    result = transcribe(
        model,
        AUDIO,
        seek_clips=True,
        clip_timestamps=[0, end, 2, 3],
        word_timestamps=True,
        fp16=False,
        verbose=True,
    )
    assert len(model.windows) == 1
    assert [s["start"] for s in result["segments"]] == [2]


def test_clip_past_eof_uses_only_available_audio():
    result = transcribe(
        RecordingModel(), AUDIO, seek_clips=True, clip_timestamps=[9, 60], fp16=False
    )
    assert 10 < result["segments"][0]["end"] < 12


@pytest.mark.parametrize("seek_clips", [False, True])
def test_later_empty_clip_keeps_finished_text(seek_clips):
    model = RecordingModel()
    result = transcribe(
        model, AUDIO, seek_clips=seek_clips, clip_timestamps="1,2,70,71,4,5", fp16=False
    )
    assert result["text"] == " hello hello"
    assert [s["start"] for s in result["segments"]] == [1, 4]
    assert len(model.windows) == 2


@pytest.mark.parametrize(
    "timestamps", ["2", "3,2", "-1,1", "1,1", "70,71", "1,inf", "nan,5"]
)
def test_invalid_clips(timestamps):
    with pytest.raises(ValueError):
        transcribe(
            RecordingModel(),
            AUDIO,
            seek_clips=True,
            clip_timestamps=timestamps,
            fp16=False,
        )
