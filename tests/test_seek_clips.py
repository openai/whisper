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


class RecordingModel:
    device = torch.device("cpu")
    dims = SimpleNamespace(n_mels=80, n_audio_ctx=1500, n_text_ctx=448)
    is_multilingual = False
    num_languages = 99

    def __init__(self):
        self.windows = []

    def decode(self, mel, options):
        self.windows.append(mel)
        tokenizer = get_tokenizer(False)
        return SimpleNamespace(
            tokens=tokenizer.encode(" hello"),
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


def test_clip_past_eof_uses_only_available_audio():
    result = transcribe(
        RecordingModel(), AUDIO, seek_clips=True, clip_timestamps=[9, 60], fp16=False
    )
    assert 10 < result["segments"][0]["end"] < 12


@pytest.mark.parametrize("timestamps", ["2", "3,2", "-1,1", "1,1", "70,71"])
def test_invalid_clips(timestamps):
    with pytest.raises(ValueError):
        transcribe(
            RecordingModel(), AUDIO, seek_clips=True, clip_timestamps=timestamps, fp16=False
        )
