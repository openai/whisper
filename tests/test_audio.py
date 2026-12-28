import os.path

import numpy as np
import pytest
import torch

from whisper.audio import SAMPLE_RATE, load_audio, log_mel_spectrogram


def test_audio():
    audio_path = os.path.join(os.path.dirname(__file__), "jfk.flac")
    audio = load_audio(audio_path)
    assert audio.ndim == 1
    assert SAMPLE_RATE * 10 < audio.shape[0] < SAMPLE_RATE * 12
    assert 0 < audio.std() < 1

    mel_from_audio = log_mel_spectrogram(audio)
    mel_from_file = log_mel_spectrogram(audio_path)

    assert np.allclose(mel_from_audio, mel_from_file)
    assert mel_from_audio.max() - mel_from_audio.min() <= 2.0


@pytest.mark.parametrize("n_mels", [80, 128])
def test_log_mel_ignores_default_dtype(n_mels):
    audio = torch.linspace(-1, 1, SAMPLE_RATE, dtype=torch.float32)
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        expected = log_mel_spectrogram(audio, n_mels=n_mels)
        torch.set_default_dtype(torch.float64)
        actual = log_mel_spectrogram(audio, n_mels=n_mels)
    finally:
        torch.set_default_dtype(original_dtype)

    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
