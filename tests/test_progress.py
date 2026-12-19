from unittest.mock import Mock, call, patch

import torch

import whisper
from whisper.audio import FRAMES_PER_SECOND, N_FRAMES, SAMPLE_RATE


def test_progress_on_skipped_silence():
    model = Mock(device=torch.device("cpu"), is_multilingual=False, num_languages=99)
    model.dims.n_mels = 80
    model.dims.n_audio_ctx = 1500
    model.dims.n_text_ctx = 448
    model.decode.return_value = whisper.DecodingResult(
        audio_features=torch.empty(0),
        language="en",
        no_speech_prob=1.0,
        avg_logprob=-2.0,
    )

    audio = torch.zeros(31 * SAMPLE_RATE)
    with patch("whisper.transcribe.tqdm.tqdm") as progress:
        result = whisper.transcribe(model, audio, verbose=False, fp16=False)

    assert result["segments"] == []
    bar = progress.return_value.__enter__.return_value
    assert bar.update.call_args_list == [call(N_FRAMES), call(FRAMES_PER_SECOND)]
