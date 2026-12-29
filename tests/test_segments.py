from types import SimpleNamespace

import pytest
import torch

import whisper
from whisper.audio import SAMPLE_RATE
from whisper.tokenizer import get_tokenizer


@pytest.mark.parametrize(
    "decoded, start, end",
    [
        ("<|0.50|> Hello<|1.50|>", 1.5, 2.5),
        ("<|0.00|> Hello<|1.50|>", 1.0, 2.5),
        ("<|0.00|> Hello", 1.0, 3.0),
        (" Hello", 1.0, 3.0),
    ],
)
def test_single_segment_timestamps(decoded, start, end):
    tokenizer = get_tokenizer(multilingual=False)
    tokens = tokenizer.encode(decoded, allowed_special="all")
    model = SimpleNamespace(
        device=torch.device("cpu"),
        dims=SimpleNamespace(n_mels=80, n_audio_ctx=1500, n_text_ctx=448),
        is_multilingual=False,
        num_languages=tokenizer.num_languages,
        decode=lambda mel, options: whisper.DecodingResult(
            audio_features=mel, language="en", tokens=tokens
        ),
    )
    result = whisper.transcribe(
        model, torch.zeros(3 * SAMPLE_RATE), clip_timestamps="1", fp16=False
    )
    (segment,) = result["segments"]
    assert segment["text"] == " Hello"
    assert segment["start"] == start
    assert segment["end"] == end
