from pathlib import Path

import pytest

import whisper
from whisper.tokenizer import get_tokenizer


@pytest.mark.parametrize("beam_size", [None, 3])
def test_decode_with_eot_in_prompt(beam_size):
    model = whisper.load_model("tiny.en", device="cpu")
    tokenizer = get_tokenizer(multilingual=False)
    prompt = tokenizer.encode(" Last segment.") + [tokenizer.eot]
    audio = whisper.load_audio(str(Path(__file__).with_name("jfk.flac")))
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio))

    result = model.decode(
        mel, language="en", prompt=prompt, beam_size=beam_size, fp16=False
    )

    assert "my fellow americans" in result.text.lower()
    assert tokenizer.eot not in result.tokens
