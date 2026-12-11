import pytest
import torch

import whisper


@pytest.fixture
def english_model():
    dims = whisper.ModelDimensions(
        n_mels=80,
        n_audio_ctx=2,
        n_audio_state=4,
        n_audio_head=1,
        n_audio_layer=1,
        n_vocab=51864,
        n_text_ctx=8,
        n_text_state=4,
        n_text_head=1,
        n_text_layer=1,
    )
    model = whisper.Whisper(dims)
    torch.nn.init.zeros_(model.decoder.positional_embedding)
    return model


def test_decode_english_model_defaults_to_english(english_model):
    audio_features = torch.zeros(2, 4)
    options = whisper.DecodingOptions(fp16=False, sample_len=1)

    result = english_model.decode(audio_features, options)

    assert result.language == "en"


def test_decode_english_model_rejects_explicit_language_detection(english_model):
    audio_features = torch.zeros(2, 4)
    options = whisper.DecodingOptions(fp16=False, task="lang_id")

    with pytest.raises(ValueError, match="doesn't have language tokens"):
        english_model.decode(audio_features, options)
