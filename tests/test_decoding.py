from types import SimpleNamespace

import pytest
import torch

from whisper import detect_language
from whisper.tokenizer import LANGUAGES, get_tokenizer


@pytest.mark.parametrize("num_languages", [99, 100])
def test_detect_language(num_languages):
    tokenizer = get_tokenizer(multilingual=True, num_languages=num_languages)
    logits = torch.zeros(2, 1, tokenizer.encoding.n_vocab)
    logits[0, 0, tokenizer.eot] = 100  # all languages tied
    logits[1, 0, tokenizer.to_language_token("de")] = 1
    model = SimpleNamespace(
        dims=SimpleNamespace(n_audio_ctx=2, n_audio_state=3),
        logits=lambda tokens, audio: logits,
    )

    tokens, probs = detect_language(model, torch.zeros(2, 2, 3), tokenizer)

    assert list(probs[0]) == list(LANGUAGES)[:num_languages]
    assert probs[0]["en"] == pytest.approx(1 / num_languages)
    for token, distribution, expected in zip(tokens, probs, ["en", "de"]):
        assert max(distribution, key=distribution.get) == expected
        assert token.item() == tokenizer.to_language_token(expected)
