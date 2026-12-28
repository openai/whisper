from types import SimpleNamespace

import pytest

from whisper.decoding import DecodingOptions, DecodingTask
from whisper.tokenizer import get_tokenizer


def make_task(options):
    task = object.__new__(DecodingTask)
    task.model = SimpleNamespace(dims=SimpleNamespace(n_vocab=51866))
    task.options = options
    task.tokenizer = get_tokenizer(True, num_languages=100)
    return task


@pytest.mark.parametrize(
    "options",
    [
        DecodingOptions(beam_size=0),
        DecodingOptions(beam_size=-1),
        DecodingOptions(best_of=0, temperature=0.5),
        DecodingOptions(best_of=-2, temperature=0.5),
        DecodingOptions(sample_len=0),
        DecodingOptions(sample_len=-5),
        DecodingOptions(beam_size=5, patience=0),
        DecodingOptions(beam_size=5, patience=-1),
        DecodingOptions(temperature=-1.0),
        DecodingOptions(max_initial_timestamp=-1.0),
    ],
)
def test_invalid_decoding_options_raise(options):
    with pytest.raises(ValueError):
        make_task(options)._verify_options(options)


@pytest.mark.parametrize(
    "options",
    [
        DecodingOptions(),
        DecodingOptions(beam_size=5, patience=2.0),
        DecodingOptions(best_of=5, temperature=0.5),
        DecodingOptions(sample_len=10, max_initial_timestamp=0.0),
    ],
)
def test_valid_decoding_options_pass(options):
    assert make_task(options)._verify_options(options) is options


@pytest.mark.parametrize(
    "suppress_tokens",
    ["999999", "-2", " ", "1,,2", "abc", [51866], [-2]],
)
def test_invalid_suppress_tokens_raise(suppress_tokens):
    options = DecodingOptions(suppress_tokens=suppress_tokens)
    with pytest.raises(ValueError):
        make_task(options)._get_suppress_tokens()


def test_valid_suppress_tokens_pass():
    options = DecodingOptions(suppress_tokens="-1,100")
    tokens = make_task(options)._get_suppress_tokens()
    assert 100 in tokens
    assert all(0 <= token < 51866 for token in tokens)
