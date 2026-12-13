import pytest

from whisper.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize("writer_cls", [WriteVTT, WriteSRT])
@pytest.mark.parametrize("second_start", [3598.9, 3599.0001])
def test_highlight_words_only_fills_real_gaps(writer_cls, second_start):
    writer = writer_cls(".")
    words = [
        {"word": "one", "start": 3598.0, "end": 3599.0},
        {"word": " two", "start": second_start, "end": 3599.5},
        {"word": " three", "start": 3600.1, "end": 3600.5},
    ]
    result = {"segments": [{"start": 3598.0, "end": 3600.5, "words": words}]}

    # The first two words overlap or meet after millisecond rounding.
    # Only the pause across the hour needs a cue.
    timestamp = writer.format_timestamp
    assert list(writer.iterate_result(result, highlight_words=True)) == [
        (timestamp(3598.0), timestamp(3599.0), "<u>one</u> two three"),
        (timestamp(second_start), timestamp(3599.5), "one <u>two</u> three"),
        (timestamp(3599.5), timestamp(3600.1), "one two three"),
        (timestamp(3600.1), timestamp(3600.5), "one two <u>three</u>"),
    ]
