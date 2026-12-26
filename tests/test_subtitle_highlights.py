import pytest

from whisper.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize("writer_cls", [WriteSRT, WriteVTT])
@pytest.mark.parametrize("end", [1.0, 1.0004])
def test_skip_empty_highlight_intervals(writer_cls, end):
    writer = writer_cls(".")
    words = [
        {"word": "one", "start": 0.0, "end": 1.0},
        {"word": " two", "start": 1.0, "end": end},
        {"word": " three", "start": 1.5, "end": 2.0},
    ]
    result = {"segments": [{"start": 0.0, "end": 2.0, "words": words}]}
    stamp = writer.format_timestamp
    assert list(writer.iterate_result(result, highlight_words=True)) == [
        (stamp(0), stamp(1), "<u>one</u> two three"),
        (stamp(1), stamp(1.5), "one two three"),
        (stamp(1.5), stamp(2), "one two <u>three</u>"),
    ]


def test_keep_plain_cue_before_zero_duration_final_highlight():
    writer = WriteVTT(".")
    words = [
        {"word": "one", "start": 0.0, "end": 1.0},
        {"word": " two", "start": 1.5, "end": 1.5004},
    ]
    result = {"segments": [{"start": 0.0, "end": 1.5004, "words": words}]}
    stamp = writer.format_timestamp
    assert list(writer.iterate_result(result, highlight_words=True)) == [
        (stamp(0), stamp(1), "<u>one</u> two"),
        (stamp(1), stamp(1.5), "one two"),
    ]
