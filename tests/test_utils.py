from whisper.utils import WriteVTT


def test_highlight_words_with_pause_and_line_break():
    words = [
        {"word": " One", "start": 0.0, "end": 0.5},
        {"word": " two", "start": 0.5, "end": 1.0},
        {"word": " three", "start": 1.5, "end": 2.0},
    ]
    result = {"segments": [{"start": 0.0, "words": words}]}

    cues = WriteVTT(".").iterate_result(result, highlight_words=True, max_line_width=7)
    assert list(cues) == [
        ("00:00.000", "00:00.500", "<u>One</u> two\nthree"),
        ("00:00.500", "00:01.000", "One <u>two</u>\nthree"),
        ("00:01.000", "00:01.500", "One two\nthree"),
        ("00:01.500", "00:02.000", "One two\n<u>three</u>"),
    ]
