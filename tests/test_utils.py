from whisper.utils import get_end, get_start


def test_get_start_and_end_without_words():
    segments = [
        {"start": 1.25, "end": 3.5, "text": "hello"},
        {"start": 3.5, "end": 7.75, "text": "world"},
    ]
    assert get_start(segments) == 1.25
    assert get_end(segments) == 7.75


def test_get_start_and_end_with_words():
    segments = [
        {"start": 1.0, "end": 4.0, "words": [{"start": 1.2, "end": 2.0}]},
        {"start": 4.0, "end": 8.0, "words": [{"start": 4.1, "end": 7.6}]},
    ]
    assert get_start(segments) == 1.2
    assert get_end(segments) == 7.6


def test_get_start_and_end_empty():
    assert get_start([]) is None
    assert get_end([]) is None


def test_get_start_and_end_mixed_words():
    segments = [
        {"start": 1.0, "end": 3.0, "text": "intro"},
        {"start": 3.0, "end": 5.0, "words": [{"start": 3.25, "end": 4.75}]},
        {"start": 5.0, "end": 8.0, "text": "outro"},
    ]
    assert get_start(segments) == 3.25
    assert get_end(segments) == 4.75
