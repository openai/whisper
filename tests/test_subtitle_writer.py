import pytest

from whisper.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize("writer_type", [WriteSRT, WriteVTT])
def test_max_line_width_takes_precedence_over_word_limit(writer_type):
    words = [
        {"word": " " + word, "start": index, "end": index + 1}
        for index, word in enumerate(("one", "two", "three"))
    ]
    result = {"segments": [{"start": 0, "end": 3, "words": words}]}
    writer = writer_type(".")

    def cue_texts(**options):
        return [text for _, _, text in writer.iterate_result(result, **options)]

    assert cue_texts(max_words_per_line=1) == ["one", "two", "three"]
    assert cue_texts(max_line_width=30, max_words_per_line=1) == ["one two three"]
    assert cue_texts(options={"max_line_width": 30, "max_words_per_line": 1}) == [
        "one two three"
    ]
