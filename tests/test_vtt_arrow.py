from io import StringIO

import pytest

from whisper.utils import WriteVTT


@pytest.mark.parametrize("highlight_words", [False, True])
@pytest.mark.parametrize("parts", [(" -->",), (" --->",), (" --", ">"), (" -", "-", ">")])
def test_vtt_arrow_in_word_timestamps(highlight_words, parts):
    tokens = [" A", *parts, " B"]
    words = [
        {"word": token, "start": i, "end": i + 1}
        for i, token in enumerate(tokens)
    ]
    segment = {"start": 0, "end": len(words), "text": "".join(tokens), "words": words}
    output = StringIO()
    WriteVTT(".").write_result(
        {"segments": [segment]}, output, highlight_words=highlight_words
    )

    cues = output.getvalue().strip().split("\n\n")[1:]
    assert len(cues) == (len(words) if highlight_words else 1)
    for cue in cues:
        timing, payload = cue.split("\n", 1)
        assert "-->" in timing
        assert "-->" not in payload
        if not highlight_words:
            assert payload == "A -> B"

    if highlight_words and parts == (" -", "-", ">"):
        assert cues[2].endswith("\nA -<u>-</u>> B")
