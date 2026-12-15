from io import StringIO

import pytest

from whisper.utils import get_writer


@pytest.mark.parametrize("format_name", ["srt", "vtt"])
@pytest.mark.parametrize(
    "options, kwargs, expected",
    [
        ({"highlight_words": True}, {"highlight_words": False}, False),
        ({"highlight_words": False}, {"highlight_words": True}, True),
        ({"highlight_words": True}, {}, True),
        ({}, {}, False),
    ],
)
def test_highlight_keyword_overrides_options(format_name, options, kwargs, expected):
    word = {"start": 0.0, "end": 1.0, "word": " hello"}
    result = {"segments": [{"start": 0.0, "end": 1.0, "words": [word]}]}
    output = StringIO()
    writer = get_writer(format_name, ".")
    writer.write_result(result, output, options, **kwargs)
    assert "hello" in output.getvalue()
    assert ("<u>hello</u>" in output.getvalue()) is expected
