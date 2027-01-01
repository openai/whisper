import io

from whisper.utils import WriteSRT, WriteVTT


def _result_with_word_timestamps():
    return {
        "segments": [
            {
                "start": 0.0,
                "end": 2.0,
                "text": "a --> b",
                "words": [
                    {"word": "a", "start": 0.0, "end": 1.0},
                    {"word": " -->", "start": 1.0, "end": 1.5},
                    {"word": " b", "start": 1.5, "end": 2.0},
                ],
            }
        ]
    }


def test_srt_escapes_arrow_in_word_timestamps():
    output = io.StringIO()
    WriteSRT("/tmp").write_result(_result_with_word_timestamps(), output)
    assert output.getvalue() == "1\n00:00:00,000 --> 00:00:02,000\na -> b\n\n"


def test_vtt_escapes_arrow_in_word_timestamps():
    output = io.StringIO()
    WriteVTT("/tmp").write_result(_result_with_word_timestamps(), output)
    assert output.getvalue() == "WEBVTT\n\n00:00.000 --> 00:02.000\na -> b\n\n"


def test_srt_escapes_arrow_with_highlighted_words():
    output = io.StringIO()
    WriteSRT("/tmp").write_result(
        _result_with_word_timestamps(),
        output,
        options={"highlight_words": True},
    )
    # The only remaining arrows are the cue timing separators.
    for line in output.getvalue().splitlines():
        if "-->" in line:
            assert line.count("-->") == 1
            assert line.split("-->")[0].strip().replace(",", ".").count(":") == 2
