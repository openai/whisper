from io import StringIO

import pytest

from whisper.utils import WriteSRT, WriteTSV, WriteVTT, format_timestamp


@pytest.mark.parametrize(
    "writer,expected",
    [
        (
            WriteSRT,
            "1\n00:00:00,001 --> 00:00:00,002\none\n\n"
            "2\n00:00:00,002 --> 00:00:00,003\ntwo\n\n",
        ),
        (
            WriteVTT,
            "WEBVTT\n\n00:00.001 --> 00:00.002\none\n\n"
            "00:00.002 --> 00:00.003\ntwo\n\n",
        ),
        (WriteTSV, "start\tend\ttext\n1\t2\tone\n2\t3\ttwo\n"),
    ],
)
def test_adjacent_millisecond_segments(writer, expected):
    result = {
        "segments": [
            {"start": 0.0005, "end": 0.0015, "text": "one"},
            {"start": 0.0015, "end": 0.0025, "text": "two"},
        ]
    }
    output = StringIO()
    writer(".").write_result(result, output)
    assert output.getvalue() == expected


def test_timestamp_rounding():
    assert format_timestamp(0.500499) == "00:00.500"
    assert format_timestamp(0.5005) == "00:00.501"
    assert format_timestamp(0.500501) == "00:00.501"
    assert format_timestamp(59.9995) == "01:00.000"
    assert format_timestamp(3599.9995) == "01:00:00.000"
