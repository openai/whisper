from io import StringIO

import pytest

from whisper.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize(
    "writer,start,end,expected",
    [
        (WriteSRT, 0.0015, 0.0025, "00:00:00,002 --> 00:00:00,003"),
        (WriteVTT, 0.0015, 0.0025, "00:00.002 --> 00:00.003"),
        (WriteSRT, 3599.9991, 3599.9994, "00:59:59,999 --> 01:00:00,000"),
        (WriteVTT, 3599.9991, 3599.9994, "59:59.999 --> 01:00:00.000"),
    ],
)
@pytest.mark.parametrize("word_timestamps", [False, True])
def test_positive_cue_survives_millisecond_rounding(
    tmp_path, writer, start, end, expected, word_timestamps
):
    segment = {"start": start, "end": end, "text": "test cue"}
    if word_timestamps:
        split = (start + end) / 2
        segment["words"] = [
            {"start": start, "end": split, "word": "test"},
            {"start": split, "end": end, "word": " cue"},
        ]
    stream = StringIO()
    instance = writer(str(tmp_path))
    instance.write_result({"segments": [segment]}, stream)
    rendered = stream.getvalue()
    assert expected in rendered
    assert "test cue" in rendered


@pytest.mark.parametrize("writer", [WriteSRT, WriteVTT])
def test_other_cue_timings_keep_their_rounding(tmp_path, writer):
    instance = writer(str(tmp_path))
    for start, end in ((0.0005, 0.0015), (2.0, 2.0), (59.998, 60.0)):
        result = {"segments": [{"start": start, "end": end, "text": "control"}]}
        stream = StringIO()
        instance.write_result(result, stream)
        assert (
            f"{instance.format_timestamp(start)} --> {instance.format_timestamp(end)}"
            in stream.getvalue()
        )
