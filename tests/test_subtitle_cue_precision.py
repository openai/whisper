from io import StringIO

import pytest

from whisper.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize(
    "writer,expected",
    [
        (WriteSRT, "00:00:00,002 --> 00:00:00,003"),
        (WriteVTT, "00:00.002 --> 00:00.003"),
    ],
)
@pytest.mark.parametrize("word_timestamps", [False, True])
def test_positive_cue_survives_millisecond_rounding(
    tmp_path, writer, expected, word_timestamps
):
    segment = {"start": 0.0015, "end": 0.0025, "text": "test cue"}
    if word_timestamps:
        segment["words"] = [{"start": 0.0015, "end": 0.0025, "word": "test cue"}]
    stream = StringIO()
    instance = writer(str(tmp_path))
    instance.write_result({"segments": [segment]}, stream)
    assert expected in stream.getvalue()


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
