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
@pytest.mark.parametrize("word_timestamps", [False, True])
@pytest.mark.parametrize(
    "second_start,rounded_second_start",
    [
        pytest.param(1.0002, 1.0, id="touching"),
        pytest.param(1.00035, 1.0, id="gap-rounds-to-same-ms"),
        pytest.param(1.0006, 1.001, id="gap-rounds-to-next-ms"),
    ],
)
def test_extending_a_cue_keeps_the_next_cue_start(
    tmp_path, writer, word_timestamps, second_start, rounded_second_start
):
    segments = [
        {"start": 1.0001, "end": 1.0002, "text": "first cue"},
        {"start": second_start, "end": 1.0022, "text": "second cue"},
    ]
    if word_timestamps:
        for segment in segments:
            start, end = segment["start"], segment["end"]
            first_word, last_word = segment["text"].split()
            middle = (start + end) / 2
            segment["words"] = [
                {"start": start, "end": middle, "word": first_word},
                {"start": middle, "end": end, "word": f" {last_word}"},
            ]

    stream = StringIO()
    instance = writer(str(tmp_path))
    instance.write_result({"segments": segments}, stream)
    lines = stream.getvalue().splitlines()
    cues = [(line, lines[i + 1]) for i, line in enumerate(lines) if " --> " in line]
    stamp = instance.format_timestamp

    # Extending the first cue overlaps the next one by 1 ms if their starts coincide.
    assert cues == [
        (f"{stamp(1.0)} --> {stamp(1.001)}", "first cue"),
        (f"{stamp(rounded_second_start)} --> {stamp(1.002)}", "second cue"),
    ]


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
