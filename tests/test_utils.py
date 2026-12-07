import csv
import io

from whisper.utils import WriteTSV


def test_tsv_keeps_multiline_text_in_one_row_per_segment(tmp_path):
    result = {
        "segments": [
            {
                "start": 0.125,
                "end": 1.5,
                "text": "  第一行\n第二行\r\n第三行\r尾聲\t小夜曲  ",
            },
            {"start": 1.5, "end": 2.75, "text": "  Next segment  "},
        ]
    }
    output = io.StringIO()

    WriteTSV(str(tmp_path)).write_result(result, file=output)

    rows = list(csv.reader(io.StringIO(output.getvalue(), newline=""), delimiter="\t"))
    assert rows == [
        ["start", "end", "text"],
        ["125", "1500", "第一行 第二行 第三行 尾聲 小夜曲"],
        ["1500", "2750", "Next segment"],
    ]
