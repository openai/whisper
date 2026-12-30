from io import StringIO
from unittest import TestCase

from whisper.utils import WriteVTT


class TestWriteVTT(TestCase):
    def test_blank_lines_do_not_end_cue_early(self):
        for separator in ("\n\n", "\r\n\r\n", "\r\r"):
            with self.subTest(separator=separator):
                segments = [
                    {"start": 0, "end": 1, "text": f"First{separator}second"},
                    {"start": 1, "end": 2, "text": "Third"},
                ]
                output = StringIO()
                WriteVTT(".").write_result({"segments": segments}, output)
                self.assertEqual(
                    output.getvalue(),
                    "WEBVTT\n\n"
                    "00:00.000 --> 00:01.000\nFirst\nsecond\n\n"
                    "00:01.000 --> 00:02.000\nThird\n\n",
                )

    def test_word_wrapping_keeps_single_line_break(self):
        words = [
            {"start": 0, "end": 1, "word": " First"},
            {"start": 1, "end": 2, "word": " second"},
        ]
        result = {"segments": [{"start": 0, "end": 2, "words": words}]}
        output = StringIO()
        WriteVTT(".").write_result(result, output, max_line_width=6)
        self.assertEqual(
            output.getvalue(), "WEBVTT\n\n00:00.000 --> 00:02.000\nFirst\nsecond\n\n"
        )
