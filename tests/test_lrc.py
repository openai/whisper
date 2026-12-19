from whisper.utils import get_writer


def test_lrc_timed_lines(tmp_path):
    result = {
        "segments": [
            {"start": 0.0, "text": "  Intro  "},
            {"start": 1.5, "text": "   "},
            {"start": 59.999, "text": " Část první\r\n druhý řádek "},
            {"start": 3600.01, "text": "Encore"},
        ]
    }

    get_writer("lrc", str(tmp_path))(result, "track.wav")

    assert (tmp_path / "track.lrc").read_text(encoding="utf-8") == (
        "[00:00.00]Intro\n[01:00.00]Část první druhý řádek\n[60:00.01]Encore\n"
    )


def test_lrc_empty_transcript(tmp_path):
    get_writer("lrc", str(tmp_path))({"segments": []}, "quiet.wav")

    assert (tmp_path / "quiet.lrc").read_bytes() == b""


def test_lrc_is_opt_in(tmp_path):
    get_writer("all", str(tmp_path))({"segments": []}, "track.wav")

    assert {path.suffix for path in tmp_path.iterdir()} == {
        ".txt",
        ".vtt",
        ".srt",
        ".tsv",
        ".json",
        ".jsonl",
    }
