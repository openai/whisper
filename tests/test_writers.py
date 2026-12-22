import json
import os
import stat

import pytest

from whisper.utils import get_writer


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("fmt", ["json", "jsonl"])
def test_failed_export_does_not_publish_partial_results(tmp_path, fmt, existing):
    output = tmp_path / f"audio.{fmt}"
    if existing:
        output.write_bytes(b'{"text":"previous"}\n')

    writer = get_writer(fmt, str(tmp_path))
    result = {"segments": [{"text": "first"}, {"text": object()}]}
    with pytest.raises(TypeError):
        writer(result, "audio.wav")

    assert list(tmp_path.iterdir()) == ([output] if existing else [])
    if existing:
        assert output.read_bytes() == b'{"text":"previous"}\n'


def test_jsonl_replaces_previous_export(tmp_path):
    output = tmp_path / "audio.jsonl"
    output.write_text("previous\n", encoding="utf-8")
    output.chmod(0o600)
    segments = [{"text": "first"}, {"text": "second"}]

    get_writer("jsonl", str(tmp_path))({"segments": segments}, "audio.wav")

    lines = output.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == segments
    assert list(tmp_path.iterdir()) == [output]
    if os.name == "posix":
        assert stat.S_IMODE(output.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="requires symlink support")
def test_export_preserves_symlink(tmp_path):
    target = tmp_path / "target"
    output = tmp_path / "audio.txt"
    output.symlink_to(target)

    get_writer("txt", str(tmp_path))({"segments": [{"text": "hello"}]}, "audio.wav")

    assert output.is_symlink()
    assert target.read_text(encoding="utf-8") == "hello\n"


def test_failed_replace_cleans_up_staging(tmp_path, monkeypatch):
    output = tmp_path / "audio.jsonl"
    output.write_bytes(b"previous\n")

    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        get_writer("jsonl", str(tmp_path))({"segments": []}, "audio.wav")

    assert list(tmp_path.iterdir()) == [output]
    assert output.read_bytes() == b"previous\n"


def test_read_only_output(tmp_path):
    output = tmp_path / "audio.jsonl"
    output.write_bytes(b"previous\n")
    output.chmod(0o400)
    try:
        if os.access(output, os.W_OK):
            pytest.skip("current user can write read-only files")
        with pytest.raises(PermissionError):
            get_writer("jsonl", str(tmp_path))({"segments": []}, "audio.wav")
        assert output.read_bytes() == b"previous\n"
    finally:
        output.chmod(0o600)
