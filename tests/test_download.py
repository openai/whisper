import hashlib
import io
import os

import pytest

import whisper


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, content_length=True):
        super().__init__(data)
        self._content_length = str(len(data)) if content_length else None

    def info(self):
        return {"Content-Length": self._content_length}


def model_url(data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    return f"https://example.com/models/{digest}/tiny.pt"


def test_download_without_content_length(tmp_path, monkeypatch):
    data = b"model-bytes"
    monkeypatch.setattr(
        whisper.urllib.request,
        "urlopen",
        lambda url: FakeResponse(data, content_length=False),
    )

    result = whisper._download(model_url(data), str(tmp_path), in_memory=False)

    assert result == str(tmp_path / "tiny.pt")
    assert (tmp_path / "tiny.pt").read_bytes() == data
    assert os.listdir(tmp_path) == ["tiny.pt"]


def test_failed_download_leaves_no_partial_file(tmp_path, monkeypatch):
    data = b"model-bytes"

    class FailingResponse(FakeResponse):
        def read(self, size=-1):
            raise ConnectionError("connection dropped")

    monkeypatch.setattr(
        whisper.urllib.request, "urlopen", lambda url: FailingResponse(data)
    )

    with pytest.raises(ConnectionError):
        whisper._download(model_url(data), str(tmp_path), in_memory=False)

    assert os.listdir(tmp_path) == []


def test_checksum_mismatch_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        whisper.urllib.request, "urlopen", lambda url: FakeResponse(b"corrupt")
    )

    with pytest.raises(RuntimeError, match="SHA256 checksum"):
        whisper._download(model_url(b"model-bytes"), str(tmp_path), in_memory=True)

    assert os.listdir(tmp_path) == []
