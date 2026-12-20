import contextlib
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import time
import traceback

ROOT = Path(os.environ["LOCALAPPDATA"]) / "WHISPRA"
MODELS = ROOT / "models"
EXTENSIONS = {".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".mp4"}
FORMATS = ("txt", "srt", "vtt")
protocol = sys.stdout


def emit(event, **data):
    print(json.dumps({"event": event, **data}, ensure_ascii=True), file=protocol, flush=True)


def run(config):
    import torch
    import whisper
    import tqdm
    import subprocess
    from functools import partial
    whisper.audio.run = partial(subprocess.run, creationflags=subprocess.CREATE_NO_WINDOW)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if config.get("require_gpu") and device != "cuda":
        raise RuntimeError("CUDA no está disponible.")
    emit("device", name=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
         device=device, torch=torch.__version__, cuda=torch.version.cuda)
    MODELS.mkdir(exist_ok=True)
    emit("loading", model=config["model"])
    class DownloadProgress(tqdm.std.tqdm):
        def update(self, n=1):
            result = super().update(n)
            if self.total:
                emit("download", value=min(100, 100 * self.n / self.total),
                     received=self.n, total=self.total)
            return result
    whisper.tqdm = DownloadProgress
    with contextlib.redirect_stdout(sys.stderr):
        model = whisper.load_model(config["model"], device=device, download_root=str(MODELS))
    emit("loaded", device=str(next(model.parameters()).device))

    class SegmentStream:
        # Whisper 20250625 prints one timestamped record per decoded segment.
        def write(self, line):
            match = re.fullmatch(r"\[([\d:.]+) --> ([\d:.]+)\] (.*)", line, re.DOTALL)
            if match and match[1] != match[2] and match[3].strip():
                emit("segment", index=current, text=match[3])
            return len(line)

        def flush(self):
            pass

    class Progress(tqdm.std.tqdm):
        def __init__(self, *args, **kwargs):
            # Verbose mode disables tqdm's counter. Keep the real frame count.
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            result = super().update(n)
            if self.total:
                emit("progress", index=current, value=min(100, 100 * self.n / self.total))
            return result

    tqdm.tqdm = Progress
    destination = Path(config["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    errors = []
    for current, filename in enumerate(config["files"]):
        started = time.monotonic()
        emit("start", index=current)
        try:
            source = Path(filename)
            if source.suffix.lower() not in EXTENSIONS:
                raise ValueError("Formato de entrada no compatible.")
            with contextlib.redirect_stdout(SegmentStream()):
                result = model.transcribe(str(source), language=config["language"], task="transcribe",
                                          verbose=True, fp16=device == "cuda")
            if device == "cuda":
                torch.cuda.synchronize()
            emit("text", index=current, text=result["text"].strip())
            stem = source.stem
            suffix = 2
            while any((destination / (stem + "." + fmt)).exists() for fmt in config["formats"]):
                stem = f"{source.stem} ({suffix})"
                suffix += 1
            with tempfile.TemporaryDirectory(dir=destination) as staging:
                for fmt in config["formats"]:
                    whisper.utils.get_writer(fmt, staging)(result, stem + ".audio", {})
                for fmt in config["formats"]:
                    name = stem + "." + fmt
                    os.rename(Path(staging) / name, destination / name)
            emit("done", index=current, elapsed=time.monotonic() - started, language=result["language"],
                 outputs=[str(destination / (stem + "." + f)) for f in config["formats"]],
                 gpu_memory=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
        except Exception as exc:
            errors.append(str(exc))
            emit("error", index=current, message=str(exc))
            traceback.print_exc(file=sys.stderr)
    emit("finished", errors=len(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        # Keep existing FFmpeg available even when launched from Explorer.
        ffmpeg_bin = ROOT / "ffmpeg-path.txt"
        if ffmpeg_bin.exists():
            os.environ["PATH"] = ffmpeg_bin.read_text(encoding="utf-8").strip() + os.pathsep + os.environ["PATH"]
        config = json.load(sys.stdin)
        if config.get("offline_test") or os.environ.get("WHISPRA_OFFLINE_TEST") == "1":
            import socket
            def blocked(*args, **kwargs):
                raise OSError("Network disabled for offline verification")
            socket.socket.connect = blocked
            socket.create_connection = blocked
        sys.exit(run(config))
    except Exception as exc:
        emit("fatal", message=str(exc))
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
