import hashlib
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

app_path, original_path, sample_path, target_path = map(Path, sys.argv[1:])
os.environ["WHISPRA_OFFLINE_TEST"] = "1"
namespace = runpy.run_path(str(app_path))
namespace["messagebox"].showerror = lambda title, message: print("GUI ERROR", title, message, flush=True)
root = namespace["TkinterDnD"].Tk()
app = namespace["App"](root)
original_hash = hashlib.sha256(original_path.read_bytes()).hexdigest()
events = []
put = app.events.put
def record(event):
    events.append(event)
    put(event)
app.events.put = record
assert [key for key, var in app.formats.items() if var.get()] == ["TXT"]
assert tuple(app.model_box["values"]) == ("Rápido (turbo)", "Pro (large-v3)")
assert app.model_box.current() == 0
for size in ("980x640", "1180x784"):
    root.geometry(size)
    root.update()
    assert app.dropzone.winfo_height() >= 85 and app.reader.winfo_width() >= 360
for box in (app.model_box, app.language_box):
    box.event_generate("<Button-1>", x=box.winfo_width()-15, y=16)
    root.update()
    popup = root.tk.call("ttk::combobox::PopdownWindow", box)
    assert root.tk.call("winfo", "ismapped", popup)
    root.tk.call("ttk::combobox::Unpost", box)
app.checks[1].invoke()
app.checks[2].invoke()
with patch("tkinter.filedialog.askdirectory", return_value=str(target_path)):
    app.browse_button.invoke()
assert app.destination.get() == str(target_path)
with patch("tkinter.filedialog.askopenfilenames", return_value=(str(original_path),)):
    app.add_button.invoke()
app.drop(SimpleNamespace(data="{" + str(sample_path) + "}"))
with patch("tkinter.filedialog.askdirectory", return_value=str(sample_path.parent / "formats")):
    app.folder_button.invoke()
assert len(app.files) == 7
assert app.model.get() == "turbo" and app.language.get() == "Español"
root.update()
app.start_button.invoke()
deadline = time.monotonic() + 300
while app.running and time.monotonic() < deadline:
    root.update()
    time.sleep(0.05)
root.update()
assert not app.running, "Batch timed out"
assert all(app.tree.set(item, "status") == "Completado" for item in app.files), [(item, app.tree.set(item, "status"), app.details.get(item)) for item in app.files]
assert any(e["event"] == "loaded" and e["device"] == "cuda:0" for e in events), events
assert any(e["event"] == "progress" and e["value"] > 0 for e in events), events
completed = [e for e in events if e["event"] == "done"]
assert len(completed) == 7
assert app.elapsed.get() != "00:00"
for index, name in enumerate(app.files):
    app.tree.selection_set(name)
    root.update()
    kinds = [e["event"] for e in events if e.get("index") == index]
    assert kinds.index("segment") < kinds.index("text") < kinds.index("done")
    final = next(e["text"] for e in events if e["event"] == "text" and e["index"] == index)
    assert app.reader.get("1.0", "end-1c") == app.transcripts[name] == final
    assert app.transcripts[name].strip()
with patch.object(root, "clipboard_clear"), patch.object(root, "clipboard_append") as copy:
    app.copy_button.invoke()
    copy.assert_called_once_with(app.transcripts[name])
with patch("os.startfile") as opened:
    app.open_button.invoke()
    opened.assert_called_once_with(target_path)
for event in completed:
    assert event["gpu_memory"] > 0 and event["language"] == "es", event
    outputs = [Path(f) for f in event["outputs"]]
    assert {p.suffix for p in outputs} == {".txt", ".srt", ".vtt"}
    for path in outputs:
        content = path.read_text(encoding="utf-8")
        assert content.strip()
        if path.suffix == ".srt":
            assert "-->" in content and content.startswith("1\n")
        if path.suffix == ".vtt":
            assert content.startswith("WEBVTT") and "-->" in content
    print("SUCCESS", Path(app.files[event["index"]]).suffix, round(event["elapsed"], 2),
          "seconds; CUDA peak", round(event["gpu_memory"] / 1024**2), "MiB; exported TXT/SRT/VTT")
assert hashlib.sha256(original_path.read_bytes()).hexdigest() == original_hash
assert float(app.progress["value"]) == 100
app.start_button.invoke()
root.update()
app.cancel_button.invoke()
deadline = time.monotonic() + 20
while app.running and time.monotonic() < deadline:
    root.update()
    time.sleep(0.05)
assert not app.running
assert all(app.tree.set(item, "status") == "Cancelado" for item in app.files)
assert app.start_button["state"] == "normal" or str(app.start_button["state"]) == "normal"
print("SUCCESS GUI queue, simulated drop, progress, cancel and original SHA-256; network blocked")
app.tree.selection_set(app.files)
app.remove_button.invoke()
app.add([str(sample_path.parent / "english-test.wav")])
app.language.set("Detección automática")
app.model_box.current(1)
app.model_box.event_generate("<<ComboboxSelected>>")
app.checks[0].invoke()
app.checks[2].invoke()
root.update()
assert app.model.get() == "large-v3"
events.clear()
app.start_button.invoke()
deadline = time.monotonic() + 120
while app.running and time.monotonic() < deadline:
    root.update()
    time.sleep(0.05)
assert not app.running
assert len(app.files) == 1 and app.tree.set(app.files[0], "status") == "Completado"
assert any(e["event"] == "done" and e["language"] == "en" for e in events), events
assert app.reader.get("1.0", "end-1c").strip()
assert [Path(f).suffix for f in app.details[app.files[0]].splitlines()] == [".srt"]
print("SUCCESS automatic English detection, local speech sample")
root.destroy()
