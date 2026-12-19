import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinterdnd2 import TkinterDnD, DND_FILES

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(os.environ["LOCALAPPDATA"]) / "WHISPRA"
EXTENSIONS = {".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".mp4"}
LANGUAGES = {"Español": "es", "Detección automática": None, "Inglés": "en",
             "Portugués": "pt", "Francés": "fr", "Italiano": "it", "Alemán": "de"}
BG, PANEL, FG, MUTED, ACCENT = "#111827", "#1f2937", "#f3f4f6", "#9ca3af", "#22c55e"

class App:
    def __init__(self, root):
        self.root = root
        self.files = []
        self.process = None
        self.events = queue.Queue()
        self.started = None
        self.cancelled = False
        self.running = False
        self.destination = tk.StringVar(value=str(Path.home() / "Documents" / "WHISPRA Results"))
        self.language = tk.StringVar(value="Español")
        self.model = tk.StringVar(value="turbo")
        self.formats = {fmt: tk.BooleanVar(value=True) for fmt in ("TXT", "SRT", "VTT")}
        self.device = tk.StringVar(value="Dispositivo: verificando…")
        self.status = tk.StringVar(value="Añade archivos de audio para comenzar.")
        self.elapsed = tk.StringVar(value="00:00")
        root.title("WHISPRA 0.1.0")
        root.geometry("950x670")
        root.minsize(760, 550)
        root.configure(bg=BG)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BG, foreground=FG,
                        fieldbackground=PANEL, bordercolor="#374151", selectbackground="#374151")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TButton", background=PANEL, padding=(12, 8))
        style.map("TButton", background=[("active", "#374151")], foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", background=ACCENT, foreground="#052e16")
        style.map("Accent.TButton", background=[("active", "#4ade80"), ("disabled", PANEL)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG,
                        rowheight=33, borderwidth=0)
        style.configure("Treeview.Heading", background="#374151", foreground=FG, font=("Segoe UI", 10, "bold"))
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL)
        root.option_add("*TCombobox*Listbox.background", PANEL)
        root.option_add("*TCombobox*Listbox.foreground", FG)

        body = ttk.Frame(root, padding=24)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="WHISPRA 0.1.0", style="Title.TLabel").pack(anchor="w")
        ttk.Label(body, text="Local. Private. Unlimited.  |  Powered by OpenAI Whisper", style="Muted.TLabel").pack(anchor="w")
        ttk.Label(body, textvariable=self.device, style="Muted.TLabel").pack(anchor="w", pady=(2, 17))
        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=(0, 8))
        self.add_button = ttk.Button(actions, text="Añadir archivos", command=self.add_files)
        self.add_button.pack(side="left")
        self.folder_button = ttk.Button(actions, text="Añadir carpeta", command=self.add_folder)
        self.folder_button.pack(side="left", padx=8)
        self.remove_button = ttk.Button(actions, text="Quitar selección", command=self.remove)
        self.remove_button.pack(side="left")
        ttk.Label(actions, text="También puedes arrastrar archivos y carpetas", style="Muted.TLabel").pack(side="right")
        table = ttk.Frame(body)
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, columns=("file", "status", "progress"), show="headings", selectmode="extended")
        for key, name, width in (("file", "Archivo", 450), ("status", "Estado", 230), ("progress", "Progreso", 90)):
            self.tree.heading(key, text=name)
            self.tree.column(key, width=width, minwidth=70, stretch=key == "file")
        self.tree.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.drop_target_register(DND_FILES)
        self.tree.dnd_bind("<<Drop>>", self.drop)
        self.tree.bind("<Double-1>", self.show_details)
        settings = ttk.Frame(body)
        settings.pack(fill="x", pady=(14, 8))
        ttk.Label(settings, text="Idioma").grid(row=0, column=0, sticky="w")
        ttk.Label(settings, text="Modelo").grid(row=0, column=1, sticky="w", padx=16)
        ttk.Label(settings, text="Exportar").grid(row=0, column=2, sticky="w")
        self.language_box = ttk.Combobox(settings, textvariable=self.language, values=list(LANGUAGES), state="readonly", width=22)
        self.language_box.grid(row=1, column=0, sticky="w")
        self.model_box = ttk.Combobox(settings, values=("turbo", "tiny", "base", "small", "medium", "large-v3"),
                                     textvariable=self.model, state="readonly", width=12)
        self.model_box.grid(row=1, column=1, sticky="w", padx=16)
        format_box = ttk.Frame(settings)
        format_box.grid(row=1, column=2, sticky="w")
        self.checks = []
        for fmt, var in self.formats.items():
            check = ttk.Checkbutton(format_box, text=fmt, variable=var)
            check.pack(side="left", padx=(0, 8))
            self.checks.append(check)
        dest = ttk.Frame(body)
        dest.pack(fill="x", pady=8)
        ttk.Label(dest, text="Destino").pack(side="left", padx=(0, 10))
        self.destination_entry = ttk.Entry(dest, textvariable=self.destination)
        self.destination_entry.pack(side="left", fill="x", expand=True)
        self.browse_button = ttk.Button(dest, text="Cambiar", command=self.choose_destination)
        self.browse_button.pack(side="left", padx=8)

        self.progress = ttk.Progressbar(body, maximum=100)
        self.progress.pack(fill="x", pady=(10, 6))
        footer = ttk.Frame(body)
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        ttk.Label(footer, textvariable=self.elapsed, style="Muted.TLabel").pack(side="right")
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(0, 10), before=table)
        self.start_button = ttk.Button(buttons, text="Iniciar transcripciones", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(buttons, text="Cancelar", state="disabled", command=self.cancel)
        self.cancel_button.pack(side="left", padx=8)
        ttk.Button(buttons, text="Abrir carpeta", command=self.open_results).pack(side="left")
        ttk.Label(buttons, text="Los modelos adicionales se descargan al primer uso.", style="Muted.TLabel").pack(side="right")
        self.details = {}
        self.last_result_folder = None
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)
        threading.Thread(target=self.detect_device, daemon=True).start()

    def detect_device(self):
        try:
            py = RUNTIME / ".venv" / "Scripts" / "python.exe"
            result = subprocess.check_output([str(py), "-c",
                "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"],
                creationflags=subprocess.CREATE_NO_WINDOW, text=True, stderr=subprocess.DEVNULL)
            self.events.put({"event": "detected", "name": result.strip()})
        except Exception:
            self.events.put({"event": "detected", "name": "No disponible"})

    def add(self, paths):
        if self.running:
            return
        for raw in paths:
            path = Path(raw)
            candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
            for item in candidates:
                if item.is_file() and item.suffix.lower() in EXTENSIONS and str(item.resolve()) not in self.files:
                    filename = str(item.resolve())
                    self.files.append(filename)
                    self.tree.insert("", "end", iid=filename, values=(item.name, "Pendiente", "0%"))
        self.status.set(f"{len(self.files)} archivo(s) en la cola")

    def add_files(self):
        self.add(filedialog.askopenfilenames(filetypes=[("Audio y video", "*.mp3 *.wav *.ogg *.opus *.m4a *.flac *.mp4"), ("Todos", "*.*")]))

    def add_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.add([path])

    def drop(self, event):
        self.add(self.root.tk.splitlist(event.data))

    def remove(self):
        for item in self.tree.selection():
            self.files.remove(item)
            self.tree.delete(item)
        self.status.set(f"{len(self.files)} archivo(s) en la cola")

    def choose_destination(self):
        path = filedialog.askdirectory()
        if path:
            self.destination.set(path)

    def open_results(self):
        try:
            selected = next((iid for iid in self.tree.selection()
                             if self.tree.set(iid, "status") == "Completado"), None)
            if selected:
                path = Path(self.details[selected].splitlines()[0]).parent
            else:
                path = self.last_result_folder or Path(self.destination.get())
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(path)
        except OSError as exc:
            messagebox.showerror("Destino", str(exc))

    def controls(self, running):
        self.running = running
        for control in (self.add_button, self.folder_button, self.remove_button, self.start_button,
                        self.browse_button, self.destination_entry, *self.checks):
            control.configure(state="disabled" if running else "normal")
        for control in (self.language_box, self.model_box):
            control.configure(state="disabled" if running else "readonly")
        self.cancel_button.configure(state="normal" if running else "disabled")

    def start(self):
        formats = [fmt.lower() for fmt, var in self.formats.items() if var.get()]
        if not self.files or not formats or not self.destination.get().strip():
            messagebox.showwarning("Configuración", "Añade archivos, elige formatos y selecciona un destino.")
            return
        self.details.clear()
        for file in self.files:
            self.tree.set(file, "status", "Pendiente")
            self.tree.set(file, "progress", "0%")
        self.progress["value"] = 0
        self.cancelled = False
        self.started = time.monotonic()
        self.controls(True)
        self.status.set("Inicializando Whisper…")
        config = {"files": list(self.files), "destination": self.destination.get(), "formats": formats,
                  "language": LANGUAGES[self.language.get()], "model": self.model.get()}
        try:
            self.process = subprocess.Popen([str(RUNTIME / ".venv" / "Scripts" / "python.exe"), str(ROOT / "app" / "engines" / "whisper_worker.py")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(RUNTIME / "last-run.log", "w", encoding="utf-8"),
                text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
                cwd=ROOT)
            self.process.stdin.write(json.dumps(config))
            self.process.stdin.close()
            threading.Thread(target=self.read_worker, args=(self.process,), daemon=True).start()
        except OSError as exc:
            self.controls(False)
            self.started = None
            messagebox.showerror("Error de inicio", str(exc))

    def read_worker(self, process):
        for line in process.stdout:
            try:
                self.events.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        self.events.put({"event": "exit", "code": process.wait()})

    def cancel(self):
        if self.process and self.process.poll() is None:
            self.cancelled = True
            self.status.set("Cancelando…")
            self.process.terminate()

    def close(self):
        if self.running and not messagebox.askyesno("Salir", "¿Cancelar la transcripción y cerrar?"):
            return
        self.cancel()
        self.root.destroy()

    def show_details(self, event):
        iid = self.tree.identify_row(event.y)
        if iid:
            messagebox.showinfo("Archivo", iid + "\n\n" + self.details.get(iid, self.tree.set(iid, "status")))

    def poll(self):
        while True:
            try:
                msg = self.events.get_nowait()
            except queue.Empty:
                break
            event = msg["event"]
            if event in ("device", "detected"):
                if event == "device" or not self.running:
                    self.device.set("Dispositivo: " + msg["name"])
            elif event == "loading":
                self.status.set("Preparando modelo " + msg["model"] + "…")
                for iid in self.files:
                    self.tree.set(iid, "status", "Preparando modelo")
            elif event == "download":
                value = msg["value"]
                self.progress["value"] = value
                self.status.set(f"Descargando modelo: {value:.1f}% ({msg['received']/1024**2:.0f} / {msg['total']/1024**2:.0f} MiB)")
                for iid in self.files:
                    self.tree.set(iid, "status", f"Descargando modelo {value:.0f}%" if value < 100 else "Verificando modelo")
            elif event == "loaded":
                self.device.set(self.device.get() + " • " + msg["device"].upper())
                self.progress["value"] = 0
                self.status.set("Modelo listo. Iniciando transcripción…")
                for iid in self.files:
                    self.tree.set(iid, "status", "Pendiente")
            elif event in ("start", "progress", "done", "error"):
                index = msg["index"]
                iid = self.files[index]
                if event == "start":
                    self.tree.set(iid, "status", "Transcribiendo")
                    self.status.set(f"Transcribiendo archivo {index + 1} de {len(self.files)}")
                elif event == "progress":
                    self.tree.set(iid, "progress", f"{msg['value']:.0f}%")
                    self.progress["value"] = (index + msg["value"] / 100) * 100 / len(self.files)
                elif event == "done":
                    self.tree.set(iid, "status", "Completado")
                    self.tree.set(iid, "progress", "100%")
                    self.details[iid] = "\n".join(msg["outputs"])
                    self.last_result_folder = Path(msg["outputs"][0]).parent
                    self.progress["value"] = (index + 1) * 100 / len(self.files)
                else:
                    self.tree.set(iid, "status", "Error (doble clic para detalles)")
                    self.details[iid] = msg["message"]
                    self.progress["value"] = (index + 1) * 100 / len(self.files)
            elif event == "finished":
                self.status.set(f"Finalizado • {msg['errors']} error(es)")
            elif event == "fatal":
                self.status.set("Error de inicialización")
                messagebox.showerror("Whisper", msg["message"])
            elif event == "exit":
                if self.cancelled or msg["code"]:
                    for iid in self.files:
                        if self.tree.set(iid, "status") not in ("Completado", "Error (doble clic para detalles)"):
                            self.tree.set(iid, "status", "Cancelado" if self.cancelled else "Interrumpido")
                    if self.cancelled:
                        self.status.set("Transcripción cancelada")
                    elif not self.status.get().startswith(("Error", "Finalizado")):
                        self.status.set("Error de ejecución. Consulta last-run.log.")
                self.controls(False)
                self.started = None
                self.process = None
        if self.started is not None:
            seconds = int(time.monotonic() - self.started)
            self.elapsed.set(f"{seconds // 60:02d}:{seconds % 60:02d}")
        self.root.after(100, self.poll)


if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = App(root)
    root.mainloop()
