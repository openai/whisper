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

ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
RUNTIME = Path(os.environ["LOCALAPPDATA"]) / "WHISPRA"
EXTENSIONS = {".mp3", ".wav", ".ogg", ".opus", ".m4a", ".flac", ".mp4"}
LANGUAGES = {"Español": "es", "Detección automática": None, "Inglés": "en",
             "Portugués": "pt", "Francés": "fr", "Italiano": "it", "Alemán": "de"}
VERSION = "0.2.0"
ASSETS = ROOT / "assets"
MODELS = {"turbo": ("Rápido (turbo)", "Optimizado para transcripciones rápidas."),
          "large-v3": ("Pro (large-v3)", "Prioriza la precisión y requiere más recursos."),
          "tiny": ("Tiny", ""), "base": ("Base", ""), "small": ("Small", ""), "medium": ("Medium", "")}
VISIBLE_MODELS = ("turbo", "large-v3")
BG, PANEL, FIELD, EDGE = "#0D0F14", "#151820", "#1D212C", "#2C3140"
FG, MUTED, DIM = "#F1F3F8", "#A2AABB", "#7D8599"
ACCENT, LILAC, HOVER, PRESSED = "#6061E8", "#AAAEFF", "#292F40", "#343B51"
SUCCESS, ERROR, WARNING = "#5CD69B", "#FF8189", "#F7BC64"
FONT = "Segoe UI"
ICON_NAMES = "add folder trash play stop copy wave lines chip arrow off on time done open".split()


def theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    images = {}
    sheet = tk.PhotoImage(file=ASSETS / "controls.png")
    for i, key in enumerate(ICON_NAMES):
        icon = tk.PhotoImage(width=18, height=18)
        icon.tk.call(icon, "copy", sheet, "-from", i * 18, 0, (i + 1) * 18, 18)
        images[key] = icon
    for key in ("mark", "upload", "document"):
        images[key] = tk.PhotoImage(file=ASSETS / (key + ".png"))

    # Small stretchable tiles keep rounded edges sharp at every window size.
    def tile(fill, border, outside=PANEL, radius=8):
        size = 2 * radius + (96 if radius == 14 else 24)
        image = tk.PhotoImage(width=size, height=size)
        def mix(a, b, ratio):
            return "#" + "".join(f"{round(int(a[i:i+2], 16) * (1-ratio) + int(b[i:i+2], 16) * ratio):02x}"
                                 for i in (1, 3, 5))
        rows = []
        for y in range(size):
            row = []
            for x in range(size):
                dx = max(0, radius - min(x, size - x - 1))
                dy = max(0, radius - min(y, size - y - 1))
                distance = radius + 0.5 - (dx*dx + dy*dy)**0.5
                if distance < 1:
                    color = mix(outside, border, max(0, distance))
                else:
                    color = mix(border, fill, min(1, distance - 1))
                row.append(color)
            rows.append("{" + " ".join(row) + "}")
        image.put(" ".join(rows))
        images[str(image)] = image
        return image

    style.configure(".", background=PANEL, foreground=FG, font=(FONT, -14), borderwidth=0)
    style.configure("Base.TFrame", background=BG)
    style.configure("Divider.TFrame", background=EDGE)
    style.element_create("Card", "image", tile(PANEL, EDGE, BG, 14), border=(14, 14, 14, 14), sticky="nswe")
    style.layout("Card.TFrame", [("Card", {"sticky": "nswe"})])
    for name, color, edge, hover, pressed in (
        ("Soft", FIELD, "#333948", HOVER, PRESSED),
        ("Action", ACCENT, "#7878FA", "#7173F5", "#5153CE"),
        ("Quiet", PANEL, PANEL, FIELD, HOVER)):
        style.element_create(name, "image", tile(color, edge),
                             ("disabled", tile(FIELD, EDGE)), ("pressed", tile(pressed, LILAC)),
                             ("focus", tile(color, LILAC)), ("active", tile(hover, "#464D63")),
                             border=8, padding=0, sticky="nswe")
        style.layout(name + ".TButton", [(name, {"sticky": "nswe", "children": [
            ("Button.padding", {"sticky": "nswe", "children": [("Button.label", {"sticky": "nswe"})]})]})])
        style.configure(name + ".TButton", padding=(12, 9), anchor="center", width=0,
                        font=(FONT + " Semibold", -14))
        style.map(name + ".TButton", foreground=[("disabled", DIM)])
    style.element_create("Field", "image", tile(FIELD, "#343949"),
                         ("focus", tile(FIELD, LILAC)), ("active", tile(FIELD, "#464D63")),
                         border=8, padding=0, sticky="nswe")
    style.element_create("Chevron", "image", images["arrow"], sticky="e")
    for name in ("Entry", "Combobox"):
        children = [(name + ".textarea", {"sticky": "nswe"})]
        if name == "Combobox":
            children.insert(0, ("Chevron", {"side": "right", "sticky": "e"}))
        style.layout("T" + name, [("Field", {"sticky": "nswe", "children": [
            (name + ".padding", {"sticky": "nswe", "children": children})]})])
        style.configure("T" + name, padding=(12, 10), fieldbackground=FIELD,
                        insertcolor=FG, selectbackground=PRESSED, selectforeground=FG)
        style.map("T" + name, foreground=[("disabled", DIM), ("readonly", FG)],
                  fieldbackground=[("readonly", FIELD)], selectbackground=[("readonly", FIELD)])
    for key, color in (("background", FIELD), ("foreground", FG),
                       ("selectBackground", ACCENT), ("selectForeground", FG)):
        root.option_add("*TCombobox*Listbox." + key, color)
    style.element_create("Tick", "image", images["off"], ("selected", images["on"]))
    style.layout("TCheckbutton", [("Tick", {"side": "left"}), ("Checkbutton.label", {"side": "left"})])
    style.map("TCheckbutton", background=[("active", PANEL)],
              foreground=[("disabled", DIM), ("active", LILAC), ("focus", LILAC)])
    style.configure("Treeview", background=PANEL, fieldbackground=PANEL, rowheight=34,
                    foreground=FG, bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL)
    style.map("Treeview", background=[("selected", "#292D4A")], foreground=[("selected", FG)])
    style.layout("Treeview.Heading", [("Treeheading.cell", {"sticky": "nswe"}),
                 ("Treeheading.padding", {"sticky": "nswe", "children": [
                     ("Treeheading.text", {"sticky": "nswe"})]})])
    style.configure("Treeview.Heading", background=FIELD, foreground=MUTED, padding=(4, 7),
                    font=(FONT + " Semibold", -13))
    style.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns",
                 "children": [("Vertical.Scrollbar.thumb", {"expand": True, "sticky": "nswe"})]})])
    style.configure("Vertical.TScrollbar", background="#41485D", troughcolor=PANEL, arrowsize=7,
                    bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL, gripcount=0)
    style.map("Vertical.TScrollbar", background=[("active", "#646C84")])
    for part, color in (("Track.trough", EDGE), ("Fill.pbar", ACCENT)):
        strip = tk.PhotoImage(width=16, height=5)
        strip.put(color, to=(0, 0, 16, 5))
        images[part] = strip
        style.element_create(part, "image", strip, sticky="nswe")
    style.layout("Horizontal.TProgressbar", [("Track.trough", {"sticky": "nswe", "children": [
        ("Fill.pbar", {"side": "left", "sticky": "ns"})]})])
    return images


def label(parent, text="", color=FG, size=14, bold=False, background=PANEL, **kwargs):
    return tk.Label(parent, text=text, bg=background, fg=color, bd=0, padx=0, pady=0,
                    font=(FONT + (" Semibold" if bold else ""), -size), **kwargs)


def divider(parent):
    ttk.Frame(parent, style="Divider.TFrame", height=1).pack(fill="x", pady=14)


class App:
    def __init__(self, root):
        self.root = root
        RUNTIME.mkdir(parents=True, exist_ok=True)
        self.files = []
        self.process = None
        self.events = queue.Queue()
        self.started = None
        self.cancelled = False
        self.running = False
        self.destination = tk.StringVar(value=str(Path.home() / "Documents" / "WHISPRA Results"))
        self.language = tk.StringVar(value="Español")
        self.model = tk.StringVar(value="turbo")
        self.formats = {fmt: tk.BooleanVar(value=fmt == "TXT") for fmt in ("TXT", "SRT", "VTT")}
        self.transcripts = {}
        self.details = {}
        self.last_result_folder = None
        self.selected = None
        self.device = tk.StringVar(value="Detectando dispositivo…")
        self.status = tk.StringVar(value="En espera")
        self.elapsed = tk.StringVar(value="00:00")
        root.title("WHISPRA " + VERSION)
        root.iconbitmap(str(ASSETS / "whispra.ico"))
        root.geometry(f"{min(1180, root.winfo_screenwidth()-48)}x{min(784, root.winfo_screenheight()-90)}")
        root.minsize(980, 640)
        root.configure(bg=BG)
        self.icons = theme(root)
        self.header()
        body = ttk.Frame(root, style="Base.TFrame")
        body.pack(fill="both", expand=True, padx=24, pady=(0, 22))
        body.columnconfigure((0, 1), weight=1, uniform="panels")
        body.rowconfigure(0, weight=1)
        left, right, settings = [ttk.Frame(body, style="Card.TFrame", padding=19) for _ in range(3)]
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        settings.grid(row=1, column=0, sticky="ew", columnspan=2, pady=(16, 0))
        self.queue_panel(left)
        self.reader_panel(right)
        self.settings_panel(settings)
        self.sync_queue()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(70, self.poll)
        threading.Thread(target=self.detect_device, daemon=True).start()

    def button(self, parent, title, icon, command, style="Soft"):
        return ttk.Button(parent, text="  " + title, image=(self.icons[icon], "disabled", self.icons[icon]), compound="left",
                          style=style + ".TButton", command=command, cursor="hand2")

    def header(self):
        bar = ttk.Frame(self.root, style="Base.TFrame")
        bar.pack(fill="x", padx=25, pady=19)
        label(bar, image=self.icons["mark"], background=BG).pack(side="left", padx=(0, 13))
        brand = ttk.Frame(bar, style="Base.TFrame")
        brand.pack(side="left")
        label(brand, "WHISPRA", FG, 23, True, BG).grid(row=0, column=0, sticky="w")
        label(brand, "v" + VERSION, LILAC, 13, True, BG).grid(row=0, column=1, sticky="sw", padx=9, pady=4)
        label(brand, "Local. Private. Unlimited.", MUTED, 13, background=BG).grid(
            row=1, column=0, columnspan=2, sticky="w")
        hardware = ttk.Frame(bar, style="Base.TFrame")
        hardware.pack(side="right")
        label(hardware, image=self.icons["chip"], background=BG).grid(row=0, column=0, padx=8)
        label(hardware, textvariable=self.device, bold=True, background=BG).grid(row=0, column=1)
        label(hardware, "Powered by OpenAI Whisper", MUTED, 13, background=BG).grid(
            row=1, column=0, columnspan=2, sticky="e", pady=(3, 0))

    def queue_panel(self, panel):
        heading = ttk.Frame(panel)
        heading.pack(fill="x")
        label(heading, "  Archivos", size=18, bold=True, image=self.icons["wave"], compound="left").pack(side="left")
        self.count = label(heading, color=MUTED, size=13)
        self.count.pack(side="left", padx=10)
        self.remove_button = self.button(heading, "Quitar selección", "trash", self.remove, "Quiet")
        self.remove_button.pack(side="right")
        actions = ttk.Frame(panel)
        actions.pack(fill="x", pady=(9, 12))
        self.add_button = self.button(actions, "Añadir archivos", "add", self.add_files)
        self.add_button.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.folder_button = self.button(actions, "Añadir carpeta", "folder", self.add_folder)
        self.folder_button.pack(side="left", expand=True, fill="x", padx=(5, 0))
        buttons = ttk.Frame(panel)
        buttons.pack(side="bottom", fill="x", pady=(12, 0))
        self.start_button = self.button(buttons, "Iniciar transcripción", "play", self.start, "Action")
        self.start_button.pack(side="left", fill="x", expand=True)
        self.cancel_button = self.button(buttons, "Cancelar", "stop", self.cancel)
        self.cancel_button.pack(side="left", padx=(10, 0))
        self.cancel_button.configure(state="disabled")
        self.progress = ttk.Progressbar(panel, maximum=100)
        self.progress.pack(side="bottom", fill="x")
        footer = ttk.Frame(panel)
        footer.pack(side="bottom", fill="x", pady=(9, 7))
        label(footer, textvariable=self.elapsed, color=MUTED, size=13).pack(side="right")
        label(footer, image=self.icons["time"]).pack(side="right", padx=5)
        label(footer, textvariable=self.status, anchor="w", color=MUTED, size=13).pack(fill="x")
        table = ttk.Frame(panel)
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, columns=("file", "status", "progress"), height=1,
                                 show="headings", selectmode="extended")
        for key, name, width in (("file", "Archivo", 130), ("status", "Estado", 144), ("progress", "Progreso", 77)):
            align = "center" if key == "progress" else "w"
            self.tree.heading(key, text=name, anchor=align)
            self.tree.column(key, width=width, anchor=align, stretch=key == "file")
        for key, color in (("done", SUCCESS), ("error", ERROR), ("start", LILAC), ("cancel", WARNING)):
            self.tree.tag_configure(key, foreground=color)
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.tree.bind("<Double-1>", self.show_details)
        self.tree.bind("<Delete>", lambda event: self.remove())
        self.dropzone = tk.Canvas(table, bg=PANEL, highlightthickness=0, cursor="hand2")
        self.dropzone.bind("<Configure>", self.draw_dropzone)
        self.dropzone.bind("<Button-1>", lambda event: self.add_button.invoke())
        for widget in (self.tree, self.dropzone, self.root):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self.drop)

    def draw_dropzone(self, event):
        area = self.dropzone
        area.delete("all")
        w, h = event.width, event.height
        area.create_line(12, 1, w-12, 1, w-1, 1, w-1, 12, w-1, h-12, w-1, h-1,
                         w-12, h-1, 12, h-1, 1, h-1, 1, h-12, 1, 12, 1, 1, 12, 1,
                         smooth=True, fill="#414960", dash=(5, 4))
        mid = h // 2
        if h >= 130:
            area.create_image(w//2, mid-28, image=self.icons["upload"])
            mid += 23
        area.create_text(w//2, mid-5, text="Arrastra archivos o carpetas aquí",
                         fill=FG, font=(FONT + " Semibold", -16))
        area.create_text(w//2, mid+21, text="MP3 · WAV · OGG · OPUS · M4A · FLAC · MP4",
                         fill=MUTED, font=(FONT, -12))

    def reader_panel(self, panel):
        heading = ttk.Frame(panel)
        heading.pack(fill="x")
        label(heading, "  Transcripción", size=18, bold=True, image=self.icons["lines"], compound="left").pack(side="left")
        self.copy_button = self.button(heading, "Copiar todo", "copy", self.copy_text)
        self.copy_button.pack(side="right")
        self.filename = label(panel, "Sin archivo seleccionado", MUTED, 13, anchor="w")
        self.filename.pack(fill="x", pady=(7, 0))
        divider(panel)
        container = ttk.Frame(panel)
        container.pack(fill="both", expand=True)
        self.reader = tk.Text(container, wrap="word", font=(FONT, -16), fg=FG, bg=PANEL,
                              selectbackground=ACCENT, selectforeground=FG, spacing2=6, spacing3=6,
                              bd=0, highlightthickness=0, state="disabled", width=1, height=1,
                              exportselection=False)
        scroll = ttk.Scrollbar(container, command=self.reader.yview)
        def toggle_scroll(first, last):
            scroll.set(first, last)
            if float(first) == 0 and float(last) == 1:
                scroll.grid_remove()
            else:
                scroll.grid()
        self.reader.configure(yscrollcommand=toggle_scroll)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        self.reader.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.empty_reader = ttk.Frame(container)
        label(self.empty_reader, image=self.icons["document"]).pack(pady=(0, 13))
        self.hint = label(self.empty_reader, size=16, bold=True)
        self.hint.pack()
        self.subhint = label(self.empty_reader, color=MUTED, size=14)
        self.subhint.pack(pady=(5, 0))

    def settings_panel(self, panel):
        for index, weight in enumerate((3, 4, 3)):
            panel.columnconfigure(index, weight=weight, uniform="settings")
        for col, title in enumerate(("Idioma", "Modelo", "Exportar como")):
            label(panel, title, bold=True).grid(row=0, column=col, sticky="w", pady=(0, 8))
        self.language_box = ttk.Combobox(panel, textvariable=self.language, values=list(LANGUAGES),
                                         state="readonly", width=1, font=(FONT, -14))
        self.language_box.grid(row=1, column=0, sticky="ew", padx=(0, 24))
        self.model_box = ttk.Combobox(panel, values=[MODELS[k][0] for k in VISIBLE_MODELS],
                                      state="readonly", width=1, font=(FONT, -14))
        self.model_box.grid(row=1, column=1, sticky="ew", padx=(0, 24))
        self.model_box.current(0)
        self.model_hint = label(panel, MODELS["turbo"][1], MUTED, 13)
        self.model_hint.grid(row=2, column=1, sticky="w", pady=(5, 0))
        self.model_box.bind("<<ComboboxSelected>>", self.change_model)
        formats = ttk.Frame(panel)
        formats.grid(row=1, column=2, sticky="ew")
        self.checks = []
        for fmt, var in self.formats.items():
            check = ttk.Checkbutton(formats, text="  " + fmt, variable=var, cursor="hand2")
            check.pack(side="left", padx=(0, 18))
            self.checks.append(check)
        dest = ttk.Frame(panel)
        dest.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(14, 0))
        label(dest, "Destino", bold=True).pack(side="left", padx=(0, 16))
        self.open_button = self.button(dest, "Abrir carpeta", "open", self.open_results)
        self.open_button.pack(side="right")
        self.browse_button = self.button(dest, "Cambiar", "folder", self.choose_destination)
        self.browse_button.pack(side="right", padx=10)
        self.destination_entry = ttk.Entry(dest, textvariable=self.destination, font=(FONT, -14))
        self.destination_entry.pack(fill="x")

    def change_model(self, event):
        key = VISIBLE_MODELS[self.model_box.current()]
        self.model.set(key)
        self.model_hint.configure(text=MODELS[key][1])

    def sync_queue(self):
        self.count.configure(text=str(len(self.files)) if self.files else "")
        self.add_button.configure(style="Soft.TButton" if self.files else "Action.TButton")
        if self.files:
            self.dropzone.place_forget()
        else:
            self.dropzone.place(relwidth=1, relheight=1)
        self.start_button.configure(state="normal" if self.files and not self.running else "disabled")
        self.select()

    def select(self, event=None):
        selection = self.tree.selection()
        self.remove_button.configure(state="normal" if selection and not self.running else "disabled")
        self.selected = self.tree.focus() if self.tree.focus() in selection else next(iter(selection), None)
        self.filename.configure(text=Path(self.selected).name if self.selected else "Sin archivo seleccionado")
        self.render_text()

    def render_text(self, append=None):
        text = self.transcripts.get(self.selected, "")
        self.copy_button.configure(state="normal" if text.strip() else "disabled")
        self.reader.configure(state="normal")
        if append is None:
            self.reader.delete("1.0", "end")
            self.reader.insert("end", text)
            self.reader.yview_moveto(0)
        else:
            follow = self.reader.yview()[1] >= 0.99
            self.reader.insert("end", append)
            if follow:
                self.reader.see("end")
        self.reader.configure(state="disabled")
        if text.strip():
            self.empty_reader.place_forget()
        else:
            state = self.tree.set(self.selected, "status") if self.selected else ""
            self.hint.configure(text=state or "Aún no hay transcripción")
            message = "El texto aparecerá aquí al procesar el audio."
            if state == "Completado":
                message = "No se detectó voz en este archivo."
            elif state == "Error":
                message = "Haz doble clic en el archivo para ver el error."
            self.subhint.configure(text=message)
            self.empty_reader.place(relx=0.5, rely=0.5, anchor="center")

    def copy_text(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.transcripts[self.selected])
        self.copy_button.configure(text="  Copiado", image=(self.icons["done"], "disabled", self.icons["done"]))
        self.root.after(1400, lambda: self.copy_button.configure(text="  Copiar todo", image=(self.icons["copy"], "disabled", self.icons["copy"])))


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
        if self.files and not self.tree.selection():
            self.tree.selection_set(self.files[0])
            self.tree.focus(self.files[0])
        self.sync_queue()
        self.status.set("Listo para transcribir" if self.files else "En espera")
        self.progress["value"] = 0

    def add_files(self):
        self.add(filedialog.askopenfilenames(filetypes=[("Audio y video", "*.mp3 *.wav *.ogg *.opus *.m4a *.flac *.mp4"), ("Todos", "*.*")]))

    def add_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.add([path])

    def drop(self, event):
        self.add(self.root.tk.splitlist(event.data))

    def remove(self):
        if self.running:
            return
        for item in self.tree.selection():
            self.transcripts.pop(item, None)
            self.details.pop(item, None)
            self.files.remove(item)
            self.tree.delete(item)
        if self.files and not self.tree.selection():
            self.tree.selection_set(self.files[0])
            self.tree.focus(self.files[0])
        self.sync_queue()
        self.status.set("Listo para transcribir" if self.files else "En espera")
        self.progress["value"] = 0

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
        self.sync_queue()

    def start(self):
        formats = [fmt.lower() for fmt, var in self.formats.items() if var.get()]
        if not self.files or not formats or not self.destination.get().strip():
            messagebox.showwarning("Configuración", "Añade archivos, elige formatos y selecciona un destino.")
            return
        if not (RUNTIME / ".venv" / "Scripts" / "python.exe").is_file():
            messagebox.showerror("WHISPRA", "Falta el entorno de WHISPRA. Ejecuta scripts/setup.ps1 para instalarlo.")
            return
        self.details.clear()
        self.elapsed.set("00:00")
        for file in self.files:
            self.tree.item(file, tags=())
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
            with (RUNTIME / "last-run.log").open("w", encoding="utf8") as log:
                self.process = subprocess.Popen(
                    [str(RUNTIME / ".venv" / "Scripts" / "python.exe"),
                     str(ROOT / "app" / "engines" / "whisper_worker.py")],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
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
                    self.device.set(("GPU   ·   " if "NVIDIA" in msg["name"] else "") + msg["name"])
            elif event == "loading":
                self.status.set("Preparando modelo " + msg["model"] + "…")
                for iid in self.files:
                    self.tree.set(iid, "status", "Preparando…")
            elif event == "download":
                value = msg["value"]
                self.progress["value"] = value
                self.status.set(f"Descargando modelo: {value:.1f}% ({msg['received']/1024**2:.0f} / {msg['total']/1024**2:.0f} MiB)")
                for iid in self.files:
                    self.tree.set(iid, "status", f"Descarga {value:.0f}%" if value < 100 else "Verificando…")
            elif event == "loaded":
                self.device.set(self.device.get() + "   ·   CUDA" if msg["device"].startswith("cuda") else "CPU")
                self.progress["value"] = 0
                self.status.set("Modelo listo. Iniciando transcripción…")
                for iid in self.files:
                    self.tree.set(iid, "status", "Pendiente")
            elif event in ("start", "progress", "segment", "text", "done", "error"):
                index = msg["index"]
                iid = self.files[index]
                if event == "segment":
                    piece = msg["text"]
                    self.transcripts[iid] += piece
                    if iid == self.selected:
                        self.render_text(append=piece)
                    continue
                if event == "text":
                    self.transcripts[iid] = msg["text"]
                    if iid == self.selected:
                        self.render_text()
                    continue
                if event != "progress":
                    self.tree.item(iid, tags=(event,))
                if event == "start":
                    self.transcripts[iid] = ""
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
                    self.tree.set(iid, "status", "Error")
                    self.details[iid] = msg["message"]
                    self.progress["value"] = (index + 1) * 100 / len(self.files)
                if iid == self.selected and event != "progress" and not self.transcripts.get(iid):
                    self.render_text()
            elif event == "finished":
                self.status.set(f"Finalizado • {msg['errors']} error(es)")
            elif event == "fatal":
                self.status.set("Error de inicialización")
                messagebox.showerror("WHISPRA", msg["message"])
            elif event == "exit":
                if self.cancelled or msg["code"]:
                    for iid in self.files:
                        if self.tree.set(iid, "status") not in ("Completado", "Error"):
                            self.tree.item(iid, tags=("cancel",))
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
        self.root.after(70, self.poll)


if __name__ == "__main__":
    import ctypes
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Muriciod.WHISPRA")
    root = TkinterDnD.Tk()
    if getattr(sys, "frozen", False):
        # External PyTorch and FFmpeg must load their own DLLs.
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    # Use the dark title bar where supported by Windows.
    root.update_idletasks()
    hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
    ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(ctypes.c_int(1)), 4)
    app = App(root)
    root.mainloop()
