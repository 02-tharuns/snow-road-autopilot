"""SnowDrive launcher: pick a map, start point and car, then run the self-driving demo with one click.

Run from the project folder (CARLA can be started from the window):
    python -m gui.launcher            or double-click run_gui.bat

The demo itself opens its own live window, where the snow level can be changed with a slider while the car drives.

The window itself only needs plain Python. For the runs it finds the project's environment by itself: the first of
  1. the one that worked last time   2. .venv inside the project folder   3. snowdrive-env* next to the project folder
  4. Python 3.10 from the py launcher   5. the Python running this window
where torch, carla, cv2 and transformers can be imported (so an environment Windows blocks is skipped).
"""
import glob
import json
import os
import queue
import random
import re
import socket
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CARLA = r"C:\Pulsemo\WindowsNoEditor\CarlaUE4.exe"

CARS = {
    "Ours (snow AI + Bézier + lane memory)": dict(key="ours", model=r"models\snow_roadside", lanes="ego",
                                                    name="Ours"),
    "Conventional (follows lane markings)": dict(key="conv", model=r"models\baseline", lanes="markings",
                                                 name="Conventional"),
}
BOTH = "Both: conventional, then ours (+ side-by-side video)"

# per map: metres of junction-free road needed at the start, run length (s), snow delay / ramp (s), note
MAPS = {
    "Town02": (80, 35, 3, 12, "small town, 90° corners · never seen in training"),
    "Town07": (80, 40, 3, 12, "rural winding roads · never seen in training (AdditionalMaps)"),
    "Town04": (250, 75, 8, 25, "highway, several lanes"),
    "Town01": (80, 40, 3, 12, "small town, two-lane roads"),
    "Town03": (60, 40, 3, 12, "city with junctions and a roundabout"),
    "Town05": (80, 45, 3, 12, "city grid and multi-lane roads"),
    "Town06": (250, 60, 8, 20, "long multi-lane highways (AdditionalMaps)"),
    "Town10HD_Opt": (60, 40, 3, 12, "downtown, many junctions"),
}

RESULT_RE = re.compile(r"^(.+?): drove (\d+) m in (\d+) s, (\d+) m without leaving the lane(.*)$")
VIDEO_RE = re.compile(r"^video saved: (.+?\.mp4)")


SETTINGS_FILE = os.path.join(ROOT, ".snowdrive_gui.json")      # per computer, ignored by git
PY_TEST = "import torch, carla, cv2, transformers; print('GPU' if torch.cuda.is_available() else 'CPU only')"
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_python = None                                                   # the environment found for the runs


def load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(**values):
    s = load_settings()
    s.update(values)
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
    except OSError:
        pass


def _console(exe):
    """pythonw.exe -> python.exe (the console version, so a run's output can be read)."""
    if exe and exe.lower().endswith("pythonw.exe"):
        exe = exe[:-len("pythonw.exe")] + "python.exe"
    return exe


def _env_python(folder):
    return os.path.join(folder, "Scripts", "python.exe") if os.name == "nt" else os.path.join(folder, "bin", "python")


def python_candidates():
    """Places to look for the project's environment, best first (only ones that exist)."""
    out = []

    def add(p):
        p = _console(p)
        if p and os.path.isfile(p) and os.path.normcase(os.path.abspath(p)) not in map(os.path.normcase, out):
            out.append(os.path.abspath(p))

    add(load_settings().get("python"))
    add(_env_python(os.path.join(ROOT, ".venv")))
    for d in sorted(glob.glob(os.path.join(os.path.dirname(ROOT), "snowdrive-env*"))):
        add(_env_python(d))
    try:
        r = subprocess.run(["py", "-3.10", "-c", "import sys; print(sys.executable)"], capture_output=True,
                           text=True, timeout=20, creationflags=NO_WINDOW)
        if r.returncode == 0:
            add(r.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    add(sys.executable)
    return out


def check_python(exe):
    """(True, 'GPU' / 'CPU only') if this Python can run the demo, else (False, short reason)."""
    try:
        r = subprocess.run([exe, "-c", PY_TEST], capture_output=True, text=True, timeout=180, cwd=ROOT,
                           creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)[:120]
    if r.returncode == 0:
        return True, ((r.stdout or "").strip().splitlines() or ["ok"])[-1]
    lines = [ln.strip() for ln in (r.stderr or "").splitlines() if ln.strip()]
    msg = lines[-1] if lines else f"exit code {r.returncode}"
    if "Application Control policy" in msg:
        msg = "blocked by Windows (Smart App Control)"
    elif msg.startswith("ModuleNotFoundError") and "'" in msg:
        msg = "package missing: " + msg.split("'")[1]
    return False, msg[:120]


def find_carla():
    """CarlaUE4.exe: the one used last time, else one next to the project folder (WindowsNoEditor, CARLA*),
    else the usual install places. Returns the best guess even if it does not exist (the … button fixes it)."""
    parent = os.path.dirname(ROOT)
    cands = [load_settings().get("carla")]
    for pat in ("WindowsNoEditor", "CARLA*", os.path.join("CARLA*", "WindowsNoEditor")):
        cands += [os.path.join(d, "CarlaUE4.exe") for d in sorted(glob.glob(os.path.join(parent, pat)))]
    cands += [DEFAULT_CARLA, r"C:\carla\WindowsNoEditor\CarlaUE4.exe", r"C:\CARLA_0.9.15\WindowsNoEditor\CarlaUE4.exe"]
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.normpath(c)
    return load_settings().get("carla") or DEFAULT_CARLA


def python_exe():
    """The project's Python for the runs (found at startup), console version."""
    return _python or _console(sys.executable)


def carla_running(host="localhost", port=2000):
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


ROUTES = {
    "Straight where possible": "straight",
    "Random turns (GPS picks)": "random",
    "Turn left where possible": "left",
    "Turn right where possible": "right",
    "Camera only (no GPS)": "none",
}


def demo_command(car, town, seed, duration, clear_dist, snow_end, snow_delay, snow_ramp, live, speed,
                 route="straight"):
    """Command line for one demo run (same as typing it in cmd)."""
    label = f"{car['name']} {town} seed{seed}"
    if car["lanes"] == "markings":
        route = "none"                     # conventional car: classic lane keeping, camera only, no navigation
    cmd = [python_exe(), "-m", "demo.run_demo",
           "--model", car["model"], "--lanes", car["lanes"],
           "--town", town, "--seed", str(seed),
           "--clear-dist", f"{clear_dist:g}", "--duration", f"{duration:g}",
           "--snow-end", f"{snow_end:.2f}", "--snow-delay", f"{snow_delay:g}", "--snow-ramp", f"{snow_ramp:g}",
           "--speed", f"{speed:g}", "--route", route, "--label", label]
    if not live:
        cmd.append("--no-show")
    return cmd, label


def _dpi_aware():
    """Sharp text on scaled laptop screens (125-150 %)."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


class Launcher(tk.Tk):
    def __init__(self):
        _dpi_aware()
        super().__init__()
        self.title("SnowDrive · self-driving on snow-covered roads")
        self.proc = None
        self.lines = queue.Queue()
        self.jobs = []                 # runs still to do in this session (for "Both")
        self.videos = {}               # car key -> last video path
        self.last_video = None
        self._style()
        self._build()
        self._on_map()
        self.update_idletasks()
        self.minsize(self.winfo_reqwidth(), self.winfo_reqheight())
        self.after(100, self._pump)
        self.after(500, self._check_carla)
        if not os.path.isfile(self.carla_path.get()):
            self._write("CarlaUE4.exe not found: pick it once with the … button under Start CARLA "
                        "(it is remembered).\n", "err")
        self.py_ok = False
        threading.Thread(target=self._find_python, args=(python_candidates,), daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self._close)

    # ------------------------------------------------------------------ layout
    def _style(self):
        st = ttk.Style(self)
        if "vista" in st.theme_names():
            st.theme_use("vista")
        st.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        st.configure("Sub.TLabel", foreground="#555")
        st.configure("Run.TButton", font=("Segoe UI", 11, "bold"), padding=8)
        import tkinter.font as tkfont
        line = tkfont.nametofont("TkDefaultFont").metrics("linespace")
        st.configure("Treeview", rowheight=int(line * 1.5))          # rows readable on scaled screens

    def _build(self):
        head = ttk.Frame(self, padding=(14, 12, 14, 4))
        head.pack(fill="x")
        ttk.Label(head, text="❄ SnowDrive", style="Title.TLabel").pack(side="left")
        ttk.Label(head, text="   fine-tuned SegFormer · SnowyLane Bézier lanes · road-edge lane memory",
                  style="Sub.TLabel").pack(side="left")

        body = ttk.Frame(self, padding=(14, 4, 14, 8))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        # --- CARLA
        box = ttk.LabelFrame(left, text=" 1 · Simulator ", padding=10)
        box.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x")
        self.carla_dot = tk.Label(row, text="●", fg="#c33", font=("Segoe UI", 14))
        self.carla_dot.pack(side="left")
        self.carla_txt = ttk.Label(row, text="CARLA not running")
        self.carla_txt.pack(side="left", padx=4)
        ttk.Button(box, text="Start CARLA", command=self._start_carla).pack(fill="x", pady=(8, 0))
        self.carla_path = tk.StringVar(value=find_carla())
        prow = ttk.Frame(box)
        prow.pack(fill="x", pady=(6, 0))
        ttk.Entry(prow, textvariable=self.carla_path, width=30).pack(side="left", fill="x", expand=True)
        ttk.Button(prow, text="…", width=3, command=self._pick_carla).pack(side="left", padx=(4, 0))
        prow = ttk.Frame(box)
        prow.pack(fill="x", pady=(6, 0))
        self.py_dot = tk.Label(prow, text="●", fg="#c90", font=("Segoe UI", 14))
        self.py_dot.pack(side="left")
        self.py_txt = ttk.Label(prow, text="Python: looking for the environment...")
        self.py_txt.pack(side="left", padx=4, fill="x", expand=True)
        ttk.Button(prow, text="…", width=3, command=self._pick_python).pack(side="left", padx=(4, 0))

        # --- scenario
        box = ttk.LabelFrame(left, text=" 2 · Scenario ", padding=10)
        box.pack(fill="x", pady=(10, 0))
        self.car = tk.StringVar(value=BOTH)
        ttk.Label(box, text="Car").grid(row=0, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.car, values=[BOTH] + list(CARS), state="readonly", width=44) \
            .grid(row=0, column=1, columnspan=2, sticky="we", pady=2)
        self.town = tk.StringVar(value="Town02")
        ttk.Label(box, text="Map").grid(row=1, column=0, sticky="w")
        cb = ttk.Combobox(box, textvariable=self.town, values=list(MAPS), state="readonly", width=14)
        cb.grid(row=1, column=1, sticky="w", pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_map())
        self.map_note = ttk.Label(box, text="", style="Sub.TLabel", wraplength=300)
        self.map_note.grid(row=2, column=1, columnspan=2, sticky="w")
        self.seed = tk.IntVar(value=7)
        ttk.Label(box, text="Start point (seed)").grid(row=3, column=0, sticky="w")
        srow = ttk.Frame(box)
        srow.grid(row=3, column=1, columnspan=2, sticky="w", pady=2)
        ttk.Spinbox(srow, from_=0, to=999, textvariable=self.seed, width=8).pack(side="left")
        ttk.Button(srow, text="🎲 Random", command=lambda: self.seed.set(random.randint(0, 999))) \
            .pack(side="left", padx=(6, 0))
        self.duration = tk.DoubleVar()
        ttk.Label(box, text="Run length (s)").grid(row=4, column=0, sticky="w")
        ttk.Spinbox(box, from_=10, to=300, increment=5, textvariable=self.duration, width=8) \
            .grid(row=4, column=1, sticky="w", pady=2)
        self.speed = tk.DoubleVar(value=35)
        ttk.Label(box, text="Cruise speed (km/h)").grid(row=5, column=0, sticky="w")
        ttk.Spinbox(box, from_=15, to=60, increment=5, textvariable=self.speed, width=8) \
            .grid(row=5, column=1, sticky="w", pady=2)
        self.route = tk.StringVar(value=list(ROUTES)[0])
        ttk.Label(box, text="At junctions\n(our car)").grid(row=6, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.route, values=list(ROUTES), state="readonly", width=26)             .grid(row=6, column=1, columnspan=2, sticky="w", pady=2)
        self.clear_dist = tk.DoubleVar()

        # --- snow
        box = ttk.LabelFrame(left, text=" 3 · Snow ", padding=10)
        box.pack(fill="x", pady=(10, 0))
        self.snow_end = tk.DoubleVar(value=100)
        self.snow_delay = tk.DoubleVar()
        self.snow_ramp = tk.DoubleVar()
        self._slider(box, 0, "Final snow level", self.snow_end, 0, 100, "%")
        self._slider(box, 1, "Clear road first", self.snow_delay, 0, 30, "s")
        self._slider(box, 2, "Snow comes in over", self.snow_ramp, 1, 60, "s")
        self.live = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Live window (drag the snow slider while driving)", variable=self.live) \
            .grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

        # --- actions
        box = ttk.Frame(left, padding=(0, 12, 0, 0))
        box.pack(fill="x")
        self.run_btn = ttk.Button(box, text="▶  Run demo", style="Run.TButton", command=self._run)
        self.run_btn.pack(fill="x")
        self.stop_btn = ttk.Button(box, text="■  Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(fill="x", pady=(6, 0))
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Side-by-side video", command=self._side_by_side).pack(side="left", fill="x",
                                                                                   expand=True)
        ttk.Button(row, text="Open last video", command=self._open_last).pack(side="left", fill="x",
                                                                             expand=True, padx=(6, 0))
        ttk.Button(box, text="Open project folder", command=lambda: os.startfile(ROOT)).pack(fill="x", pady=(6, 0))

        # --- results + log
        box = ttk.LabelFrame(right, text=" Results ", padding=8)
        box.pack(fill="x")
        cols = ("car", "map", "dist", "clean", "result")
        self.table = ttk.Treeview(box, columns=cols, show="headings", height=6)
        for c, w, t in zip(cols, (250, 110, 80, 100, 200),
                           ("Run", "Map", "Driven", "In lane for", "Result")):
            self.table.heading(c, text=t)
            self.table.column(c, width=w, anchor="w")
        self.table.tag_configure("ok", foreground="#1a7f37")
        self.table.tag_configure("bad", foreground="#c33")
        self.table.pack(fill="x")
        self.table.bind("<Double-1>", self._open_row)
        self.row_video = {}

        box = ttk.LabelFrame(right, text=" Output ", padding=8)
        box.pack(fill="both", expand=True, pady=(10, 0))
        self.status = ttk.Label(box, text="Ready.", style="Sub.TLabel")
        self.status.pack(fill="x")
        self.log = tk.Text(box, height=12, wrap="word", font=("Consolas", 9), bg="#111", fg="#ddd",
                           insertbackground="#ddd", relief="flat")
        sb = ttk.Scrollbar(box, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("cmd", foreground="#6cf")
        self.log.tag_configure("res", foreground="#7f7", font=("Consolas", 9, "bold"))
        self.log.tag_configure("err", foreground="#f77")

    def _slider(self, parent, row, text, var, lo, hi, unit):
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w")
        val = ttk.Label(parent, width=6)
        val.grid(row=row, column=2, sticky="e")

        def show(*_):
            val.configure(text=f"{var.get():.0f} {unit}")
        ttk.Scale(parent, from_=lo, to=hi, variable=var, length=170, command=show) \
            .grid(row=row, column=1, sticky="we", padx=6, pady=2)
        var.trace_add("write", show)
        show()

    # ------------------------------------------------------------------ helpers
    def _on_map(self):
        clear, dur, delay, ramp, note = MAPS[self.town.get()]
        self.clear_dist.set(clear)
        self.duration.set(dur)
        self.snow_delay.set(delay)
        self.snow_ramp.set(ramp)
        self.map_note.configure(text=note)

    def _write(self, s, tag=None):
        self.log.insert("end", s, tag)
        self.log.see("end")

    def _check_carla(self):
        ok = carla_running()
        self.carla_dot.configure(fg="#1a7f37" if ok else "#c33")
        self.carla_txt.configure(text="CARLA running (port 2000)" if ok else "CARLA not running")
        self.after(2000, self._check_carla)

    # ------------------------------------------------------------------ Python environment
    def _find_python(self, candidates):
        """Background thread: test the candidates in order and take the first that can run the demo."""
        cands = candidates() if callable(candidates) else candidates
        for exe in cands:
            self.lines.put(("__py__", "check", exe, ""))
            ok, msg = check_python(exe)
            self.lines.put(("__py__", "ok" if ok else "bad", exe, msg))
            if ok:
                return
        self.lines.put(("__py__", "none", "", ""))

    def _py_event(self, kind, exe, msg):
        global _python
        name = os.path.basename(os.path.dirname(os.path.dirname(exe))) if exe else ""
        if kind == "check":
            self.py_dot.configure(fg="#c90")
            self.py_txt.configure(text=f"Python: testing {name} ...")
        elif kind == "bad":
            self._write(f"Python {exe}: not usable ({msg})\n", "err")
        elif kind == "ok":
            _python, self.py_ok = exe, True
            save_settings(python=exe)
            self.py_dot.configure(fg="#1a7f37")
            self.py_txt.configure(text=f"Python: {name} ({msg})")
            self._write(f"Python for the runs: {exe} ({msg})\n", "cmd")
        else:
            self.py_dot.configure(fg="#c33")
            self.py_txt.configure(text="Python: no working environment")
            self._write("No Python environment can run the demo. Set one up as described in requirements.txt "
                        "(python.org Python 3.10, .venv in the project folder), or pick one with the … button.\n",
                        "err")

    def _pick_python(self):
        p = filedialog.askopenfilename(title="python.exe of the project's environment",
                                       filetypes=[("Python", "python.exe pythonw.exe python"), ("All", "*")])
        if p:
            self.py_ok = False
            threading.Thread(target=self._find_python, args=([_console(p)],), daemon=True).start()

    def _pick_carla(self):
        p = filedialog.askopenfilename(title="CarlaUE4.exe", filetypes=[("CARLA", "CarlaUE4.exe"), ("exe", "*.exe")])
        if p:
            self.carla_path.set(os.path.normpath(p))
            save_settings(carla=os.path.normpath(p))          # remembered for the next start

    def _start_carla(self):
        exe = self.carla_path.get()
        if carla_running():
            messagebox.showinfo("CARLA", "CARLA is already running.")
            return
        if not os.path.exists(exe):
            messagebox.showerror("CARLA", f"Not found:\n{exe}\n\nPick CarlaUE4.exe with the … button.")
            return
        save_settings(carla=exe)
        try:
            subprocess.Popen([exe, "-ResX=640", "-ResY=360"], cwd=os.path.dirname(exe))
        except Exception as e:                       # e.g. Windows refused to start it from this Python
            msg = f"Could not start CARLA:\n{exe}\n\n{type(e).__name__}: {e}"
            self._write(msg.replace("\n\n", "\n") + f"\n(window Python: {sys.executable})\n", "err")
            messagebox.showerror("CARLA", msg + "\n\nYou can start CarlaUE4.exe by hand; the dot turns green "
                                 "when it is running.")
            return
        self._write("Starting CARLA... (the dot turns green when it is ready, ~20-60 s)\n", "cmd")

    # ------------------------------------------------------------------ running
    def _run(self):
        if self.proc is not None:
            return
        if not self.py_ok:
            messagebox.showerror("Python", "No working Python environment yet.\n\n"
                                 "It is still being searched for, or none was found (see the output on the right).")
            return
        if not carla_running():
            if not messagebox.askyesno("CARLA", "CARLA does not seem to be running. Run anyway?"):
                return
        cars = [CARS[k] for k in CARS if k.startswith("Conventional")] + \
               [CARS[k] for k in CARS if k.startswith("Ours")] if self.car.get() == BOTH else [CARS[self.car.get()]]
        missing = [c["model"] for c in cars if not os.path.isdir(os.path.join(ROOT, c["model"]))]
        if missing:
            messagebox.showerror("Model missing", "Model folder not found:\n" + "\n".join(missing)
                                 + f"\n\n(looked in {ROOT})")
            return
        self.jobs = []
        for car in cars:
            cmd, label = demo_command(car, self.town.get(), int(self.seed.get()), float(self.duration.get()),
                                      float(self.clear_dist.get()), self.snow_end.get() / 100.0,
                                      float(self.snow_delay.get()), float(self.snow_ramp.get()),
                                      self.live.get(), float(self.speed.get()), ROUTES[self.route.get()])
            self.jobs.append((car, cmd, label))
        self.combine_after = self.car.get() == BOTH
        self._next_job()

    def _next_job(self):
        if not self.jobs:
            self._set_running(False)
            if self.combine_after and "conv" in self.videos and "ours" in self.videos:
                self.combine_after = False
                self._side_by_side()
            return
        car, cmd, label = self.jobs.pop(0)
        self.current = (car, label)
        self._set_running(True, f"Running: {label} ...")
        self._write("\n> " + subprocess.list2cmdline(cmd[1:]) + "\n", "cmd")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self.lines.put(line)
        proc.wait()
        self.lines.put(("__done__", proc.returncode))

    def _pump(self):
        try:
            while True:
                item = self.lines.get_nowait()
                if isinstance(item, tuple) and item[0] == "__py__":
                    self._py_event(*item[1:])
                    continue
                if isinstance(item, tuple):
                    self._job_done(item[1])
                    continue
                line = item.replace("\r", "")
                if not line.strip() or "Redirects are currently not supported" in line:
                    continue
                m, v = RESULT_RE.match(line.strip()), VIDEO_RE.match(line.strip())
                if m:
                    self._add_result(m)
                    self._write(line, "res")
                elif v:
                    self._video_saved(v.group(1))
                    self._write(line)
                else:
                    self._write(line, "err" if ("Error" in line or "Traceback" in line) else None)
        except queue.Empty:
            pass
        self.after(100, self._pump)

    def _add_result(self, m):
        label, drove, secs, clean, rest = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
        ok = not rest.strip()
        town = self.town.get()
        if "COLLISION" in rest:
            result = "collision"
        elif "left the lane" in rest:
            result = "left the lane at " + rest.split("t =")[-1].strip().rstrip(",")
        else:
            result = "never left the lane ✔"
        iid = self.table.insert("", 0, values=(label, town, f"{drove} m", f"{clean} m", result),
                                tags=("ok" if ok else "bad",))
        self.pending_row = iid

    def _video_saved(self, path):
        self.last_video = path
        car, _ = self.current
        self.videos[car["key"]] = path
        if getattr(self, "pending_row", None):
            self.row_video[self.pending_row] = path
            self.pending_row = None

    def _job_done(self, code):
        self.proc = None
        if code not in (0, None):
            self._write(f"(run ended with code {code})\n", "err")
            self.jobs = []
        self._next_job()

    def _set_running(self, running, msg=None):
        self.run_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")
        self.status.configure(text=msg or ("Running..." if running else "Ready."))

    def _stop(self):
        self.jobs = []
        if self.proc is not None:
            self.proc.terminate()
            self._write("stopped\n", "err")

    # ------------------------------------------------------------------ videos
    def _open_last(self):
        if self.last_video and os.path.exists(self.last_video):
            os.startfile(self.last_video)
        else:
            p = filedialog.askopenfilename(initialdir=ROOT, filetypes=[("Video", "*.mp4")])
            if p:
                os.startfile(p)

    def _open_row(self, _event):
        sel = self.table.selection()
        if sel and self.row_video.get(sel[0]) and os.path.exists(self.row_video[sel[0]]):
            os.startfile(self.row_video[sel[0]])

    def _side_by_side(self):
        left, right = self.videos.get("conv"), self.videos.get("ours")
        if not (left and right):
            left = filedialog.askopenfilename(title="LEFT video (conventional)", initialdir=ROOT,
                                              filetypes=[("Video", "*.mp4")])
            if not left:
                return
            right = filedialog.askopenfilename(title="RIGHT video (ours)", initialdir=ROOT,
                                               filetypes=[("Video", "*.mp4")])
            if not right:
                return
        base = os.path.splitext(os.path.basename(right))[0].replace("demo_ours_", "")
        out = os.path.join(ROOT, f"side_by_side_{base}.mp4")
        cmd = [python_exe(), "-m", "demo.make_video", left, right, "--out", out]
        self._write("\n> " + subprocess.list2cmdline(cmd[1:]) + "\n", "cmd")
        self.status.configure(text="Making side-by-side video...")
        self.update_idletasks()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, creationflags=flags)
        self._write((r.stdout or "") + (r.stderr or ""), "err" if r.returncode else None)
        if r.returncode == 0 and os.path.exists(out):
            self.last_video = out
            self._write(f"side-by-side saved: {out}\n", "res")
            self.status.configure(text="Side-by-side video ready (Open last video).")
        else:
            self.status.configure(text="Side-by-side video failed (see output).")

    def _close(self):
        if self.proc is not None and not messagebox.askyesno("Quit", "A run is still going. Stop it and quit?"):
            return
        self._stop()
        self.destroy()


def main():
    Launcher().mainloop()


if __name__ == "__main__":
    main()
