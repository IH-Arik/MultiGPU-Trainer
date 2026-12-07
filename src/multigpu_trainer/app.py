"""
MultiGPU Trainer GUI
=====================
A desktop app (pywebview host + HTML/CSS/JS front-end in trainer_gui.html)
for launching training scripts/notebooks on this machine's WSL2 GPU as part
of a 2-node distributed (Gloo/DDP) run, with live GPU/RAM/loss monitoring
for both nodes, a checkpoint browser, run history, desktop notifications,
and optional auto-restart on crash.

Run the same app on both the Master PC and the laptop. Pick rank 0 on the
master, rank 1 on the laptop, point both at the master's IP, and press Start
on both.

Notes / limitations:
  - This tool automates *launching and monitoring* a script that already
    knows how to run distributed (accepts --rank/--world_size/--master_ip/
    --master_port/--gloo_ifname). It does NOT automatically rewrite
    arbitrary training code to be DDP-safe.
  - .ipynb files are auto-flattened into a .py file (code cells concatenated
    in order) before running.
  - Peer monitoring works by each GUI instance running a small local HTTP
    server (STATS_PORT) that reports its own stats, which the other
    instance polls. Falls inside the Gloo dynamic port range already opened
    for distributed training on the machine(s) where that's set up; add an
    explicit inbound rule for STATS_PORT otherwise.
"""
import csv
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import webview

APP_VERSION = "3.3.1"
STATS_PORT = 29600
IS_FROZEN = getattr(sys, "frozen", False)
BASE_DIR = Path(sys.executable).parent if IS_FROZEN else Path(__file__).resolve().parents[2]
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
CONFIG_PATH = BASE_DIR / "trainer_gui_config.json"
LOG_DIR = BASE_DIR / "trainer_gui_logs"
HISTORY_CSV = BASE_DIR / "trainer_gui_history.csv"
HTML_PATH = (
    RESOURCE_DIR / "ui" / "index.html"
    if (RESOURCE_DIR / "ui" / "index.html").exists()
    else BASE_DIR / "src" / "multigpu_trainer" / "ui" / "index.html"
)
MAX_AUTO_RESTARTS = 5

DEFAULTS = {
    "script_path": "",
    "rank": "0",
    "world_size": "2",
    "master_ip": "192.168.1.100",
    "master_port": "29500",
    "peer_ip": "",
    "gloo_ifname": "eth0",
    "wsl_distro": "Ubuntu-24.04",
    "venv_python": "/root/ddp_env/bin/python",
    "remote_script_dir": "/root",
    "extra_args": "",
    "auto_restart": False,
    "notifications": True,
    "cluster_token": "change-me",
    "watchdog_minutes": "10",
}

PROGRESS_RE = re.compile(
    r"^(?P<desc>.+?):\s*(?P<pct>\d+)%\|.*?\|\s*(?P<cur>\d+)/(?P<total>\d+)\s*"
    r"\[(?P<elapsed>[\d:]+)<(?P<remaining>[\d:]+),\s*(?P<rate>[\d.]+)(?P<rate_unit>s/it|it/s)"
    r"(?:,\s*(?P<extra>.*))?\]"
)
WSLPID_RE = re.compile(r"__WSLPID__:(\d+)")
EPOCH_SUMMARY_RE = re.compile(
    r"S(?P<stage>\d) Epoch \[(?P<epoch>\d+)/(?P<total_epochs>\d+)\] "
    r"Train Loss=(?P<train_loss>[\d.]+).*?Val m?F1=(?P<val_f1>[\d.]+)"
)
ERROR_RE = re.compile(r"Traceback \(most recent call last\)|CUDA out of memory|RuntimeError|DistNetworkError")


# ── small helpers ───────────────────────────────────────────────────
def load_config():
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            merged = dict(DEFAULTS)
            merged.update(data)
            return merged
        except Exception:
            pass
    return dict(DEFAULTS)


def save_config(cfg):
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        pass


def to_wsl_path(windows_path: str) -> str:
    p = Path(windows_path).resolve()
    drive = p.drive.rstrip(":").lower()
    rest = str(p)[len(p.drive) + 1:].replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def convert_notebook_to_py(ipynb_path: Path) -> Path:
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    parts = ['"""Auto-flattened from {} by trainer_gui.py"""\n'.format(ipynb_path.name)]
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if src.lstrip().startswith("%") or src.lstrip().startswith("!"):
            continue
        parts.append(f"\n# ===== Cell {i} =====\n")
        parts.append(src if src.endswith("\n") else src + "\n")
    out_path = ipynb_path.with_name(ipynb_path.stem + "_flattened.py")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def check_wsl_distro(distro: str, timeout=8):
    try:
        out = subprocess.run(
            ["wsl", "-l", "-q"], capture_output=True, text=True,
            encoding="utf-16le", errors="replace", timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError:
        return False, "wsl.exe not found. Is WSL installed on this machine?"
    except subprocess.TimeoutExpired:
        return False, "Timed out asking Windows for the list of WSL distros."
    except Exception as e:
        return False, f"Could not query WSL distros: {e}"
    names = {n.strip() for n in out.stdout.splitlines() if n.strip()}
    if distro not in names:
        return False, f"WSL distro '{distro}' not found. Installed: {', '.join(sorted(names)) or '(none)'}"
    return True, "OK"


# Without this flag, every wsl.exe child spawned from a --noconsole exe pops
# up (and tears down) its own console window — a constant on/off flicker.
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_wsl(distro, args, timeout=10):
    try:
        out = subprocess.run(
            ["wsl", "-d", distro, "-u", "root", "--"] + args,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
        return out.returncode == 0, out.stdout
    except Exception as e:
        return False, str(e)


def read_local_stats(distro):
    # Deliberately avoid awk/'$' in the remote command: passing '$' through
    # Windows -> wsl.exe -> Linux argv is unreliable (multiple re-quoting
    # layers). Grab raw command output instead and parse it here in Python.
    ok, out = run_wsl(distro, [
        "bash", "-c",
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu "
        "--format=csv,noheader,nounits 2>/dev/null; echo SECTION; "
        "free -m; echo SECTION; "
        "cat /proc/loadavg",
    ])
    stats = {"gpu_util": None, "vram_used": None, "vram_total": None, "gpu_temp": None,
              "ram_total": None, "ram_used": None, "load1": None, "ok": ok}
    if not ok:
        return stats
    try:
        sections = out.split("SECTION")
        gpu_line = sections[0].strip().splitlines()[0]
        util, vused, vtotal, temp = [x.strip() for x in gpu_line.split(",")]
        stats["gpu_util"], stats["vram_used"], stats["vram_total"], stats["gpu_temp"] = \
            float(util), float(vused), float(vtotal), float(temp)
        for line in sections[1].strip().splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                stats["ram_total"], stats["ram_used"] = float(parts[1]), float(parts[2])
                break
        stats["load1"] = float(sections[2].strip().splitlines()[0].split()[0])
    except Exception:
        pass
    return stats


# ── tiny stats HTTP server so the peer machine can see our numbers ────
class StatsHandler(BaseHTTPRequestHandler):
    """Stats endpoint + control agent: the peer's GUI can remotely launch or
    stop training here (token-gated), which is what makes the one-click
    "Start Cluster" button work without touching the other machine."""
    shared_state = {}
    api = None  # set by Api.__init__

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/stats":
            self._send_json({"error": "not found"}, 404)
            return
        self._send_json(self.shared_state)

    def do_POST(self):
        api = StatsHandler.api
        if api is None:
            self._send_json({"error": "agent not ready"}, 503)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._send_json({"error": "bad json"}, 400)
            return
        token = api.cfg.get("cluster_token", "")
        if not token or payload.get("token") != token:
            self._send_json({"error": "bad or missing cluster token"}, 403)
            return
        if self.path == "/launch":
            self._send_json(api.remote_launch(payload))
        elif self.path == "/stop":
            api.stop_training()
            self._send_json({"ok": True})
        else:
            self._send_json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):
        pass


def fetch_peer_stats(ip, timeout=1.5):
    try:
        with urllib.request.urlopen(f"http://{ip}:{STATS_PORT}/stats", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def js_str(x) -> str:
    """JSON-encode a value for safe interpolation into an evaluate_js() call."""
    return json.dumps(x)


# ── main API exposed to the web front-end ──────────────────────────
class Api:
    def __init__(self):
        self.window = None
        self.cfg = load_config()
        self.proc = None
        self.wsl_pid = None
        self.reader_thread = None
        self.log_file = None
        self.stop_requested = False
        self.restart_count = 0
        self.run_start_time = None
        self.last_loss = None
        self.local_speed = "—"
        self.peer_speed = "—"
        self.last_output_time = None
        self._hang_alerted = False
        self._log_buffer = []
        self._log_lock = threading.Lock()
        self._pending_progress = None
        self._threads_stop = False
        LOG_DIR.mkdir(exist_ok=True)
        StatsHandler.shared_state = {"rank": None, "hostname": socket.gethostname()}
        StatsHandler.api = self

    # ── lifecycle ──────────────────────────────────────────────
    def attach_window(self, window):
        self.window = window
        self._start_stats_server()
        # Wait for the page to actually finish loading before the background
        # loops start calling evaluate_js -- otherwise the first call or two
        # races the native window/webview control coming up.
        window.events.loaded += self._on_page_loaded

    def _on_page_loaded(self):
        threading.Thread(target=self._peer_reachability_loop, daemon=True).start()
        threading.Thread(target=self._local_stats_loop, daemon=True).start()
        threading.Thread(target=self._peer_stats_loop, daemon=True).start()
        threading.Thread(target=self._watchdog_loop, daemon=True).start()
        threading.Thread(target=self._js_flush_loop, daemon=True).start()

    def _eval(self, fn, *args):
        if self.window is None:
            return
        arg_str = ", ".join(js_str(a) for a in args)
        try:
            self.window.evaluate_js(f"{fn}({arg_str})")
        except Exception:
            pass  # window not fully initialized yet, or JS context torn down on close

    # ── JS-callable methods ───────────────────────────────────
    def get_version(self):
        return APP_VERSION

    def get_config(self):
        return self.cfg

    def browse_script(self):
        # NB: pywebview validates file_types descriptions against [\w ]+ — no
        # slashes or punctuation allowed, or the dialog silently fails.
        dialog_open = getattr(webview, "FileDialog", None)
        dialog_open = dialog_open.OPEN if dialog_open else webview.OPEN_DIALOG
        result = self.window.create_file_dialog(
            dialog_open, file_types=("Training scripts (*.py;*.ipynb)", "All files (*.*)")
        )
        if result:
            return result[0]
        return None

    def start_training(self, cfg, is_restart=False):
        if self.proc is not None:
            return {"error": "A training run is already in progress."}

        script_path = cfg.get("script_path", "").strip()
        if not script_path or not Path(script_path).exists():
            return {"error": "Pick a valid .py or .ipynb file first."}

        problems = self._validate_inputs(cfg)
        if problems:
            return {"error": "\n".join(problems)}

        if not is_restart:
            ok, msg = check_wsl_distro(cfg["wsl_distro"])
            if not ok:
                return {"error": msg}
            self.restart_count = 0

        p = Path(script_path)
        try:
            if p.suffix.lower() == ".ipynb":
                self._emit_log(f"Flattening notebook {p.name} -> .py ...\n")
                p = convert_notebook_to_py(p)
                self._emit_log(f"Wrote {p}\n")
            wsl_script_path = to_wsl_path(str(p))
        except Exception as e:
            return {"error": f"Conversion failed: {e}"}

        world_size = cfg.get("world_size", "1")
        distributed_args = []
        if world_size and world_size != "1":
            distributed_args = [
                "--rank", cfg["rank"], "--world_size", world_size,
                "--master_ip", cfg["master_ip"], "--master_port", cfg["master_port"],
            ]
            if cfg.get("gloo_ifname"):
                distributed_args += ["--gloo_ifname", cfg["gloo_ifname"]]
        extra = cfg["extra_args"].split() if cfg.get("extra_args") else []

        remote_dir = self.cfg.get("remote_script_dir", DEFAULTS["remote_script_dir"])
        wsl_cmd = (
            f"echo __WSLPID__:$$ && cd {remote_dir} && "
            f"exec {cfg['venv_python']} -u \"{wsl_script_path}\" "
            + " ".join(distributed_args + extra)
        )
        full_cmd = ["wsl", "-d", cfg["wsl_distro"], "-u", "root", "--", "bash", "-c", wsl_cmd]

        try:
            log_path = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}_rank{cfg['rank']}.log"
            self.log_file = open(log_path, "a", encoding="utf-8")
        except Exception:
            self.log_file = None

        if not is_restart:
            self._eval("clearLog")
            self._eval("clearLoss")
            self._eval("resetProgress")
        self._emit_log(f"$ {' '.join(full_cmd)}\n\n", "cmd")

        cfg["remote_script_dir"] = remote_dir
        save_config(cfg)
        self.cfg = cfg
        self.wsl_pid = None
        self.stop_requested = False
        self.last_output_time = time.time()
        self._hang_alerted = False
        self.run_start_time = datetime.now()
        self.last_loss = None
        StatsHandler.shared_state["rank"] = cfg["rank"]

        env = dict(os.environ)
        env["MSYS_NO_PATHCONV"] = "1"
        try:
            self.proc = subprocess.Popen(
                full_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                creationflags=CREATE_NO_WINDOW,
            )
        except Exception as e:
            return {"error": f"Launch failed: {e}"}

        self._eval("onStatus", f"● Running (rank {cfg['rank']})", "running")
        self.reader_thread = threading.Thread(target=self._read_output, daemon=True)
        self.reader_thread.start()
        return {"ok": True}

    def stop_training(self):
        if self.proc is None:
            return {"ok": True}
        self.stop_requested = True
        self._emit_log("\n[stopping...]\n", "warn")
        self._eval("onStatus", "◐ Stopping...", "warn")
        if self.wsl_pid:
            try:
                subprocess.run(
                    ["wsl", "-d", self.cfg["wsl_distro"], "-u", "root", "--", "kill", "-9", self.wsl_pid],
                    timeout=8, capture_output=True, creationflags=CREATE_NO_WINDOW,
                )
            except Exception as e:
                self._emit_log(f"[warning] could not kill remote pid {self.wsl_pid}: {e}\n", "warn")
        try:
            self.proc.terminate()
        except Exception:
            pass
        return {"ok": True}

    def list_checkpoints(self, cfg):
        remote_dir = self.cfg.get("remote_script_dir", "/root") + "/data/working"
        ok, out = run_wsl(cfg["wsl_distro"], ["bash", "-c", f"ls -la --time-style=+%Y-%m-%d\\ %H:%M {remote_dir}/*.pth 2>/dev/null"])
        rows = []
        if not ok or not out.strip():
            return rows
        for line in out.strip().splitlines():
            parts = line.split()
            if len(parts) < 7:
                continue
            rows.append({"path": parts[-1], "name": Path(parts[-1]).name, "size": parts[4], "modified": f"{parts[5]} {parts[6]}"})
        return rows

    def load_checkpoint_info(self, path, cfg):
        py = (
            "import torch;"
            f"c=torch.load('{path}', map_location='cpu', weights_only=False);"
            "print('epoch:', c.get('epoch'));"
            "print('stage:', c.get('stage'));"
            "print('best_metric:', c.get('best_metric'));"
            "print('config:', c.get('config'))"
        )
        ok, out = run_wsl(cfg["wsl_distro"], [cfg["venv_python"], "-c", py], timeout=30)
        return out if ok else f"Failed to read checkpoint:\n{out}"

    def get_history(self):
        if not HISTORY_CSV.exists():
            return []
        try:
            with open(HISTORY_CSV, encoding="utf-8") as f:
                return list(csv.DictReader(f))
        except Exception:
            return []

    def export_history(self):
        if not HISTORY_CSV.exists():
            return None
        dialog_save = getattr(webview, "FileDialog", None)
        dialog_save = dialog_save.SAVE if dialog_save else webview.SAVE_DIALOG
        dest = self.window.create_file_dialog(dialog_save, save_filename="training_history.csv")
        if not dest:
            return None
        dest_path = dest if isinstance(dest, str) else dest[0]
        try:
            Path(dest_path).write_bytes(HISTORY_CSV.read_bytes())
            return f"Saved to {dest_path}"
        except Exception as e:
            return f"Export failed: {e}"

    def copy_to_clipboard(self, text):
        # Via a temp file + Set-Clipboard: clip.exe needs a UTF-16 BOM to keep
        # unicode intact but then leaks the BOM into the clipboard text.
        try:
            import tempfile
import utils.transport
import utils.session
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt",
                                              delete=False) as f:
                f.write(text)
                tmp = f.name
            try:
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     f"Set-Clipboard -Value (Get-Content -Raw -Encoding UTF8 '{tmp}')"],
                    timeout=15, creationflags=CREATE_NO_WINDOW, check=True, capture_output=True,
                )
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            return True
        except Exception:
            return False

    def open_logs_folder(self):
        try:
            LOG_DIR.mkdir(exist_ok=True)
            os.startfile(str(LOG_DIR))
            return True
        except Exception:
            return False

    # ── batched UI updates ─────────────────────
    def _emit_log(self, text, tag=None):
        """Queue a log line; the flush loop ships them to JS in batches so a
        burst of output can never flood the WebView2 UI thread (per-line
        synchronous evaluate_js calls were freezing the window)."""
        with self._log_lock:
            self._log_buffer.append([text, tag])

    def _js_flush_loop(self):
        while not self._threads_stop:
            time.sleep(0.15)
            with self._log_lock:
                lines = self._log_buffer[:400]
                del self._log_buffer[:400]
                progress = self._pending_progress
                self._pending_progress = None
            if lines or progress:
                self._eval("onBatch", {"lines": lines, "progress": progress})

    # ── hang watchdog ──────────────────────────
    def _watchdog_loop(self):
        """DDP hangs are silent: a rank blocked in a dead collective produces
        no output and no error, forever. Watch for output silence and, when
        it trips, diagnose using local process state + the peer agent."""
        while not self._threads_stop:
            time.sleep(30)
            try:
                minutes = float(self.cfg.get("watchdog_minutes", "10") or 0)
            except (ValueError, TypeError):
                minutes = 10.0
            if minutes <= 0 or self.proc is None or self.last_output_time is None:
                continue
            age = time.time() - self.last_output_time
            if age < minutes * 60 or self._hang_alerted:
                continue
            self._hang_alerted = True
            try:
                self._run_hang_diagnosis(age)
            except Exception as e:
                self._emit_log(f"[WATCHDOG] diagnosis failed: {e}\n", "warn")

    def _run_hang_diagnosis(self, age):
        lines = [f"[WATCHDOG] No training output for {age/60:.1f} minutes. Running diagnosis..."]

        gpu_util = StatsHandler.shared_state.get("gpu_util")
        busy = (gpu_util or 0) > 20
        lines.append(f"[WATCHDOG] Local GPU util: {gpu_util}% "
                     + ("(computing - maybe just a very slow step)" if busy
                        else "(idle - the process is waiting, not working)"))

        if self.wsl_pid:
            ok, out = run_wsl(self.cfg.get("wsl_distro", DEFAULTS["wsl_distro"]),
                              ["bash", "-c", f"ps -o stat=,wchan= -p {self.wsl_pid} 2>/dev/null | head -1"])
            state = out.strip() if ok and out.strip() else "process not found"
            hint = " (blocked on network recv - waiting for the peer)" if "skb_wait" in state else ""
            lines.append(f"[WATCHDOG] Local process state: {state}{hint}")

        peer_ip = self.cfg.get("peer_ip", "").strip()
        peer = fetch_peer_stats(peer_ip) if peer_ip else None
        if peer is None:
            verdict = ("Peer agent unreachable - the other machine's app is closed or the "
                       "network dropped. This rank will stay blocked; use Stop Cluster and restart.")
            kind = "error"
        elif not peer.get("running"):
            verdict = ("Peer's training process is NOT running - this rank is stuck in a dead "
                       "collective and will never continue. Press Stop Cluster, then restart "
                       "(training resumes from the last checkpoint).")
            kind = "error"
        else:
            peer_age = peer.get("last_output_age")
            if peer_age is not None and peer_age > age * 0.8:
                verdict = (f"Both ranks silent (peer {peer_age/60:.1f} min) - looks like a real DDP "
                           "deadlock (mismatched collectives). Stop Cluster and restart from checkpoint.")
                kind = "error"
            else:
                shown = 0 if peer_age is None else int(peer_age)
                verdict = (f"Peer is still producing output (last {shown}s ago) - likely a long "
                           "quiet phase on this side (validation, mask generation). Will keep watching.")
                kind = "warn"

        lines.append(f"[WATCHDOG] Verdict: {verdict}")
        for i, ln in enumerate(lines):
            self._emit_log(ln + "\n", kind if i == len(lines) - 1 else "warn")
        self._eval("onToast", "Watchdog alert", verdict, "error" if kind == "error" else "warn")
        if kind == "error":
            self._eval("onStatus", "⚠ Possible hang detected", "warn")

    # ── cluster control ────────────────────────────────────────
    def _peer_post(self, peer_ip, endpoint, payload, timeout=8):
        req = urllib.request.Request(
            f"http://{peer_ip}:{STATS_PORT}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def remote_launch(self, payload):
        """Peer pressed Start Cluster: start here using OUR saved config
        (script path, rank, ifname stay local), syncing only the shared
        rendezvous fields sent over the wire."""
        if self.proc is not None:
            return {"error": "already running on this machine"}
        cfg = dict(self.cfg)
        for key in ("master_ip", "master_port", "world_size", "extra_args"):
            if payload.get(key) is not None:
                cfg[key] = payload[key]
        result = self.start_training(cfg)
        return result if isinstance(result, dict) else {"ok": True}

    def start_cluster(self, cfg):
        peer_ip = cfg.get("peer_ip", "").strip()
        if not peer_ip:
            return {"error": "Peer IP is empty - cannot reach the other machine."}
        local = self.start_training(cfg)
        if isinstance(local, dict) and local.get("error"):
            return local
        try:
            r = self._peer_post(peer_ip, "/launch", {
                "token": cfg.get("cluster_token", ""),
                "master_ip": cfg.get("master_ip"),
                "master_port": cfg.get("master_port"),
                "world_size": cfg.get("world_size"),
                "extra_args": cfg.get("extra_args"),
            })
            if r.get("error"):
                return {"warn": f"Started locally, but peer refused: {r['error']}"}
            return {"ok": True}
        except Exception as e:
            return {"warn": f"Started locally, but peer launch failed: {e}"}

    def stop_cluster(self, cfg):
        peer_ip = cfg.get("peer_ip", "").strip()
        self.stop_training()
        if peer_ip:
            try:
                self._peer_post(peer_ip, "/stop", {"token": cfg.get("cluster_token", "")})
            except Exception as e:
                return {"warn": f"Stopped locally; could not reach peer: {e}"}
        return {"ok": True}

    # ── internal ───────────────────────────────────────────────
    def _validate_inputs(self, cfg):
        problems = []
        for key, label in [("rank", "Rank"), ("world_size", "World size"), ("master_port", "Master port")]:
            try:
                int(cfg[key])
            except (ValueError, TypeError, KeyError):
                problems.append(f"{label} must be a whole number.")
        try:
            if int(cfg.get("world_size", 1)) > 1 and not cfg.get("master_ip"):
                problems.append("Master IP is required when world size > 1.")
        except (ValueError, TypeError):
            pass
        if not cfg.get("venv_python"):
            problems.append("Venv python (WSL path) is required.")
        if not cfg.get("wsl_distro"):
            problems.append("WSL distro name is required.")
        return problems

    def _read_output(self):
        proc = self.proc
        buf = ""
        try:
            while True:
                ch = proc.stdout.read(1)
                if ch == "":
                    break
                if ch in ("\r", "\n"):
                    if buf:
                        self._handle_line(buf)
                    buf = ""
                else:
                    buf += ch
            if buf:
                self._handle_line(buf)
        except Exception as e:
            self._emit_log(f"[reader error] {e}\n", "error")
        finally:
            rc = proc.wait()
            self._emit_log(f"[process exited with code {rc}]\n")
            self._on_process_done(rc)

    def _handle_line(self, line):
        if self._hang_alerted and self.last_output_time is not None:
            stalled_min = (time.time() - self.last_output_time) / 60
            self._emit_log(f"[WATCHDOG] Output resumed after {stalled_min:.1f} min of silence.\n", "ok")
        self._hang_alerted = False
        self.last_output_time = time.time()
        m = WSLPID_RE.search(line)
        if m:
            self.wsl_pid = m.group(1)

        if self.log_file is not None:
            try:
                self.log_file.write(line + "\n")
                self.log_file.flush()
            except Exception:
                pass

        if ERROR_RE.search(line) and self.cfg.get("notifications", True):
            self._eval("onToast", "Training error", line[:200], "error")

        em = EPOCH_SUMMARY_RE.search(line)
        if em:
            self._eval("onEpoch", float(em.group("train_loss")), float(em.group("val_f1")))
            if self.cfg.get("notifications", True):
                self._eval("onToast", f"Epoch {em.group('epoch')}/{em.group('total_epochs')} done",
                            f"Stage {em.group('stage')} — train loss {em.group('train_loss')}, val F1 {em.group('val_f1')}", "")

        if "Saved best" in line and self.cfg.get("notifications", True):
            self._eval("onToast", "Checkpoint saved", line.strip(), "")

        pm = PROGRESS_RE.match(line.strip())
        if pm:
            rate_txt = f"{pm.group('rate')} {pm.group('rate_unit')}"
            self.local_speed = rate_txt
            extra = pm.group("extra") or ""
            lm = re.search(r"loss=([\d.]+)", extra)
            if lm:
                self.last_loss = lm.group(1)
            self._pending_progress = {
                "stage": pm.group("desc"),
                "step": f"{pm.group('cur')}/{pm.group('total')} ({pm.group('pct')}%)",
                "speed": rate_txt,
                "loss": lm.group(1) if lm else None,
                "eta": pm.group("remaining"),
                "pct": int(pm.group("pct")),
            }
            return

        self._emit_log(line + "\n")

    def _on_process_done(self, rc):
        self.proc = None
        self.wsl_pid = None
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None

        self._record_history(rc)

        crashed = str(rc) not in ("0",) and not self.stop_requested
        if crashed and self.cfg.get("auto_restart") and self.restart_count < MAX_AUTO_RESTARTS:
            self.restart_count += 1
            self._eval("onStatus", f"⚠ Crashed (exit {rc}) — restarting in 5s [{self.restart_count}/{MAX_AUTO_RESTARTS}]", "warn")
            if self.cfg.get("notifications", True):
                self._eval("onToast", "Training crashed",
                            f"Exit code {rc}. Auto-restarting ({self.restart_count}/{MAX_AUTO_RESTARTS})...", "warn")
            timer = threading.Timer(5.0, lambda: self.start_training(self.cfg, is_restart=True))
            timer.daemon = True
            timer.start()
            return

        self._eval("onStatus", "○ Idle", "")
        if crashed:
            self._eval("onStatus", f"✕ Stopped (exit {rc})", "error")
            if self.cfg.get("notifications", True):
                self._eval("onToast", "Training stopped", f"Process exited with code {rc}.", "error")
        elif str(rc) == "0" and self.cfg.get("notifications", True):
            self._eval("onToast", "Training finished", "Process exited normally.", "")

    def _record_history(self, rc):
        cfg = self.cfg
        row = {
            "start": self.run_start_time.isoformat(sep=" ", timespec="seconds") if self.run_start_time else "",
            "end": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "rank": cfg.get("rank", ""),
            "script": Path(cfg.get("script_path", "")).name,
            "exit_code": rc,
            "last_loss": self.last_loss or "",
        }
        is_new = not HISTORY_CSV.exists()
        try:
            with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if is_new:
                    w.writeheader()
                w.writerow(row)
        except Exception:
            pass

    # ── background watchers ────────────────────────────────────
    def _start_stats_server(self):
        try:
            self.stats_server = ThreadingHTTPServer(("0.0.0.0", STATS_PORT), StatsHandler)
            threading.Thread(target=self.stats_server.serve_forever, daemon=True).start()
        except Exception as e:
            self.stats_server = None
            self._emit_log(f"[warning] could not start stats server on port {STATS_PORT}: {e}\n", "warn")

    def _peer_reachability_loop(self):
        while not self._threads_stop:
            ip = self.cfg.get("master_ip", "")
            try:
                port = int(self.cfg.get("master_port", 0))
            except (ValueError, TypeError):
                port = None
            ok = False
            if ip and port:
                try:
                    with socket.create_connection((ip, port), timeout=1.5):
                        ok = True
                except OSError:
                    ok = False
            text = f"Master {ip}:{port} — {'reachable' if ok else 'not reachable'}" if ip and port else "Peer: (set master IP/port)"
            self._eval("onPeer", text, ok)
            time.sleep(5)

    def _local_stats_loop(self):
        while not self._threads_stop:
            distro = self.cfg.get("wsl_distro") or DEFAULTS["wsl_distro"]
            s = read_local_stats(distro)
            _running = self.proc is not None
            _age = (time.time() - self.last_output_time) if (_running and self.last_output_time) else None
            StatsHandler.shared_state.update({
                "gpu_util": s["gpu_util"], "vram_used": s["vram_used"], "vram_total": s["vram_total"],
                "ram_used": s["ram_used"], "ram_total": s["ram_total"], "load1": s["load1"],
                "speed": self.local_speed, "timestamp": time.time(),
                "running": _running, "last_output_age": _age,
            })
            self._eval("onStats", "local", "gpu_util", s["gpu_util"])
            self._eval("onStats", "local", "vram", s["vram_used"])
            self._eval("onStats", "local", "ram", s["ram_used"])
            self._eval("onStats", "local", "load", s["load1"])
            self._eval("onSpeedCompare", self.local_speed, self.peer_speed)
            time.sleep(2)

    def _peer_stats_loop(self):
        while not self._threads_stop:
            peer_ip = self.cfg.get("peer_ip", "")
            if peer_ip:
                data = fetch_peer_stats(peer_ip)
                if data:
                    self._eval("onStats", "peer", "gpu_util", data.get("gpu_util"))
                    self._eval("onStats", "peer", "vram", data.get("vram_used"))
                    self._eval("onStats", "peer", "ram", data.get("ram_used"))
                    self._eval("onStats", "peer", "load", data.get("load1"))
                    self.peer_speed = data.get("speed", "—")
            time.sleep(2)

    def shutdown(self):
        if self.proc is not None:
            self.stop_training()
        self._threads_stop = True
        if getattr(self, "stats_server", None) is not None:
            try:
                self.stats_server.shutdown()
            except Exception:
                pass


def main():
    api = Api()
    window = webview.create_window(
        f"MultiGPU Trainer v{APP_VERSION}",
        url=str(HTML_PATH),
        js_api=api,
        width=1180, height=800, min_size=(900, 620),
        background_color="#0b0c0e",
    )
    api.attach_window(window)
    window.events.closing += api.shutdown
    webview.start()


if __name__ == "__main__":
    main()
