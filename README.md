# MultiGPU Trainer

[![Version](https://img.shields.io/badge/version-3.3.1-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%2B%20WSL2-0078D6.svg)](#prerequisites)
[![Python](https://img.shields.io/badge/python-3.10%2B-yellow.svg)](requirements.txt)

A lightweight desktop GUI (`pywebview` + HTML/CSS/JS) and CLI toolkit for running **2-node PyTorch DistributedDataParallel (DDP)** training across two Windows machines (e.g., a desktop PC and a laptop) over **LAN or Wi-Fi** using **WSL2** and the **Gloo** backend.

> **বাংলা গাইড:** বাংলায় সেটআপ নির্দেশনার জন্য [docs/README.bn.md](docs/README.bn.md) দেখুন।

---

## Features

- **Desktop Control Center (`src/multigpu_trainer/`):** Launch, monitor, and stop distributed PyTorch runs on WSL2 without juggling multiple terminal windows.
- **Live Dual-Node Telemetry:** Real-time GPU utilization, VRAM usage, system RAM, CPU load, and training speed comparison for both Master (Rank 0) and Worker (Rank 1) nodes over a lightweight HTTP stats endpoint (`STATS_PORT = 29600`).
- **Jupyter Notebook Auto-Flattening:** Select a `.ipynb` file directly—MultiGPU Trainer automatically flattens code cells into a runnable `.py` script before launching.
- **Checkpoint Browser & Run History:** Track training runs in `trainer_gui_history.csv`, inspect saved checkpoints, and review per-run logs in `trainer_gui_logs/`.
- **Fault Tolerance & Watchdog:** Optional crash auto-restart (up to 5 retries), stall watchdog timer, and desktop notifications.
- **Network Diagnostics:** Built-in TCP connectivity tester (`examples/ping_test.py`) and minimal DDP smoke-test script (`examples/ddp_train_wifi.py`) to verify your firewall and Gloo setup before starting long runs.
- **Standalone Windows Build:** Package as a single `MultiGPUTrainer.exe` with PyInstaller (`packaging/MultiGPUTrainer.spec`) or via the included GitHub Actions release workflow.

---

## Project Structure

```text
MultiGPU-Trainer/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── workflows/build-release.yml
├── src/
│   └── multigpu_trainer/
│       ├── __init__.py
│       ├── __main__.py
│       ├── app.py
│       └── ui/index.html
├── assets/
│   └── trainer_icon.ico
├── scripts/
│   ├── start_master.ps1 / .bat
│   └── start_laptop.ps1 / .bat
├── examples/
│   ├── ddp_train_wifi.py
│   └── ping_test.py
├── docs/
│   └── README.bn.md
├── packaging/
│   └── MultiGPUTrainer.spec
├── run.py
├── requirements.txt
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE
```

---

## Architecture

```text
+-----------------------------------+          LAN / Wi-Fi          +-----------------------------------+
|      Master PC (Rank 0)           | <===== PyTorch DDP (Gloo) ==> |       Worker / Laptop (Rank 1)    |
|  MultiGPU Trainer GUI (Windows)   |          TCP :29500           |  MultiGPU Trainer GUI (Windows)   |
|         └─ WSL2 (Ubuntu)          |                               |         └─ WSL2 (Ubuntu)          |
|            └─ PyTorch + CUDA      | <==== Live Stats Polling ===> |            └─ PyTorch + CUDA      |
+-----------------------------------+          HTTP :29600          +-----------------------------------+
```

Run the same app on both machines: set **Rank 0** on the Master PC, **Rank 1** on the Worker/Laptop, point both to the Master's LAN IP, and click **Start** on both.

---

## Prerequisites

1. **Windows 10/11** on both machines connected to the same local network (Ethernet or Wi-Fi).
2. **WSL2** with a Linux distro (e.g., `Ubuntu-24.04`) and **NVIDIA CUDA drivers** configured for WSL2.
3. **Python 3.10+** on Windows (for running the GUI from source) and a PyTorch virtual environment inside WSL2 (e.g., `/root/ddp_env/bin/python`).
4. **Windows Firewall Inbound Rules** allowing TCP ports:
   - `29500` — PyTorch DDP rendezvous (`MASTER_PORT`)
   - `29600` — Live peer stats polling (`STATS_PORT`)

---

## Quick Start

### Option A: Download Standalone `.exe` (Recommended)
1. Download `MultiGPUTrainer.exe` from the [Releases](../../releases) page.
2. Place it on both the Master PC and the Worker machine and launch it.

### Option B: Run from Source
```bash
git clone https://github.com/IH-Arik/MultiGPU-Trainer.git
cd MultiGPU-Trainer
pip install -r requirements.txt
python run.py
```

### Step 1 — Verify Network Connectivity
On the **Master PC**:
```bash
python examples/ping_test.py --mode master --port 29500
```
On the **Worker / Laptop** (replace with your Master's IPv4 address from `ipconfig`):
```bash
python examples/ping_test.py --mode laptop --ip 192.168.1.100 --port 29500
```
If you see `Connection SUCCESSFUL!`, your firewall and LAN routing are ready.

### Step 2 — Run a Distributed Smoke Test
On the **Master PC (Rank 0)**:
```bash
python examples/ddp_train_wifi.py --rank 0 --world_size 2 --master_ip 192.168.1.100 --master_port 29500 --gloo_ifname "Ethernet"
```
On the **Worker / Laptop (Rank 1)**:
```bash
python examples/ddp_train_wifi.py --rank 1 --world_size 2 --master_ip 192.168.1.100 --master_port 29500 --gloo_ifname "Wi-Fi"
```

### Step 3 — Launch Your Own Training Script via GUI
MultiGPU Trainer automates **launching and monitoring** scripts that already support PyTorch DDP. Your script should accept these CLI arguments:

```text
--rank <int>
--world_size <int>
--master_ip <str>
--master_port <int>
--gloo_ifname <str>
```

You can also use the included PowerShell/Batch wrappers in `scripts/` (`start_master.ps1`, `start_laptop.ps1`, `start_master.bat`, `start_laptop.bat`) for headless CLI launches.

---

## Building the Windows Executable

```bash
pip install -r requirements.txt
pyinstaller --clean packaging/MultiGPUTrainer.spec
```
The compiled executable will be generated at `dist/MultiGPUTrainer.exe`.

---

## Security Note

The peer stats server (`STATS_PORT = 29600`) and cluster token (`cluster_token`) are intended for **trusted private LANs**. Change the default `cluster_token` in the GUI settings before running on a shared network, and do not expose ports `29500` or `29600` to the public internet.

---

## Contributing

Contributions, bug reports, and feature suggestions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the [MIT License](LICENSE).
