# MultiGPU Trainer

[![Version](https://img.shields.io/badge/version-3.3.1-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%2B%20WSL2-0078D6.svg)](#prerequisites)
[![Python](https://img.shields.io/badge/python-3.10%2B-yellow.svg)](requirements.txt)

**No cloud bills, no SLURM, no SSH headaches** — turn your Windows desktop PC and gaming laptop into a **local 2-node PyTorch DistributedDataParallel (DDP)** training cluster over **LAN or Wi-Fi** with a lightweight desktop GUI, **one-click cluster launch**, live dual-node GPU telemetry, and automatic `.ipynb` support.

> **বাংলা গাইড:** বাংলায় সেটআপ নির্দেশনার জন্য [docs/README.bn.md](docs/README.bn.md) দেখুন।

<p align="center">
  <img src="assets/gui_preview.png" alt="MultiGPU Trainer Desktop GUI" width="900">
</p>

---

## Table of Contents

- [Introduction](#introduction)
- [Features](#features)
- [How It Works](#how-it-works)
- [Prerequisites](#prerequisites)
- [Step-by-Step Setup Guide](#step-by-step-setup-guide)
  - [1. Prepare WSL2 & PyTorch on Both Machines](#1-prepare-wsl2--pytorch-on-both-machines)
  - [2. Configure WSL2 Networking & Windows Firewall](#2-configure-wsl2-networking--windows-firewall)
  - [3. Install or Download MultiGPU Trainer](#3-install-or-download-multigpu-trainer)
  - [4. Verify Connectivity (Required First Test)](#4-verify-connectivity-required-first-test)
  - [5. Configure & Launch a Distributed Run](#5-configure--launch-a-distributed-run)
- [Adapting Your Own PyTorch Script](#adapting-your-own-pytorch-script)
- [GUI Configuration Reference](#gui-configuration-reference)
- [Headless CLI Launchers](#headless-cli-launchers)
- [Building the Standalone `.exe`](#building-the-standalone-exe)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [Security Note](#security-note)
- [Contributing & License](#contributing--license)

---

## Introduction

Training modern deep learning models on a single consumer GPU is often slow and memory-constrained—yet many students, researchers, and independent developers already have a **second GPU sitting idle** in another Windows machine on the same home Wi-Fi or LAN (such as a gaming laptop alongside a desktop PC).

Setting up multi-node **PyTorch DistributedDataParallel (DDP)** across Windows and WSL2 manually is notoriously tedious: you have to juggle `MASTER_ADDR`, `MASTER_PORT`, and `GLOO_SOCKET_IFNAME` environment variables, launch matching commands on both machines, watch two separate terminals for crashes or stalls, and keep checkpoints organized.

**MultiGPU Trainer** removes that friction. It wraps Windows + WSL2 distributed training into a clean, lightweight desktop application so you can:
- **Pool two everyday consumer GPUs** (even different models, e.g., an RTX desktop + an RTX laptop) over your existing LAN or Wi-Fi—no cloud bills or Linux-only SLURM cluster required.
- **Launch and monitor both nodes from one screen** with one-click cluster start/stop, live GPU/VRAM/RAM telemetry, and automatic `.ipynb` notebook flattening.
- **Train reliably overnight** with built-in stall detection, crash auto-restart, per-run log archives, and run history tracking.

### How It Compares

| Approach | Cost | Setup Effort | Windows + WSL2 GUI | Live Dual-Node Telemetry | 100% Offline / Local |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **MultiGPU Trainer** | **Free (MIT)** | **Low** | **Yes** | **Yes** | **Yes** |
| Cloud GPUs (Colab Pro, RunPod, Lambda) | Paid / Hourly | Medium | Web | Partial | No |
| Enterprise Orchestrators (SLURM, Run:ai, Ray) | Free / Paid | High (Linux) | No | Separate tool | Varies |
| Manual `torchrun` + SSH + `nvidia-smi` | Free | High / Tedious | No | Manual terminals | Yes |

---

## Features

- **One-Click Cluster Control:** Start or stop training on **both** machines from one GUI using the built-in token-authenticated HTTP control agent (`POST /launch`, `POST /stop` on port `29600`).
- **Live Dual-Node Telemetry:** Monitor GPU utilization, VRAM usage, GPU temperature, system RAM, CPU load, and training speed side-by-side for Master (Rank 0) and Worker (Rank 1).
- **Jupyter Notebook Auto-Flattening:** Point the GUI directly at a `.ipynb` file—code cells are automatically flattened into a runnable `.py` script before execution.
- **Checkpoint Browser & Run History:** Automatically logs runs to `trainer_gui_history.csv`, saves per-run stdout/stderr logs in `trainer_gui_logs/`, and lets you inspect saved checkpoints.
- **Crash Recovery & Watchdog:** Optional auto-restart on crash (up to 5 retries), stall watchdog timer, and Windows desktop notifications.
- **Built-in Network Diagnostics:** Includes `examples/ping_test.py` and `examples/ddp_train_wifi.py` so you can verify ports, IPs, and Gloo before starting a long training job.
- **Standalone Windows Executable:** Run from Python source or package into a single `MultiGPUTrainer.exe` via PyInstaller.

---

## How It Works

```mermaid
flowchart LR
    subgraph Master["Master PC (Rank 0)"]
        MGUI["MultiGPU Trainer GUI\n(Windows)"] --> MWSL["WSL2 (Ubuntu)\nPyTorch + CUDA"]
    end

    subgraph Worker["Worker / Laptop (Rank 1)"]
        WGUI["MultiGPU Trainer GUI\n(Windows)"] --> WWSL["WSL2 (Ubuntu)\nPyTorch + CUDA"]
    end

    MWSL <-->|"PyTorch DDP (Gloo)\nTCP :29500"| WWSL
    MGUI <-->|"Live Telemetry & Remote Start/Stop\nHTTP :29600"| WGUI
```

Both machines run the same app. **Master** runs as `Rank 0` and hosts the PyTorch rendezvous on port `29500`; **Worker** runs as `Rank 1` and connects to the Master's LAN IP. Each GUI also exposes a lightweight HTTP agent on port `29600` for live stats polling and one-click cluster start/stop.

---

## Prerequisites

Install these on **both** Windows machines before starting:

| Requirement | Details |
| :--- | :--- |
| **OS** | Windows 10 (22H2+) or Windows 11 on the same LAN / Wi-Fi network |
| **GPU Drivers** | Latest **Windows** NVIDIA Game Ready / Studio Driver (do **not** install Linux GPU drivers inside WSL2) |
| **WSL2** | Ubuntu distro (e.g., `Ubuntu-24.04`) with CUDA visible via `nvidia-smi` |
| **Python (Windows)** | Python `3.10+` *(only needed if running from source; not needed for `.exe`)* |
| **Python (WSL2)** | Matching PyTorch + CUDA version installed in a virtual environment on **both** machines |

---

## Step-by-Step Setup Guide

### 1. Prepare WSL2 & PyTorch on Both Machines

1. Open **PowerShell as Administrator** on both PCs and install WSL2 with Ubuntu (skip if already installed):
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
2. Open Ubuntu (`wsl -d Ubuntu-24.04 -u root`) and verify your GPU is visible:
   ```bash
   nvidia-smi
   ```
3. Create a Python virtual environment and install **the exact same PyTorch version** on both machines:
   ```bash
   python3 -m venv /root/ddp_env
   source /root/ddp_env/bin/activate
   pip install --upgrade pip
   pip install torch torchvision torchaudio
   python -c "import torch; print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

> **Tip:** Both machines must have the same dataset accessible at the path your training script expects (either copied locally to each WSL2 filesystem for fast I/O, or mounted consistently).

---

### 2. Configure WSL2 Networking & Windows Firewall

For two WSL2 instances on different Windows PCs to talk over LAN/Wi-Fi, **mirrored networking mode** is the cleanest setup (Windows 11 22H2+):

1. On **both** PCs, create or edit `C:\Users\<YourUsername>\.wslconfig`:
   ```ini
   [wsl2]
   networkingMode=mirrored
   ```
   Then restart WSL in PowerShell:
   ```powershell
   wsl --shutdown
   ```
2. Open **PowerShell as Administrator** on **both** PCs and allow TCP ports `29500` (PyTorch DDP) and `29600` (GUI telemetry & remote control) through Windows Firewall:
   ```powershell
   New-NetFirewallRule -DisplayName "MultiGPU Trainer (DDP + Telemetry)" -Direction Inbound -Protocol TCP -LocalPort 29500,29600 -Action Allow -Profile Private,Domain
   ```
3. Find each machine's **LAN IPv4 address** by running `ipconfig` in PowerShell (e.g., Master = `192.168.1.100`, Worker = `192.168.1.101`).
4. Find each WSL2 **network interface name** (`gloo_ifname`) by running this inside Ubuntu:
   ```bash
   ip -br a
   ```
   Look for the active interface matching your LAN IP (usually `eth0`, `wlan0`, `Ethernet`, or `Wi-Fi`).

---

### 3. Install or Download MultiGPU Trainer

Choose **one** option on both machines:

- **Option A — Standalone `.exe` (Easiest):**
  Download `MultiGPUTrainer.exe` from the [Releases](../../releases) page and place it in a folder on both PCs.
- **Option B — Run from Source:**
  ```powershell
  git clone https://github.com/IH-Arik/MultiGPU-Trainer.git
  cd MultiGPU-Trainer
  pip install -r requirements.txt
  python run.py
  ```

---

### 4. Verify Connectivity (Required First Test)

Always run these two quick checks before launching a full training job:

#### A. Port Connectivity Test (`examples/ping_test.py`)
- On **Master PC**:
  ```powershell
  python examples/ping_test.py --mode master --port 29500
  ```
- On **Worker / Laptop** (replace with your Master's IP):
  ```powershell
  python examples/ping_test.py --mode laptop --ip 192.168.1.100 --port 29500
  ```
You should see: `Connection SUCCESSFUL! Message received: Hello from Master PC!`

#### B. 2-Node PyTorch DDP Smoke Test (`examples/ddp_train_wifi.py`)
- On **Master PC (Rank 0)**:
  ```powershell
  python examples/ddp_train_wifi.py --rank 0 --world_size 2 --master_ip 192.168.1.100 --master_port 29500 --gloo_ifname "Ethernet"
  ```
- On **Worker / Laptop (Rank 1)**:
  ```powershell
  python examples/ddp_train_wifi.py --rank 1 --world_size 2 --master_ip 192.168.1.100 --master_port 29500 --gloo_ifname "Wi-Fi"
  ```
Both terminals should synchronize gradients for 10 epochs and print `Training complete!`.

---

### 5. Configure & Launch a Distributed Run

Launch `MultiGPUTrainer.exe` (or `python run.py`) on **both** machines and fill in the settings:

| Setting | Master PC (Rank 0) | Worker / Laptop (Rank 1) |
| :--- | :--- | :--- |
| **Script Path** | Path to your `.py` or `.ipynb` file | Same script (or synced automatically to `remote_script_dir`) |
| **Rank** | `0` | `1` |
| **World Size** | `2` | `2` |
| **Master IP** | Master's LAN IP (e.g. `192.168.1.100`) | **Same** Master LAN IP (`192.168.1.100`) |
| **Master Port** | `29500` | `29500` |
| **Peer IP** | Worker's LAN IP (e.g. `192.168.1.101`) | Master's LAN IP (`192.168.1.100`) |
| **Gloo Interface** | Master's interface (e.g. `eth0`) | Worker's interface (e.g. `eth0` or `wlan0`) |
| **WSL Distro** | `Ubuntu-24.04` | `Ubuntu-24.04` |
| **Venv Python** | `/root/ddp_env/bin/python` | `/root/ddp_env/bin/python` |
| **Cluster Token** | Any shared secret (e.g. `my-lab-secret`) | **Same** shared secret (`my-lab-secret`) |

Once both GUIs show **Peer reachable** and live telemetry:
- Click **Start Cluster** on the Master PC to launch both nodes simultaneously, **or**
- Click **Start** on Master (Rank 0) first, then **Start** on Worker (Rank 1).

---

## Adapting Your Own PyTorch Script

MultiGPU Trainer **launches and monitors** your training code—it does not rewrite single-GPU code automatically. To make any PyTorch script compatible, accept the 5 standard CLI arguments and wrap your model with `DistributedDataParallel`:

```python
import argparse
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--master_ip", type=str, default="127.0.0.1")
    parser.add_argument("--master_port", type=int, default=29500)
    parser.add_argument("--gloo_ifname", type=str, default=None)
    args, _ = parser.parse_known_args()

    if args.world_size > 1:
        os.environ["MASTER_ADDR"] = args.master_ip
        os.environ["MASTER_PORT"] = str(args.master_port)
        if args.gloo_ifname:
            os.environ["GLOO_SOCKET_IFNAME"] = args.gloo_ifname
        dist.init_process_group("gloo", rank=args.rank, world_size=args.world_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = YourModel().to(device)
    if args.world_size > 1:
        model = DDP(model, device_ids=[0] if torch.cuda.is_available() else None)

    # Use DistributedSampler so each node trains on a distinct shard
    sampler = DistributedSampler(dataset, num_replicas=args.world_size, rank=args.rank) if args.world_size > 1 else None
    loader = DataLoader(dataset, batch_size=16, sampler=sampler, shuffle=(sampler is None))

    for epoch in range(10):
        if sampler is not None:
            sampler.set_epoch(epoch)
        # ... standard training loop ...
        if args.rank == 0:
            # Save checkpoints only on Rank 0 to avoid file collisions
            torch.save(model.module.state_dict() if args.world_size > 1 else model.state_dict(), "checkpoint.pth")

    if args.world_size > 1:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

See [examples/ddp_train_wifi.py](examples/ddp_train_wifi.py) for a complete runnable example.

---

## GUI Configuration Reference

Settings are automatically saved to `trainer_gui_config.json` in the app directory.

| Field | Default | Description |
| :--- | :--- | :--- |
| `script_path` | `""` | Local `.py` or `.ipynb` training script to launch |
| `rank` | `"0"` | Node rank (`0` = Master, `1` = Worker) |
| `world_size` | `"2"` | Total number of participating nodes |
| `master_ip` | `"192.168.1.100"` | IPv4 address of the Rank 0 Master PC |
| `master_port` | `"29500"` | TCP rendezvous port for PyTorch DDP |
| `peer_ip` | `""` | IPv4 address of the other node (for live telemetry & remote control) |
| `gloo_ifname` | `"eth0"` | Linux/Windows network interface bound by Gloo (`GLOO_SOCKET_IFNAME`) |
| `wsl_distro` | `"Ubuntu-24.04"` | WSL2 distro name from `wsl -l -q` |
| `venv_python` | `"/root/ddp_env/bin/python"` | Path to the Python executable inside WSL2 |
| `remote_script_dir` | `"/root"` | Working directory inside WSL2 for scripts/checkpoints |
| `extra_args` | `""` | Additional CLI flags forwarded to your script (e.g. `--epochs 50 --lr 1e-4`) |
| `cluster_token` | `"change-me"` | Shared secret required by `POST /launch` and `POST /stop` |
| `watchdog_minutes` | `"10"` | Alert / trigger recovery if training produces no output for N minutes |
| `auto_restart` | `false` | Automatically restart crashed runs (up to 5 attempts) |
| `notifications` | `true` | Enable Windows desktop notifications for finish/crash events |

---

## Headless CLI Launchers

If you prefer launching without the GUI, use the scripts in `scripts/`:

```powershell
# Master (Rank 0)
.\scripts\start_master.ps1 -ScriptName ddp_train_wifi.py -MasterIp 192.168.1.100

# Worker (Rank 1)
.\scripts\start_laptop.ps1 -ScriptName ddp_train_wifi.py -MasterIp 192.168.1.100
```

Batch equivalents (`scripts/start_master.bat` and `scripts/start_laptop.bat`) are also provided:
```cmd
scripts\start_master.bat ddp_train_wifi.py 192.168.1.100
scripts\start_laptop.bat ddp_train_wifi.py 192.168.1.100
```

---

## Building the Standalone `.exe`

```powershell
pip install -r requirements.txt
pyinstaller --clean packaging/MultiGPUTrainer.spec
```
The compiled executable is created at `dist/MultiGPUTrainer.exe`. Pushing a version tag (e.g. `v3.3.1`) also triggers [.github/workflows/build-release.yml](.github/workflows/build-release.yml) to build and publish a GitHub Release automatically.

---

## Troubleshooting

| Symptom / Error | Likely Cause | Fix |
| :--- | :--- | :--- |
| `Connection refused` / `DistNetworkError` | Firewall blocking port `29500`, wrong `master_ip`, or Worker started before Master | Re-run the `New-NetFirewallRule` command on both PCs, verify with `examples/ping_test.py`, and start Rank 0 first. |
| `Unable to find address for: eth0` | Wrong `GLOO_SOCKET_IFNAME` inside WSL2 | Run `ip -br a` inside WSL2 and set **Gloo Interface** to the exact active interface name. |
| `WSL distro '...' not found` | Distro name mismatch | Run `wsl -l -q` in PowerShell and enter the exact name in **WSL Distro**. |
| Peer stats stay blank / `403 bad cluster token` | Port `29600` blocked or mismatched `cluster_token` | Ensure both GUIs are open, port `29600` is allowed, `peer_ip` is set, and `cluster_token` matches identically on both machines. |
| `CUDA available: False` in WSL2 | Missing/outdated Windows NVIDIA driver or CPU-only PyTorch wheel | Update the Windows NVIDIA driver and install a CUDA-enabled PyTorch wheel inside WSL2. |
| Training hangs mid-epoch | Unequal batch counts across ranks (e.g., different dataset sizes or missing `DistributedSampler`) | Ensure both ranks execute the exact same number of forward/backward steps per epoch (`drop_last=True` or `DistributedSampler`). |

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
│   ├── gui_preview.png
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

## Security Note

The peer telemetry and control server (`STATS_PORT = 29600`) is designed for **trusted private LANs**. Always change the default `cluster_token` (`change-me`) before using on a shared network, and never expose ports `29500` or `29600` to the public internet.

---

## Contributing & License

Contributions, bug reports, and feature requests are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a Pull Request.

This project is licensed under the [MIT License](LICENSE).
