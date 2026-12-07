import os
import sys
sys.stdout.reconfigure(line_buffering=True)
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup(rank, world_size, master_ip, master_port):
    os.environ['MASTER_ADDR'] = master_ip
    os.environ['MASTER_PORT'] = str(master_port)

    # Initialize the process group using the Gloo backend (necessary/recommended for Windows multi-node)
    print(f"[Rank {rank}] Initializing process group to {master_ip}:{master_port}...")
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    print(f"[Rank {rank}] Process group initialized successfully!")

def cleanup():
    dist.destroy_process_group()

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)

import subprocess

def get_auto_gloo_ifname():
    try:
        cmd = 'powershell -Command "Get-NetAdapter | Where-Object Status -eq Up | Select-Object -ExpandProperty Name"'
        out = subprocess.check_output(cmd, shell=True).decode('utf-8').strip()
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if lines:
            return lines[0]
    except Exception:
        pass
    return "Wi-Fi"

def train(rank, world_size, master_ip, master_port, gloo_ifname):
    if not gloo_ifname or gloo_ifname.lower() == "auto":
        gloo_ifname = get_auto_gloo_ifname()
    print(f"[Rank {rank}] Auto-configured GLOO_SOCKET_IFNAME to: {gloo_ifname}")
    os.environ["GLOO_SOCKET_IFNAME"] = gloo_ifname
    setup(rank, world_size, master_ip, master_port)

    # Device configuration
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Rank {rank}] Using device: {device}")

    model = SimpleModel().to(device)
    # Wrap model in DDP
    model = DDP(model)

    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # Dummy data
    torch.manual_seed(42 + rank)
    inputs = torch.randn(100, 10).to(device)
    targets = torch.randn(100, 1).to(device)

    print(f"[Rank {rank}] Starting training loop...")
    for epoch in range(10):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()
        print(f"[Rank {rank}] Epoch {epoch} | Loss: {loss.item():.4f}")

    print(f"[Rank {rank}] Training complete!")
    cleanup()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple DDP Training on WiFi")
    parser.add_argument("--rank", type=int, required=True, help="Rank of current node")
    parser.add_argument("--world_size", type=int, default=2, help="Number of total nodes")
    parser.add_argument("--master_ip", type=str, default="192.168.1.100", help="IP address of Master (Rank 0)")
    parser.add_argument("--master_port", type=int, default=29500, help="Port of Master (Rank 0)")
    parser.add_argument("--gloo_ifname", type=str, default="auto", help="Network interface name for Gloo backend (default: auto)")

    args = parser.parse_args()
    train(args.rank, args.world_size, args.master_ip, args.master_port, args.gloo_ifname)
