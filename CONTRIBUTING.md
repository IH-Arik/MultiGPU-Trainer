# Contributing to MultiGPU Trainer

Thank you for your interest in contributing to **MultiGPU Trainer**!

## How to Contribute

1. **Fork** the repository and create a feature branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Make your changes** cleanly and test them locally (`python trainer_gui.py`).
4. **Keep commits focused** using clear messages (e.g., `feat: ...`, `fix: ...`, `docs: ...`).
5. **Open a Pull Request** describing what changed and why.

## Reporting Bugs

Please open an issue using the **Bug Report** template and include:
- Windows version & WSL2 distro
- GPU models on Master and Worker nodes
- Relevant log excerpts from `trainer_gui_logs/` (with any private IPs redacted)
