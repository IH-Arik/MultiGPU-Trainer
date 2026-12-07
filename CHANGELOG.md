# Changelog

All notable changes to **MultiGPU Trainer** will be documented in this file.

## [3.3.1] - 2026-12-08
### Added
- Open-source release setup with MIT license, `.gitignore`, `requirements.txt`, and GitHub Actions Windows executable build workflow.
- Structured package layout (`src/multigpu_trainer/`, `assets/`, `scripts/`, `examples/`, `docs/`, `packaging/`) with root `run.py` entry point.
- Comprehensive English (`README.md`) and Bengali (`docs/README.bn.md`) setup documentation.
- Support for PyInstaller single-file bundled assets (`ui/index.html` and `assets/trainer_icon.ico`) via `sys._MEIPASS` fallback.

### Changed
- Replaced hardcoded personal LAN IPs and GPU labels with generic defaults and CLI parameters across `trainer_gui.py`, `ddp_train_wifi.py`, `ping_test.py`, and PowerShell/Batch launcher scripts.
