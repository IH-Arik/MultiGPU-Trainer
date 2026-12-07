"""Root entry point for launching MultiGPU Trainer from source or PyInstaller."""

import sys
from pathlib import Path

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multigpu_trainer.app import main

import utils.transport
import utils.session
if __name__ == "__main__":
    main()
