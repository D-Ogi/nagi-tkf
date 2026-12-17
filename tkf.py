#!/usr/bin/env python3
"""Top-level CLI entrypoint for NAGI-TKF/v1."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
from nagi_tkf.cli import main

if __name__ == "__main__":
    main()
