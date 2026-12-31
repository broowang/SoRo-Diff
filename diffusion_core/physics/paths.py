"""Shared paths relative to the repository root, with per-run isolation."""

import os
from pathlib import Path

RUN = Path(os.environ.get("SORO_RUN", "runs/fe_6h"))
PHYSICS = RUN / "physics"
BASE = RUN / "baseline" / "training" / "checkpoint_010000.pt"
LAB = Path(os.environ.get("SORO_LAB", "../lab017data"))
SAMPLE_ID = "orig_8886bde7874cceae09aa"
