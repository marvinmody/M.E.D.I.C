"""Settings shared by the detection pipeline and the backend.

Anything marked "proposed" comes from the Milestone 2.4 test plan and still
has to be approved by the team before formal testing.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Defect classes the system reports (SYS-FR-2, SYS-FR-3).
CLASSES = ("pothole", "crack")


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


# SIYI A8 Mini horizontal field of view. Used to turn altitude into a ground
# sample distance until a real camera calibration exists.
CAMERA_HFOV_DEG = env_float("MEDIC_CAMERA_HFOV", 81.0)
