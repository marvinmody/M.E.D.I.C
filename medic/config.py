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
MIN_RESOLUTION = (1920, 1080)  # HW-FR-2

# Image quality gate (SG-02). Sharpness is the variance of the Laplacian on a
# 1024 px wide copy. Sharp synthetic frames score 55-110 and blurred ones
# 2-11, so 20 leaves margin on both sides. Needs retuning on real imagery.
MIN_SHARPNESS = env_float("MEDIC_MIN_SHARPNESS", 20.0)
MIN_BRIGHTNESS = 40.0
MAX_BRIGHTNESS = 215.0
MAX_SATURATED_FRACTION = 0.25

# Model input size used by the letterbox step (SG-03).
MODEL_INPUT_SIZE = 640

# Confidence policy (SG-06). At or above ACCEPT a detection is reported.
# Between REVIEW and ACCEPT it is kept but flagged for an operator to check.
# Below REVIEW it is dropped. Both values are proposed.
CONFIDENCE_ACCEPT = env_float("MEDIC_CONF_ACCEPT", 0.50)
CONFIDENCE_REVIEW = env_float("MEDIC_CONF_REVIEW", 0.30)
