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

# Image quality gate (SG-02). Sharpness is the weaker of the x/y second
# derivative variances on a 1024 px wide copy. Sharp synthetic frames score
# 200 and up, Gaussian and motion blurred ones 12 or less, so 60 leaves
# margin on both sides. Needs retuning on real imagery.
MIN_SHARPNESS = env_float("MEDIC_MIN_SHARPNESS", 60.0)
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

# Measurement (SG-07). Sizes are only trusted inside the envelope we expect
# to validate: 2-40 m above the road and at most 30 degrees of gimbal tilt.
VALIDATED_ALTITUDE_M = (2.0, 40.0)
MAX_CAMERA_TILT_DEG = 30.0

# Severity rules (SG-08), proposed, the team still has to approve them.
# Potholes use the largest visible dimension because depth cannot be
# measured from a single image (Table XXVIII). Cracks use visible length.
# LTPP grades cracks by mean width, which needs imagery finer than about
# 2 mm/px, so width is recorded but not used for the grade yet.
POTHOLE_SEVERITY_M = (0.35, 0.70)   # low < 0.35 m <= moderate < 0.70 m <= high
CRACK_SEVERITY_M = (1.0, 2.5)       # low < 1.0 m <= moderate < 2.5 m <= high

# GPS association (SG-09, SG-10). Proposed 200 ms frame/telemetry budget.
TIMESTAMP_TOLERANCE_S = 0.200

# Two observations of the same class closer than this (plus half the size
# of the larger defect) are treated as one defect (SG-11).
DUPLICATE_RADIUS_M = 1.5
