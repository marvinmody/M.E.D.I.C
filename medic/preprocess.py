"""Model input preparation (SG-02, SG-03).

YOLO models want a square input. letterbox() scales the frame to fit and
pads the rest, and keeps what it needs to map boxes back to the original
frame. Getting that reverse mapping wrong would shift every defect, so it is
tested on its own (proposed limit is 2 px of reconstruction error).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from medic import config

PAD_COLOR = (114, 114, 114)  # same gray Ultralytics uses


@dataclass
class Letterbox:
    image: np.ndarray
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    original_size: tuple[int, int]  # (width, height)

    def to_letterbox(self, box):
        x1, y1, x2, y2 = box
        return (x1 * self.scale_x + self.pad_x, y1 * self.scale_y + self.pad_y,
                x2 * self.scale_x + self.pad_x, y2 * self.scale_y + self.pad_y)

    def to_original(self, box):
        """Map a box from letterbox pixels back to the original frame."""
        w, h = self.original_size
        x1, y1, x2, y2 = box
        x1 = (x1 - self.pad_x) / self.scale_x
        x2 = (x2 - self.pad_x) / self.scale_x
        y1 = (y1 - self.pad_y) / self.scale_y
        y2 = (y2 - self.pad_y) / self.scale_y
        return (min(max(x1, 0.0), w), min(max(y1, 0.0), h),
                min(max(x2, 0.0), w), min(max(y2, 0.0), h))


def letterbox(image: np.ndarray, size: int = config.MODEL_INPUT_SIZE) -> Letterbox:
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas = np.full((size, size, 3), PAD_COLOR, np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    # use the real per-axis scale after rounding, not the requested one
    return Letterbox(canvas, new_w / w, new_h / h, pad_x, pad_y, (w, h))


def to_model_input(image: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> RGB float32 3xHxW in [0, 1]."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
