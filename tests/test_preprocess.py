"""SG-02 (model input format) and SG-03 (spatial transformation)."""

import cv2
import numpy as np

from medic.preprocess import letterbox, to_model_input


def test_sg03_box_round_trip_under_2px():
    """At least 50 aspect ratios, known boxes, forward then reverse."""
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(60):
        w = int(rng.integers(200, 4000))
        h = int(rng.integers(200, 3000))
        lb = letterbox(np.zeros((h, w, 3), np.uint8), 640)
        for _ in range(5):
            x1, x2 = sorted(rng.uniform(0, w, 2))
            y1, y2 = sorted(rng.uniform(0, h, 2))
            back = lb.to_original(lb.to_letterbox((x1, y1, x2, y2)))
            worst = max(worst, max(abs(a - b) for a, b in zip(back, (x1, y1, x2, y2))))
    assert worst <= 2.0


def test_sg03_measured_box_maps_back_to_drawn_box():
    """Draw a box, letterbox the frame, find the box again and map it back."""
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.rectangle(image, (300, 200), (700, 500), (255, 255, 255), -1)
    lb = letterbox(image, 640)
    gray = cv2.cvtColor(lb.image, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray > 200)
    found = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    back = lb.to_original(found)
    assert all(abs(a - b) <= 2 for a, b in zip(back, (300, 200, 701, 501)))


def test_letterbox_keeps_aspect_and_centers():
    lb = letterbox(np.zeros((360, 1280, 3), np.uint8), 640)
    assert lb.image.shape == (640, 640, 3)
    assert lb.pad_x == 0
    assert lb.pad_y == (640 - 180) // 2
    assert abs(lb.scale_x - lb.scale_y) < 0.01


def test_sg02_model_input_format():
    image = np.zeros((640, 640, 3), np.uint8)
    image[..., 0] = 255  # pure blue in BGR
    tensor = to_model_input(image)
    assert tensor.shape == (3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0
    # channel order must be RGB, so blue ends up last
    assert tensor[2].mean() == 1.0 and tensor[0].mean() == 0.0
