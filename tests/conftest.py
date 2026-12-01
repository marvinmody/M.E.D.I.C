import cv2
import numpy as np
import pytest

from medic.synthetic import generate_sample


@pytest.fixture
def make_scene():
    """Small deterministic synthetic frames so tests stay fast."""
    def _make(seed=0, size=(640, 360), **kwargs):
        return generate_sample(np.random.default_rng(seed), size, **kwargs)
    return _make


@pytest.fixture
def jpeg_bytes():
    def _encode(image, quality=90):
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        return buf.tobytes()
    return _encode
