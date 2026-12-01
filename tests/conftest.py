import logging

import cv2
import numpy as np
import pytest

from medic.synthetic import generate_sample


def _close_log_handlers():
    logger = logging.getLogger("medic")
    for handler in list(logger.handlers):
        if getattr(handler, "_medic", False):
            logger.removeHandler(handler)
            handler.close()


@pytest.fixture
def app_factory(tmp_path):
    """Build backend apps that use a throwaway database and folders."""
    from backend.main import create_app

    def _make(**overrides):
        config = {
            "TESTING": True,
            "DATABASE": str(tmp_path / "medic-test.db"),
            "UPLOAD_DIR": str(tmp_path / "uploads"),
            "LOG_DIR": str(tmp_path / "logs"),
            "DETECTOR": "baseline",
            "API_KEY": None,
        }
        config.update(overrides)
        return create_app(config)

    yield _make
    _close_log_handlers()


@pytest.fixture
def app(app_factory):
    return app_factory()


@pytest.fixture
def client(app):
    return app.test_client()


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
