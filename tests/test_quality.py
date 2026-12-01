"""SG-01 (acquisition and input validation) and SG-02 (image quality)."""

import cv2
import numpy as np
import pytest

from medic.quality import InvalidImage, assess_quality, check_array, decode_image


def degrade(image, kind):
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), 3)
    if kind == "motion":
        k = np.zeros((21, 21), np.float32)
        k[10, :] = 1 / 21
        return cv2.filter2D(image, -1, k)
    if kind == "dark":
        return (image * 0.25).astype(np.uint8)
    if kind == "overexposed":
        return np.clip(image.astype(np.float32) * 2.6, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def test_sg01_valid_frames_decode(make_scene, jpeg_bytes):
    for seed in range(10):
        image = make_scene(seed).image
        decoded = decode_image(jpeg_bytes(image), "frame.jpg")
        assert decoded.shape == image.shape
        assert decoded.dtype == np.uint8


@pytest.mark.parametrize("data,name,message", [
    (b"", "empty.jpg", "empty"),
    (b"\x00" * 2048, "noise.jpg", "could not decode"),
    (b"GIF89a....", "anim.gif", "unsupported"),
    (b"hello", "notes.txt", "unsupported"),
])
def test_sg01_invalid_inputs_rejected(data, name, message):
    # repeated five times per the test procedure, the result must not change
    for _ in range(5):
        with pytest.raises(InvalidImage, match=message):
            decode_image(data, name)


def test_sg01_truncated_jpeg_rejected(make_scene, jpeg_bytes):
    data = jpeg_bytes(make_scene(1).image)
    with pytest.raises(InvalidImage):
        decode_image(data[:200], "cut.jpg")


def test_sg01_tiny_and_wrong_shape_frames_rejected():
    with pytest.raises(InvalidImage, match="too small"):
        check_array(np.zeros((20, 20, 3), np.uint8))
    with pytest.raises(InvalidImage, match="uint8"):
        check_array(np.zeros((100, 100, 3), np.float32))
    with pytest.raises(InvalidImage):
        check_array(np.zeros((0, 0, 3), np.uint8))


def test_sg01_grayscale_frame_converted():
    out = check_array(np.full((100, 120), 90, np.uint8))
    assert out.shape == (100, 120, 3)


def test_sg02_sharp_frame_passes(make_scene):
    report = assess_quality(make_scene(2).image)
    assert report.ok, report.to_dict()
    # 640x360 is under the HW-FR-2 camera spec, that is a warning only
    assert "below_camera_resolution" in report.warnings


@pytest.mark.parametrize("kind,issue", [
    ("blur", "blurry"),
    ("motion", "blurry"),
    ("dark", "too_dark"),
    ("overexposed", "overexposed"),
])
def test_sg02_bad_frames_flagged(make_scene, kind, issue):
    report = assess_quality(degrade(make_scene(3).image, kind))
    assert not report.ok
    assert issue in report.issues


def test_sg02_quality_classification_accuracy(make_scene):
    """Proposed target is 95 % correct accept/reject decisions."""
    kinds = ["blur", "motion", "dark", "overexposed"]
    correct = total = 0
    for seed in range(20):
        image = make_scene(100 + seed).image
        correct += assess_quality(image).ok
        correct += not assess_quality(degrade(image, kinds[seed % 4])).ok
        total += 2
    assert correct / total >= 0.95
