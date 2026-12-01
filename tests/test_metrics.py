"""Metric definitions used for MM-02 and MM-03 (Section XII.C, XII.G)."""

import pytest

from medic.boxes import iou
from medic.metrics import Box, Evaluation, describe, match


def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_matching_is_one_to_one():
    """Two boxes on one pothole: one hit and one false positive."""
    gts = [Box("pothole", (0, 0, 100, 100))]
    preds = [Box("pothole", (2, 2, 100, 100), 0.9), Box("pothole", (0, 0, 98, 98), 0.8)]
    pairs, lone_preds, lone_gts = match(preds, gts)
    assert len(pairs) == 1 and pairs[0][0] == 0  # the more confident one wins
    assert lone_preds == [1] and lone_gts == []


def test_classification_accuracy_uses_class_agnostic_matching():
    ev = Evaluation()
    ev.add_image([Box("crack", (0, 0, 100, 100), 0.9)], [Box("pothole", (0, 0, 100, 100))])
    ev.add_image([Box("pothole", (0, 0, 100, 100), 0.9)], [Box("pothole", (0, 0, 100, 100))])
    s = ev.summary()
    assert s["matched_detections"] == 2
    assert s["classification_accuracy"] == 0.5
    # class aware: the crack box is a false positive and the pothole a miss
    assert s["per_class"]["crack"]["fp"] == 1
    assert s["per_class"]["pothole"]["fn"] == 1
    assert s["per_class"]["pothole"]["tp"] == 1


def test_precision_recall_f1():
    ev = Evaluation()
    gts = [Box("pothole", (0, 0, 10, 10)), Box("pothole", (20, 0, 30, 10)),
           Box("pothole", (40, 0, 50, 10)), Box("pothole", (60, 0, 70, 10))]
    preds = [Box("pothole", (0, 0, 10, 10)), Box("pothole", (20, 0, 30, 10)),
             Box("pothole", (40, 0, 50, 10)), Box("pothole", (100, 100, 110, 110))]
    ev.add_image(preds, gts)
    s = ev.summary()
    assert s["precision"] == pytest.approx(0.75)
    assert s["recall"] == pytest.approx(0.75)
    assert s["f1"] == pytest.approx(0.75)
    assert s["identification_rate"] == pytest.approx(0.75)


def test_negative_image_false_positive_rate():
    ev = Evaluation()
    for _ in range(3):
        ev.add_image([], [])
    ev.add_image([Box("crack", (0, 0, 5, 50), 0.6)], [])
    assert ev.summary()["negative_image_false_positive_rate"] == 0.25


def test_confusion_matrix_counts_background():
    ev = Evaluation()
    ev.add_image([Box("pothole", (0, 0, 10, 10), 0.9), Box("crack", (50, 50, 60, 90), 0.9)],
                 [Box("pothole", (0, 0, 10, 10)), Box("crack", (200, 200, 210, 260))])
    cm = ev.summary()["confusion_matrix"]
    labels, rows = cm["labels"], cm["rows_actual_cols_predicted"]
    get = lambda a, p: rows[labels.index(a)][labels.index(p)]  # noqa: E731
    assert get("pothole", "pothole") == 1
    assert get("background", "crack") == 1
    assert get("crack", "background") == 1


def test_empty_cases_do_not_divide_by_zero():
    s = Evaluation().summary()
    assert s["precision"] is None and s["classification_accuracy"] is None


def test_describe_matches_hand_calculation():
    d = describe([2, 4, 4, 4, 5, 5, 7, 9])
    assert d["n"] == 8 and d["mean"] == 5.0
    assert d["std"] == pytest.approx(2.138, abs=1e-3)  # sample standard deviation
    assert d["min"] == 2 and d["max"] == 9
    assert d["p95"] == pytest.approx(8.3, abs=1e-6)
    assert describe([])["mean"] is None
