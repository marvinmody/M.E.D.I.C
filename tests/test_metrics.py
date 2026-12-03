"""Metric definitions used for MM-02 and MM-03 (Section XII.C, XII.G)."""

from collections import Counter

import pytest

from medic.boxes import iou
from medic.metrics import (AveragePrecision, Box, Evaluation, ThresholdSweep, choose_thresholds,
                           describe, group_summary, match)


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


def test_a_group_of_photos_gets_its_recall_per_class():
    """One country's photos: both potholes missed, the crack found. The total alone would read 33%."""
    ev, counts = Evaluation(), Counter()
    counts.update(ev.add_image([Box("crack", (50, 50, 60, 90), 0.9)],
                               [Box("pothole", (0, 0, 10, 10)), Box("crack", (50, 50, 60, 90))]))
    counts.update(ev.add_image([Box("crack", (0, 0, 5, 50), 0.6)], [Box("pothole", (100, 100, 140, 140))]))
    row = group_summary(counts)
    assert row["recall"] == pytest.approx(1 / 3) and row["precision"] == 0.5
    assert row["per_class"]["pothole"] == {"ground_truth": 2, "recall": 0.0, "fp": 0}
    assert row["per_class"]["crack"] == {"ground_truth": 1, "recall": 1.0, "fp": 1}
    assert group_summary(Counter())["per_class"]["pothole"]["recall"] is None  # no photos, nothing to divide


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


# ---- mean average precision (Section XII.C)

def test_average_precision_matches_hand_calculation():
    ap = AveragePrecision()
    # two potholes; ranked detections are hit, false alarm, hit
    ap.add_image([Box("pothole", (0, 0, 10, 10), 0.9), Box("pothole", (200, 200, 220, 220), 0.8),
                  Box("pothole", (50, 50, 60, 60), 0.7)],
                 [Box("pothole", (0, 0, 10, 10)), Box("pothole", (50, 50, 60, 60))])
    # precision is 1 up to recall 0.5 (51 of the 101 points) and 2/3 beyond it (50 points)
    assert ap.ap("pothole", 0.5) == pytest.approx((51 + 50 * 2 / 3) / 101)
    summary = ap.summary()
    assert summary["per_class"]["crack"]["ap50"] is None  # no cracks in the labels
    assert summary["map50"] == pytest.approx(ap.ap("pothole", 0.5))


def test_average_precision_drops_with_stricter_overlap():
    ap = AveragePrecision()
    ap.add_image([Box("crack", (0, 0, 100, 10), 0.9)], [Box("crack", (0, 0, 80, 10))])  # IoU 0.8
    assert ap.ap("crack", 0.5) == pytest.approx(1.0) and ap.ap("crack", 0.75) == pytest.approx(1.0)
    assert ap.ap("crack", 0.85) == 0.0
    assert ap.summary()["map50_95"] == pytest.approx(0.7)  # hits at 0.50 to 0.80, misses at 0.85 to 0.95


# ---- choosing confidence cut-offs (SG-06)

def _sweep():
    sweep = ThresholdSweep()
    gt = [Box("pothole", (0, 0, 10, 10)), Box("crack", (50, 50, 60, 90))]
    # two hits at 0.9 and 0.6, one false alarm at 0.4, in a photo with two defects
    sweep.add_image([Box("pothole", (0, 0, 10, 10), 0.9), Box("crack", (50, 50, 60, 90), 0.6),
                     Box("pothole", (200, 200, 220, 220), 0.4)], gt)
    # defect-free photos: one clean, one with a 0.3 false alarm
    sweep.add_image([], [])
    sweep.add_image([Box("crack", (5, 5, 30, 9), 0.3)], [])
    return sweep


def test_sweep_counts_match_hand_calculation():
    sweep = _sweep()
    low, mid, high = sweep.at(0.25), sweep.at(0.5), sweep.at(0.8)
    assert low["precision"] == pytest.approx(2 / 4) and low["recall"] == 1.0
    assert low["clean_image_fp_rate"] == 0.5
    assert mid["precision"] == 1.0 and mid["recall"] == 1.0 and mid["clean_image_fp_rate"] == 0.0
    assert high["recall"] == 0.5 and high["detections"] == 1


def test_sweep_matches_evaluation_at_the_same_cutoff():
    sweep, ev = _sweep(), Evaluation()
    preds = [Box("pothole", (0, 0, 10, 10), 0.9), Box("crack", (50, 50, 60, 90), 0.6),
             Box("pothole", (200, 200, 220, 220), 0.4)]
    ev.add_image([p for p in preds if p.confidence >= 0.5],
                 [Box("pothole", (0, 0, 10, 10)), Box("crack", (50, 50, 60, 90))])
    assert sweep.at(0.5)["precision"] == ev.summary()["precision"]
    assert sweep.at(0.5)["recall"] == ev.summary()["recall"]


def test_accept_is_lowest_cutoff_inside_the_limits():
    chosen = choose_thresholds(_sweep().rows(), min_precision=0.80, max_clean_fp=0.05)
    assert chosen["limits_met"]
    # 0.41 is the first cut-off above the 0.40 false alarm, everything from there up is all hits
    assert chosen["accept"] == pytest.approx(0.41)
    assert chosen["review"] <= chosen["accept"] - 0.05
    assert chosen["at_accept"]["recall"] == 1.0


def test_no_cutoff_inside_limits_is_reported():
    sweep = ThresholdSweep()
    sweep.add_image([Box("pothole", (200, 200, 220, 220), 0.9)], [Box("pothole", (0, 0, 10, 10))])
    chosen = choose_thresholds(sweep.rows(), min_precision=0.80)
    assert chosen["limits_met"] is False
