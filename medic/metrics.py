"""Detection metrics from Section XII.C and XII.G of the test plan.

Matching is one-to-one and greedy by confidence, with IoU >= 0.5 by
default, so two boxes on the same pothole count as one hit and one false
positive (MM-02). Classification accuracy uses class-agnostic matching as
the plan describes. Per-class precision/recall use class-aware matching.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from medic.boxes import iou
from medic.config import CLASSES


@dataclass
class Box:
    label: str
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0


def match(preds: list[Box], gts: list[Box], iou_threshold: float = 0.5,
          class_aware: bool = False):
    """Returns (pairs, unmatched_pred_indices, unmatched_gt_indices).

    pairs is a list of (pred_index, gt_index, iou).
    """
    order = sorted(range(len(preds)), key=lambda i: preds[i].confidence, reverse=True)
    used: set[int] = set()
    pairs = []
    for pi in order:
        best_iou, best_gi = 0.0, None
        for gi, gt in enumerate(gts):
            if gi in used or (class_aware and gt.label != preds[pi].label):
                continue
            value = iou(preds[pi].bbox, gt.bbox)
            if value >= iou_threshold and value > best_iou:
                best_iou, best_gi = value, gi
        if best_gi is not None:
            used.add(best_gi)
            pairs.append((pi, best_gi, best_iou))
    matched_preds = {p for p, _, _ in pairs}
    return (pairs,
            [i for i in range(len(preds)) if i not in matched_preds],
            [i for i in range(len(gts)) if i not in used])


def _ratio(num: float, den: float):
    return None if den == 0 else num / den


def _f1(p, r):
    if p is None or r is None or p + r == 0:
        return None
    return 2 * p * r / (p + r)


@dataclass
class Evaluation:
    iou_threshold: float = 0.5
    images: int = 0
    negative_images: int = 0
    negative_with_detection: int = 0
    tp: Counter = field(default_factory=Counter)
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    gt_count: Counter = field(default_factory=Counter)
    matched: int = 0
    correctly_classified: int = 0
    identified: int = 0
    ious: list = field(default_factory=list)
    confusion: Counter = field(default_factory=Counter)  # (actual, predicted)

    def add_image(self, preds: list[Box], gts: list[Box]) -> dict:
        """Add one image, returns its own counts for per-condition breakdowns."""
        self.images += 1
        for g in gts:
            self.gt_count[g.label] += 1
        if not gts:
            self.negative_images += 1
            self.negative_with_detection += bool(preds)

        # conditional classification accuracy, class agnostic matching
        pairs, lone_preds, lone_gts = match(preds, gts, self.iou_threshold, class_aware=False)
        for pi, gi, value in pairs:
            self.matched += 1
            self.ious.append(value)
            self.confusion[(gts[gi].label, preds[pi].label)] += 1
            if preds[pi].label == gts[gi].label:
                self.correctly_classified += 1
                self.identified += 1
        for pi in lone_preds:
            self.confusion[("background", preds[pi].label)] += 1
        for gi in lone_gts:
            self.confusion[(gts[gi].label, "background")] += 1

        # detection metrics, class aware matching
        pairs, lone_preds, lone_gts = match(preds, gts, self.iou_threshold, class_aware=True)
        image_counts = Counter()
        for pi, _, _ in pairs:
            self.tp[preds[pi].label] += 1
            image_counts["tp"] += 1
        for pi in lone_preds:
            self.fp[preds[pi].label] += 1
            image_counts["fp"] += 1
        for gi in lone_gts:
            self.fn[gts[gi].label] += 1
            image_counts["fn"] += 1
        return image_counts

    def summary(self) -> dict:
        per_class = {}
        for c in CLASSES:
            p = _ratio(self.tp[c], self.tp[c] + self.fp[c])
            r = _ratio(self.tp[c], self.tp[c] + self.fn[c])
            per_class[c] = {"ground_truth": self.gt_count[c], "tp": self.tp[c], "fp": self.fp[c],
                            "fn": self.fn[c], "precision": p, "recall": r, "f1": _f1(p, r)}
        tp, fp, fn = sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values())
        p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        labels = list(CLASSES) + ["background"]
        return {
            "images": self.images,
            "negative_images": self.negative_images,
            "iou_threshold": self.iou_threshold,
            "classification_accuracy": _ratio(self.correctly_classified, self.matched),
            "matched_detections": self.matched,
            "precision": p,
            "recall": r,
            "f1": _f1(p, r),
            "negative_image_false_positive_rate": _ratio(self.negative_with_detection, self.negative_images),
            "identification_rate": _ratio(self.identified, sum(self.gt_count.values())),
            "mean_iou": _ratio(sum(self.ious), len(self.ious)),
            "per_class": per_class,
            "confusion_matrix": {
                "labels": labels,
                "rows_actual_cols_predicted": [[self.confusion[(a, b)] for b in labels] for a in labels],
            },
        }


def describe(values) -> dict:
    """Sample count, mean, min, max, sample std and 95th percentile (XII.G)."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "min": None, "max": None, "std": None, "p95": None}
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    k = (n - 1) * 0.95
    lo, hi = math.floor(k), math.ceil(k)
    p95 = vals[lo] + (vals[hi] - vals[lo]) * (k - lo)
    return {"n": n, "mean": mean, "min": vals[0], "max": vals[-1], "std": std, "p95": p95}
