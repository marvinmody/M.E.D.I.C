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
        image_counts = Counter()  # "tp", "fp" and "fn", and the same per class as ("tp", label)
        for pi, _, _ in pairs:
            self.tp[preds[pi].label] += 1
            image_counts["tp"] += 1
            image_counts["tp", preds[pi].label] += 1
        for pi in lone_preds:
            self.fp[preds[pi].label] += 1
            image_counts["fp"] += 1
            image_counts["fp", preds[pi].label] += 1
        for gi in lone_gts:
            self.fn[gts[gi].label] += 1
            image_counts["fn"] += 1
            image_counts["fn", gts[gi].label] += 1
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


def group_summary(counts) -> dict:
    """Precision and recall of one group of images, from the summed counts add_image() returned for them.

    Recall is also given per class. One country can hold most of a class and
    be labeled in its own way, and the totals hide that.
    """
    row = {"precision": _ratio(counts["tp"], counts["tp"] + counts["fp"]),
           "recall": _ratio(counts["tp"], counts["tp"] + counts["fn"]),
           "per_class": {}}
    for c in CLASSES:
        tp, fn = counts["tp", c], counts["fn", c]
        row["per_class"][c] = {"ground_truth": tp + fn, "recall": _ratio(tp, tp + fn), "fp": counts["fp", c]}
    return row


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


# ---- mean average precision


@dataclass
class AveragePrecision:
    """mAP@0.5 and mAP@0.5:0.95, which Section XII.C asks to be reported.

    Needs every candidate box down to a low confidence, not only the reported
    ones, because average precision is the area under the whole
    precision-recall curve. Uses the 101 recall points COCO uses.
    """
    iou_thresholds: tuple = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
    scored: dict = field(default_factory=dict)  # (class, IoU threshold) -> [(confidence, is a hit)]
    gt_count: Counter = field(default_factory=Counter)

    def add_image(self, preds: list[Box], gts: list[Box]) -> None:
        for g in gts:
            self.gt_count[g.label] += 1
        for t in self.iou_thresholds:
            pairs, _, _ = match(preds, gts, t, class_aware=True)
            hits = {pi for pi, _, _ in pairs}
            for i, p in enumerate(preds):
                self.scored.setdefault((p.label, t), []).append((p.confidence, i in hits))

    def ap(self, label: str, iou_threshold: float) -> float | None:
        total = self.gt_count[label]
        if total == 0:
            return None
        ranked = sorted(self.scored.get((label, iou_threshold), []), key=lambda item: -item[0])
        curve, tp = [], 0
        for n, (_, hit) in enumerate(ranked, 1):
            tp += hit
            curve.append((tp / total, tp / n))  # (recall, precision)
        # precision at a recall level is the best precision at that recall or beyond
        best, envelope = 0.0, []
        for recall, precision in reversed(curve):
            best = max(best, precision)
            envelope.append((recall, best))
        envelope.reverse()
        area, k = 0.0, 0
        for step in range(101):
            level = step / 100
            while k < len(envelope) and envelope[k][0] < level - 1e-12:
                k += 1
            area += envelope[k][1] if k < len(envelope) else 0.0
        return area / 101

    def summary(self) -> dict:
        per_class = {}
        for c in CLASSES:
            values = [self.ap(c, t) for t in self.iou_thresholds]
            per_class[c] = {"ap50": values[0],
                            "ap50_95": None if values[0] is None else sum(values) / len(values)}
        have = [v for v in per_class.values() if v["ap50"] is not None]
        return {"map50": _ratio(sum(v["ap50"] for v in have), len(have)),
                "map50_95": _ratio(sum(v["ap50_95"] for v in have), len(have)),
                "per_class": per_class}


# ---- choosing confidence cut-offs for a model


@dataclass
class ThresholdSweep:
    """Collects detections scored against labels so the confidence cut-offs
    can be chosen afterwards.

    Each image is matched once at a low confidence floor. Matching is greedy
    from the most confident box down, so whether a box is a hit does not
    depend on boxes below it, and the counts at any higher cut-off can be
    read off without running the detector again.
    """
    iou_threshold: float = 0.5
    scored: list = field(default_factory=list)       # (confidence, is a hit)
    clean_peaks: list = field(default_factory=list)  # top confidence in each defect-free image
    ground_truth: int = 0
    images: int = 0

    def add_image(self, preds: list[Box], gts: list[Box]) -> None:
        self.images += 1
        self.ground_truth += len(gts)
        if not gts:
            self.clean_peaks.append(max((p.confidence for p in preds), default=0.0))
        pairs, _, _ = match(preds, gts, self.iou_threshold, class_aware=True)
        hits = {pi for pi, _, _ in pairs}
        self.scored += [(p.confidence, i in hits) for i, p in enumerate(preds)]

    def at(self, threshold: float) -> dict:
        kept = [hit for conf, hit in self.scored if conf >= threshold]
        tp = sum(kept)
        p, r = _ratio(tp, len(kept)), _ratio(tp, self.ground_truth)
        return {"threshold": round(threshold, 2), "detections": len(kept), "precision": p, "recall": r,
                "f1": _f1(p, r),
                "clean_image_fp_rate": _ratio(sum(c >= threshold for c in self.clean_peaks),
                                              len(self.clean_peaks))}

    def rows(self, start: float = 0.05, stop: float = 0.95, step: float = 0.01) -> list[dict]:
        count = int(round((stop - start) / step)) + 1
        return [self.at(start + i * step) for i in range(count)]


def choose_thresholds(rows: list[dict], min_precision: float = 0.80,
                      max_clean_fp: float = 0.05, min_band: float = 0.05) -> dict:
    """Pick the accept and review cut-offs from a sweep.

    accept: the lowest cut-off where reported detections are still right at
            least min_precision of the time and at most max_clean_fp of the
            defect-free photos get a false alarm. Going as low as those limits
            allow keeps as many real defects as possible.
    review: the cut-off with the best F1, at least min_band under accept, so
            there is always a band of uncertain detections a person looks at.
    """
    usable = [r for r in rows if r["precision"] is not None]
    if not usable:
        raise ValueError("the sweep has no detections to choose from")

    def within_limits(r):
        return (r["precision"] >= min_precision
                and (r["clean_image_fp_rate"] is None or r["clean_image_fp_rate"] <= max_clean_fp))

    passing = [r for r in usable if within_limits(r)]
    accept = min(passing, key=lambda r: r["threshold"]) if passing else         max(usable, key=lambda r: (r["precision"], r["threshold"]))
    below = [r for r in usable if r["threshold"] <= accept["threshold"] - min_band + 1e-9]
    review = max(below, key=lambda r: (r["f1"] or 0.0, -r["threshold"])) if below else accept
    return {"accept": accept["threshold"], "review": review["threshold"],
            "limits_met": bool(passing), "at_accept": accept, "at_review": review,
            "rule": f"accept: lowest cut-off with precision >= {min_precision:.2f} and false alarms on "
                    f"at most {max_clean_fp:.0%} of defect-free photos; review: best F1 below that"}
