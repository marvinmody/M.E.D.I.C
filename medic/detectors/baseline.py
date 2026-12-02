"""Classical OpenCV detector used until the YOLO model is trained.

This is a hand-tuned baseline, not a learned model. It looks for two things
on the pavement:

  potholes  dark, compact blobs that are clearly darker than the road
            around them (background is estimated with a large median)
  cracks    thin dark lines, found with a black-hat filter and grouped
            into connected traces that are long, thin and not perfectly
            straight (straight lines are usually joints, curbs or paint)

Grass and paint are masked out first by color. The numbers below were tuned
on the synthetic set only, so expect to retune them (or replace this with
the YOLO backend) once real imagery is available.
"""

from __future__ import annotations

import cv2
import numpy as np

from medic.detectors.base import Detection, Detector, apply_confidence_policy


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


class BaselineDetector(Detector):
    name = "baseline-opencv"
    version = "1.0"

    work_width = 1920          # frames wider than this are downscaled first
    pothole_contrast = 22      # gray levels darker than the local background
    pothole_min_side = 0.012   # fraction of frame width
    crack_contrast = 22        # black-hat response
    crack_min_length = 0.035   # fraction of frame width
    crack_max_width = 7.0      # px at work resolution

    def detect(self, image: np.ndarray) -> list[Detection]:
        h, w = image.shape[:2]
        return apply_confidence_policy(self.analyze(image)["raw"], w, h)

    def analyze(self, image: np.ndarray) -> dict:
        """Run every step and keep the intermediate maps.

        detect() only needs "raw" (detections before the confidence policy).
        The other entries are used by the frame walkthrough page to show
        what each step saw. Maps are at work resolution ("scale").
        """
        h, w = image.shape[:2]
        scale = min(1.0, self.work_width / w)
        small = image if scale == 1.0 else cv2.resize(
            image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        steps = {"scale": scale}
        pavement, paint = self._surface_masks(small)
        potholes, pothole_mask = self._find_potholes(gray, pavement, steps)
        cracks = self._find_cracks(gray, pavement, paint, pothole_mask, steps)
        steps.update(pavement=pavement, paint=paint, pothole_mask=pothole_mask,
                     raw=[d.scaled(1 / scale) for d in potholes + cracks])
        return steps

    # -- masks -------------------------------------------------------------

    def _surface_masks(self, bgr: np.ndarray):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s, v = hsv[..., 1], hsv[..., 2]
        white = (s < 50) & (v > 190)
        yellow = (s > 80) & (v > 110) & (hsv[..., 0] > 12) & (hsv[..., 0] < 40)
        paint = (white | yellow).astype(np.uint8)
        # bright specks in concrete are not paint
        paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        # close first so the thin gap inside a double line counts as paint
        paint = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        paint = cv2.dilate(paint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        pavement = ((s < 60) & (v > 12)).astype(np.uint8) | paint
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        pavement = cv2.morphologyEx(pavement, cv2.MORPH_CLOSE, k)
        pavement = cv2.morphologyEx(pavement, cv2.MORPH_OPEN, k)
        # stay a few pixels away from the edge of the pavement
        pavement = cv2.erode(pavement, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        return pavement.astype(bool), paint.astype(bool)

    # -- potholes ----------------------------------------------------------

    def _background(self, gray: np.ndarray, pavement: np.ndarray) -> np.ndarray:
        """Local road brightness from a large median (window ~20 % of the frame).

        Grass and other non-pavement pixels are replaced by the pavement
        median first so they do not drag the estimate down near the edges.
        """
        h, w = gray.shape
        filled = gray.copy()
        if pavement.any():
            filled[~pavement] = int(np.median(gray[pavement]))
        f = max(1, w // 160)
        small = cv2.resize(filled, (max(8, w // f), max(8, h // f)), interpolation=cv2.INTER_AREA)
        k = min(31, (min(small.shape) // 2) * 2 - 1)
        med = cv2.medianBlur(small, max(3, k))
        return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)

    def _find_potholes(self, gray: np.ndarray, pavement: np.ndarray, steps: dict):
        h, w = gray.shape
        blur = cv2.GaussianBlur(gray, (0, 0), 2)
        diff = self._background(blur, pavement).astype(np.int16) - blur.astype(np.int16)
        cand = ((diff > self.pothole_contrast) & pavement).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        steps["darkness"] = diff
        steps["pothole_candidates"] = cand

        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3) / 8
        grad = cv2.magnitude(gx, gy)

        min_side = self.pothole_min_side * w
        found = []
        keep_mask = np.zeros_like(cand)
        contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_side * min_side:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            long_side, short_side = max(rw, rh), max(1.0, min(rw, rh))
            if short_side < min_side or long_side / short_side > 4.0:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < 0.6:
                continue

            x, y, bw, bh = cv2.boundingRect(c)
            region = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(region, [c - [x, y]], -1, 1, -1)
            inside = region.astype(bool)
            contrast = float(diff[y:y + bh, x:x + bw][inside].mean())

            # Pothole edges are abrupt, shadow edges fade out. Compare the
            # gradient on the outline with the depth of the region.
            edge = float(np.percentile(grad[c[:, 0, 1], c[:, 0, 0]], 75))
            sharpness = edge / max(contrast, 1.0)
            if sharpness < 0.08:
                continue

            conf = (0.30
                    + 0.30 * _clip01((contrast - self.pothole_contrast) / 30)
                    + 0.20 * _clip01((solidity - 0.6) / 0.3)
                    + 0.20 * _clip01((sharpness - 0.08) / 0.12))
            found.append(Detection("pothole", conf, (x, y, x + bw, y + bh),
                                   length_px=long_side, width_px=short_side, area_px=area))
            cv2.drawContours(keep_mask, [c], -1, 1, -1)
        return found, keep_mask

    # -- cracks ------------------------------------------------------------

    def _find_cracks(self, gray, pavement, paint, pothole_mask, steps: dict):
        h, w = gray.shape
        smooth = cv2.GaussianBlur(gray, (0, 0), 0.8)
        blackhat = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        near_pothole = cv2.dilate(pothole_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        cand = (blackhat > self.crack_contrast) & pavement & ~paint & ~near_pothole.astype(bool)
        cand = cand.astype(np.uint8)

        min_len = self.crack_min_length * w

        # Remove long straight features (joints, curb edges, the gap inside a
        # double line) before grouping. Otherwise a real crack touching one
        # of them would absorb it into one huge detection.
        lines = cv2.HoughLinesP(cand, 1, np.pi / 180, threshold=150,
                                minLineLength=int(0.2 * w), maxLineGap=12)
        if lines is not None:
            straight = np.zeros_like(cand)
            for x1, y1, x2, y2 in lines[:, 0]:
                cv2.line(straight, (int(x1), int(y1)), (int(x2), int(y2)), 1, 5)
            cand[straight.astype(bool)] = 0

        # Drop specks, small bits that hug lane paint (left over from the
        # paint edges) and short straight pieces. Real cracks crossing paint
        # are bigger than these and survive.
        near_paint = cv2.dilate(paint.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        drop = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 12:
                drop.append(i)
                continue
            if area < 150:
                piece = labels[y:y + bh, x:x + bw] == i
                if near_paint[y:y + bh, x:x + bw][piece].mean() > 0.6:
                    drop.append(i)
                    continue
            if max(bw, bh) < min_len:
                continue
            ys, xs = np.nonzero(labels[y:y + bh, x:x + bw] == i)
            if self._line_residual(xs, ys) < 1.5:
                drop.append(i)
        cand[np.isin(labels, drop)] = 0
        steps["blackhat"] = blackhat
        steps["crack_candidates"] = cand

        # group fragments that belong to the same crack
        groups = cv2.dilate(cand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        n, glabels, gstats, _ = cv2.connectedComponentsWithStats(groups, connectivity=8)
        found = []
        for gid in range(1, n):
            x, y, bw, bh, _ = gstats[gid]
            if max(bw, bh) < min_len:
                continue
            sub = cand[y:y + bh, x:x + bw] * (glabels[y:y + bh, x:x + bw] == gid)
            area = int(sub.sum())
            if area == 0:
                continue
            contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            length = sum(cv2.arcLength(c, True) for c in contours) / 2
            if length < min_len:
                continue
            width = area / length
            if width > self.crack_max_width:
                continue
            ys, xs = np.nonzero(sub)
            fill = area / float(bw * bh)
            if fill > 0.35 and max(bw, bh) > 3 * min_len:
                continue  # dense patch, not a line

            # Joints, curb edges and paint are straight. Cracks wander.
            if self._line_residual(xs, ys) < 1.5:
                continue

            response = float(blackhat[y:y + bh, x:x + bw][sub.astype(bool)].mean())
            conf = (0.30
                    + 0.35 * _clip01((length - min_len) / (3 * min_len))
                    + 0.35 * _clip01((response - self.crack_contrast) / 25))
            found.append(Detection("crack", conf,
                                   (x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1),
                                   length_px=length, width_px=width, area_px=float(area)))
        return self._merge_close(found, gap=0.025 * w)

    @staticmethod
    def _line_residual(xs, ys) -> float:
        """Mean distance of the pixels from their best fit straight line."""
        pts = np.column_stack([xs, ys]).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        return float(np.mean(np.abs((pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx)))

    @staticmethod
    def _merge_close(cracks: list[Detection], gap: float) -> list[Detection]:
        """Join crack pieces that were split by paint, a pothole or a shadow."""
        def close(a, b):
            dx = max(0.0, max(a.bbox[0], b.bbox[0]) - min(a.bbox[2], b.bbox[2]))
            dy = max(0.0, max(a.bbox[1], b.bbox[1]) - min(a.bbox[3], b.bbox[3]))
            return dx <= gap and dy <= gap

        merged = True
        while merged:
            merged = False
            for i in range(len(cracks)):
                for j in range(i + 1, len(cracks)):
                    a, b = cracks[i], cracks[j]
                    if not close(a, b):
                        continue
                    length = a.length_px + b.length_px
                    area = a.area_px + b.area_px
                    cracks[i] = Detection(
                        "crack", max(a.confidence, b.confidence),
                        (min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1]),
                         max(a.bbox[2], b.bbox[2]), max(a.bbox[3], b.bbox[3])),
                        length_px=length, width_px=area / length, area_px=area)
                    del cracks[j]
                    merged = True
                    break
                if merged:
                    break
        return cracks
