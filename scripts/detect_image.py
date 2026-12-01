"""Run the detector on images and save annotated copies.

    python scripts/detect_image.py path/to/image.jpg
    python scripts/detect_image.py data/generated/eval/images --out data/generated/detections
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from medic.annotate import draw_detections  # noqa: E402
from medic.detectors import BaselineDetector  # noqa: E402
from medic.quality import SUPPORTED_EXTENSIONS, InvalidImage, assess_quality, load_image  # noqa: E402


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS)
        else:
            yield p


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect potholes and cracks in images.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="data/generated/detections")
    args = parser.parse_args()

    detector = BaselineDetector()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in iter_images(args.paths):
        try:
            image = load_image(path)
        except InvalidImage as exc:
            print(f"{path.name}: skipped ({exc})")
            continue
        quality = assess_quality(image)
        start = time.perf_counter()
        detections = detector.detect(image)
        ms = (time.perf_counter() - start) * 1000

        flags = "" if quality.ok else f"  [quality: {', '.join(quality.issues)}]"
        print(f"{path.name}: {len(detections)} detection(s) in {ms:.0f} ms{flags}")
        for d in detections:
            box = ", ".join(f"{v:.0f}" for v in d.bbox)
            print(f"    {d.label:8s} conf {d.confidence:.2f}  {d.status:8s}  box [{box}]")
        cv2.imwrite(str(out_dir / f"{path.stem}_detections.jpg"), draw_detections(image, detections))

    print(f"annotated images written to {out_dir}")


if __name__ == "__main__":
    main()
