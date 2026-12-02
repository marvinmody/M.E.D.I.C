"""Train a YOLO model on a MEDIC dataset folder and register it in models/.

    pip install -r requirements-yolo.txt
    python scripts/train_yolo.py --data data/generated/eval/data.yaml --epochs 50

By default training starts from the architecture definition (yolov8n.yaml),
so nothing is downloaded. Pass --base with a checkpoint you trust to
fine-tune instead. The result is copied to models/<name>.pt next to a JSON
record of how it was made (dataset, seed, epochs, size, checksum) so the
run can be reproduced and the model identified later (MM-01, TR-02).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medic.config import MODELS_DIR  # noqa: E402
from medic.detectors.yolo import file_sha256  # noqa: E402


def dataset_fingerprint(data_yaml: Path) -> str | None:
    manifest = data_yaml.parent / "manifest.csv"
    if not manifest.is_file():
        return None
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MEDIC YOLO model.")
    parser.add_argument("--data", required=True, help="path to data.yaml")
    parser.add_argument("--base", default="yolov8n.yaml", help="architecture yaml or trusted .pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="0 for the first GPU, or cpu (default: GPU if there is one)")
    parser.add_argument("--workers", type=int, default=None, help="data loader processes")
    parser.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    parser.add_argument("--name", default=datetime.now().strftime("medic-%Y%m%d-%H%M"))
    args = parser.parse_args()

    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not installed: pip install -r requirements-yolo.txt")

    import torch

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers is not None else (0 if device == "cpu" else 4)
    print(f"training on {'GPU ' + torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'}")

    data_yaml = Path(args.data).resolve()
    model = YOLO(args.base)
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                seed=args.seed, deterministic=True, device=device, workers=workers,
                patience=args.patience, project=str(ROOT / "data" / "generated" / "runs"),
                name=args.name, exist_ok=True, plots=False, verbose=False)

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / f"{args.name}.pt"
    shutil.copy2(best, target)

    record = {
        "name": args.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights_sha256": file_sha256(target),
        "base": args.base,
        "data": str(data_yaml),
        "dataset_manifest_sha256": dataset_fingerprint(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device != "cpu" else "cpu",
        "classes": list(model.names.values()),
        "final_validation": {k: round(float(v), 4) for k, v in (model.trainer.metrics or {}).items()},
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    target.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print(f"saved {target}")
    print(f"use it with: MEDIC_DETECTOR={target.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
