"""Train a YOLO model on a MEDIC dataset folder and register it in models/.

    pip install -r requirements-yolo.txt
    python scripts/train_yolo.py --data data/generated/eval/data.yaml --epochs 50

By default training starts from the architecture definition (yolov8n.yaml),
so nothing is downloaded. Pass --base with a checkpoint you trust to
fine-tune instead. The result is copied to models/<name>.pt next to a JSON
record of how it was made (dataset, seed, epochs, size, checksum) so the
run can be reproduced and the model identified later (MM-01, TR-02).

If a run is interrupted, continue it from its last checkpoint. The epoch
count, learning rate schedule and optimizer state carry over:

    python scripts/train_yolo.py --resume data/generated/runs/<name>/weights/last.pt --workers 2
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
    parser.add_argument("--data", help="path to data.yaml (not needed with --resume)")
    parser.add_argument("--base", default="yolov8n.yaml", help="architecture yaml or trusted .pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="0 for the first GPU, or cpu (default: GPU if there is one)")
    parser.add_argument("--workers", type=int, default=None, help="data loader processes")
    parser.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    parser.add_argument("--name", default=datetime.now().strftime("medic-%Y%m%d-%H%M"))
    parser.add_argument("--resume", help="last.pt of an interrupted run to continue")
    args = parser.parse_args()

    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not installed: pip install -r requirements-yolo.txt")

    import torch

    if not args.data and not args.resume:
        parser.error("--data is required unless you --resume a run")

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers is not None else (0 if device == "cpu" else 4)
    print(f"training on {'GPU ' + torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'}")

    if args.resume:
        # only settings that don't change the result can be overridden on resume
        model = YOLO(args.resume)
        model.train(resume=True, device=device, workers=workers)
    else:
        model = YOLO(args.base)
        model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, seed=args.seed, deterministic=True, device=device,
                    workers=workers, patience=args.patience,
                    project=str(ROOT / "data" / "generated" / "runs"),
                    name=args.name, exist_ok=True, plots=False, verbose=False)

    run = model.trainer.args
    save_dir = Path(model.trainer.save_dir)
    name = save_dir.name
    data_yaml = Path(run.data).resolve()
    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / f"{name}.pt"
    shutil.copy2(save_dir / "weights" / "best.pt", target)

    record = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights_sha256": file_sha256(target),
        "base": args.base if not args.resume else f"resumed from {args.resume}",
        "data": str(data_yaml),
        "dataset_manifest_sha256": dataset_fingerprint(data_yaml),
        "epochs": run.epochs,
        "imgsz": run.imgsz,
        "batch": run.batch,
        "seed": run.seed,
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
