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

On a computer with 16 GB of memory add --val-workers 0, to a new run and to
a continued one. Without it the run can stop at its first validation pass.

To teach a model of ours something new without starting over, give it as
--base with a short run and a low learning rate. The warm-up is left out
because it starts with a high rate that would undo what the model knows.
In one line:

    python scripts/train_yolo.py --data data/extra/data.yaml --base models/medic-yolov8n-v4.pt
        --epochs 12 --lr0 0.002 --optimizer SGD --warmup-epochs 0 --close-mosaic 4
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


def train_entries(data_yaml: Path) -> tuple[Path, list[str]]:
    """Where a data.yaml's paths start from, and its train entries as written.

    Most of our data.yaml files have one entry. The one for RDD2022 plus the
    extra sets has several, and lists the extra folder more than once.
    """
    base, entries, inside = data_yaml.parent, [], False
    for line in data_yaml.read_text().splitlines():
        value = line.partition(":")[2].strip().strip("'\"")
        if line.startswith("path:"):
            base = data_yaml.parent / value  # an absolute path replaces the parent
        elif line.startswith("train:"):
            inside = not value
            if value:
                entries.append(value)
        elif inside and line.strip().startswith("- "):
            entries.append(line.strip()[2:].strip().strip("'\""))
        elif line.strip() and not line.startswith((" ", "\t", "#")):
            inside = False
    return base, entries


def dataset_folders(data_yaml: Path) -> list[Path]:
    """The dataset folders a data.yaml trains on, each once. A train entry is <folder>/images/<split>."""
    base, entries = train_entries(data_yaml)
    folders = []
    for entry in entries:
        folder = (base / entry).parent.parent
        if folder not in folders:
            folders.append(folder)
    return folders or [data_yaml.parent]


def dataset_fingerprint(data_yaml: Path) -> str | None:
    """Checksum of the dataset's manifest.csv. With several folders, the checksum of their checksums."""
    manifests = [folder / "manifest.csv" for folder in dataset_folders(data_yaml)]
    sums = [hashlib.sha256(m.read_bytes()).hexdigest() if m.is_file() else None for m in manifests]
    if not any(sums):
        return None
    if len(sums) == 1:
        return sums[0]
    return hashlib.sha256("".join(s or "-" for s in sums).encode()).hexdigest()


def trainer_class(val_workers: int | None):
    """A detection trainer whose validation loader has this many worker processes. None is the stock trainer.

    The stock trainer starts twice as many workers for validation as for
    training, and the training workers stay alive next to them. Every worker
    is a whole Python process, so --workers 2 means six of them. On a 16 GB
    laptop that ran out of memory at the first validation pass, and it shows
    up as a CUDA out of memory error. With 0 the validation photos are loaded
    by the main process: each pass takes a little longer, and the training
    itself does not change.
    """
    if val_workers is None:
        return None

    from ultralytics.data import build_dataloader
    from ultralytics.models.yolo.detect import DetectionTrainer

    class Trainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            return build_dataloader(dataset, batch=batch_size, workers=val_workers, shuffle=False,
                                    rank=rank, device=self.device)

    return Trainer


def schedule(args) -> dict:
    """The learning rate settings that were given on the command line. The trainer keeps its own for the rest."""
    given = {"lr0": args.lr0, "optimizer": args.optimizer, "warmup_epochs": args.warmup_epochs,
             "close_mosaic": args.close_mosaic}
    return {name: value for name, value in given.items() if value is not None}


def base_checksum(base: str) -> str | None:
    """Checksum of the weights a run started from. None for an architecture file, there are no weights in it."""
    path = Path(base)
    return file_sha256(path) if path.suffix == ".pt" and path.is_file() else None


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
    parser.add_argument("--val-workers", type=int, default=None,
                        help="data loader processes for validation (default: twice --workers, 0 saves memory)")
    parser.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    parser.add_argument("--lr0", type=float, default=None, help="learning rate at the start (default: the trainer's)")
    parser.add_argument("--optimizer", default=None, help="SGD, AdamW, ... (default: the trainer chooses)")
    parser.add_argument("--warmup-epochs", type=float, default=None, help="0 leaves the warm-up out")
    parser.add_argument("--close-mosaic", type=int, default=None,
                        help="how many of the last epochs run without mosaic (default: 10)")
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
        model.train(resume=True, device=device, workers=workers, trainer=trainer_class(args.val_workers))
    else:
        model = YOLO(args.base)
        model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, seed=args.seed, deterministic=True, device=device,
                    workers=workers, patience=args.patience,
                    project=str(ROOT / "data" / "generated" / "runs"),
                    name=args.name, exist_ok=True, plots=False, verbose=False,
                    trainer=trainer_class(args.val_workers), **schedule(args))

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
        "base_sha256": base_checksum(args.base) if not args.resume else None,
        "data": str(data_yaml),
        "dataset_manifest_sha256": dataset_fingerprint(data_yaml),
        "train_folders": train_entries(data_yaml)[1],
        "epochs": run.epochs,
        "imgsz": run.imgsz,
        "batch": run.batch,
        "seed": run.seed,
        "lr0": run.lr0,
        "optimizer": run.optimizer,
        "warmup_epochs": run.warmup_epochs,
        "close_mosaic": run.close_mosaic,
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
