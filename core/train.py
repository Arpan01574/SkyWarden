"""Train a full-frame detector or fine-tune it on full frames or crops."""

import argparse
from pathlib import Path

import yaml

from data.dataset import check_dataset

from .weights import detector_from

# Default epochs and number of frozen layers.
STAGES = {"full": (20, 0), "frozen": (10, 20), "crops": (10, 20)}


def run_paths(args, *, evaluation=False):
    if min(args.batch, args.imgsz) < 1 or args.workers < 0:
        raise ValueError("Use positive batch and image sizes and nonnegative workers.")
    data = check_dataset(args.data, evaluation=evaluation)
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(data.parent):
        raise ValueError("Choose a new output directory outside the dataset.")
    return data, output


def train(args):
    defaults, freeze = STAGES[args.stage]
    epochs = args.epochs if args.epochs is not None else defaults
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    if freeze and not args.weights:
        raise ValueError("Fine-tuning requires --weights from a previous detection stage.")
    data, output = run_paths(args)
    if args.weights:
        model = detector_from(args.weights)
    else:
        from ultralytics import YOLO

        model = YOLO("yolov8m.yaml")
    return model.train(
        data=str(data),
        epochs=epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        freeze=freeze,
        seed=args.seed,
        project=str(output.parent),
        name=output.name,
        save=True,
        save_period=5,
        pretrained=bool(args.weights),
        exist_ok=False,
    )


def add_run_options(parser):
    parser.add_argument("--data", required=True, type=Path, help="Generated dataset.yaml")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    add_run_options(parser)
    parser.add_argument(
        "--weights", type=Path, help="Compatible detector checkpoint for fine-tuning"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        train(args)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
