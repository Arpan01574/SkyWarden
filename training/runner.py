"""Shared, import-safe command line for the three SkyWarden training stages."""

import argparse
from pathlib import Path
import sys

import yaml

if not __package__:  # Support running the original scripts directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.common import CLASS_NAMES, IMAGE_TYPES


def check_dataset(path):
    """Require the generated layout and stable label order before loading a model."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("names") != CLASS_NAMES:
        raise ValueError("The dataset must use the 77 classes in preprocessing/common.py order.")
    if "download" in config or "path" in config:
        raise ValueError("Use the local dataset.yaml produced by the converter.")
    for split in ("train", "val"):
        if config.get(split) != f"{split}/images":
            raise ValueError(f"Expected {split}/images relative to dataset.yaml.")
        images = path.parent / split / "images"
        labels = images.parent / "labels"
        files = [p for p in images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES]
        if not files:
            raise ValueError(f"No images in {images}")
        for image in files:
            label = labels / f"{image.stem}.txt"
            if not label.is_file() or not label.stat().st_size:
                raise ValueError(f"Missing or empty label: {label}")


def train(args):
    data = args.data.resolve(strict=True)
    output = args.output.resolve()
    check_dataset(data)
    if output.exists() or output.is_relative_to(data.parent):
        raise ValueError("Choose a new output directory outside the dataset.")
    if args.weights and not args.weights.is_file():
        raise FileNotFoundError(f"Missing starting checkpoint: {args.weights}")
    if min(args.epochs, args.batch, args.imgsz) < 1:
        raise ValueError("Epochs, batch size and image size must be positive.")

    from ultralytics import YOLO

    initial = str(args.weights.resolve()) if args.weights else "yolov8m.yaml"
    model = YOLO(initial)
    if model.task != "detect":
        raise ValueError("Expected a YOLO detection model.")
    if args.freeze and model.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("Fine-tuning requires a checkpoint with the same ordered class names.")
    return model.train(
        data=str(data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        device=args.device, workers=args.workers, freeze=args.freeze, seed=args.seed,
        project=str(output.parent), name=output.name, save=True, save_period=5,
        pretrained=bool(args.weights), exist_ok=False,
    )


def main(description, *, epochs, freeze):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True, help="Generated dataset.yaml")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--weights", type=Path, required=bool(freeze),
                        help="Trusted local .pt starting checkpoint")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(freeze=freeze)
    args = parser.parse_args()
    try:
        train(args)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
