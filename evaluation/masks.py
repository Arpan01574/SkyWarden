"""Measure SAM mask quality with labeled prompts or the app's YOLO detections."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from core import CHECKPOINT
from core.detector import MIN_SCORE, Detection, predict, read_image
from core.segmentation import CHECKPOINTS, combine_masks, fetch_base, load_sam, segment_boxes
from data.common import CLASS_NAMES, new_output
from data.dataset import check_dataset, read_boxes


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pair(photo, reference):
    """Apply the app's resize to both inputs, preserving binary reference values."""
    with Image.open(photo) as original:
        if original.getexif().get(274, 1) != 1:
            raise ValueError(f"Bake orientation into the photo and its labels first: {photo}")
        original_size = original.size
    with photo.open("rb") as stream:
        image = read_image(stream)
    with Image.open(reference) as mask:
        if mask.format != "PNG" or mask.mode not in ("1", "L") or mask.size != original_size:
            raise ValueError(f"Expected an aligned, single-channel PNG: {reference}")
        mask = mask.convert("L")
        values = set(np.unique(np.asarray(mask)))
        if not (values <= {0, 255} or values <= {0, 1}):
            raise ValueError(f"Expected a binary mask (0/255 or 0/1): {reference}")
        truth = mask.resize(image.size, Image.Resampling.NEAREST)
    return image, np.asarray(truth) > 0


def labeled_prompts(label, size):
    width, height = size
    for category, x, y, w, h in read_boxes(label, allow_empty=True):
        box = (
            round((x - w / 2) * width),
            round((y - h / 2) * height),
            round((x + w / 2) * width),
            round((y + h / 2) * height),
        )
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"Box is too small at the app's resolution: {label}")
        yield Detection(CLASS_NAMES[category], 1.0, box)


def scores(tp, fp, fn):
    """An empty foreground on both sides has undefined IoU and Dice."""
    union = tp + fp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou": tp / union if union else None,
        "dice": 2 * tp / (union + tp) if union else None,
    }


def measure(image, truth, boxes, sam):
    predicted = np.zeros_like(truth)
    if boxes:
        segments = segment_boxes(image, boxes, sam, allow_empty=True)
        mask, _ = combine_masks(image, segments)
        predicted = np.asarray(mask) > 0
    tp = int(np.count_nonzero(predicted & truth))
    return scores(tp, int(predicted.sum()) - tp, int(truth.sum()) - tp)


def evaluate(args):
    root = check_dataset(args.data, evaluation=True).parent
    test = root / "test"
    masks = args.masks.resolve(strict=True)
    photos = sorted((test / "images").iterdir())
    expected = {p.stem + ".png" for p in photos}
    if {p.name for p in masks.glob("*.png")} != expected:
        raise ValueError("Supply exactly one reference PNG per test image with the same stem.")
    output = args.output.resolve()
    if output.is_relative_to(masks):
        raise ValueError("Store results outside the reference mask directory.")
    if args.checkpoint is None and args.variant != "vit_b":
        raise ValueError("Provide --checkpoint for this SAM variant.")
    if args.prompts == "labels" and args.weights:
        raise ValueError("--weights only applies to detector prompts.")

    with new_output(root, output) as run:
        path = args.checkpoint or fetch_base()
        sam = load_sam(path, args.variant, args.device)
        report = {
            "split": "test",
            "prompts": args.prompts,
            "variant": args.variant,
            "sam_sha256": digest(path),
            "images": [],
        }
        if args.prompts == "detector":
            weights = (args.weights or CHECKPOINT).resolve(strict=True)
            stat = weights.stat()
            report.update(detector_sha256=digest(weights), minimum_score=MIN_SCORE)

        for photo in photos:
            reference = masks / (photo.stem + ".png")
            image, truth = read_pair(photo, reference)
            label = test / "labels" / (photo.stem + ".txt")
            boxes = list(labeled_prompts(label, image.size))
            if bool(boxes) != bool(truth.any()):
                raise ValueError(f"Label and reference disagree on aircraft presence: {photo}")
            if args.prompts == "detector":
                boxes = predict(image, weights, stat.st_mtime_ns, stat.st_size)
            report["images"].append(
                {
                    "file": photo.name,
                    "image_sha256": digest(photo),
                    "reference_sha256": digest(reference),
                    "boxes": len(boxes),
                    **measure(image, truth, boxes, sam),
                }
            )

        rows = report["images"]
        report["image_count"] = len(rows)
        report["pixel_totals"] = scores(
            *(sum(row[key] for row in rows) for key in ("tp", "fp", "fn"))
        )
        valid = [row for row in rows if row["iou"] is not None]
        report["images_with_union"] = len(valid)
        report["image_mean"] = {
            metric: sum(row[metric] for row in valid) / len(valid) if valid else None
            for metric in ("iou", "dice")
        }
        (run / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"Mask metrics written to {output / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Generated dataset.yaml")
    parser.add_argument("--masks", required=True, type=Path, help="Test reference PNG folder")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--prompts", choices=("labels", "detector"), default="labels")
    parser.add_argument("--variant", choices=CHECKPOINTS, default="vit_b")
    parser.add_argument(
        "--checkpoint", type=Path, help="SAM checkpoint (defaults to verified ViT-B)"
    )
    parser.add_argument("--weights", type=Path, help="YOLO checkpoint for detector prompts")
    parser.add_argument(
        "--device", choices=("cpu", "cuda", "auto"), default="cpu", help="SAM device"
    )
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
