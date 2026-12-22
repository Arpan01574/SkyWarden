"""Generate unclassified SAM candidates for manual review of training images."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from core import ROOT
from core.segmentation import CHECKPOINTS, load_sam

from .common import IMAGE_TYPES, new_output


def candidates(dataset):
    """Keep original pixel coordinates consistent with the annotation converters."""
    folder = dataset / "train" / "images"
    labels = dataset / "train" / "labels"
    if not folder.is_dir():
        raise ValueError(f"Expected training images in {folder}")
    if labels.exists() and not labels.is_dir():
        raise NotADirectoryError(labels)
    labeled = {p.stem.casefold() for p in labels.glob("*") if p.suffix.lower() == ".txt"}
    seen = set()
    result = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
            continue
        key = path.stem.casefold()
        if key in seen:
            raise ValueError(f"Ambiguous image stem: {path.stem}")
        seen.add(key)
        if path.is_symlink() or not path.resolve().is_relative_to(dataset / "train"):
            raise ValueError(f"Expected a local training image: {path}")
        if key not in labeled:
            result.append(path)
    return result


def proposal(mask, width, height):
    """Convert SAM's pixel top-left xywh into normalized center xywh."""
    x, y, w, h = map(float, mask["bbox"])
    quality = float(mask["predicted_iou"])
    stability = float(mask["stability_score"])
    if not all(math.isfinite(v) for v in (x, y, w, h, quality, stability)):
        raise ValueError("SAM returned a non-finite coordinate or score.")
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return {
        "xywh": [
            (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        ],
        "predicted_iou": quality,
        "stability_score": stability,
    }


def export_proposals(dataset, destination, generator_factory, variant):
    """Create a review directory atomically. A label file, even empty, takes priority."""
    dataset = Path(dataset).resolve(strict=True)
    with new_output(dataset, destination) as output:
        images = candidates(dataset)
        if not images:
            raise ValueError("No unlabeled training images found.")
        generator = generator_factory()
        for path in images:
            with Image.open(path) as source:
                rgb = np.asarray(source.convert("RGB"))
            height, width = rgb.shape[:2]
            boxes = []
            for mask in generator.generate(rgb):
                candidate = proposal(mask, width, height)
                if candidate is not None:
                    boxes.append(candidate)
            record = {
                "source": path.relative_to(dataset).as_posix(),
                "width": width,
                "height": height,
                "variant": variant,
                "format": "normalized_center_xywh",
                "proposals": boxes,
            }
            (output / f"{path.name}.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    return len(images)


def build_generator(args):
    checkpoint = args.checkpoint or ROOT / "models" / CHECKPOINTS[args.variant]
    from segment_anything import SamAutomaticMaskGenerator

    model = load_sam(checkpoint, args.variant, args.device)
    return SamAutomaticMaskGenerator(
        model=model,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        output_mode="uncompressed_rle",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--variant", choices=CHECKPOINTS, default="vit_b")
    parser.add_argument("--checkpoint", type=Path, help="Trusted local SAM state dictionary")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--points-per-batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.points_per_side, args.points_per_batch) < 1:
        parser.error("Point counts must be positive.")
    try:
        count = export_proposals(
            args.dataset, args.destination, lambda: build_generator(args), args.variant
        )
    except (ImportError, OSError, RuntimeError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    print(
        f"Review proposals for {count} training images in {args.destination} before assigning labels."
    )


if __name__ == "__main__":
    main()
