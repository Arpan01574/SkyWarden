"""Export unclassified SAM proposals for human review without touching YOLO labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .common import IMAGE_TYPES, new_output
else:
    from common import IMAGE_TYPES, new_output


def get_yolo_bbox(mask):
    """Return pixel center and size, including single-pixel masks."""
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    left, top, right, bottom = x.min(), y.min(), x.max() + 1, y.max() + 1
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def export_proposals(dataset, destination, predictor):
    dataset = Path(dataset).resolve()
    images = dataset / "train" / "images"
    labels = dataset / "train" / "labels"
    processed = 0
    with new_output(dataset, destination) as output:
        for path in sorted(images.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
                continue
            if (labels / f"{path.stem}.txt").exists():
                continue
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            height, width = rgb.shape[:2]
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(multimask_output=True)
            proposals = []
            for mask, score in zip(masks, scores, strict=True):
                box = get_yolo_bbox(mask)
                if box is not None:
                    normalized = np.asarray(box) / [width, height, width, height]
                    proposals.append({"xywh": normalized.tolist(), "mask_score": float(score)})
            record = {"source": path.relative_to(dataset).as_posix(), "proposals": proposals}
            (output / f"{path.name}.json").write_text(
                json.dumps(record, allow_nan=False, indent=2), encoding="utf-8"
            )
            processed += 1
        if not processed:
            raise ValueError("No unlabeled images found in train/images.")
    return processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local SAM ViT-H weights")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("Provide a local SAM ViT-H checkpoint.")
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        model = sam_model_registry["vit_h"](checkpoint=str(args.checkpoint))
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        count = export_proposals(args.dataset, args.destination, SamPredictor(model))
        print(f"Exported proposals for {count} training images. Review before labeling.")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
