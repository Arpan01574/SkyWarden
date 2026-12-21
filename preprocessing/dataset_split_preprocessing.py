"""Convert paired image/CSV files to a new YOLO dataset without modifying originals."""

import argparse
import csv
from pathlib import Path
import random

if __package__:
    from .common import IMAGE_TYPES, class_id, image_size
    from .dataset import write_dataset
else:
    from common import IMAGE_TYPES, class_id, image_size
    from dataset import write_dataset


def convert_csv_to_yolo(csv_path, img_width, img_height):
    lines = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream), 2):
            try:
                if (int(row["width"]), int(row["height"])) != (img_width, img_height):
                    raise ValueError("CSV dimensions disagree with image")
                category = class_id(row["class"] or "")
                x1, y1, x2, y2 = (float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                if not (0 <= x1 < x2 <= img_width and 0 <= y1 < y2 <= img_height):
                    raise ValueError("Invalid or out-of-bounds box")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{csv_path}, row {number}: {error}") from error
            values = ((x1 + x2) / (2 * img_width), (y1 + y2) / (2 * img_height),
                      (x2 - x1) / img_width, (y2 - y1) / img_height)
            lines.append(f"{category} " + " ".join(f"{v:.10g}" for v in values))
    if not lines:
        raise ValueError(f"No annotations in {csv_path}")
    return "\n".join(lines) + "\n"


def examples(source, seed):
    images, labels = {}, {}
    for path in sorted(source.iterdir()):
        ext = path.suffix.lower()
        if not path.is_file() or ext not in IMAGE_TYPES | {".csv"}:
            continue
        files = labels if ext == ".csv" else images
        key = path.stem.casefold()
        if key in files:
            raise ValueError(f"Duplicate input stem: {path.name}")
        files[key] = path
    if images.keys() != labels.keys():
        missing = sorted(images.keys() ^ labels.keys())
        raise ValueError(f"Unpaired images or annotations: {missing[:5]}")
    keys = sorted(images)
    if len(keys) < 3:
        raise ValueError("At least three labeled images are needed for three splits.")
    random.Random(seed).shuffle(keys)
    test_count = max(1, round(len(keys) * 0.1))
    val_count = max(1, round(len(keys) * 0.2))
    for index, key in enumerate(keys):
        if index < test_count:
            split = "test"
        elif index < test_count + val_count:
            split = "val"
        else:
            split = "train"
        image = images[key]
        label = convert_csv_to_yolo(labels[key], *image_size(image))
        yield split, image, image.name, label


def convert(source, destination, seed=42):
    source = Path(source).resolve()
    return write_dataset(source, destination, examples(source, seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(convert(args.source, args.destination, args.seed))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
