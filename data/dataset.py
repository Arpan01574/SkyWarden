"""Write each image and label pair once and retain its split and source provenance."""

import csv
import math
import shutil
from pathlib import Path

import yaml

from .common import (
    CLASS_NAMES,
    IMAGE_TYPES,
    SPLITS,
    file_sha256,
    image_size,
    new_output,
    prepare_folders,
)


def _check_split(image, split, seen):
    digest = file_sha256(image)
    if seen.setdefault(digest, split) != split:
        raise ValueError(f"Identical image in multiple splits: {image}")
    return digest


def write_dataset(source, destination, examples, *, test_only=False):
    source = Path(source).resolve()
    seen_names = set()
    seen_images = {}
    counts = dict.fromkeys(("test",) if test_only else SPLITS, 0)
    with new_output(source, destination) as output:
        prepare_folders(output, counts)
        with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
            rows = csv.writer(manifest)
            rows.writerow(["source", "split", "image", "sha256"])
            for split, original, name, label in examples:
                if split not in counts or not name or Path(name).name != name:
                    raise ValueError(f"Invalid output path: {split}/{name}")
                stem = Path(name).stem
                key = split, stem.casefold()
                if key in seen_names:
                    raise ValueError(f"Duplicate output label for {original}")
                seen_names.add(key)
                image = output / split / "images" / name
                shutil.copyfile(original, image)
                digest = _check_split(image, split, seen_images)
                (output / split / "labels" / f"{stem}.txt").write_text(label, encoding="utf-8")
                rows.writerow([original.relative_to(source).as_posix(), split, name, digest])
                counts[split] += 1
        if not all(counts.values()):
            raise ValueError(f"Each requested split needs at least one image. Found {counts}")
    return counts


def read_boxes(path, *, allow_empty=False):
    if not path.is_file():
        raise ValueError(f"Missing label: {path}")
    rows = path.read_text(encoding="utf-8").splitlines()
    if not rows and not allow_empty:
        raise ValueError(f"Empty label: {path}")
    boxes = []
    for n, row in enumerate(rows, 1):
        try:
            category, *values = row.split()
            x, y, w, h = map(float, values)
            if not 0 <= int(category) < len(CLASS_NAMES):
                raise ValueError("Unknown class ID")
            for center, span in ((x, w), (y, h)):
                if not (
                    math.isfinite(center)
                    and 0 < span <= 1
                    and span / 2 - 1e-8 <= center <= 1 - span / 2 + 1e-8
                ):
                    raise ValueError("Invalid normalized box")
            boxes.append((int(category), x, y, w, h))
        except ValueError as exc:
            raise ValueError(f"{path}, line {n}: {exc}") from exc
    return boxes


def check_dataset(path, *, evaluation=False):
    """Require local converter paths and check labels and cross-split duplicates."""
    path = Path(path).resolve(strict=True)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("names") != CLASS_NAMES:
        raise ValueError("Expected the 77 classes in data/common.py order.")
    if set(config) != {"names", *SPLITS} or path.suffix != ".yaml":
        raise ValueError("Use the local dataset.yaml produced by a converter.")
    standalone = config["train"] is None and config["val"] is None
    if standalone and not evaluation:
        raise ValueError("A test-only dataset cannot be used for training.")
    seen = {}
    for split in ("test",) if standalone else SPLITS:
        if config[split] != f"{split}/images":
            raise ValueError(f"Expected {split}/images relative to dataset.yaml.")
        images = path.parent / split / "images"
        labels = images.parent / "labels"
        if any(folder.is_symlink() for folder in (images.parent, images, labels)):
            raise ValueError(f"Expected local image and label directories in {split}")
        if not images.is_dir() or not labels.is_dir():
            raise ValueError(f"Missing images or labels in {split}")
        entries = list(images.iterdir())
        if any(p.is_symlink() or not p.is_file() for p in entries):
            raise ValueError(f"Expected a flat directory of local images: {images}")
        files = [p for p in entries if p.suffix.lower() in IMAGE_TYPES]
        if len(files) != len(entries) or len({p.stem.casefold() for p in files}) != len(files):
            raise ValueError(f"Unexpected files or ambiguous image names in {images}")
        if not files:
            raise ValueError(f"No images in {images}")
        expected = {f"{image.stem}.txt" for image in files}
        for label in labels.iterdir():
            if label.suffix.lower() == ".txt" and (
                label.is_symlink() or not label.is_file() or label.name not in expected
            ):
                raise ValueError(f"Unexpected label without a matching local image: {label}")
        for image in files:
            read_boxes(labels / f"{image.stem}.txt", allow_empty=standalone)
            image_size(image)
            _check_split(image, split, seen)
    return path
