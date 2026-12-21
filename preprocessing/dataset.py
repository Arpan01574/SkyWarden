"""Write each image and label pair once and retain its split and source provenance."""

import csv
import hashlib
import shutil
from pathlib import Path

if __package__:
    from .common import SPLITS, new_output, prepare_folders
else:
    from common import SPLITS, new_output, prepare_folders


def write_dataset(source, destination, examples):
    source = Path(source).resolve()
    seen_names = set()
    seen_images = {}
    counts = dict.fromkeys(SPLITS, 0)
    with new_output(source, destination) as output:
        prepare_folders(output)
        with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
            rows = csv.writer(manifest)
            rows.writerow(["source", "split", "image", "sha256"])
            for split, original, name, label in examples:
                stem = Path(name).stem
                key = split, stem.casefold()
                if key in seen_names:
                    raise ValueError(f"Duplicate output label for {original}")
                seen_names.add(key)
                image = output / split / "images" / name
                shutil.copyfile(original, image)
                with image.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if seen_images.setdefault(digest, split) != split:
                    raise ValueError(f"Identical image in multiple splits: {original}")
                (output / split / "labels" / f"{stem}.txt").write_text(label, encoding="utf-8")
                rows.writerow([original.relative_to(source).as_posix(), split, name, digest])
                counts[split] += 1
        if not all(counts.values()):
            raise ValueError(f"Every split needs at least one labeled image. Found {counts}")
    return counts
