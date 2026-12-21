"""Copy pre-split class folders into a fresh YOLO dataset with full-image boxes."""

import argparse
from pathlib import Path

if __package__:
    from .common import IMAGE_TYPES, SPLITS, class_id, image_size
    from .dataset import write_dataset
else:
    from common import IMAGE_TYPES, SPLITS, class_id, image_size
    from dataset import write_dataset


def examples(source):
    for split in SPLITS:
        for folder in sorted((source / split).iterdir()):
            if not folder.is_dir():
                continue
            category = class_id(folder.name)
            for image in sorted(folder.iterdir()):
                if image.is_file() and image.suffix.lower() in IMAGE_TYPES:
                    image_size(image)
                    yield split, image, f"{folder.name}__{image.name}", f"{category} 0.5 0.5 1 1\n"


def convert(source, destination):
    source = Path(source).resolve()
    return write_dataset(source, destination, examples(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        print(convert(args.source, args.destination))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
