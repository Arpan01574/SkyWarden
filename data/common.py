"""Shared label order, file checks and safe publication of derived datasets."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL.Image import DecompressionBombError
from PIL.Image import open as open_image

CLASS_NAMES = [
    "A10",
    "A400M",
    "AG600",
    "AH64",
    "AV8B",
    "An124",
    "An22",
    "An225",
    "An72",
    "B1",
    "B2",
    "B21",
    "B52",
    "Be200",
    "C130",
    "C17",
    "C2",
    "C390",
    "C5",
    "CH47",
    "CL415",
    "E2",
    "E7",
    "EF2000",
    "F117",
    "F14",
    "F15",
    "F16",
    "F18",
    "F22",
    "F35",
    "F4",
    "H6",
    "J10",
    "J20",
    "J35",
    "JAS39",
    "JF17",
    "JH7",
    "KAAN",
    "KC135",
    "KF21",
    "KJ600",
    "Ka27",
    "Ka52",
    "MQ9",
    "Mi24",
    "Mi26",
    "Mi28",
    "Mi8",
    "Mig29",
    "Mig31",
    "Mirage2000",
    "P3",
    "RQ4",
    "Rafale",
    "SR71",
    "Su24",
    "Su25",
    "Su34",
    "Su57",
    "TB001",
    "TB2",
    "Tornado",
    "Tu160",
    "Tu22M",
    "Tu95",
    "U2",
    "UH60",
    "US2",
    "V22",
    "Vulcan",
    "WZ7",
    "XB70",
    "Y20",
    "YF23",
    "Z19",
]
CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Display categories for the 77 checkpoint labels. FA18 is an alias for F18.
FRIEND_CLASSES = (
    "A10",
    "AG600",
    "AV8B",
    "An124",
    "An22",
    "An225",
    "An72",
    "B1",
    "B2",
    "B21",
    "B52",
    "Be200",
    "C130",
    "C17",
    "C2",
    "C390",
    "C5",
    "E7",
    "EF2000",
    "F117",
    "F14",
    "F15",
    "F16",
    "F18",
    "F22",
    "F35",
    "F4",
    "Mi28",
    "Mi8",
    "TB001",
    "TB2",
    "Tornado",
    "Tu160",
    "Tu22M",
    "Tu95",
    "UH60",
    "US2",
    "Vulcan",
    "WZ7",
    "Y20",
    "YF23",
    "Z19",
)
ENEMY_CLASSES = (
    "A400M",
    "AH64",
    "CH47",
    "CL415",
    "E2",
    "H6",
    "J10",
    "J20",
    "J35",
    "JAS39",
    "JF17",
    "JH7",
    "KAAN",
    "KC135",
    "KF21",
    "KJ600",
    "Ka27",
    "Ka52",
    "MQ9",
    "Mi24",
    "Mi26",
    "Mig29",
    "Mig31",
    "Mirage2000",
    "P3",
    "RQ4",
    "Rafale",
    "SR71",
    "Su24",
    "Su25",
    "Su34",
    "Su57",
    "U2",
    "V22",
    "XB70",
)
ALLEGIANCE_MAP = dict.fromkeys(FRIEND_CLASSES, "Friend") | dict.fromkeys(ENEMY_CLASSES, "Enemy")

SPLITS = ("train", "val", "test")
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def normalize_class_name(name):
    name = name.strip()
    if name == "FA18":
        return "F18"
    return name


def class_id(name):
    name = normalize_class_name(name)
    if name not in CLASS_MAP:
        raise ValueError(f"Unknown aircraft type {name!r}")
    return CLASS_MAP[name]


def allegiance(name):
    """Classify a detected aircraft type as 'Friend', 'Enemy' or 'Unknown'."""
    if not isinstance(name, str):
        return "Unknown"
    return ALLEGIANCE_MAP.get(normalize_class_name(name), "Unknown")


def file_sha256(path):
    """Hash the file bytes without loading a whole checkpoint into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def dataset_image(path):
    """Use the same pixel coordinates for annotations, proposals and evaluation."""
    try:
        with open_image(path, formats=("JPEG", "PNG")) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Bake orientation into the photo and its labels first: {path}")
            yield image
    except (OSError, SyntaxError, ImportError, DecompressionBombError) as error:
        raise ValueError(f"Cannot decode dataset image: {path}") from error


def image_size(path):
    with dataset_image(path) as image:
        image.load()
        return image.size


@contextmanager
def new_output(source, destination):
    """Reject overlapping paths. Only publish complete output, never overwrite a run."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Use separate, non-overlapping input and output directories.")
    if destination.exists():
        raise FileExistsError(f"Output already exists. Choose a new directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


def prepare_folders(output, splits=SPLITS):
    for split in splits:
        for folder in ("images", "labels"):
            (output / split / folder).mkdir(parents=True)
    # Ultralytics requires train and val keys even for a standalone test set.
    config = {split: f"{split}/images" if split in splits else None for split in SPLITS}
    config["names"] = CLASS_NAMES
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
