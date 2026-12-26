"""Local detector loading shared by the app and command-line experiments."""

import os
from pathlib import Path

from .data.common import CLASS_NAMES


def detector_from(weights):
    weights = Path(weights).resolve(strict=True)
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise ValueError("Expected a local .pt checkpoint.")
    with weights.open("rb") as stream:
        if stream.read(48).startswith(b"version https://git-lfs"):
            raise ValueError("A Git LFS pointer is not a detector. Fetch the model file.")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    detector = YOLO(str(weights))
    if detector.task != "detect" or detector.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("Expected a SkyWarden detector with the 77 ordered class names.")
    return detector
