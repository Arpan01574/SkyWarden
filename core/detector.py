"""Image validation and cached inference for the SkyWarden demonstration."""

import logging
import os
from dataclasses import dataclass
from threading import Lock

import numpy as np
import streamlit as st
from dotenv import dotenv_values
from PIL import Image, ImageOps
from PIL.Image import (
    open as open_image,  # Keep Pillow's decoder before YOLO patches Image.open.
)

from data.common import allegiance as classify_allegiance

from . import CHECKPOINT, ROOT
from .weights import detector_from

MAX_MB = 20
MAX_PIXELS = 20_000_000
MIN_SCORE = 0.25
LOG = logging.getLogger(__name__)


def setting(name, default):
    return os.getenv(name) or dotenv_values(ROOT / ".env").get(name) or default


def model_path():
    return (ROOT / setting("YOLO_MODEL_PATH", CHECKPOINT)).resolve()


def read_image(stream):
    """Validate the decoded format and dimensions before allocating an RGB image."""
    stream.seek(0, 2)
    if stream.tell() > MAX_MB * 1024**2:
        raise ValueError(f"Choose an image up to {MAX_MB} MB.")
    stream.seek(0)
    try:
        image = open_image(stream, formats=("JPEG", "PNG", "BMP", "TIFF"))
        with image:
            if image.width * image.height > MAX_PIXELS or max(image.size) > 8192:
                raise ValueError("Resize to at most 20 megapixels and 8,192 pixels per side.")
            image = ImageOps.exif_transpose(image)
            if image.mode.startswith("I;16"):
                image = Image.fromarray((np.asarray(image) / 257).round().astype("uint8"))
            image.thumbnail((2048, 2048))
            return image.convert("RGB")
    except (OSError, SyntaxError, ImportError, Image.DecompressionBombError) as error:
        raise ValueError(
            "Cannot open this file. Choose a valid JPEG, PNG, BMP or TIFF image."
        ) from error


@st.cache_resource(max_entries=1, show_spinner="Loading the aircraft model…")
def load_detector(path, modified_ns, size):
    """Cache by path and file metadata. Serialize access to the mutable YOLO predictor."""
    return detector_from(path), Lock()


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    xyxy: tuple[int, int, int, int]
    allegiance: str = ""

    def __post_init__(self):
        if not self.allegiance:
            object.__setattr__(self, "allegiance", classify_allegiance(self.label))


def summarize_allegiance(boxes):
    """Count Friend, Enemy and Unknown detections."""
    counts = {"Friend": 0, "Enemy": 0, "Unknown": 0}
    for box in boxes:
        status = box.allegiance if box.allegiance in counts else "Unknown"
        counts[status] += 1
    return counts


def predict(image, path, modified_ns, size):
    model, lock = load_detector(path, modified_ns, size)
    with lock:
        result = model.predict(image, conf=MIN_SCORE, verbose=False, save=False)[0]
        boxes = []
        for box in result.boxes:
            label_id = int(box.cls.item())
            label = result.names.get(label_id, "Unknown")
            boxes.append(
                Detection(
                    label,
                    float(box.conf.item()),
                    tuple(round(v) for v in box.xyxy[0].tolist()),
                    classify_allegiance(label),
                )
            )
    return sorted(
        (b for b in boxes if b.xyxy[0] < b.xyxy[2] and b.xyxy[1] < b.xyxy[3]),
        key=lambda item: item.score,
        reverse=True,
    )
