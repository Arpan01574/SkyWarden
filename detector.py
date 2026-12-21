"""Image validation and cached inference for the SkyWarden demonstration."""

import logging
import os
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values
import numpy as np
from PIL import Image, ImageOps
from PIL.Image import open as open_image  # Keep Pillow's decoder before YOLO patches Image.open.
import streamlit as st

from preprocessing.common import CLASS_NAMES

ROOT = Path(__file__).resolve().parent
MAX_MB = 20
MAX_PIXELS = 20_000_000
CONFIDENCE = 0.25
LOG = logging.getLogger(__name__)


def model_path():
    value = os.getenv("YOLO_MODEL_PATH") or dotenv_values(ROOT / ".env").get("YOLO_MODEL_PATH")
    return (ROOT / (value or "models/best.pt")).resolve()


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
        raise ValueError("Cannot open this file. Choose a valid JPEG, PNG, BMP or TIFF image.") from error


@st.cache_resource(max_entries=1, show_spinner="Loading the aircraft model…")
def load_detector(path, modified_ns, size):
    """Cache by path and file metadata. Serialize access to the mutable YOLO predictor."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    model = YOLO(str(path))
    if model.task != "detect" or model.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("Expected the SkyWarden 77-class detector.")
    return model, Lock()


def detect(image):
    path = model_path()
    stats = path.stat()
    if not path.is_file() or path.suffix.lower() != ".pt":
        raise ValueError("Expected a local .pt file.")
    model, lock = load_detector(path, stats.st_mtime_ns, stats.st_size)
    with lock:
        result = model.predict(image, conf=CONFIDENCE, verbose=False, save=False)[0]
        rows = [{"Predicted type": result.names[int(box.cls.item())],
                 "Model score": f"{box.conf.item():.1%}"} for box in result.boxes]
        annotated = Image.fromarray(result.plot()[:, :, ::-1]) if rows else image
    return annotated, rows
