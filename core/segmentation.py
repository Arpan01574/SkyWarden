"""Shared SAM weight handling and box-prompted mask generation."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from zipfile import is_zipfile

import numpy as np
from PIL import Image, ImageChops

from data.common import file_sha256

from . import ROOT

CHECKPOINTS = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}
DEFAULT_SAM = ROOT / "models" / CHECKPOINTS["vit_b"]
BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything/"
BASE_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
_download_lock = Lock()


def verify_base(path):
    """Check a local copy of Meta's ViT-B checkpoint without loading the model."""
    if file_sha256(path) != BASE_SHA256:
        raise ValueError(
            f"SAM ViT-B checksum mismatch for {path}. Move the file aside and run "
            "python -m core.segmentation --download again."
        )


def fetch_base():
    """Download the official file if absent. Verify existing copies before reuse."""
    with _download_lock:
        if DEFAULT_SAM.exists():
            verify_base(DEFAULT_SAM)
        else:
            import torch

            DEFAULT_SAM.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                BASE_URL + DEFAULT_SAM.name,
                str(DEFAULT_SAM),
                hash_prefix=BASE_SHA256,
                progress=False,
            )
    return DEFAULT_SAM


def load_sam(checkpoint, variant, device):
    """Load a trusted local state dictionary on CPU before moving to the chosen device."""
    checkpoint = Path(checkpoint)
    if variant not in CHECKPOINTS:
        raise ValueError("Choose one of vit_b, vit_l or vit_h.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {variant} checkpoint: {checkpoint}")
    with checkpoint.open("rb") as stream:
        if stream.read(48).startswith(b"version https://git-lfs"):
            raise ValueError("Fetch the actual SAM weights before using this Git LFS pointer.")
    if checkpoint.resolve() == DEFAULT_SAM.resolve():
        verify_base(checkpoint)

    import torch
    from segment_anything import sam_model_registry

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or an available CUDA device.")
    model = sam_model_registry[variant](checkpoint=None)
    # File-backed tensors avoid keeping a second complete copy of the weights in RAM.
    state = torch.load(
        checkpoint, map_location="cpu", weights_only=True, mmap=is_zipfile(checkpoint)
    )
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if device == "cpu":
        from .sam_cpu import SequentialHeadAttention

        for block in model.image_encoder.blocks:
            if block.window_size == 0:
                block.attn = SequentialHeadAttention(block.attn)
    return model.eval().to(device)


@dataclass(frozen=True)
class Segment:
    mask: Image.Image
    predicted_iou: float
    pixels: int


def segment_boxes(image, boxes, model, *, allow_empty=False):
    """Encode once per photo. Prompts are XYXY pixels in this exact RGB image."""
    import torch
    from segment_anything import SamPredictor

    predictor = SamPredictor(model)
    segments = []
    with torch.inference_mode():
        predictor.set_image(np.array(image, dtype=np.uint8), image_format="RGB")
        for detection in boxes:
            prompt = np.asarray(detection.xyxy, dtype=np.float32)
            masks, quality, _ = predictor.predict(box=prompt, multimask_output=False)
            if masks.shape != (1, image.height, image.width) or not np.isfinite(quality[0]):
                raise ValueError("Unexpected SAM output shape or score.")
            pixels = int(np.count_nonzero(masks[0]))
            if not pixels and not allow_empty:
                raise ValueError("SAM returned an empty mask. No complete result is available.")
            segments.append(
                Segment(
                    Image.fromarray(masks[0]).convert("1"),
                    float(quality[0]),
                    pixels,
                )
            )
    return segments


def mask_union(size, segments):
    """Count overlapping pixels once, without rendering a color preview."""
    mask = None
    for item in segments:
        if item.mask.size != size:
            raise ValueError("Mask dimensions must match the photo.")
        layer = item.mask.convert("L")
        mask = layer if mask is None else ImageChops.lighter(mask, layer)
    return mask if mask is not None else Image.new("L", size)


def combine_masks(image, segments, boxes=None):
    """Return the visible union as a binary PNG-ready mask and a tinted preview."""
    if boxes is None:
        mask = mask_union(image.size, segments)
        tint = Image.blend(image, Image.new("RGB", image.size, "#00E3B1"), 0.45)
        return mask, Image.composite(tint, image, mask)

    from .render import ALLEGIANCE_COLORS

    # Render the red category last to match the banner's display priority.
    grouped = {"Friend": [], "Unknown": [], "Enemy": []}
    for item, box in zip(segments, boxes, strict=True):
        status = box.allegiance if box.allegiance in grouped else "Unknown"
        grouped[status].append(item)

    mask = Image.new("L", image.size)
    overlay = image.copy()
    for status, items in grouped.items():
        if not items:
            continue
        layer = mask_union(image.size, items)
        mask = ImageChops.lighter(mask, layer)
        accent = ALLEGIANCE_COLORS[status][1]
        alpha = 0.45 if status == "Enemy" else 0.40
        tint = Image.blend(image, Image.new("RGB", image.size, accent), alpha)
        overlay = Image.composite(tint, overlay, layer)
    return mask, overlay


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the official SAM ViT-B checkpoint.")
    parser.add_argument("--download", action="store_true", required=True)
    parser.parse_args()
    try:
        print(f"Verified SAM ViT-B at {fetch_base()}")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
