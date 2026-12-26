"""SkyWarden aircraft detection, segmentation and dataset tools."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "best.pt"
