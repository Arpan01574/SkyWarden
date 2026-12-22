"""Shared model paths and processing code for SkyWarden."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "models" / "best.pt"
