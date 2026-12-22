"""Evaluate a selected checkpoint on a separately documented test split."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from core import CHECKPOINT
from core.train import add_run_options, run_paths
from core.weights import detector_from


def evaluate(args):
    data, output = run_paths(args, evaluation=True)
    model = detector_from(args.weights)
    report = model.val(
        data=str(data),
        split="test",
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(output.parent),
        name=output.name,
        plots=True,
        exist_ok=False,
    )
    with args.weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    record = {
        "split": "test",
        "weights_sha256": digest,
        "image_size": args.imgsz,
        "metrics": {name: float(value) for name, value in report.results_dict.items()},
    }
    destination = Path(report.save_dir) / "metrics.json"
    destination.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Test metrics written to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--weights", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
