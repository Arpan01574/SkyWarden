"""File-contract tests with a stand-in generator. No model or SAM installation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from PIL import Image

from data.proposals import export_proposals, proposal


class ProposalTests(unittest.TestCase):
    def test_training_only_export(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "input"
            out = Path(folder) / "proposals"
            for split in ("train", "val", "test"):
                images = source / split / "images"
                images.mkdir(parents=True)
                Image.new("RGB", (80, 40)).save(images / "new.png")
            labels = source / "train/labels"
            labels.mkdir()
            label = labels / "existing.txt"
            label.write_bytes(b"")
            Image.new("RGB", (30, 30)).save(source / "train/images/existing.jpg")
            generator = Mock()
            generator.generate.return_value = [
                {"bbox": [10, 4, 40, 20], "predicted_iou": 0.95, "stability_score": 0.98}
            ]
            self.assertEqual(export_proposals(source, out, lambda: generator, "vit_b"), 1)
            generator.generate.assert_called_once()
            self.assertEqual(generator.generate.call_args.args[0].shape, (40, 80, 3))
            data = json.loads((out / "new.png.json").read_text())
            self.assertEqual(data["source"], "train/images/new.png")
            self.assertEqual(data["proposals"][0]["xywh"], [0.375, 0.35, 0.5, 0.5])
            self.assertEqual(label.read_bytes(), b"")
            self.assertFalse(list(out.rglob("*.txt")))
            with self.assertRaises(FileExistsError):
                export_proposals(source, out, lambda: generator, "vit_b")

    def test_unaligned_image_never_reaches_proposal_generator(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "input"
            out = Path(folder) / "proposals"
            images = source / "train/images"
            images.mkdir(parents=True)
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (80, 40)).save(images / "new.jpg", exif=exif)
            generator = Mock()
            with self.assertRaisesRegex(ValueError, "orientation"):
                export_proposals(source, out, lambda: generator, "vit_b")
            generator.generate.assert_not_called()
            self.assertFalse(out.exists())

    def test_invalid_mask(self):
        scores = {"predicted_iou": 0.9, "stability_score": 0.97}
        self.assertIsNone(proposal(dict(scores, bbox=[0, 0, 0, 5]), 10, 10))
        with self.assertRaises(ValueError):
            proposal(dict(scores, bbox=[0, 0, 1, float("nan")]), 10, 10)
