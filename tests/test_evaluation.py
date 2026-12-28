"""Exercise evaluation commands on tiny fixtures without evaluating model accuracy."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from core.detector import Detection
from core.segmentation import Segment
from data.dataset import check_dataset
from data.frames import convert
from evaluation import detection, masks


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.raw, self.masks = root / "raw", root / "references"
        self.raw.mkdir()
        self.masks.mkdir()
        self.checkpoint = root / "fixture.pt"
        self.checkpoint.write_bytes(b"placeholder")
        self.run = root / "run"
        self.data = root / "held-out" / "dataset.yaml"
        header = "width,height,class,xmin,ymin,xmax,ymax\n"
        for index, stem in enumerate(("aircraft", "background")):
            Image.new("RGB", (8, 4), (index, 40, 60)).save(self.raw / f"{stem}.png")
            mask = Image.new("L", (8, 4))
            annotation = ""
            if not index:
                mask.paste(255, (2, 0, 6, 4))
                annotation = "8,4,F16,2,0,6,4\n"
            mask.save(self.masks / f"{stem}.png")
            (self.raw / f"{stem}.csv").write_text(header + annotation, encoding="utf-8")
        convert(self.raw, self.data.parent, test_only=True)
        self.args = ["evaluate", "--data", str(self.data), "--output", str(self.run)]
        self.mask_args = [
            *self.args,
            "--masks",
            str(self.masks),
            "--checkpoint",
            str(self.checkpoint),
        ]

    def report(self):
        return json.loads((self.run / "metrics.json").read_text(encoding="utf-8"))

    def test_standalone_test_set_is_never_used_for_training(self):
        from ultralytics.data.utils import check_det_dataset

        with self.assertRaisesRegex(ValueError, "test-only"):
            check_dataset(self.data)
        with patch("ultralytics.data.utils.check_font"):
            config = check_det_dataset(self.data, autodownload=False, split="test")
        self.assertIsNone(config["train"])
        self.assertIsNone(config["val"])
        self.assertEqual(Path(config["test"]), self.data.parent / "test/images")
        self.assertEqual(len(list(Path(config["test"]).iterdir())), 2)

    @patch("evaluation.detection.detector_from")
    def test_detector_evaluation_selects_test_and_records_metrics(self, loader):
        result = SimpleNamespace(save_dir=self.run, results_dict={"fixture": 0.5})

        def validate(**options):
            self.assertEqual(options["split"], "test")
            self.assertEqual(Path(options["data"]), self.data)
            self.run.mkdir()
            return result

        loader.return_value.val.side_effect = validate
        with patch.object(sys, "argv", [*self.args, "--weights", str(self.checkpoint)]):
            detection.main()
        loader.assert_called_once_with(self.checkpoint)
        self.assertEqual(self.report()["metrics"], {"fixture": 0.5})

    @patch("evaluation.masks.load_sam")
    @patch("evaluation.masks.segment_boxes")
    def test_reference_prompts_and_exact_overlap(self, segment, load):
        mask = Image.new("1", (8, 4))
        mask.paste(255, (4, 0, 8, 4))
        segment.return_value = [Segment(mask, 0.9, 16)]
        with patch.object(sys, "argv", self.mask_args):
            masks.main()
        segment.assert_called_once()
        self.assertEqual(segment.call_args.args[1][0].xyxy, (2, 0, 6, 4))
        self.assertIs(segment.call_args.args[2], load.return_value)
        result = self.report()
        self.assertEqual(result["image_count"], 2)
        self.assertEqual(result["images_with_union"], 1)
        self.assertAlmostEqual(result["pixel_totals"]["iou"], 1 / 3)
        self.assertEqual(result["image_mean"]["dice"], 0.5)
        self.assertIsNone(result["images"][1]["iou"])

    @patch("evaluation.masks.load_sam")
    @patch("evaluation.masks.predict", return_value=[])
    @patch("evaluation.masks.segment_boxes")
    def test_missed_detection_counts_against_pipeline(self, segment, predict, _load):
        args = [*self.mask_args, "--prompts", "detector", "--weights", str(self.checkpoint)]
        with patch.object(sys, "argv", args):
            masks.main()
        self.assertEqual(predict.call_count, 2)
        segment.assert_not_called()
        self.assertEqual(self.report()["pixel_totals"]["fn"], 16)
        self.assertEqual(self.report()["image_mean"]["iou"], 0)

    @patch("evaluation.masks.load_sam")
    @patch("evaluation.masks.predict")
    @patch("evaluation.masks.segment_boxes")
    def test_detector_prompts_include_false_positives(self, segment, predict, _load):
        box = Detection("F16", 0.75, (2, 0, 6, 4))
        predict.return_value = [box]
        mask = Image.new("1", (8, 4))
        mask.paste(255, box.xyxy)
        segment.return_value = [Segment(mask, 0.8, 16)]
        args = [*self.mask_args, "--prompts", "detector", "--weights", str(self.checkpoint)]
        with patch.object(sys, "argv", args):
            masks.main()
        self.assertEqual(segment.call_count, 2)
        self.assertIs(segment.call_args.args[1][0], box)
        result = self.report()
        self.assertEqual(result["pixel_totals"]["fp"], 16)
        self.assertEqual(result["pixel_totals"]["iou"], 0.5)
        self.assertAlmostEqual(result["pixel_totals"]["dice"], 2 / 3)

    def test_duplicate_images_across_splits_are_rejected_before_evaluation(self):
        other = self.raw.parent / "split"
        for index in range(3):
            Image.new("RGB", (8, 4), (index, 30, 20)).save(self.raw / f"copy{index}.png")
            (self.raw / f"copy{index}.csv").write_bytes((self.raw / "aircraft.csv").read_bytes())
        (self.raw / "background.csv").write_bytes((self.raw / "aircraft.csv").read_bytes())
        convert(self.raw, other)
        train = next((other / "train/images").iterdir())
        test = next((other / "test/images").iterdir())
        test.write_bytes(train.read_bytes())
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            check_dataset(other / "dataset.yaml", evaluation=True)

    def test_mirrored_reference_cannot_be_used_with_unmirrored_photo(self):
        mask = self.masks / "aircraft.png"
        exif = Image.Exif()
        exif[274] = 2
        Image.new("L", (8, 4), 255).save(mask, exif=exif)
        with self.assertRaisesRegex(ValueError, "aligned"):
            masks.read_pair(self.data.parent / "test/images/aircraft.png", mask)

    @patch("evaluation.masks.load_sam")
    def test_unpaired_or_invalid_reference_cannot_produce_a_report(self, _load):
        mask = self.masks / "aircraft.png"
        mask.unlink()
        args = SimpleNamespace(
            data=self.data,
            output=self.run,
            masks=self.masks,
            checkpoint=self.checkpoint,
            variant="vit_b",
            prompts="labels",
            weights=None,
            device="cpu",
        )
        with self.assertRaisesRegex(ValueError, "one reference"):
            masks.evaluate(args)
        for size, value in [((4, 8), 255), ((8, 4), 120), ((8, 4), 0)]:
            Image.new("L", size, value).save(mask)
            with self.assertRaises(ValueError):
                masks.evaluate(args)
            self.assertFalse(self.run.exists())
