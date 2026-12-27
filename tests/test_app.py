"""Offline UI checks using the shipped detector and ordinary image fixtures."""

import os
import unittest
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from skywarden import detector
from skywarden.data.common import CLASS_NAMES
from skywarden.render import annotate, export_csv, export_png
from skywarden.segmentation import Segment

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/best.pt"


def blank(mode="RGB", fmt="PNG"):
    data = BytesIO()
    Image.new(mode, (160, 120)).save(data, format=fmt)
    return data.getvalue()


class ImageTests(unittest.TestCase):
    def test_normalize_accepted_formats(self):
        for mode, fmt in [
            ("I;16", "TIFF"),
            ("CMYK", "JPEG"),
            ("L", "PNG"),
            ("RGBA", "PNG"),
            ("P", "PNG"),
            ("RGB", "BMP"),
        ]:
            with self.subTest(mode=mode):
                rgb = detector.read_image(BytesIO(blank(mode, fmt)))
                self.assertEqual(rgb.mode, "RGB")
                self.assertEqual(rgb.size, (160, 120))

    def test_limits_and_invalid_content(self):
        with patch.object(detector, "MAX_PIXELS", 50), self.assertRaisesRegex(ValueError, "Resize"):
            detector.read_image(BytesIO(blank()))
        with patch.object(detector, "MAX_MB", 0), self.assertRaisesRegex(ValueError, "MB"):
            detector.read_image(BytesIO(blank()))
        for data in (b"broken", blank(fmt="GIF")):
            with self.assertRaises(ValueError):
                detector.read_image(BytesIO(data))

    def test_imports_do_not_launch_servers_or_training(self):
        with patch("subprocess.call") as call, patch("webbrowser.open") as browser:
            for name in (
                "app",
                "skywarden.evaluate",
                "skywarden.train",
                "skywarden.data.crops",
                "skywarden.data.frames",
            ):
                import_module(name)
            call.assert_not_called()
            browser.assert_not_called()


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        env = patch.dict(
            os.environ,
            YOLO_CONFIG_DIR=folder.name,
            YOLO_OFFLINE="true",
            YOLO_AUTOINSTALL="false",
            YOLO_MODEL_PATH=str(WEIGHTS),
            SAM_CHECKPOINT=str(Path(folder.name) / "missing.pth"),
            SAM_VARIANT="vit_b",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(detector.load_detector.clear)

    def start(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        return app

    def test_shipped_model_and_cache(self):
        stat = WEIGHTS.stat()
        model, _ = detector.load_detector(WEIGHTS, stat.st_mtime_ns, stat.st_size)
        self.assertEqual(model.names, dict(enumerate(CLASS_NAMES)))
        self.assertEqual(model.task, "detect")
        self.assertIs(model, detector.load_detector(WEIGHTS, stat.st_mtime_ns, stat.st_size)[0])

    def test_default_photo_reaches_segmentation_with_real_detector(self):
        # The test checkpoint path keeps SAM offline while YOLO runs on the shipped photo.
        app = self.start()
        self.assertFalse(app.error)
        _, image, boxes = app.session_state["prediction"]
        self.assertEqual(image.mode, "RGB")
        self.assertTrue(boxes)
        self.assertEqual(boxes[0].label, "F16")
        self.assertIn("SAM weights missing", app.warning[0].value)
        self.assertEqual(len(app.get("download_button")), 2)

    def test_views_and_threshold_reuse_one_prediction(self):
        sample = detector.Detection("F16", 0.393, (12, 15, 102, 98))
        with patch.object(detector, "predict", return_value=[sample]) as predict:
            app = self.start()
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("download_button")), 2)
            app.segmented_control[0].set_value("Compare").run()
            self.assertEqual(len(app.get("image")), 2)
            app.slider[0].set_value(60).run()
            self.assertIn("Lower", app.info[0].value)
            self.assertFalse(app.get("download_button"))
            app.slider[0].set_value(25).run()
            self.assertEqual(len(app.get("download_button")), 2)
            predict.assert_called_once()
            app.pills[0].set_value("Flyover").run()
            self.assertEqual(predict.call_count, 2)
            self.assertFalse(app.exception)

    def test_score_filter_keeps_masks_and_exports_in_sync(self):
        image = Image.new("RGB", (20, 10))
        boxes = [
            detector.Detection("F16", 0.8, (0, 0, 5, 10)),
            detector.Detection("An72", 0.4, (10, 0, 15, 10)),
        ]
        masks = []
        for box in boxes:
            mask = Image.new("1", image.size)
            mask.paste(255, box.xyxy)
            masks.append(Segment(mask, 0.9, 50))

        checkpoint = Path(os.environ["SAM_CHECKPOINT"]).with_name("fixture.pth")
        checkpoint.touch()
        with (
            patch.dict(os.environ, SAM_CHECKPOINT=str(checkpoint)),
            patch("skywarden.ui.session.read_image", return_value=image),
            patch.object(detector, "predict", return_value=boxes) as predict,
            patch("skywarden.ui.session.cached_sam", return_value=(object(), Lock())),
            patch("skywarden.ui.session.segment_boxes", return_value=masks) as segment,
        ):
            app = self.start()
            self.assertEqual(app.metric[0].value, "50.0%")
            app.segmented_control[0].set_value("Mask").run()
            app.slider[0].set_value(60).run()
            self.assertEqual(app.metric[0].value, "25.0%")
            self.assertEqual(len(app.get("download_button")), 3)
            app.slider[0].set_value(90).run()
            self.assertFalse(app.get("download_button"))
            app.slider[0].set_value(25).run()
            self.assertEqual(app.metric[0].value, "50.0%")
            self.assertFalse(app.exception)
            predict.assert_called_once()
            segment.assert_called_once()

    def test_corrupt_upload_then_valid_tiff(self):
        with patch.object(detector, "predict", return_value=[]):
            app = self.start()
            app.pills[0].set_value("Upload photo").run()
            app.file_uploader[0].set_value(("bad.jpg", b"bad", "image/jpeg")).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            app.file_uploader[0].set_value(("ok.tiff", blank("I;16", "TIFF"), "image/tiff")).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("No aircraft detected", app.info[0].value)

    def test_missing_checkpoint(self):
        with patch.dict(os.environ, YOLO_MODEL_PATH=str(ROOT / "models/missing-test.pt")):
            app = self.start()
            self.assertIn("missing", app.error[0].value.lower())
            self.assertFalse(app.table)

    def test_exports_preserve_input(self):
        image = Image.new("RGB", (160, 120))
        boxes = [detector.Detection("F16", 0.52, (2, 4, 83, 93))]
        rendered = annotate(image, boxes)
        self.assertIsNone(image.getbbox())
        self.assertIsNotNone(rendered.getbbox())
        self.assertTrue(export_png(rendered).startswith(b"\x89PNG"))
        self.assertIn("1,F16,0.52,2,4,83,93,160,120", export_csv(boxes, image.size))
