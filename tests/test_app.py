"""Offline UI checks using the shipped detector and ordinary image fixtures."""

from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

import detector
from preprocessing.common import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/best.pt"


def blank(mode="RGB", fmt="PNG"):
    data = BytesIO()
    Image.new(mode, (160, 120)).save(data, format=fmt)
    return data.getvalue()


class ImageTests(unittest.TestCase):
    def test_normalize_accepted_formats(self):
        for mode, fmt in [("I;16", "TIFF"), ("CMYK", "JPEG"), ("L", "PNG"),
                          ("RGBA", "PNG"), ("P", "PNG"), ("RGB", "BMP")]:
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
            import app
            from training import Full_Frame_Train, crop_classification_train, full_frame_freeze_train
            from preprocessing import SAM_Bounding_Box, crop_preprocessing, dataset_split_preprocessing
            call.assert_not_called()
            browser.assert_not_called()


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        env = patch.dict(os.environ, YOLO_CONFIG_DIR=folder.name, YOLO_OFFLINE="true",
                         YOLO_AUTOINSTALL="false", YOLO_MODEL_PATH=str(WEIGHTS),
                         OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        env.start()
        cls.addClassCleanup(env.stop)
        cls.addClassCleanup(detector.load_detector.clear)

    def start(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        return app

    def test_shipped_model_and_cache(self):
        stat = WEIGHTS.stat()
        model, lock = detector.load_detector(WEIGHTS, stat.st_mtime_ns, stat.st_size)
        self.assertEqual(model.names, dict(enumerate(CLASS_NAMES)))
        self.assertEqual(model.task, "detect")
        self.assertIs(model, detector.load_detector(WEIGHTS, stat.st_mtime_ns, stat.st_size)[0])

    def test_real_sample_and_blank_image(self):
        app = self.start()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("image")), 1)
        self.assertIn("F16", app.table[0].value["Predicted type"].tolist())
        app.file_uploader[0].set_value(("blank.png", blank(), "image/png")).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.table)
        self.assertFalse(app.success)
        self.assertIn("No aircraft detected", app.info[0].value)

    def test_corrupt_input_and_valid_tiff_recovery(self):
        app = self.start()
        app.file_uploader[0].set_value(("bad.jpg", b"bad", "image/jpeg")).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        app.file_uploader[0].set_value(("ok.tiff", blank("I;16", "TIFF"), "image/tiff")).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("image")), 1)

    def test_missing_checkpoint(self):
        with patch.dict(os.environ, YOLO_MODEL_PATH=str(ROOT / "models/missing-test.pt")):
            app = self.start()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("missing", app.error[0].value)
            self.assertFalse(app.table)
