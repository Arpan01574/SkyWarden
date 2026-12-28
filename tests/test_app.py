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

from core import detector
from core.render import annotate, export_csv, export_png
from core.segmentation import Segment
from data.common import CLASS_NAMES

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
        with (
            patch.object(detector, "MAX_PIXELS", 50),
            self.assertRaisesRegex(ValueError, "Resize"),
        ):
            detector.read_image(BytesIO(blank()))
        with (
            patch.object(detector, "MAX_MB", 0),
            self.assertRaisesRegex(ValueError, "MB"),
        ):
            detector.read_image(BytesIO(blank()))
        for data in (b"broken", blank(fmt="GIF")):
            with self.assertRaises(ValueError):
                detector.read_image(BytesIO(data))


class StartupTests(unittest.TestCase):
    def test_imports_do_not_launch_servers_or_training(self):
        with patch("subprocess.call") as call, patch("webbrowser.open") as browser:
            for name in (
                "app",
                "interface.workspace",
                "evaluation.detection",
                "evaluation.masks",
                "core.segmentation",
                "core.train",
                "data.proposals",
                "data.crops",
                "data.frames",
            ):
                import_module(name)
            call.assert_not_called()
            browser.assert_not_called()

    def test_local_launcher_uses_project_config_and_forwards_flags(self):
        from app import launch

        with (
            patch("streamlit.runtime.scriptrunner.get_script_run_ctx", return_value=None),
            patch("sys.argv", ["app.py", "--server.headless=true"]),
            patch("subprocess.call", return_value=0) as run,
            self.assertRaises(SystemExit) as exit_status,
        ):
            launch()
        self.assertEqual(exit_status.exception.code, 0)
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["cwd"], ROOT)
        self.assertEqual(
            run.call_args.args[0][1:],
            ["-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless=true"],
        )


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

    def upload(self, app, name="f16.jpg"):
        payload = (ROOT / "samples" / name).read_bytes()
        app.file_uploader[0].set_value((name, payload, "image/jpeg")).run()
        self.assertFalse(app.exception)
        return app

    def test_empty_uploader_does_not_run_models(self):
        with (
            patch.object(detector, "predict") as predict,
            patch("interface.workspace.segment_photo") as segment,
        ):
            app = self.start()
            self.assertEqual(len(app.file_uploader), 1)
            self.assertFalse(app.pills)
            self.assertFalse(app.metric)
            self.assertFalse(app.expander)
            self.assertFalse(app.get("column"))
            self.assertFalse(app.get("download_button"))
            self.assertNotIn("prediction", app.session_state)
            predict.assert_not_called()
            segment.assert_not_called()

    def test_demo_link_opens_at_requested_time_and_returns_to_upload(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        app.query_params["demo"] = "81"
        with patch.object(detector, "predict") as predict:
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.get("video")[0].proto.start_time, 81)
            self.assertFalse(app.file_uploader)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertNotIn("demo", app.query_params)
            self.assertFalse(app.get("video"))
            self.assertEqual(len(app.file_uploader), 1)
            predict.assert_not_called()

    def test_demo_timestamp_falls_back_to_start(self):
        from interface.demo import start_time

        for value in ("", "-1", "1.5", "1:15", "108", "9" * 10000):
            self.assertEqual(start_time(value), 0)
        self.assertEqual(start_time("107"), 107)

    def test_clear_and_reupload_same_file(self):
        with patch.object(detector, "predict", return_value=[]) as predict:
            app = self.upload(self.start())
            app.file_uploader[0].set_value(None).run()
            self.assertNotIn("prediction", app.session_state)
            self.upload(app)
            self.assertEqual(predict.call_count, 2)

    def test_replacement_survives_empty_upload_event(self):
        first = detector.Detection("An72", 0.9, (2, 2, 90, 80))
        second = detector.Detection("U2", 0.8, (3, 4, 95, 85))
        with patch.object(detector, "predict", side_effect=[[first], [second]]):
            app = self.upload(self.start(), "be200.jpg")
            upload_id = app.file_uploader[0].id
            self.assertTrue(app.success)
            app.file_uploader[0].set_value(None).run()
            self.assertFalse(app.get("download_button"))
            self.assertFalse(app.success)
            # The browser sends the replacement to the original widget ID.
            self.assertEqual(app.file_uploader[0].id, upload_id)
            self.upload(app, "us2.jpg")
            self.assertIn("enemy aircraft detected", app.error[0].value.lower())
            self.assertEqual(app.session_state["prediction"][2], [second])

    def test_renaming_an_upload_preserves_the_result(self):
        box = detector.Detection("F16", 0.93, (4, 8, 53, 72))
        with patch.object(detector, "predict", return_value=[box]):
            app = self.start()
            for name in ("photo.png", "renamed.png"):
                with self.subTest(name=name):
                    app.file_uploader[0].set_value((name, blank(), "image/png")).run()
                    self.assertFalse(app.exception)
                    (result,) = app.get("progress")
                    self.assertIn(box.label, result.proto.text)
                    self.assertIn("Friend", result.proto.text)
                    self.assertIn("93.0%", result.proto.text)
                    self.assertIn("friendly", app.success[0].value.lower())
                    self.assertFalse(app.error)
                    self.assertEqual(app.session_state["prediction"][2], [box])

    def test_invalid_replacement_clears_the_previous_result(self):
        with patch.object(detector, "predict", return_value=[]):
            app = self.upload(self.start())
            self.assertIn("prediction", app.session_state)
            app.file_uploader[0].set_value(("broken.jpg", b"broken", "image/jpeg")).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            self.assertNotIn("prediction", app.session_state)
            self.assertNotIn("segments", app.session_state)
            self.assertFalse(app.get("download_button"))

    def test_shipped_model_and_cache(self):
        stat = WEIGHTS.stat()
        model, _ = detector.load_detector(WEIGHTS, stat.st_mtime_ns, stat.st_size)
        self.assertEqual(model.names, dict(enumerate(CLASS_NAMES)))
        self.assertEqual(model.task, "detect")
        self.assertIs(model, detector.load_detector(WEIGHTS, stat.st_mtime_ns, stat.st_size)[0])

    def test_uploaded_photo_reaches_segmentation_with_real_detector(self):
        # The test checkpoint path keeps SAM offline while YOLO runs on the shipped photo.
        app = self.upload(self.start())
        self.assertFalse(app.error)
        _, image, boxes = app.session_state["prediction"]
        self.assertEqual(image.mode, "RGB")
        self.assertTrue(boxes)
        self.assertEqual(boxes[0].label, "F16")
        self.assertEqual(boxes[0].allegiance, "Friend")
        self.assertIn("friendly", app.success[0].value.lower())
        self.assertIn("SAM weights missing", app.warning[0].value)
        self.assertEqual(len(app.get("download_button")), 2)

    def test_views_and_threshold_reuse_one_prediction(self):
        sample = detector.Detection("F16", 0.393, (12, 15, 102, 98))
        with patch.object(detector, "predict", return_value=[sample]) as predict:
            app = self.upload(self.start())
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
            self.upload(app, "us2.jpg")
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
            patch("interface.session.read_image", return_value=image),
            patch.object(detector, "predict", return_value=boxes) as predict,
            patch("interface.session.cached_sam", return_value=(object(), Lock())),
            patch("interface.session.segment_boxes", return_value=masks) as segment,
        ):
            app = self.upload(self.start())
            self.assertEqual(app.metric[0].value, "50.0%")
            app.segmented_control[0].set_value("Mask").run()
            app.slider[0].set_value(60).run()
            self.assertEqual(app.metric[0].value, "25.0%")
            self.assertEqual(len(app.get("download_button")), 3)
            app.slider[0].set_value(90).run()
            self.assertFalse(app.get("download_button"))
            app.slider[0].set_value(25).run()
            self.assertEqual(app.metric[0].value, "50.0%")
            self.assertEqual(len(app.get("download_button")), 3)
            app.file_uploader[0].set_value(None).run()
            self.assertNotIn("prediction", app.session_state)
            self.assertNotIn("segments", app.session_state)
            self.assertFalse(app.get("download_button"))
            self.assertFalse(app.exception)
            predict.assert_called_once()
            segment.assert_called_once()

    def test_corrupt_upload_then_valid_tiff(self):
        with patch.object(detector, "predict", return_value=[]):
            app = self.start()
            app.file_uploader[0].set_value(("bad.jpg", b"bad", "image/jpeg")).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            app.file_uploader[0].set_value(("ok.tiff", blank("I;16", "TIFF"), "image/tiff")).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("No aircraft detected", app.info[0].value)
            self.assertFalse(app.success)

    def test_missing_checkpoint(self):
        with patch.dict(os.environ, YOLO_MODEL_PATH=str(ROOT / "models/missing-test.pt")):
            app = self.upload(self.start())
            self.assertIn("missing", app.error[0].value.lower())
            self.assertFalse(app.table)

    def test_enemy_alert_and_filter_sync(self):
        boxes = [
            detector.Detection("F16", 0.80, (4, 8, 53, 72)),
            detector.Detection("Su57", 0.50, (60, 10, 120, 80)),
        ]
        self.assertEqual([b.allegiance for b in boxes], ["Friend", "Enemy"])
        with patch.object(detector, "predict", return_value=boxes):
            app = self.upload(self.start())
            self.assertIn("enemy aircraft detected", app.error[0].value.lower())
            self.assertFalse(app.success)
            app.slider[0].set_value(60).run()
            self.assertFalse(app.error)
            self.assertIn("friendly", app.success[0].value.lower())
            app.slider[0].set_value(90).run()
            self.assertFalse(app.error)
            self.assertFalse(app.success)
            self.assertIn("lower", app.info[0].value.lower())

    def test_unknown_allegiance_warning(self):
        box = detector.Detection("CustomJet", 0.72, (4, 8, 53, 72))
        self.assertEqual(box.allegiance, "Unknown")
        with patch.object(detector, "predict", return_value=[box]):
            app = self.upload(self.start())
            self.assertFalse(app.error)
            self.assertFalse(app.success)
            self.assertIn("unclassified", app.warning[0].value.lower())

    def test_exports_preserve_input(self):
        image = Image.new("RGB", (160, 120))
        boxes = [
            detector.Detection("F16", 0.52, (2, 4, 83, 93)),
            detector.Detection("Su57", 0.67, (90, 10, 150, 90)),
            detector.Detection("CustomJet", 0.31, (10, 95, 50, 118)),
        ]
        self.assertEqual(
            detector.summarize_allegiance(boxes),
            {"Friend": 1, "Enemy": 1, "Unknown": 1},
        )
        rendered = annotate(image, boxes)
        self.assertIsNone(image.getbbox())
        self.assertIsNotNone(rendered.getbbox())
        self.assertTrue(export_png(rendered).startswith(b"\x89PNG"))
        csv_text = export_csv(boxes, image.size)
        self.assertIn("id,type,allegiance,score,left,top,right,bottom,width_px,height_px", csv_text)
        self.assertIn("1,F16,Friend,0.52,2,4,83,93,160,120", csv_text)
        self.assertIn("2,Su57,Enemy,0.67,90,10,150,90,160,120", csv_text)
        self.assertIn("3,CustomJet,Unknown,0.31,10,95,50,118,160,120", csv_text)
