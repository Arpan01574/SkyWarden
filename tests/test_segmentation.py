"""Regression checks for mask coordinates, overlap and exports without a checkpoint."""

import csv
import hashlib
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from core import segmentation
from core.detector import Detection
from core.render import export_csv, export_png
from core.segmentation import Segment, combine_masks, mask_union, segment_boxes


class SegmentationTests(unittest.TestCase):
    def test_cpu_global_attention_matches_sam(self):
        import torch
        from segment_anything.modeling.image_encoder import Attention

        from core.sam_cpu import SequentialHeadAttention

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(42)
            native = Attention(
                dim=32, num_heads=4, qkv_bias=True, use_rel_pos=True, input_size=(4, 5)
            )
            native.rel_pos_h.normal_()
            native.rel_pos_w.normal_()
            compact = SequentialHeadAttention(native)
            self.assertEqual(native.state_dict().keys(), compact.state_dict().keys())
            image = torch.randn(2, 4, 5, 32)
            torch.testing.assert_close(compact(image), native(image))

    def test_reuse_only_verified_base_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sam.pth"
            data = b"fixture checkpoint"
            path.write_bytes(data)
            with (
                patch.object(segmentation, "DEFAULT_SAM", path),
                patch.object(segmentation, "BASE_SHA256", hashlib.sha256(data).hexdigest()),
                patch("torch.hub.download_url_to_file") as download,
            ):
                self.assertEqual(segmentation.fetch_base(), path)
                path.write_bytes(data[:4])
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    segmentation.fetch_base()
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    segmentation.load_sam(path, "vit_b", "cpu")
                self.assertEqual(path.read_bytes(), data[:4])
                download.assert_not_called()

    def setUp(self):
        self.image = Image.new("RGB", (16, 10), (12, 50, 91))
        self.boxes = [
            Detection("F16", 0.76, (1, 2, 7, 6)),
            Detection("An72", 0.47, (5, 2, 9, 6)),
        ]

    def test_mask_union_handles_empty_input_and_rejects_wrong_dimensions(self):
        self.assertIsNone(mask_union(self.image.size, []).getbbox())
        wrong = Segment(Image.new("1", (10, 16)), 0.7, 0)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            mask_union(self.image.size, [wrong])

    def test_csv_rejects_missing_or_extra_masks(self):
        item = Segment(Image.new("1", self.image.size), 0.7, 0)
        for count in (1, 3):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "one mask"):
                export_csv(self.boxes, self.image.size, [item] * count)

    @patch("segment_anything.SamPredictor")
    def test_same_image_prompts_and_union(self, predictor):
        masks = np.zeros((2, 1, 10, 16), dtype=bool)
        masks[0, 0, 2:6, 1:7] = True
        masks[1, 0, 2:6, 5:9] = True
        api = predictor.return_value
        api.predict.side_effect = [(mask, [0.91], None) for mask in masks]
        items = segment_boxes(self.image, self.boxes, object())
        api.set_image.assert_called_once()
        np.testing.assert_array_equal(api.set_image.call_args.args[0], np.asarray(self.image))
        self.assertEqual(api.set_image.call_args.kwargs["image_format"], "RGB")
        for call, box in zip(api.predict.call_args_list, self.boxes, strict=True):
            np.testing.assert_array_equal(call.kwargs["box"], box.xyxy)
            self.assertFalse(call.kwargs["multimask_output"])

        binary, overlay = combine_masks(self.image, items)
        self.assertEqual(binary.histogram()[255], 32)
        self.assertEqual(overlay.getpixel((0, 0)), self.image.getpixel((0, 0)))
        self.assertNotEqual(overlay.getpixel((4, 4)), self.image.getpixel((4, 4)))
        with Image.open(BytesIO(export_png(binary))) as saved:
            self.assertEqual(saved.size, self.image.size)
            self.assertEqual(saved.histogram()[255], 32)
        rows = list(csv.DictReader(StringIO(export_csv(self.boxes, self.image.size, items))))
        self.assertEqual([row["mask_pixels"] for row in rows], ["24", "16"])
        self.assertEqual([row["allegiance"] for row in rows], ["Friend", "Friend"])
        self.assertEqual(rows[0]["sam_predicted_iou"], "0.91")
        first, _ = combine_masks(self.image, items[:1])
        self.assertEqual(first.histogram()[255], 24)

    @patch("segment_anything.SamPredictor")
    def test_allegiance_tints_and_enemy_priority(self, predictor):
        boxes = [
            Detection("F16", 0.82, (1, 2, 7, 6)),
            Detection("Su57", 0.64, (5, 2, 9, 6)),
        ]
        masks = np.zeros((2, 1, 10, 16), dtype=bool)
        masks[0, 0, 2:6, 1:7] = True
        masks[1, 0, 2:6, 5:9] = True
        predictor.return_value.predict.side_effect = [(mask, [0.9], None) for mask in masks]
        items = segment_boxes(self.image, boxes, object())

        binary, overlay = combine_masks(self.image, items, boxes)
        self.assertEqual(binary, mask_union(self.image.size, items))
        self.assertEqual(binary.histogram()[255], 32)
        self.assertEqual(overlay.getpixel((0, 0)), self.image.getpixel((0, 0)))
        friend_px = overlay.getpixel((2, 4))
        overlap_px = overlay.getpixel((6, 4))
        enemy_px = overlay.getpixel((8, 4))
        self.assertGreater(friend_px[1], friend_px[0])
        self.assertGreater(overlap_px[0], overlap_px[1])
        self.assertGreater(enemy_px[0], enemy_px[1])
        with self.assertRaises(ValueError):
            combine_masks(self.image, items, boxes[:1])
        rows = list(csv.DictReader(StringIO(export_csv(boxes, self.image.size, items))))
        self.assertEqual([row["allegiance"] for row in rows], ["Friend", "Enemy"])

    @patch("segment_anything.SamPredictor")
    def test_incomplete_masks_stop_segmentation(self, predictor):
        for shape in [(1, 10, 16), (1, 16, 10)]:
            with self.subTest(shape=shape):
                predictor.return_value.predict.return_value = np.zeros(shape, bool), [0.4], None
                with self.assertRaises(ValueError):
                    segment_boxes(self.image, self.boxes, object())
