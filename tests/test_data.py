"""Regression checks for the original data loss and label corruption failures."""

import csv
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image

from data import crops as crop
from data import frames
from data.common import (
    ALLEGIANCE_MAP,
    CLASS_NAMES,
    ENEMY_CLASSES,
    FRIEND_CLASSES,
    allegiance,
    class_id,
    normalize_class_name,
)
from data.dataset import check_dataset


def snapshot(directory):
    return {
        p.relative_to(directory): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "dataset"

    def pairs(self, count=20):
        for i in range(count):
            Image.new("RGB", (100, 80), (i, 30, 150)).save(self.source / f"{i}.png")
            (self.source / f"{i}.csv").write_text(
                f"filename,width,height,class,xmin,ymin,xmax,ymax\n{i}.png,100,80,F16,0,8,100,72\n"
            )

    def test_full_conversion_repeatability_and_preservation(self):
        self.pairs()
        before = snapshot(self.source)
        counts = frames.convert(self.source, self.output)
        self.assertEqual(counts, {"train": 14, "val": 4, "test": 2})
        self.assertEqual(before, snapshot(self.source))
        check_dataset(self.output / "dataset.yaml")
        labels = list(self.output.glob("*/labels/*.txt"))
        self.assertEqual(len(labels), 20)
        self.assertTrue(all(p.read_text().strip() == "27 0.5 0.5 1 0.8" for p in labels))
        with (self.output / "manifest.csv").open(newline="") as f:
            self.assertEqual(len({row["sha256"] for row in csv.DictReader(f)}), 20)
        result = snapshot(self.output)
        with self.assertRaises(FileExistsError):
            frames.convert(self.source, self.output)
        self.assertEqual(result, snapshot(self.output))
        frames.convert(self.source, self.root / "again")
        self.assertEqual(result, snapshot(self.root / "again"))

    def test_bad_rows_leave_no_partial_dataset(self):
        self.pairs(5)
        f = self.source / "2.csv"
        original = f.read_text()
        for part, replacement in [
            ("F16", "unknown"),
            ("100,80", "100,90"),
            ("0,8,100,72", "90,50,20,10"),
            ("0,8,100,72", "0,0,101,70"),
            ("0,8,100,72", "nan,1,2,3"),
        ]:
            with self.subTest(replacement=replacement):
                f.write_text(original.replace(part, replacement))
                with self.assertRaises(ValueError):
                    frames.convert(self.source, self.output)
                self.assertFalse(self.output.exists())
                self.assertTrue(f.exists())

    def test_unpaired_and_overlapping_paths(self):
        self.pairs(4)
        (self.source / "extra.csv").write_text("not paired")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            frames.convert(self.source, self.output)
        for path in (self.source, self.source / "nested", self.root):
            with self.assertRaisesRegex(ValueError, "overlapping"):
                frames.convert(self.source, path)

    def test_never_leak_identical_images_across_splits(self):
        self.pairs(3)
        (self.source / "2.png").write_bytes((self.source / "1.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            frames.convert(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_crops_preserve_notes_and_duplicate_filenames(self):
        for i, split in enumerate(("train", "val", "test")):
            for j, name in enumerate(("F16", "FA18")):
                folder = self.source / split / name
                folder.mkdir(parents=True)
                (folder / "notes.txt").write_text("keep this")
                Image.new("RGB", (20, 20), (i, j, 200)).save(folder / "same.png")
        before = snapshot(self.source)
        self.assertEqual(crop.convert(self.source, self.output), {"train": 2, "val": 2, "test": 2})
        self.assertEqual(len(list(self.output.rglob("*.png"))), 6)
        self.assertEqual((self.output / "val/labels/FA18__same.txt").read_text().split()[0], "28")
        after = snapshot(self.output)
        with self.assertRaises(FileExistsError):
            crop.convert(self.source, self.output)
        with self.assertRaises(ValueError):
            crop.convert(self.output, self.root / "rerun")
        self.assertEqual(snapshot(self.source), before)
        self.assertEqual(snapshot(self.output), after)

    def test_manifest_rejects_wrong_filename(self):
        self.pairs(4)
        csv_path = self.source / "2.csv"
        csv_path.write_text(csv_path.read_text().replace("2.png", "0.png"))
        with self.assertRaisesRegex(ValueError, "filename"):
            frames.convert(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_generated_dataset_rejects_invalid_boxes(self):
        self.pairs(8)
        frames.convert(self.source, self.output)
        first = next((self.output / "train/labels").glob("*.txt"))
        for label in ("77 0.5 0.5 1 1", "0 0.5 0.5 1 nan", "0 1 1 1 1", "1 0.4 0.5", ""):
            with self.subTest(label=label):
                first.write_text(label)
                with self.assertRaises(ValueError):
                    check_dataset(self.output / "dataset.yaml")

    def test_unmatched_label_is_reported_and_preserved(self):
        self.pairs(4)
        frames.convert(self.source, self.output)
        extra = self.output / "train/labels/orphan.txt"
        extra.write_text("27 0.5 0.5 1 1")
        with self.assertRaisesRegex(ValueError, "orphan.txt"):
            check_dataset(self.output / "dataset.yaml")
        self.assertEqual(extra.read_text(), "27 0.5 0.5 1 1")

    def test_recheck_rejects_damaged_image(self):
        self.pairs(4)
        frames.convert(self.source, self.output)
        photo = next((self.output / "test/images").glob("*.png"))
        photo.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Cannot decode dataset image"):
            check_dataset(self.output / "dataset.yaml", evaluation=True)

    def test_exif_rotation_requires_aligned_labels_before_conversion(self):
        self.pairs(4)
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (100, 80)).save(self.source / "1.png", exif=exif)
        with self.assertRaisesRegex(ValueError, "orientation"):
            frames.convert(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_training_rejects_wrong_class_order_and_missing_labels(self):
        self.pairs(6)
        frames.convert(self.source, self.output)
        path = self.output / "dataset.yaml"
        config = yaml.safe_load(path.read_text())
        self.assertEqual(config["names"], CLASS_NAMES)
        bad = self.root / "wrong.yaml"
        bad.write_text(yaml.safe_dump(dict(config, names=CLASS_NAMES[::-1])))
        with self.assertRaisesRegex(ValueError, "77 classes"):
            check_dataset(bad)
        (self.output / "train/labels").rename(self.output / "train/hidden")
        with self.assertRaisesRegex(ValueError, "label"):
            check_dataset(path)

    def test_friend_enemy_partition_and_allegiance_lookup(self):
        friends = set(FRIEND_CLASSES)
        enemies = set(ENEMY_CLASSES)
        self.assertEqual(len(FRIEND_CLASSES), 42)
        self.assertEqual(len(ENEMY_CLASSES), 35)
        self.assertEqual(len(friends), 42)
        self.assertEqual(len(enemies), 35)
        self.assertFalse(friends & enemies)
        self.assertEqual(friends | enemies, set(CLASS_NAMES))
        self.assertEqual(set(ALLEGIANCE_MAP), set(CLASS_NAMES))
        self.assertEqual(normalize_class_name(" FA18 "), "F18")
        self.assertEqual(class_id("FA18"), 28)
        self.assertEqual(allegiance("FA18"), "Friend")
        self.assertEqual(allegiance("F18"), "Friend")
        self.assertEqual(allegiance(" Rafale "), "Enemy")
        self.assertEqual(allegiance("Su57"), "Enemy")
        self.assertEqual(allegiance("unknown"), "Unknown")
        self.assertEqual(allegiance(None), "Unknown")
