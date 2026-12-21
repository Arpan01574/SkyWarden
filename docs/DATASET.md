# Data preparation and training

Use Python 3.13 from the repository root with `python -m pip install -r requirements-training.txt`. The [dataset on Kaggle](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/data) is external. Keep backups and review the terms for the source data and weights.

## Class IDs and full frames

[CLASS_NAMES](../preprocessing/common.py) is the canonical order of the 77 types. IDs are zero-based. The converters accept FA18 as an alias for F18. They reject unknown names.

Put each JPG, JPEG or PNG file beside one CSV with the same stem in a flat source folder. Use one row per object. For a 1920 × 1080 image named `frame.jpg`, a valid `frame.csv` is shown below.

```csv
filename,width,height,class,xmin,ymin,xmax,ymax
frame.jpg,1920,1080,F16,480,270,1440,810
```

This produces `27 0.5 0.5 0.5 0.5`. The four numbers after the type ID are the normalized center coordinates, width and height. Reversed, zero-area and out-of-bounds boxes are rejected. The CSV dimensions must match the decoded image. The file stem establishes the pair.

```bash
python preprocessing/dataset_split_preprocessing.py datasets/raw datasets/frames --seed 42
```

Provide at least three distinct pairs. The converter shuffles sorted stems with the supplied seed, reserves roughly 20% for validation and 10% for testing, and keeps at least one example in each split. The remaining images go to training. The split does not stratify by type or group related scenes. Inspect the manifest for those issues before evaluating a model.

## Cropped images

Provide pre-split directories in the form `datasets/crops/train/F16/photo.png`. The three parent directories must be `train`, `val` and `test`, each with at least one image in a known class folder. Each crop receives a single full-image detection box. The converter prefixes filenames with their class folder to avoid collisions and preserves all source files.

```bash
python preprocessing/crop_preprocessing.py datasets/crops datasets/crop_boxes
```

Each converter writes a new destination containing the following files and directories.

```text
dataset.yaml
manifest.csv
train/images/   train/labels/
val/images/     val/labels/
test/images/    test/labels/
```

The manifest records each source, split, output name and image digest. Identical image bytes in different splits, colliding output labels and overlapping input/output paths are rejected. Choose a new destination for each run. No conversion command deletes the originals.

## Optional segmentation review

Provide a separate dataset folder containing unlabeled `train/images` files and a local [SAM ViT-H checkpoint](https://github.com/facebookresearch/segment-anything#model-checkpoints). The helper skips any existing matching file under `train/labels`. It never visits the validation or test folders.

```bash
python preprocessing/SAM_Bounding_Box.py datasets/review_input datasets/proposals --checkpoint models/sam_vit_h.pth
```

The output contains per-image JSON files with normalized candidate boxes and mask scores. They are unclassified suggestions for manual review. Keep human labels and evaluation data separate.

## Training commands

Start a new run for each stage. These commands use the CPU by default. Adjust `--batch` and `--device` for your machine. Full-frame training initializes YOLOv8m from scratch unless you supply a local checkpoint. Fine-tuning requires an existing detector with matching label order. Both fine-tuning scripts freeze the first 20 layers and start a new optimizer run.

```bash
python training/Full_Frame_Train.py --data datasets/frames/dataset.yaml --output runs/full
python training/full_frame_freeze_train.py --data datasets/frames/dataset.yaml --weights runs/full/weights/best.pt --output runs/frozen
python training/crop_classification_train.py --data datasets/crop_boxes/dataset.yaml --weights runs/frozen/weights/best.pt --output runs/crops
```

The default epoch counts are 20, 10 and 10 respectively. Keep the generated manifest, starting checkpoint, run arguments, logs and software versions with each experiment. Only evaluate on held-out labels after selecting a model. Training writes to the designated run directory and never replaces the demo weights.
