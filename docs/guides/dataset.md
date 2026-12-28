# Data preparation and training

Use Python 3.13 from the repository root with `python -m pip install -r requirements.txt`. The [dataset on Kaggle](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/data) is external. Keep backups and review the terms for the source data and weights.

## Source and label provenance

SkyWarden uses the [77 labels](#aircraft-class-ids) stored in the [bundled detector](../../models/best.pt). The [Kaggle dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/data) describes 114 types in version 105. The additional 37 types are outside this checkpoint’s output vocabulary. Its class IDs belong to the checkpoint and cannot be replaced by row numbers from the larger catalog.

The [earlier SkyWarden README](https://github.com/Arpan01574/SkyWarden/blob/c49337dbf2f958597d9da355f011c7180f22cac0/README.md) names this dataset. The original training split manifest is unavailable, so the exact training images cannot be verified from this checkout.

[Kaggle’s dataset metadata](https://www.kaggle.com/api/v1/datasets/view/a2015003713/militaryaircraftdetectiondataset) lists the license for version 105 as `Unknown`. Confirm the terms for the particular images and annotations you intend to redistribute. The checkpoint’s [license metadata](../../README.md#licensing-and-reuse) does not establish those rights.

| Evidence | What it establishes |
| --- | --- |
| Checkpoint metadata | Each detection includes a predicted type, a score and a bounding box. |
| Sample photos | The [three source JPEGs](../../samples/) and [derived test sheet](../../samples/paired.png) have no paired ground-truth annotations. |

For example, the [recorded photo](../../samples/be200.jpg) has a filename that suggests one type while the [saved prediction](../assets/exports/skywarden.csv) reports another. Neither the filename nor the model score establishes which is correct.

The [two-photo test](walkthrough.md#recorded-results) places `us2.jpg` on the left and `f16.jpg` on the right. Each panel is 540 × 362 pixels with a 10-pixel divider. Keep this sheet with its sources when checking for related images. Its file digest differs from both inputs.

## Class IDs and full frames

The 77 labels describe aircraft types. The data splits are for training, validation and testing.

The [app export](../assets/exports/skywarden.csv) contains predictions in a different schema. Training requires reviewed annotations in the format below. Use the names in the [aircraft class ID table](#aircraft-class-ids) for CSV labels and crop folders. The converters accept `FA18` as an alias for `F18` (ID 28) and reject unknown names.

Put each JPG, JPEG or PNG file beside one CSV with the same stem in a flat source folder. Use one row per object. For a 1920 × 1080 image named `frame.jpg`, a valid `frame.csv` is shown below.

```csv
filename,width,height,class,xmin,ymin,xmax,ymax
frame.jpg,1920,1080,F16,480,270,1440,810
```

This produces `27 0.5 0.5 0.5 0.5`. The four numbers after the type ID are the normalized center coordinates, width and height. Reversed, zero-area and out-of-bounds boxes are rejected. The CSV dimensions must match the decoded image. The file stem establishes the pair. If the CSV includes a filename, its stem must match. Use images with orientation baked into the pixels and matching labels.

```bash
python -m data.frames datasets/raw datasets/frames --seed 42
```

Provide at least three distinct pairs. The converter shuffles sorted stems with the supplied seed, reserves roughly 20% for validation and 10% for testing, and keeps at least one example in each split. The remaining images go to training. The split does not stratify by type or group related scenes. Inspect the manifest for those issues before evaluating a model.

## Cropped images

Provide pre-split directories in the form `datasets/crops/train/F16/photo.png`. The three parent directories must be `train`, `val` and `test`, each with at least one image in a known class folder. Each crop receives a single full-image detection box. The converter prefixes filenames with their class folder to avoid collisions and preserves all source files.

```bash
python -m data.crops datasets/crops datasets/crop_boxes
```

Each converter writes a new destination containing the following files and directories.

```text
dataset.yaml
manifest.csv
train/images/   train/labels/
val/images/     val/labels/
test/images/    test/labels/
```

The [converter](../../data/dataset.py) writes `source`, `split`, `image` and `sha256` to the manifest. The digest covers the copied image bytes. Identical image bytes in different splits, colliding output labels and overlapping input/output paths are rejected. Choose a new destination for each run. No conversion command deletes the originals.

Before training or evaluation, SkyWarden decodes each image and checks that each photo has exactly one matching `.txt` label file. It reports damaged images, unmatched labels and photos that rely on EXIF rotation or mirroring. Correct the source photo and its coordinates together, then regenerate the dataset in a new directory.

## SAM proposals for human review

The app requires SAM for segmentation. This separate data preparation command uses SAM to suggest regions when training images have no boxes yet. Prepare the [ViT-B checkpoint](../operations/deployment.md#checkpoints) first. Put unlabeled images under `datasets/review_input/train/images/`.

```bash
python -m data.proposals datasets/review_input datasets/proposals --variant vit_b --checkpoint models/sam_vit_b_01ec64.pth
```

The generator skips matching files under `train/labels/`, even empty ones, and leaves validation and test images alone. It writes a JSON file per image to a separate directory with normalized center coordinates, box width and height, predicted overlap and stability. Review the geometry, remove unrelated regions and assign real labels before conversion. Training never consumes these proposals automatically.

## Training commands

Start a new run for each stage. These commands use the CPU by default. Adjust `--batch` and `--device` for your machine. Full-frame training initializes YOLOv8m from scratch unless you supply a local checkpoint. Fine-tuning requires an existing detector with matching label order. Each stage starts a new optimizer run.

```bash
python -m core.train full --data datasets/frames/dataset.yaml --output runs/full
python -m core.train frozen --data datasets/frames/dataset.yaml --weights runs/full/weights/best.pt --output runs/frozen
python -m core.train crops --data datasets/crop_boxes/dataset.yaml --weights runs/frozen/weights/best.pt --output runs/crops
```

| Stage | Default epochs | Frozen layers | Starting point |
| --- | ---: | ---: | --- |
| `full` | 20 | 0 | YOLOv8m architecture or a compatible local detector |
| `frozen` | 10 | 20 | A previous detector checkpoint |
| `crops` | 10 | 20 | A previous detector checkpoint and the converted crop data |

The [training command](../../core/train.py) defaults to a batch size of 16, an image size of 640 and seed 42. Keep the generated manifest, starting checkpoint, run arguments, logs and software versions with each experiment. Only evaluate on held-out labels after selecting a model. Training writes to the designated run directory and never replaces the demo weights.

## Independent evaluation

Use an independently labeled test set after model selection. Review the manifest for related frames and keep them in the same split. The digest check detects identical files, while resized or re-encoded copies require a separate review. A new random split of the original data cannot demonstrate independence from an older checkpoint with an unknown training split.

```bash
python -m evaluation.detection --data datasets/frames/dataset.yaml --weights runs/frozen/weights/best.pt --output runs/held-out
```

The evaluator checks the dataset and ordered classes, then runs detector validation on `split="test"` and writes `metrics.json` with the weight digest and image size in the run directory. For a separate collection, use [test-only conversion](evaluation.md#prepare-an-independent-test-set) to keep every photo in the test split. Segmentation evaluation also requires [reference masks](evaluation.md#reference-masks).

## Aircraft class IDs

Read down each column. IDs start at zero and follow [`CLASS_NAMES`](../../data/common.py). For example, the first number in the [full-frame example](#class-ids-and-full-frames) is `27` because its label is `F16`. The [detector loader](../../core/weights.py) checks that the checkpoint uses this exact mapping.

| IDs 0–19 | IDs 20–39 | IDs 40–59 | IDs 60–76 |
| --- | --- | --- | --- |
| 0 · `A10` | 20 · `CL415` | 40 · `KC135` | 60 · `Su57` |
| 1 · `A400M` | 21 · `E2` | 41 · `KF21` | 61 · `TB001` |
| 2 · `AG600` | 22 · `E7` | 42 · `KJ600` | 62 · `TB2` |
| 3 · `AH64` | 23 · `EF2000` | 43 · `Ka27` | 63 · `Tornado` |
| 4 · `AV8B` | 24 · `F117` | 44 · `Ka52` | 64 · `Tu160` |
| 5 · `An124` | 25 · `F14` | 45 · `MQ9` | 65 · `Tu22M` |
| 6 · `An22` | 26 · `F15` | 46 · `Mi24` | 66 · `Tu95` |
| 7 · `An225` | 27 · `F16` | 47 · `Mi26` | 67 · `U2` |
| 8 · `An72` | 28 · `F18` | 48 · `Mi28` | 68 · `UH60` |
| 9 · `B1` | 29 · `F22` | 49 · `Mi8` | 69 · `US2` |
| 10 · `B2` | 30 · `F35` | 50 · `Mig29` | 70 · `V22` |
| 11 · `B21` | 31 · `F4` | 51 · `Mig31` | 71 · `Vulcan` |
| 12 · `B52` | 32 · `H6` | 52 · `Mirage2000` | 72 · `WZ7` |
| 13 · `Be200` | 33 · `J10` | 53 · `P3` | 73 · `XB70` |
| 14 · `C130` | 34 · `J20` | 54 · `RQ4` | 74 · `Y20` |
| 15 · `C17` | 35 · `J35` | 55 · `Rafale` | 75 · `YF23` |
| 16 · `C2` | 36 · `JAS39` | 56 · `SR71` | 76 · `Z19` |
| 17 · `C390` | 37 · `JF17` | 57 · `Su24` |  |
| 18 · `C5` | 38 · `JH7` | 58 · `Su25` |  |
| 19 · `CH47` | 39 · `KAAN` | 59 · `Su34` |  |

## Friend and enemy categories

The detector predicts a type. The [lookup in `data/common.py`](../../data/common.py) maps it to `Friend` or `Enemy` and falls back to `Unknown` for an unrecognized label. The two groups come from [SkyWarden’s original class lists](https://github.com/Arpan01574/SkyWarden/blob/ae0654212a753282fcd31c664944fca2995914dd/app.py). The alias `FA18` normalizes to `F18` (ID 28, `Friend`). These display rules cannot establish who operates an aircraft or its intent.

| Category | Count | Aircraft types |
| --- | ---: | --- |
| **Friend** (`FRIEND_CLASSES`) | 42 | `A10`, `AG600`, `AV8B`, `An124`, `An22`, `An225`, `An72`, `B1`, `B2`, `B21`, `B52`, `Be200`, `C130`, `C17`, `C2`, `C390`, `C5`, `E7`, `EF2000`, `F117`, `F14`, `F15`, `F16`, `F18` (`FA18`), `F22`, `F35`, `F4`, `Mi28`, `Mi8`, `TB001`, `TB2`, `Tornado`, `Tu160`, `Tu22M`, `Tu95`, `UH60`, `US2`, `Vulcan`, `WZ7`, `Y20`, `YF23`, `Z19` |
| **Enemy** (`ENEMY_CLASSES`) | 35 | `A400M`, `AH64`, `CH47`, `CL415`, `E2`, `H6`, `J10`, `J20`, `J35`, `JAS39`, `JF17`, `JH7`, `KAAN`, `KC135`, `KF21`, `KJ600`, `Ka27`, `Ka52`, `MQ9`, `Mi24`, `Mi26`, `Mig29`, `Mig31`, `Mirage2000`, `P3`, `RQ4`, `Rafale`, `SR71`, `Su24`, `Su25`, `Su34`, `Su57`, `U2`, `V22`, `XB70` |
