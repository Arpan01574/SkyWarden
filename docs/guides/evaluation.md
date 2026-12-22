# Evaluate SkyWarden on new photographs

[Set up a clean checkout](../../README.md#quick-start) · [Box annotation format](dataset.md#class-ids-and-full-frames) · [Saved validation results](../../README.md#validation-results)

Choose the question you want to answer. All three commands use a held-out test split. They run inference without training or changing the checkpoints.

| Question | Required annotations | Report |
| --- | --- | --- |
| Does YOLO detect and label aircraft correctly? | Class and box for each aircraft | Precision, recall, mAP |
| How well does SAM follow an accurate prompt? | Human-labeled boxes and binary reference masks | Mask IoU and Dice with labeled prompts |
| What outline does the app produce on its own? | The same boxes and masks for comparison | Mask IoU and Dice with YOLO prompts |

## What the walkthrough measures

The [recorded examples](walkthrough.md#recorded-results) check the interface and exported pixel counts. They lack human reference labels. For example, the U2 prediction on the paired sheet scores 97.8%, yet its mask has visible gaps. The score describes the detection. Measuring those missing pixels requires an independent mask.

The detector report evaluates the 77 type classes. The app computes Friend and Enemy from a [fixed lookup](dataset.md#friend-and-enemy-categories). Neither evaluator measures real-world affiliation. The [lookup test](../../tests/test_data.py) checks that each shipped class appears in exactly one category.

## Prepare an independent test set

Use photographs excluded from training, tuning and model selection. Keep related frames together and review near duplicates, including any crops or composite sheets derived from a source photo. The original detector's training manifest is unavailable, so a fresh split of its source dataset cannot establish independence.

From the repository root, put the test photos and [matching CSV files](dataset.md#class-ids-and-full-frames) in one flat folder. A header-only CSV denotes a reviewed photo with no aircraft. Use that convention only with `--test-only`. Bake any EXIF rotation into the image before drawing boxes and masks.

```text
datasets/
├── independent/
│   ├── flight.jpg
│   ├── flight.csv
│   ├── sky.png
│   └── sky.csv
└── reference_masks/
    ├── flight.png
    └── sky.png
```

```bash
python -m data.frames datasets/independent datasets/held_out --test-only
```

This creates `dataset.yaml`, `manifest.csv`, `test/images/` and `test/labels/`. It reserves every image for evaluation and leaves the training and validation paths empty. SkyWarden refuses to train on this configuration. If you already have a [converted dataset](dataset.md) with a suitable test split, use its YAML directly instead.

## Detector evaluation

```bash
python -m evaluation.detection --data datasets/held_out/dataset.yaml --output runs/detector
```

The default detector is [models/best.pt](../../models/best.pt). Supply `--weights path/to/best.pt` for another compatible checkpoint. The [evaluator](../../evaluation/detection.py) requests the test split and writes `runs/detector/metrics.json`. For a smaller CPU workload, use `--batch 1`. A representative test needs examples of the classes you intend to report.

## Reference masks

Use one independently annotated, single-channel PNG per test photo. Match the original width, height and filename stem. Mark all aircraft with white (255 or 1) and the background with black (0). An empty scene requires an all-black mask. Keep the reference folder separate from app exports. Scoring SAM against its own output would give a misleading result.

The [mask evaluator](../../evaluation/masks.py) applies the app's image preparation and resizes the reference with nearest-neighbor sampling. It scores the combined aircraft silhouette in that coordinate system. It checks foreground coverage across all aircraft regardless of class. A type error belongs in the detector report.

## SAM with labeled boxes

```bash
python -m evaluation.masks --data datasets/held_out/dataset.yaml --masks datasets/reference_masks --prompts labels --output runs/sam
```

This supplies the reference boxes directly to SAM. It isolates segmentation from YOLO's ability to find an aircraft. The command verifies the default ViT-B checkpoint and fetches it if absent. For offline use, [prepare the checkpoint](../operations/deployment.md#checkpoints) first.

## Full pipeline

```bash
python -m evaluation.masks --data datasets/held_out/dataset.yaml --masks datasets/reference_masks --prompts detector --output runs/pipeline
```

This uses the same detector, 25% cutoff and box prompts as the app's default view. Missed aircraft contribute false-negative pixels. Extra detections can contribute false-positive pixels. Use `--weights` to change the detector or `--variant` and `--checkpoint` to change SAM. The command defaults to CPU for SAM. Use `--device cuda` only with a CUDA-capable PyTorch installation.

## Interpret the reports

Each command expects a fresh output directory. Keep the run command, source manifest, checkpoint hashes, package versions and Git commit (`git rev-parse HEAD`) together. Each mask report includes per-image results, pixel totals and the mean across images with a nonempty union.

| Field | Meaning |
| --- | --- |
| `tp`, `fp`, `fn` | Correctly selected, extra and missed foreground pixels |
| `iou` | Intersection divided by union, or TP / (TP + FP + FN) |
| `dice` | Twice the intersection divided by the two areas combined, or 2TP / (2TP + FP + FN) |
| `pixel_totals` | Scores calculated after adding pixel counts over all images |
| `image_mean` | Each image with a nonempty union contributes equally |

If prediction and reference are both empty, that image has undefined overlap. The report uses `null` and excludes it from the image mean. A missed aircraft with a nonempty reference scores zero. Neither the app's frame coverage nor SAM's internal quality estimate is a measured overlap score.
