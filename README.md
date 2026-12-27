<div align="center">
  <img src="skywarden/ui/mark.svg" width="68" height="68" alt="">

# SkyWarden

  <p><strong>Aircraft detection and segmentation from a single photograph.</strong><br>
  Locate an aircraft, inspect the outline and measure how much of the frame it covers.</p>
  <p>
    <a href="#2-quick-start"><img src="https://img.shields.io/badge/Python-3.13-356FA2?logo=python&amp;logoColor=white" alt="Python 3.13"></a>
    <a href="skywarden/ui/workspace.py"><img src="https://img.shields.io/badge/Streamlit-1.66.0-BC3446?logo=streamlit&amp;logoColor=white" alt="Streamlit 1.66.0"></a>
    <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-2.14.1-BC472B?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.14.1"></a><br>
    <a href="models/best.pt"><img src="https://img.shields.io/badge/YOLOv8m-77_types-0B3B56" alt="YOLOv8m with 77 aircraft types"></a>
    <a href="skywarden/segmentation.py"><img src="https://img.shields.io/badge/Segment_Anything-ViT--B-08786C" alt="Segment Anything ViT-B"></a>
    <a href="https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml"><img src="https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml/badge.svg?branch=main&amp;event=push" alt="GitHub Actions status"></a>
  </p>
  <p>
    <a href="#demo-video"><strong>Watch the demo</strong></a> ·
    <a href="https://skywarden.streamlit.app/">Hosted app</a> ·
    <a href="#table-of-contents">Contents</a> ·
    <a href="#2-quick-start">Quick start</a> ·
    <a href="#3-product-tour">Product tour</a><br>
    <a href="#5-how-skywarden-works">How it works</a> ·
    <a href="#6-architecture-and-models">Architecture</a> ·
    <a href="#8-validation-results">Results</a> ·
    <a href="#project-structure">Project structure</a> ·
    <a href="docs/README.md">Documentation</a>
  </p>
</div>

## 1. The problem

How much of a photograph does an aircraft occupy? A rectangular detection box includes the sky between the wings and around the tail. Counting everything inside that rectangle overstates the area of the aircraft.

**SkyWarden uses the box as a prompt for Segment Anything (SAM).** In the recorded side view, the YOLO box covers **50.1%** of the frame. SAM selects **17.8%**. [Compare the original photo, overlay and mask](#4-mask-analysis).

## Demo video

### Where did the box go?

**1:35** · Drag the timeline to **0:20** to see why a detection disappears when the minimum score changes. At **0:32**, isolate the SAM mask. At **1:06**, compare the selected pixels with the exported measurements.

https://github.com/user-attachments/assets/3ed936da-a2b4-403c-bc36-1584a4482152

Recorded locally with real YOLO and SAM predictions, AI narration and captions. Processing waits are shortened.

---

## Table of contents

| Try the app | Understand the code | Review the evidence |
| --- | --- | --- |
| [1. The problem](#1-the-problem) | [5. How SkyWarden works](#5-how-skywarden-works) | [8. Validation results](#8-validation-results) |
| [2. Quick start](#2-quick-start) | [6. Architecture and models](#6-architecture-and-models) | [9. Verification](#9-verification) |
| [3. Product tour](#3-product-tour) | [7. Data and training](#7-data-and-training) | [10. Limitations and privacy](#10-limitations-and-privacy) |
| [4. Mask analysis](#4-mask-analysis) | [Project structure](#project-structure) | [Evaluation guide](docs/guides/evaluation.md) |

## 2. Quick start

Use Python 3.13 for the local setup below. Community Cloud runs Python 3.14. The first installation needs internet access, and both models can run on CPU. If you already have the repository, start in its root directory and skip the first two commands.

```bash
git clone https://github.com/Arpan01574/SkyWarden.git
cd SkyWarden
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements.txt
python -m skywarden.segmentation --download
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. On subsequent runs, you can also use `python app.py` or choose **Run Python File** on [app.py](app.py) in VS Code. The launcher uses the project's `.venv` when available.

The [YOLO detector](models/best.pt) is included. **SAM is required for segmentation.** The preparation command downloads the 375 MB ViT-B checkpoint from Meta if missing and verifies its SHA-256 checksum. The app can also fetch it on first use. No API key is needed. For an offline machine, copy the verified file to `models/sam_vit_b_01ec64.pth` before starting the app.

See [checkpoint paths and devices](docs/operations/deployment.md#checkpoints) or [troubleshooting](docs/operations/troubleshooting.md) for setup help.

## 3. Product tour

Start with **Banking turn**. In the recorded session the detector suggests F16 at **39.3%**. The same photo gives two different views as you change the cutoff.

| Minimum score | Visible result | Explanation |
| --- | --- | --- |
| 25% | Box and teal mask | The score clears the cutoff. |
| 50% | Original photo | The saved detection falls below the cutoff. |
| Back to 25% | Box and mask return | The current session reuses its prediction. |

[![SkyWarden detecting an aircraft in a banking turn with a teal segmentation overlay](docs/assets/screenshots/explorer.png)](docs/assets/screenshots/explorer.png)

Choose **Original** to inspect the source, **Compare** to see both versions or **Mask** to isolate the selected pixels. Try **Side profile** for the second example, or select **Upload photo** and use [the same photo](samples/be200.jpg) to follow the recording. SkyWarden accepts JPEG, PNG, BMP and TIFF files up to 20 MB, 20 megapixels and 8,192 pixels per side.

## 4. Mask analysis

Look at the gray sky above the fuselage. It falls inside the YOLO box but outside the white silhouette in the SAM mask.

| Original photo | YOLO box and SAM overlay | Binary mask |
| :---: | :---: | :---: |
| [![Side view of an aircraft against the sky](samples/be200.jpg)](samples/be200.jpg) | [![Numbered detection box with the selected aircraft in teal](docs/assets/exports/skywarden.png)](docs/assets/exports/skywarden.png) | [![White silhouette of the selected pixels on a black background](docs/assets/exports/skywarden-mask.png)](docs/assets/exports/skywarden-mask.png) |
| 513 × 345 pixels | Box covers **50.1%** | Mask covers **17.8%** |

Open **Explore mask coverage** or inspect the [exported CSV](docs/assets/exports/skywarden.csv) to compare two measurements.

- **Detection score (89.5%)** reflects YOLO’s prediction of `An72`. The filename `be200.jpg` suggests a different type. Neither establishes the aircraft’s identity.
- **Frame coverage (17.8%)** is the share of the photo selected by SAM, calculated as 31,483 white pixels divided by 176,985 total pixels.

When masks overlap, the app counts shared pixels once in the total. The CSV keeps each object's own pixel count. To measure whether the outline is correct, you need a labeled reference mask.

[Check the calculation from the files](docs/guides/walkthrough.md#verify-the-pixel-count) · [View the coverage panel](docs/assets/screenshots/coverage.png) · [Read the export fields](docs/architecture/pipeline.md#reading-the-exports)

## 5. How SkyWarden works

YOLOv8m predicts a box, aircraft type and score for each detection in one pass. Each box tells SAM where to look for an outline. Both models use the same oriented RGB image, so the box coordinates stay aligned with the downloaded mask even when the browser resizes the preview.

```mermaid
flowchart LR
    A[Photo] --> B[Oriented RGB image]
    B --> C[YOLOv8m]
    C --> D[Boxes and type scores]
    B --> E[SAM ViT-B]
    D -->|Box prompts| E
    E --> F[Per-object masks]
    D --> G[Score filter]
    F --> G
    G --> H[Preview and coverage]
    G --> I[PNG and CSV]
```

## 6. Architecture and models

| Stage | Implementation | Responsibility |
|---|---|---|
| Image preparation | [detector.py](skywarden/detector.py) | Validate the upload and preserve aspect ratio within a 2,048-pixel long edge. |
| Detection | [weights.py](skywarden/weights.py) · [detector.py](skywarden/detector.py) | Confirm the 77-label order and predict boxes in the prepared image. |
| Segmentation | [segmentation.py](skywarden/segmentation.py) · [sam_cpu.py](skywarden/sam_cpu.py) | Encode the image once and prompt SAM with each box. On CPU, process global attention heads one at a time to reduce peak memory. |
| Presentation | [workspace.py](skywarden/ui/workspace.py) · [render.py](skywarden/render.py) | Filter boxes and masks together, compute coverage and export what the viewer sees. |

When YOLO finds no aircraft above the cutoff, there is no box to prompt SAM. If SAM fails, the interface labels the detection preview and withholds mask downloads. See the [architecture guide](docs/architecture/pipeline.md) for cache behavior and export formats.

| Component | Configuration | Source |
| --- | --- | --- |
| Aircraft detector | YOLOv8m, 77 ordered aircraft types | [Bundled checkpoint](models/best.pt) · [Class IDs](docs/guides/dataset.md#aircraft-class-ids) |
| Segmenter | SAM ViT-B by default, one mask per box | [Checkpoint setup](docs/operations/deployment.md#checkpoints) |
| Interface | Streamlit with per-session image and mask reuse | [Session handling](skywarden/ui/session.py) |
| Image and tensor processing | Pillow, NumPy, PyTorch and torchvision | [Pinned dependencies](requirements.txt) |

## 7. Data and training

The detector recognizes [77 aircraft classes](docs/guides/dataset.md#aircraft-class-ids), including fighters (`F16`), bombers (`B2`), transports (`C130`), helicopters (`AH64`) and drones (`MQ9`). The [dataset guide](docs/guides/dataset.md) covers preparation of the [Military Aircraft Detection Dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/data) published by [a2015003713](https://www.kaggle.com/a2015003713).

| Tool | Use |
|---|---|
| [Full frames](skywarden/data/frames.py) | Pair photos with CSV boxes and split them into roughly 70% training, 20% validation and 10% test images. |
| [Crops](skywarden/data/crops.py) | Keep the supplied train, validation and test folders. Assign one full-image box to each labeled crop. |
| [SAM proposals](skywarden/data/proposals.py) | Suggest regions for a person to review and label on previously unlabeled training images. |
| [Training](skywarden/train.py) | Start a full-frame run, freeze layers for fine-tuning or adapt a detector to crops. |
| [Detector evaluation](skywarden/evaluate.py) | Measure precision, recall and mAP on held-out photographs with labeled boxes. |
| [Mask evaluation](skywarden/evaluate_masks.py) | Compare SAM masks with human annotations using either labeled boxes or YOLO predictions. |

Both converters write a manifest with image digests. The split above applies to [new training runs](docs/guides/dataset.md#training-commands). For an [independent test set](docs/guides/evaluation.md#prepare-an-independent-test-set), use `--test-only` to reserve every photo for evaluation. Recreating the original run would also require its starting weights and exact split.

## 8. Validation results

The bundled **25,900,903-parameter detector** contains a 20-epoch history. Its saved validation summary differs slightly from the last recorded epoch.

| Detection metric | Saved checkpoint | Final history row |
|---|---:|---:|
| Precision | **81.434%** | 78.643% |
| Recall | **67.908%** | 69.346% |
| mAP at IoU 0.50 | **76.219%** | 76.086% |
| mAP at IoU 0.50–0.95 | **70.456%** | 70.157% |

Precision describes the fraction of reported detections that matched labels. Recall describes how many labeled objects were found. The original split manifest is unavailable, so independent detector performance remains unverified. These historical values cover detection only. Mask accuracy has not been measured.

The [evaluation guide](docs/guides/evaluation.md) shows how to use a separate test set, measure mask IoU and Dice, and distinguish errors in detection from errors in segmentation.

<details>
<summary><strong>Explore the original training and validation plots</strong></summary>

![Recorded training and validation curves](docs/results/results.png)

| Question | Saved evidence |
|---|---|
| How were the labels and boxes distributed? | [Label distribution](docs/results/labels.jpg) · [Box correlations](docs/results/labels_correlogram.jpg) |
| How did the confidence cutoff affect the detector? | [Precision–recall](docs/results/PR_curve.png) · [F1](docs/results/F1_curve.png) · [Precision](docs/results/P_curve.png) · [Recall](docs/results/R_curve.png) |
| Which types were confused? | [Counts](docs/results/confusion_matrix.png) · [Normalized matrix](docs/results/confusion_matrix_normalized.png) |
| What did the validation batches look like? | Batch 1 [labels](docs/results/val_batch0_labels.jpg) / [predictions](docs/results/val_batch0_pred.jpg) · Batch 2 [labels](docs/results/val_batch1_labels.jpg) / [predictions](docs/results/val_batch1_pred.jpg) |

</details>

## 9. Verification

The **30 regression tests** cover the application, data pipeline and evaluation commands. [GitHub Actions](https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml) reports the latest run. For model performance, see the [saved validation results](#8-validation-results).

| Check | What it covers |
| --- | --- |
| [App](tests/test_app.py) | Upload limits, image conversion, detector label order, score changes, cached masks and downloads |
| [Dataset](tests/test_data.py) | Matched files, normalized labels, reproducible splits and source preservation |
| [Proposals](tests/test_proposals.py) | Existing labels and separation of training candidates from evaluation data |
| [Segmentation](tests/test_segmentation.py) | Checkpoint integrity, CPU attention equivalence, box prompts, overlapping masks and export consistency |
| [Evaluation](tests/test_evaluation.py) | Held-out splits, mask alignment, IoU and Dice, missed detections and false positives |

```bash
python -m pip check
python -m unittest discover -s tests -v
```

The [workflow](.github/workflows/verify.yml) checks dependencies, seven command-line entry points and the regression suite on Python 3.13 and 3.14. Tests use the bundled detector and controlled fixtures for segmentation and evaluation. The [recorded walkthrough](#demo-video) uses the actual SAM ViT-B checkpoint. Synthetic training runs only when selected manually.

## 10. Limitations and privacy

- **Predicted type.** The detector can only suggest one of its [77 known labels](docs/guides/dataset.md#aircraft-class-ids). Even a high score can accompany an incorrect label.
- **Missing results.** The model can overlook an aircraft. If no box clears the cutoff, SAM has no prompt to follow.
- **Interpretation.** A predicted type cannot establish identity, affiliation or intent. SAM's quality estimate can exceed 1 and should not be read as a percentage.
- **Uploads.** A hosted session sends the photo to the server for processing. Use the local app for private images. See [security and private reporting](SECURITY.md).

## Project structure

```text
SkyWarden/
├── app.py                    Streamlit entry point and local launcher
├── skywarden/
│   ├── ui/                   Workspace, session state, logo and header
│   ├── data/                 Label mapping, dataset conversion and proposals
│   ├── detector.py           Image preparation and YOLO prediction
│   ├── weights.py            Detector checkpoint validation
│   ├── segmentation.py       SAM setup, box prompts and mask union
│   ├── sam_cpu.py            Lower-memory global attention for SAM on CPU
│   ├── render.py             Overlays, PNGs and CSV rows
│   ├── train.py              Full-frame and fine-tuning stages
│   ├── evaluate.py           Held-out detector evaluation
│   └── evaluate_masks.py     SAM and end-to-end mask evaluation
├── models/                   Bundled detector and local SAM download
├── samples/                  Three photos used by the app
├── docs/
│   ├── README.md             Documentation index
│   ├── architecture/         Pipeline and export contracts
│   ├── assets/
│   │   ├── demo/             Walkthrough video and chapter player
│   │   ├── exports/          Side-view overlay, binary mask and CSV
│   │   └── screenshots/      Workspace and coverage views
│   ├── guides/               Walkthrough, datasets, training and evaluation
│   ├── operations/           Deployment and troubleshooting
│   └── results/              Original plots and validation examples
├── tests/                    Regression and synthetic training checks
├── .streamlit/               Shared theme
├── .github/                  Verification workflow and contribution templates
├── .gitattributes            Line endings and binary file handling
├── packages.txt              Linux system libraries
└── requirements.txt          Python dependencies
```

[Documentation index](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Deployment](docs/operations/deployment.md) · [Troubleshooting](docs/operations/troubleshooting.md)

---

**Acknowledgments** · [Original SkyWarden project](https://github.com/ashishsps20/SkyWarden) · [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) · [Segment Anything](https://github.com/facebookresearch/segment-anything) · [Kokoro narration](https://huggingface.co/hexgrad/Kokoro-82M)

[Back to top](#skywarden)
