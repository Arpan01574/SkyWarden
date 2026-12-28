<div align="center">
  <img src="interface/assets/mark.svg" width="68" height="68" alt="">
  <h1>SkyWarden</h1>
  <p><strong>Find aircraft in a photo and trace their outlines.</strong><br>
  Inspect predictions across 77 aircraft types, compare boxes with masks and export the results.</p>
  <p>
    <a href="models/best.pt"><img src="https://img.shields.io/badge/YOLOv8m-77_types-0B3B56" alt="YOLOv8m with 77 aircraft types"></a>
    <a href="core/segmentation.py"><img src="https://img.shields.io/badge/Segment_Anything-ViT--B-08786C" alt="Segment Anything ViT-B"></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.13-356FA2?logo=python&amp;logoColor=white" alt="Python 3.13"></a>
    <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-2.14.1-BC472B?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.14.1"></a>
    <a href="interface/workspace.py"><img src="https://img.shields.io/badge/Streamlit-1.66.0-BC3446?logo=streamlit&amp;logoColor=white" alt="Streamlit 1.66.0"></a>
    <a href="https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml"><img src="https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml/badge.svg?branch=main&amp;event=push" alt="GitHub Actions status"></a>
  </p>

  <p>
    <a href="https://skywarden.streamlit.app/"><strong>Open the live app</strong></a> ·
    <a href="#demo-video">Watch the demo</a> ·
    <a href="#product-tour">Product tour</a> ·
    <a href="#quick-start">Run locally</a> ·
    <a href="docs/README.md">Documentation</a>
  </p>
</div>

## Demo video

**1:48 · Why does the warning stay red when one box disappears?** Watch the app draw two boxes, then move the score slider to see which prediction controls the banner.

https://github.com/user-attachments/assets/ec213543-10ad-475e-a8d0-3caf2220cd9c

[Watch on Streamlit](https://skywarden.streamlit.app/?demo=0) · [0:32 Measure coverage](https://skywarden.streamlit.app/?demo=32) · [0:51 See the alert](https://skywarden.streamlit.app/?demo=51) · [1:21 Filter two boxes](https://skywarden.streamlit.app/?demo=81)

Recorded in one Streamlit session with AI narration and English captions. Model waits are shortened. [Read the transcript](docs/guides/walkthrough.md#transcript) · [Download the MP4](https://raw.githubusercontent.com/Arpan01574/SkyWarden/main/docs/assets/demo/SkyWarden-demo.mp4) · [Offline instructions](docs/operations/deployment.md#demo-playback)

| Try the app | Explore the code | Review the evidence |
| --- | --- | --- |
| [Compare two photos](#product-tour) | [Architecture](#architecture) | [Validation results](#validation-results) |
| [Filter two boxes](#try-two-labels-in-one-frame) | [Tech stack](#tech-stack) | [Verification](#verification) |
| [Measure mask coverage](#mask-analysis) | [Data and training](#data-and-training) | [Limits and privacy](#limitations-and-privacy) |
| [Run locally](#quick-start) | [Project structure](#project-structure) | [Licensing and reuse](#licensing-and-reuse) |

## Product tour

Save [be200.jpg](samples/be200.jpg) and [us2.jpg](samples/us2.jpg). Open the [live app](https://skywarden.streamlit.app/), select **Upload** and choose the first photo. When **SAM masks ready** appears, use **+** to switch to the second photo. Use **×** to clear the results.

> **Friend and Enemy are demo labels.** YOLO predicts a type. A [fixed lookup](docs/guides/dataset.md#friend-and-enemy-categories) assigns 42 types to Friend and 35 to Enemy. The label cannot establish who operates an aircraft, its intent or whether a situation is safe.

<table>
  <thead>
    <tr>
      <th width="50%" align="center"><a href="samples/be200.jpg">Green result · be200.jpg</a></th>
      <th width="50%" align="center"><a href="samples/us2.jpg">Red warning · us2.jpg</a></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="docs/assets/screenshots/explorer.png"><img src="docs/assets/screenshots/explorer.png" alt="Green An72 overlay and Friend badge in the results panel"></a></td>
      <td align="center"><a href="docs/assets/screenshots/enemy.png"><img src="docs/assets/screenshots/enemy.png" alt="Red U2 overlay and Enemy warning in the results panel"></a></td>
    </tr>
    <tr>
      <td align="center"><a href="docs/assets/exports/skywarden.csv">An72 · Friend · 89.5%</a></td>
      <td align="center"><a href="docs/assets/exports/enemy/skywarden.csv">U2 · Enemy · 86.7%</a></td>
    </tr>
  </tbody>
</table>

**Why does `be200.jpg` say An72?** The detector reads the pixels and ignores the filename. Neither sample has a verified type label. Select a screenshot to enlarge it or the score below it to inspect the exported CSV.

### Try two labels in one frame

Upload [paired.png](samples/paired.png), a test sheet made from two separate photos. Move **Minimum score** without changing the upload. The banner stays red while any visible box has the Enemy label.

[![Two photos side by side with U2 marked Enemy at 97.8% and F16 marked Friend at 64.5%. The summary counts one of each.](docs/assets/screenshots/paired.png)](docs/assets/screenshots/paired.png)

| Minimum score | Visible predictions | What changes |
| ---: | --- | --- |
| **25%** | U2 · 97.8% and F16 · 64.5% | The red banner counts one Enemy and one Friend. |
| **80%** | U2 · 97.8% | The green box drops out. The red banner remains and the CSV has one row. |
| **100%** | None | The app hides the alert, masks and downloads. |

Return to **25%** and open **Explore mask coverage**. In the [binary mask](docs/assets/exports/paired/skywarden-mask.png), the aircraft on the left has gaps through its body and wings. The 97.8% score describes the detection. It tells you little about how well the mask follows the outline.

<details>
<summary><strong>Match the numbered boxes to the CSV and aircraft class IDs</strong></summary>

The [CSV](docs/assets/exports/paired/skywarden.csv) numbers visible boxes from 1 for each photo. A [class ID](docs/guides/dataset.md#aircraft-class-ids) is the type’s fixed position in the detector’s label list, starting at 0. The CSV stores the type name.

| Box and CSV `id` | Predicted type | Class ID | Mask pixels |
| ---: | --- | ---: | ---: |
| 1 | U2 · Enemy | 67 | 19,392 |
| 2 | F16 · Friend | 27 | 40,079 |

[Compare all three samples](docs/guides/walkthrough.md#recorded-results) · [Read the export fields](docs/architecture/pipeline.md#reading-the-exports)

</details>

## Quick start

**In a browser** · Open [SkyWarden](https://skywarden.streamlit.app/) and upload [a sample photo](samples/be200.jpg). The hosted app processes images on its server. For private photos, run the app locally.

**On your computer** · Use Python 3.13. A CPU is enough for both models. The first setup needs internet access for the packages and SAM weights.

```bash
git clone https://github.com/Arpan01574/SkyWarden.git
cd SkyWarden
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements.txt
python -m core.segmentation --download
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Upload one JPEG, PNG, BMP or TIFF up to 20 MB, 20 megapixels and 8,192 pixels per side. On later visits, `python app.py` also starts the app using the project environment.

<details>
<summary><strong>Model downloads, offline setup and troubleshooting</strong></summary>

| Model | How it is loaded |
| --- | --- |
| YOLOv8m | The repository includes the [detector](models/best.pt) and its [77 ordered labels](docs/guides/dataset.md#aircraft-class-ids). |
| SAM ViT-B | The preparation command downloads the 375 MB checkpoint from Meta and verifies its SHA-256 checksum. The app can fetch it on first use. For offline use, place the verified file in `models/sam_vit_b_01ec64.pth`. |

[Checkpoint paths and devices](docs/operations/deployment.md#checkpoints) · [Deployment checks](docs/operations/deployment.md#verify-a-deployment) · [Troubleshooting](docs/operations/troubleshooting.md)

</details>

## Mask analysis

**How much of the photo does the aircraft occupy?** On `be200.jpg`, the box covers **50.1%** of the frame because it includes sky. SAM selects **17.8%**. Choose **Compare** to see the original beside the overlay, then **Mask** to see which pixels count.

| [Original photo](samples/be200.jpg) | [Detection and overlay](docs/assets/exports/skywarden.png) | [Binary SAM mask](docs/assets/exports/skywarden-mask.png) |
| :---: | :---: | :---: |
| ![Uploaded side view](samples/be200.jpg) | ![YOLO box and segmented aircraft in green](docs/assets/exports/skywarden.png) | ![White pixels marking the selected area](docs/assets/exports/skywarden-mask.png) |
| 513 × 345 pixels | 88,740 pixels in the box | 31,483 pixels in the mask |

The [CSV](docs/assets/exports/skywarden.csv) and [coverage panel](docs/assets/screenshots/coverage.png) agree. **31,483 white pixels ÷ 176,985 total pixels = 17.8%**. If two masks overlap, SkyWarden counts the shared pixels once in the frame total and keeps each object's area in its own CSV row.

[Verify the count with Pillow](docs/guides/walkthrough.md#verify-the-pixel-count) · [Export fields](docs/architecture/pipeline.md#reading-the-exports)

## Architecture

SkyWarden uses one Streamlit app for the [photo explorer](https://skywarden.streamlit.app/) and the [recorded walkthrough](https://skywarden.streamlit.app/?demo=51). The player opens the video without loading either model. Uploading a photo runs the following pipeline.

```mermaid
flowchart LR
    A[Upload] --> B[Oriented RGB image]
    B --> C[YOLOv8m]
    C --> D["Types, scores and boxes"]
    D --> I["Friend / Enemy mapping"]
    B --> E[SAM ViT-B]
    D -->|Box prompts| E
    I --> F[Score filter]
    E -->|Object masks| F
    F --> G["Alerts, overlay and coverage"]
    F --> H[PNG and CSV]
```

### Tech stack

| Stage | Tools and code | What happens |
| --- | --- | --- |
| Prepare | [Pillow](core/detector.py) | Validate the image, apply its orientation and limit the long edge to 2,048 pixels. |
| Detect | [YOLOv8m](core/weights.py) · [PyTorch](core/detector.py) | Predict box coordinates, type and score. The [lookup](data/common.py) assigns Friend, Enemy or Unknown. |
| Segment | [SAM ViT-B](core/segmentation.py) · [CPU attention](core/sam_cpu.py) | Encode the photo once, then use each box as a prompt. On CPU, process attention heads one at a time to reduce peak memory. |
| Inspect | [Streamlit](interface/workspace.py) · [Session state](interface/session.py) | Reuse predictions and masks as the slider changes. Update the banner, boxes and counts together. |
| Export | [Pillow and CSV](core/render.py) | Save the overlay, binary mask and one row per visible detection. |

When no detection meets the cutoff, the app hides the mask, alerts and exports. If SAM cannot finish, the interface labels the box preview and withholds the mask and segmented image. See the [pipeline guide](docs/architecture/pipeline.md) for failure handling and cache boundaries.

## Data and training

The bundled detector recognizes **77 aircraft types**. Version 105 of the [Kaggle dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/data) lists 114. See the [dataset guide](docs/guides/dataset.md#source-and-label-provenance) for the difference and the [label table](docs/guides/dataset.md#aircraft-class-ids) for the exact checkpoint order.

| Workflow | Entry points |
| --- | --- |
| Prepare full images or crops | [Convert box annotations](data/frames.py) · [Prepare labeled crops](data/crops.py) |
| Review unlabeled training images | [Generate SAM proposals for human review](data/proposals.py) |
| Train and fine-tune | [Training stages](core/train.py) · [Commands and manifests](docs/guides/dataset.md#training-commands) |
| Evaluate on separate labeled data | [Detector metrics](evaluation/detection.py) · [SAM and full-pipeline metrics](evaluation/masks.py) · [Evaluation guide](docs/guides/evaluation.md) |

The full-image converter uses an approximate 70/20/10 training, validation and test split. The crop converter preserves supplied splits. Both record image digests. Use `--test-only` to [reserve an independent test set](docs/guides/evaluation.md#prepare-an-independent-test-set).

## Validation results

These are historical results from a 20-epoch training run with **25,900,903 parameters**. The saved checkpoint and the last epoch report slightly different scores. The original split manifest is unavailable. Independent detector performance and SAM mask accuracy remain unmeasured.

| Detection metric | Saved checkpoint | Final history row |
|---|---:|---:|
| Precision | **81.434%** | 78.643% |
| Recall | **67.908%** | 69.346% |
| mAP at IoU 0.50 | **76.219%** | 76.086% |
| mAP at IoU 0.50–0.95 | **70.456%** | 70.157% |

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

## Verification

[GitHub Actions](.github/workflows/verify.yml) checks dependencies, seven command-line entry points and the regression suite on Python 3.13 and 3.14. To run the tests locally, start in the project root after installing the dependencies.

```bash
python -m pip check
python -m unittest discover -s tests -v
```

<details>
<summary><strong>What the tests cover</strong></summary>

| Suite | Coverage |
| --- | --- |
| [App](tests/test_app.py) | Demo timestamps, return to upload, local startup, photo replacement, real YOLO inference, cached views, mixed alerts and score filtering |
| [Data](tests/test_data.py) · [Proposals](tests/test_proposals.py) | File pairs, normalized labels, split isolation, source preservation and proposal review |
| [Segmentation](tests/test_segmentation.py) | Checkpoint validation, CPU attention equivalence, box prompts, overlapping masks and exports |
| [Demo exports](tests/test_demo.py) | Saved CSV schema, type mappings, image dimensions and white pixel counts for the three recorded inputs |
| [Evaluation](tests/test_evaluation.py) | Held-out splits, mask alignment, IoU, Dice, missed detections and false positives |

Tests use the bundled detector and controlled segmentation and evaluation fixtures. The [recorded walkthrough](#demo-video) uses the real SAM ViT-B weights.

</details>

## Project structure

Start with [`app.py`](app.py). It opens the [photo workspace](interface/workspace.py) by default and the [video player](interface/demo.py) when the URL includes `?demo=`.

```text
SkyWarden/
├── app.py                Streamlit entry point
├── interface/
│   ├── workspace.py      Photo upload and results
│   ├── session.py        Predictions and mask cache
│   ├── demo.py           Video and chapter links
│   └── assets/           Header, logo and artwork
├── core/
│   ├── weights.py        Detector loading and checks
│   ├── detector.py       Image checks and YOLO boxes
│   ├── segmentation.py   SAM masks and overlays
│   ├── sam_cpu.py        CPU attention for SAM
│   ├── render.py         PNG and CSV exports
│   └── train.py          Training and fine-tuning
├── data/                 Class IDs, labels and splits
├── evaluation/           Detector and mask metrics
├── models/best.pt        Bundled YOLOv8m weights
├── samples/              Photos for the walkthrough
├── tests/                Regression and smoke tests
├── docs/
│   ├── README.md         Documentation index
│   ├── guides/           Walkthrough, data and testing
│   ├── architecture/     Pipeline and export formats
│   ├── operations/       Setup and troubleshooting
│   ├── assets/           Demo, screenshots and exports
│   ├── results/          Training and validation plots
│   └── licenses/         Third-party license text
├── .github/workflows/    Automated checks
├── .streamlit/           Theme and page settings
├── requirements.txt      Python dependencies
└── packages.txt          Linux system libraries
```

**Follow one upload** · [Detect aircraft](core/detector.py) → [Look up the label](data/common.py) → [Trace the outline](core/segmentation.py) → [Export the result](core/render.py)

[Sample photos](samples/) · [Example exports](docs/assets/exports/) · [Training plots](docs/results/) · [Documentation index](docs/README.md)

## Limitations and privacy

- The model can miss aircraft or confuse similar types. An empty result only means no detection cleared the cutoff.
- The **Friend / Enemy** label depends on the predicted type. Different types can share a label, so a type error can either change the label or go unnoticed. Use the app for visual exploration only.
- SAM’s quality value is an internal estimate and can exceed 1. Measuring overlap requires a labeled reference mask.
- The hosted app processes uploads on the server. For private photos, use the local installation.

## Licensing and reuse

SkyWarden has no repository-wide license. The [upstream project](https://github.com/ashishsps20/SkyWarden/blob/84aea6c98d82f25cb6035539574df34dae0e2f72/README.md#license) also specifies no license. This fork grants no additional rights to upstream material. Existing licenses and permissions remain in effect.

| Component | Source and terms |
| --- | --- |
| YOLO and [`models/best.pt`](models/best.pt) | The checkpoint records Ultralytics 8.3.73 and AGPL-3.0. The [training code](https://github.com/ultralytics/ultralytics/blob/v8.3.73/ultralytics/engine/trainer.py) writes that field automatically. See the [AGPL-3.0 text](docs/licenses/Ultralytics-AGPL-3.0.txt) and [Ultralytics licensing terms](https://www.ultralytics.com/license). |
| Segment Anything | Meta publishes the [SAM model under Apache 2.0](https://github.com/facebookresearch/segment-anything#license). SkyWarden downloads its weights separately. |
| Photos, results and demo | The three JPEGs in [samples](samples/) and the [archived results](docs/results/) come from [upstream](https://github.com/ashishsps20/SkyWarden/tree/84aea6c98d82f25cb6035539574df34dae0e2f72). No separate redistribution grant was found for the images. Check the image rights before reusing the photos, validation examples, test sheet, overlays, screenshots or recording. |

See [dataset provenance](docs/guides/dataset.md#source-and-label-provenance) for the training data and its separate terms.

[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Security and private reporting](SECURITY.md)
