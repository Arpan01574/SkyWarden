<div align="center">
  <img src="interface/assets/mark.svg" width="68" height="68" alt="">
  <h1>SkyWarden</h1>
  <p><strong>Aircraft detection and segmentation from a single photo.</strong><br>
  Explore 77 aircraft types, trace an aircraft’s outline and see why the app assigns a Friend or Enemy label.</p>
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
    <a href="#demo-video">Demo video</a> ·
    <a href="#product-tour">Product tour</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#mask-analysis">Mask analysis</a><br>
    <a href="#architecture">Architecture</a> ·
    <a href="#data-and-training">Data and training</a> ·
    <a href="#validation-results">Results</a> ·
    <a href="#verification">Verification</a> ·
    <a href="docs/README.md">Documentation</a>
  </p>
</div>

## Demo video

**1:48 · What turns the warning red?** Follow a photo through detection, mask generation and export. Switch photos at **0:51** to see the Enemy alert. At **1:21**, watch the same slider filter two predictions in one frame.

https://github.com/user-attachments/assets/ec213543-10ad-475e-a8d0-3caf2220cd9c

[Open the chapter player](https://arpan01574.github.io/SkyWarden/) · [0:32 Coverage](https://arpan01574.github.io/SkyWarden/#t=32) · [0:51 Enemy alert](https://arpan01574.github.io/SkyWarden/#t=51) · [1:21 Both labels](https://arpan01574.github.io/SkyWarden/#t=81) · [Transcript](docs/guides/walkthrough.md#transcript) · [Download MP4](https://arpan01574.github.io/SkyWarden/SkyWarden-demo.mp4)

Recorded in one local Streamlit session with the bundled detector and SAM ViT-B. The walkthrough includes AI narration, English captions and shortened model waits. To watch offline, open [index.html](docs/assets/demo/index.html) from a local copy.

## Product tour

### Why the banner changes

YOLO predicts an aircraft type and a score. SkyWarden looks up the type in a [fixed list](docs/guides/dataset.md#friend-and-enemy-categories) of **42 Friend** and **35 Enemy** classes. The alert reflects the detections that meet the current cutoff.

**Friend and Enemy are demonstration labels.** A photograph cannot establish who operates the aircraft, its intent or whether a situation is safe. Even a high-scoring prediction can be wrong.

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

Use **+** to switch photos or **×** to clear the upload. The sample filenames differ from the predicted labels. Neither sample has a verified annotation. The model reads the pixels and ignores the filename.

### Try two labels in one frame

Upload [paired.png](samples/paired.png), a test sheet made from two separate photos. At **25%**, both boxes appear. The red warning takes priority while any Enemy prediction is visible. Move **Minimum score** to **80%**. The green box disappears and the red one remains. At **100%** neither prediction qualifies, so the alert and downloads disappear.

[![Two photos side by side with U2 marked Enemy at 97.8% and F16 marked Friend at 64.5%. The summary counts one of each.](docs/assets/screenshots/paired.png)](docs/assets/screenshots/paired.png)

Return to **25%** and open **Explore mask coverage**. The [binary mask](docs/assets/exports/paired/skywarden-mask.png) has gaps in the left aircraft even though YOLO scored the box at **97.8%**. The [CSV](docs/assets/exports/paired/skywarden.csv) records each mask separately. A detection score and a pixel count answer different questions.

[Repeat the walkthrough](docs/guides/walkthrough.md) · [Read the export fields](docs/architecture/pipeline.md#reading-the-exports)

## Quick start

Use Python 3.13 locally. Both models support CPU inference. The initial install needs internet access for packages and the SAM checkpoint.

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

Open the local URL and choose **Upload**. To repeat the walkthrough, select [`samples/be200.jpg`](samples/be200.jpg). The uploader accepts one JPEG, PNG, BMP or TIFF up to 20 MB, 20 megapixels and 8,192 pixels per side. Removing the photo clears its results. On later visits, `python app.py` also starts the app using the project environment.

| Model | How it is loaded |
| --- | --- |
| YOLOv8m | The repository includes the [detector](models/best.pt) and its [77 ordered labels](docs/guides/dataset.md#aircraft-class-ids). |
| SAM ViT-B | The preparation command downloads the 375 MB checkpoint from Meta and verifies its SHA-256 checksum. The app can fetch it on first use. For offline use, place the verified file in `models/sam_vit_b_01ec64.pth`. |

[Checkpoint paths and devices](docs/operations/deployment.md#checkpoints) · [Deployment checks](docs/operations/deployment.md#verify-a-deployment) · [Troubleshooting](docs/operations/troubleshooting.md)

## Mask analysis

Choose **Original** for the source, **Compare** for a side-by-side view or **Mask** for the selected pixels. On `be200.jpg`, the rectangle covers **50.1%** of the frame because it includes sky. The mask covers **17.8%**.

| [Original photo](samples/be200.jpg) | [Detection and overlay](docs/assets/exports/skywarden.png) | [Binary SAM mask](docs/assets/exports/skywarden-mask.png) |
| :---: | :---: | :---: |
| ![Uploaded side view](samples/be200.jpg) | ![YOLO box and segmented aircraft in green](docs/assets/exports/skywarden.png) | ![White pixels marking the selected area](docs/assets/exports/skywarden-mask.png) |
| 513 × 345 pixels | 88,740 pixels in the box | 31,483 pixels in the mask |

The [CSV](docs/assets/exports/skywarden.csv) reports `mask_pixels = 31483`. The white area in the PNG gives the same count. Dividing by **176,985** total pixels gives **17.8% coverage**. When masks overlap, SkyWarden counts shared pixels once in the frame total and keeps each object's area in its own CSV row.

[Verify the count with Pillow](docs/guides/walkthrough.md#verify-the-pixel-count) · [View the coverage panel](docs/assets/screenshots/coverage.png) · [Export fields](docs/architecture/pipeline.md#reading-the-exports)

## Architecture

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

| Stage | Implementation | Responsibility |
| --- | --- | --- |
| Prepare | [Image loader](core/detector.py) | Validate the upload, apply orientation and limit the long edge to 2,048 pixels. |
| Detect | [Model loader](core/weights.py) · [Detector](core/detector.py) | Validate the checkpoint and label order, predict type, score and bounds in one pass, and map each class to **Friend** (42), **Enemy** (35) or **Unknown**. |
| Segment | [SAM](core/segmentation.py) · [CPU attention](core/sam_cpu.py) | Encode the photo once and use each box as a prompt. On CPU, process global attention heads sequentially to reduce peak memory. |
| Inspect | [Workspace](interface/workspace.py) · [Session](interface/session.py) | Reuse the current prediction and masks as the viewer changes the cutoff and view, keeping alerts and counts in sync. |
| Export | [Renderer](core/render.py) | Draw green/red/slate overlays by allegiance and save a segmented PNG, binary mask and per-detection CSV including `allegiance`. |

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

The bundled detector has **25,900,903 parameters** and a 20-epoch training history. The checkpoint summary and the final epoch record slightly different validation scores.

| Detection metric | Saved checkpoint | Final history row |
|---|---:|---:|
| Precision | **81.434%** | 78.643% |
| Recall | **67.908%** | 69.346% |
| mAP at IoU 0.50 | **76.219%** | 76.086% |
| mAP at IoU 0.50–0.95 | **70.456%** | 70.157% |

These are historical detector validation scores. The original split manifest is unavailable. Independent detector performance and SAM mask accuracy remain unmeasured.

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

Run the regression suite from the project root after installing the dependencies.

```bash
python -m pip check
python -m unittest discover -s tests -v
```

| Suite | Coverage |
| --- | --- |
| [App](tests/test_app.py) | Local startup, upload limits, invalid replacements, repeat uploads, real YOLO inference, cached views, mixed alerts, score filtering and filename-independent results |
| [Data](tests/test_data.py) · [Proposals](tests/test_proposals.py) | File pairs, normalized labels, split isolation, source preservation and proposal review |
| [Segmentation](tests/test_segmentation.py) | Checkpoint validation, CPU attention equivalence, box prompts, overlapping masks and exports |
| [Demo exports](tests/test_demo.py) | Saved CSV schema, type mappings, image dimensions and white pixel counts for the three recorded inputs |
| [Evaluation](tests/test_evaluation.py) | Held-out splits, mask alignment, IoU, Dice, missed detections and false positives |

[GitHub Actions](.github/workflows/verify.yml) checks dependencies, seven command-line entry points and the regression suite on Python 3.13 and 3.14. Tests use the bundled detector and controlled segmentation and evaluation fixtures. The [recorded walkthrough](#demo-video) uses the real SAM ViT-B weights.

## Project structure

| Path | Contents |
| --- | --- |
| [`app.py`](app.py) · [`.streamlit/`](.streamlit/) | Local and hosted launcher, theme and page settings |
| [`interface/`](interface/) · [`interface/assets/`](interface/assets/) | Upload screen, results panel, session state and branding |
| [`core/`](core/) | Model loading, detection, segmentation, rendering and training |
| [`data/`](data/) | Class names, annotation conversion, split checks and proposals |
| [`evaluation/`](evaluation/) | Offline detector and mask reports |
| [`models/`](models/) · [`samples/`](samples/) | Detector checkpoint and photos for tests or manual upload |
| [`docs/`](docs/README.md) | Guides, [recording](docs/assets/demo/), [example exports](docs/assets/exports/) and [historical plots](docs/results/) |
| [`tests/`](tests/) · [`.github/`](.github/) | Regression tests, verification and demo publishing |

## Limitations and privacy

- The model can miss aircraft or confuse similar types. An empty result only means no detection cleared the cutoff.
- The **Friend / Enemy** label depends on the predicted type. Different types can share a label, so a type error can either change the label or go unnoticed. Use the app for visual exploration only.
- SAM’s quality value is an internal estimate and can exceed 1. Measuring overlap requires a labeled reference mask.
- The hosted app processes uploads on the server. For private photos, use the local installation.

[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Security and private reporting](SECURITY.md)
