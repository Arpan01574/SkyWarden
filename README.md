# SkyWarden

[Open the Streamlit demo](https://skywarden.streamlit.app/) · [Verification workflow](https://github.com/Arpan01574/SkyWarden/actions/workflows/deploy.yml)

SkyWarden uses a YOLOv8m detector to locate and label 77 aircraft types in still images. Select **Try a sample image** or upload a photo to see bounding boxes, predicted types and model scores. The model can miss aircraft and confuse similar shapes. An image alone cannot establish allegiance, intent or safety.

![Bundled example image](images/sample_f16.jpg)

## Run locally

Use Python 3.13. The [trained checkpoint](models/best.pt) is included. No API key or separate model download is required.

```bash
git clone https://github.com/Arpan01574/SkyWarden.git
cd SkyWarden
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash, then run the following commands.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The shortcut `python app.py` also works. To use a different trusted checkpoint with the same 77 labels, set `YOLO_MODEL_PATH` in the environment or local `.env`. Relative paths resolve from the project directory.

## How the demo works

1. [app.py](app.py) accepts JPEG, PNG, BMP and TIFF images. The limits are 20 MB, 20 megapixels and 8,192 pixels per side.
2. [detector.py](detector.py) handles orientation and color conversion, limits the long edge to 2,048 pixels, and loads the detector on first use. It checks the model task and ordered class names.
3. The app displays scores of at least 25%. Colors distinguish predicted types. An empty prediction means the model found no aircraft above the threshold.

## Evaluation evidence

The checkpoint contains 25,900,903 parameters and a 20-epoch history. Its saved validation metrics differ slightly from the final history row.

| Detection metric | Saved checkpoint | Final history row |
|---|---:|---:|
| Precision | 0.81434 | 0.78643 |
| Recall | 0.67908 | 0.69346 |
| mAP at IoU 0.50 | 0.76219 | 0.76086 |
| mAP at IoU 0.50–0.95 | 0.70456 | 0.70157 |

These measurements come from the stored validation record. The original split manifest is unavailable, so independent test performance remains unverified. The [example files](images/) are informal demonstrations. Their filenames can disagree with the model.

[Training curves](results/results.png) · [Precision–recall plot](results/PR_curve.png) · [Confusion matrix](results/confusion_matrix_normalized.png) · [Validation predictions](results/val_batch0_pred.jpg)

## Data preparation and training

See the [dataset guide](docs/DATASET.md) for input layouts, safe conversion, optional SAM proposals and the commands for each stage. The converters copy data to a new destination and write `dataset.yaml` plus a split manifest. Existing outputs are protected. Keep the input, converted data and training runs in separate directories.

The scripts support new experiments. Exact reproduction of the original weights also requires the original inputs, splits and starting checkpoint.

## Verification

```bash
python -m pip install -r requirements-training.txt
python -m pip check
python -m unittest discover -s tests -v
python tests/smoke_training.py
```

The regression suite loads the actual model and tests the Streamlit interface, invalid inputs, label order, data preservation and repeat conversions. SAM file handling uses a simulated predictor. The CPU smoke test runs one epoch per stage on temporary synthetic images. These checks do not measure accuracy. [GitHub Actions](.github/workflows/deploy.yml) runs the suite. Streamlit hosting is configured separately.

## Project documentation

[Architecture](docs/ARCHITECTURE.md) · [Deployment](docs/DEPLOYMENT.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Attribution and licensing

This fork builds on [the original SkyWarden repository](https://github.com/ashishsps20/SkyWarden). Credit the original contributors when citing the project. There is no project-level license file. Check the applicable terms before redistributing code, images, weights or data.

The project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [PyTorch](https://pytorch.org/), [Meta Segment Anything](https://github.com/facebookresearch/segment-anything) and the [Military Aircraft Detection Dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/data).

## Contributors

| Name | Role | GitHub |
|---|---|---|
| Ashish Gautam | Project Maintainer | [@ashishsps20](https://github.com/ashishsps20) |
| Arpan Pethkar | Core Contributor | [@Arpan01574](https://github.com/Arpan01574) |
| Alok Shukla | Contributor | [@alok027-glitch](https://github.com/alok027-glitch) |

