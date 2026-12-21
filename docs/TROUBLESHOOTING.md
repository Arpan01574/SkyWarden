# Troubleshooting

## Model startup

The normal path is `models/best.pt`. If the app reports missing weights, check for a stale `YOLO_MODEL_PATH` in the environment or local `.env`. Remove an obsolete override to restore the default. Keep the working directory separate from training outputs. Replacement checkpoints must be trusted local detection models with the ordered names in [common.py](../preprocessing/common.py).

## Dependencies

Use a clean Python 3.13 virtual environment. Install `requirements.txt` for the app or `requirements-training.txt` for all tools, then run `python -m pip check`. Install only one OpenCV provider. The manifest uses `opencv-python`. For Linux, install the system libraries in [packages.txt](../packages.txt). If a virtual environment contains multiple OpenCV providers, recreate it using the current manifest.

## Uploads and predictions

Try the built-in sample. For custom images, use a valid JPEG, PNG, BMP or TIFF within the limits shown by the uploader. Resave unsupported or damaged files in an accepted format. If detection returns no boxes, the model could have missed objects. A high model score can still accompany an incorrect type.

## Port conflicts

Use `python -m streamlit run app.py --server.port 8502` to start on a different port. Check the terminal for the actual URL.

## Data preparation

Choose a fresh output path outside your source tree. If a converter stops, check the reported filename, dimensions, class names and coordinates. Verify there is one CSV per image and that the same file content does not cross splits. The [data guide](DATASET.md) covers the expected layouts and the optional SAM dependencies.

## Verification

Run `python -m unittest discover -s tests -v` for regression tests and `python tests/smoke_training.py` for temporary one-epoch CPU runs. The smoke tests use synthetic images. Their scores have no bearing on the shipped model.
