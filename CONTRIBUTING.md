# Contributing to SkyWarden

Start with the [quick start](README.md#quick-start). Keep the Streamlit launcher in [app.py](app.py) and the page and assets in [interface/](interface/). Use [core/](core/) for model code, [data/](data/) for dataset tools and [evaluation/](evaluation/) for offline metrics. The [documentation index](docs/README.md) links to each workflow.

## Before submitting

1. Work on a branch and keep changes focused. Update related documentation and tests.
2. Run the regression suite in a Python 3.13 environment from the repository root.

   ```bash
   python -m pip check
   python -m unittest discover -s tests -v
   ```

3. For interface changes, follow the [walkthrough](docs/guides/walkthrough.md). Try the [two-photo sheet](samples/paired.png) at 25%, 80% and 100%. The warning, visible boxes, mask, table and downloads should change together.
4. For training changes, the separate `python tests/smoke_training.py` command runs short synthetic experiments. Keep real datasets and run outputs outside version control.
5. Describe the checks performed and any limitations. Include screenshots for UI changes. For third-party code, weights or media, identify the source and the terms that allow redistribution. Review [licensing and reuse](README.md#licensing-and-reuse) before including derived images or recordings.

For category changes, keep the [77 class IDs](docs/guides/dataset.md#aircraft-class-ids) in checkpoint order. Check that every type belongs to exactly one category, and update the lookup tests and documentation together.

Protect human labels and split boundaries. Keep saved validation metrics, new test results and per-photo scores distinct. Changes to mask generation should document the SAM variant and any assumptions about coordinates.

## Documentation and demo files

Follow the [recording and release checklist](docs/operations/deployment.md#replace-the-recording). Use the same MP4 for the README attachment, Streamlit player and offline player. Capture both [product tour](README.md#product-tour) panels at the same browser width, from the view selector through **Box coordinates**. Leave the page header and uploader outside both images. Keep each table column at 50% so GitHub displays the panels at the same height even when the captions differ in length.

Save overlays, binary masks and CSV rows from the current app. The [demo tests](tests/test_demo.py) check screenshot dimensions, export fields, type mapping and mask counts. Keep the three download sets separate. The app uses the same filenames for each input.

## Security

Use [private reporting](SECURITY.md) for security concerns.
