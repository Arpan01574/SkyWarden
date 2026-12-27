# Contributing to SkyWarden

Start with the [quick start](README.md#2-quick-start). Keep the entry point in `app.py`, the interface in `skywarden/ui/`, reusable inference code in `skywarden/` and dataset tools in `skywarden/data/`. Use paths relative to the project or explicit command-line arguments. See the [documentation index](docs/README.md) for the guides that describe each part of the application.

## Before submitting

1. Work on a branch and keep changes focused. Update related documentation and tests.
2. Run the regression suite in a Python 3.13 environment from the repository root.

   ```bash
   python -m pip check
   python -m unittest discover -s tests -v
   ```

3. For interface changes, follow the [walkthrough](docs/guides/walkthrough.md). Confirm that changing **Minimum score** updates both the mask and the available downloads.
4. For training changes, the separate `python tests/smoke_training.py` command runs short synthetic experiments. Keep real datasets and run outputs outside version control.
5. Describe the checks performed and any limitations. Include screenshots for UI changes. Use only media you can share.

Protect human labels and split boundaries. Keep saved validation metrics, new test results and per-photo scores distinct. Changes to mask generation should document the SAM variant and any assumptions about coordinates.

## Documentation and demo files

Keep the recording and player together under [docs/assets/demo/](docs/assets/demo/). When replacing the video, update the README attachment, chapter times and [transcript](docs/guides/walkthrough.md#transcript). Test seeking on GitHub and in the offline player.

## Security

Use [private reporting](SECURITY.md) for security concerns.
