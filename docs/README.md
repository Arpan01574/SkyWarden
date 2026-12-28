# SkyWarden documentation

[Watch the 1:48 demo](../README.md#demo-video) · [Try the Streamlit app](https://skywarden.streamlit.app/) · [Run locally](../README.md#quick-start)

Watch the [Friend result](https://skywarden.streamlit.app/?demo=10), [Enemy warning](https://skywarden.streamlit.app/?demo=51) or [two-photo test](https://skywarden.streamlit.app/?demo=81) in a browser. The recording and hosted player work without a local Python installation. For local inference, use Python 3.13, the bundled YOLO detector and the [verified SAM ViT-B checkpoint](operations/deployment.md#checkpoints).

| I want to… | Where to start |
| --- | --- |
| Repeat the three uploads | [Illustrated walkthrough](guides/walkthrough.md) · [Transcript](guides/walkthrough.md#transcript) |
| Watch or seek to a chapter | [Streamlit player](https://skywarden.streamlit.app/?demo=0) · [Offline instructions](operations/deployment.md#demo-playback) · [MP4](assets/demo/SkyWarden-demo.mp4) |
| Interpret the alert | [Type lookup and priority](architecture/pipeline.md#how-the-alert-changes) · [Example predictions](guides/walkthrough.md#recorded-results) |
| Understand how a detection prompts SAM | [Image and box coordinates](architecture/pipeline.md#one-coordinate-system) · [Session caching](architecture/pipeline.md#session-boundaries) |
| Check the demo measurements | [Side-by-side comparison](../README.md#mask-analysis) · [CSV](assets/exports/skywarden.csv) · [Verify the pixel count](guides/walkthrough.md#verify-the-pixel-count) |
| Check the source of the 77 labels | [Dataset and checkpoint provenance](guides/dataset.md#source-and-label-provenance) |
| Look up an aircraft label or export field | [All 77 class IDs](guides/dataset.md#aircraft-class-ids) · [Friend and enemy categories](guides/dataset.md#friend-and-enemy-categories) · [Reading the exports](architecture/pipeline.md#reading-the-exports) |
| Prepare labeled photos and training splits | [Dataset guide](guides/dataset.md) · [SAM proposals for human review](guides/dataset.md#sam-proposals-for-human-review) |
| Train or fine-tune a detector | [Training commands](guides/dataset.md#training-commands) · [Training stages](../core/train.py) |
| Test a detector on new photos | [Prepare a test-only dataset](guides/evaluation.md#prepare-an-independent-test-set) · [Detector evaluation](guides/evaluation.md#detector-evaluation) |
| Evaluate segmentation | [SAM with labeled boxes](guides/evaluation.md#sam-with-labeled-boxes) · [Full pipeline](guides/evaluation.md#full-pipeline) |
| Inspect the original detector evidence | [Validation results](../README.md#validation-results) · [Archived plots](results/) |
| Set up another machine or a server | [Checkpoints and deployment](operations/deployment.md) · [Troubleshooting](operations/troubleshooting.md) |
| Verify a checkout | [Regression suite](../README.md#verification) · [Python 3.13 and 3.14 runs](https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml) · [Workflow source](../.github/workflows/verify.yml) |
| Check the public release | [Streamlit checks](operations/deployment.md#verify-a-deployment) · [Video playback](operations/deployment.md#demo-playback) |
| Review or change the code | [Project structure](../README.md#project-structure) · [Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) |

For offline playback, open `docs/assets/demo/index.html` from a local copy. The player reads the adjacent MP4. Use the timeline to scrub, select any of the 11 chapters or skip ten seconds in either direction. Zoom in to inspect the values on screen.
