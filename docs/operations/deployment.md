# Running SkyWarden on another machine

[Quick start](../../README.md#2-quick-start) · [Architecture](../architecture/pipeline.md) · [Troubleshooting](troubleshooting.md)

## Checkpoints

Install [requirements.txt](../../requirements.txt) in a Python 3.13 virtual environment. The detector lives in [models/best.pt](../../models/best.pt). The app downloads [Meta's SAM ViT-B weights](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) on first use when the default file is missing. To prepare a machine before starting the server, run both commands from the repository root.

```bash
python -m skywarden.segmentation --download
python -m streamlit run app.py
```

The first command verifies an existing default checkpoint or downloads it if absent. A mismatch stops the command and leaves the original file untouched. The app also checks the default file when loading SAM. A fresh download needs a writable `models/` directory and approximately 375 MB of disk space. For offline use, copy the verified checkpoint to the same path on the target machine. Install dependencies before disconnecting.

| Setting | Default | Purpose |
|---|---|---|
| `YOLO_MODEL_PATH` | `models/best.pt` | Trusted local detector with 77 matching labels |
| `SAM_VARIANT` | `vit_b` | Select `vit_b`, `vit_l` or `vit_h` |
| `SAM_CHECKPOINT` | `models/sam_vit_b_01ec64.pth` for ViT-B | Match the file to the chosen [SAM variant](https://github.com/facebookresearch/segment-anything#model-checkpoints) |
| `SAM_DEVICE` | `auto` | Use available CUDA or fall back to CPU. Explicit choices are `cuda` and `cpu`. |

The app reads environment variables first, then the local `.env`. Relative checkpoint paths start at the repository root. Only the default ViT-B path supports automatic download. Supply your own trusted files for ViT-L, ViT-H and custom paths. The command-line proposal tool takes its own arguments.

Expected SHA-256 for `sam_vit_b_01ec64.pth` (375,042,383 bytes)

```text
ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912
```

## Streamlit deployment

The public Community Cloud app uses the `main` branch, `app.py` and Python 3.14. The local setup uses Python 3.13. [packages.txt](../../packages.txt) lists Linux system libraries. The Python requirements select CPU wheels for Linux x86-64. Keep the entire [skywarden package](../../skywarden/), including the HTML and SVG files under `skywarden/ui/`, alongside `models/best.pt`, `samples/` and `.streamlit/config.toml`.

SkyWarden memory-maps compatible SAM checkpoints and [processes global attention heads sequentially on CPU](../architecture/pipeline.md#cpu-memory-use). The server still needs room for both models, image embeddings and concurrent sessions. If the host discards local files on restart, it may need to fetch SAM again. Confirm network access and writable storage before relying on a hosted instance. The [offline player](../assets/demo/index.html) works locally without the models.

## Verify a deployment

The [verification workflow](../../.github/workflows/verify.yml) checks dependencies, starts each command with `--help` and runs the regression suite on Python 3.13 and 3.14. Model accuracy evaluation stays manual. Streamlit deploys the branch configured in its hosting settings.

1. Open the deployed app in a signed-out browser. Choose **Banking turn** and look for **SAM masks ready**.
2. Open **Mask**, then raise and lower **Minimum score**. Confirm the export controls follow the visible detections.
3. Upload the [side-view sample](../../samples/be200.jpg). Check that **Explore mask coverage** and the downloaded PNG agree.
4. Repeat the sample check on a narrow screen. If only a box preview appears, consult [troubleshooting](troubleshooting.md) before treating segmentation as available.

## Demo playback

The README uses a GitHub video attachment. Check it on the rendered repository page while signed out. The [chapter player](https://arpan01574.github.io/SkyWarden/) uses the MP4 stored in the repository and runs independently of Streamlit.

After verification succeeds on `main`, the player job publishes only the HTML, MP4, poster and logo to GitHub Pages. The repository uses **Settings → Pages → GitHub Actions** as its source. Pull requests and other forks skip publication. The local HTML keeps its relative paths for offline viewing.
