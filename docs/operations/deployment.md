# Running SkyWarden on another machine

[Quick start](../../README.md#quick-start) · [Architecture](../architecture/pipeline.md) · [Troubleshooting](troubleshooting.md)

## Checkpoints

Install [requirements.txt](../../requirements.txt) in a Python 3.13 virtual environment. The detector lives in [models/best.pt](../../models/best.pt). The app downloads [Meta's SAM ViT-B weights](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) on first use when the default file is missing. To prepare a machine before starting the server, run both commands from the repository root.

```bash
python -m core.segmentation --download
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

The public Community Cloud app uses the `main` branch, `app.py` and Python 3.14. The local setup uses Python 3.13. [packages.txt](../../packages.txt) lists Linux system libraries. The Python requirements select CPU wheels for Linux x86-64. Deploy the repository root. The entry point imports [the interface](../../interface/), [model code](../../core/) and [data tools](../../data/). Include the [interface assets](../../interface/assets/), `models/best.pt` and `.streamlit/config.toml`. The photos in `samples/` support tests and manual uploads.

SkyWarden memory-maps compatible SAM checkpoints and [processes global attention heads sequentially on CPU](../architecture/pipeline.md#cpu-memory-use). The server still needs room for both models, image embeddings and concurrent sessions. If the host discards local files on restart, it may need to fetch SAM again. Confirm network access and writable storage before relying on a hosted instance. The [offline player](../assets/demo/index.html) works locally without the models.

## Verify a deployment

The [verification workflow](../../.github/workflows/verify.yml) checks dependencies, starts each command with `--help` and runs the regression suite on Python 3.13 and 3.14. Model accuracy evaluation stays manual. Streamlit deploys the branch configured in its hosting settings.

1. Open the deployed app while signed out. The uploader should start empty.
2. Upload [be200.jpg](../../samples/be200.jpg). Wait for **SAM masks ready**. Check the green Friend label, the score and the [three downloads](../guides/walkthrough.md#recorded-results).
3. Use **+** to replace the photo with [us2.jpg](../../samples/us2.jpg). Check the red Enemy warning. Raise **Minimum score** to 95%, verify that the alert and exports disappear, then restore 25%.
4. Try [paired.png](../../samples/paired.png). Look for one box of each color and a red summary. At 80%, only the red box should remain. Open **Explore mask coverage** to confirm the table also changes.
5. Clear and reselect a file. Repeat on a narrow screen. If a rejected replacement leaves the old results on screen or SAM never completes, see [troubleshooting](troubleshooting.md).

## Demo playback

Streamlit is the only hosted deployment. The [verification workflow](../../.github/workflows/verify.yml) runs tests. Community Cloud serves the [photo explorer](https://skywarden.streamlit.app/) and the [video player](https://skywarden.streamlit.app/?demo=0) from the same app. The player opens the bundled MP4 without loading YOLO or SAM. Append `?demo=81` to start at 1:21. Choose **Try a photo** to return to the uploader.

GitHub plays the matching attachment directly in the [README](../../README.md#demo-video). To use the chapter buttons offline, open [index.html](../assets/demo/index.html) in a local clone. Keep the poster and MP4 beside it. The offline player accepts a fragment such as `index.html#t=51`.

### Replace the recording

1. Record the current interface using shareable inputs and both checkpoints. Keep inference waits and any edits clear in the walkthrough. Save the real downloads for comparison.
2. Replace the [MP4 and poster](../assets/demo/) in place. Encode H.264 video with AAC sound and put the MP4 index before the media data for faster seeking. Check the [GitHub upload limits](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files).
3. Update chapter offsets, duration, [transcript](../guides/walkthrough.md#transcript), screenshots and [example files](../assets/exports/). Update the duration in [the Streamlit player](../../interface/demo.py) and the offline timeline. Use `?demo=` followed by elapsed seconds in hosted links.
4. Upload the MP4 as a GitHub attachment and put its URL on its own line under [Demo video](../../README.md#demo-video). Keep one active recording. Check the rendered README while signed out, including audio and a seek near the end.
5. Test [the mixed example at 1:21](https://skywarden.streamlit.app/?demo=81), the return to the uploader and the offline controls. Check that the video in the README matches the checked-in MP4.
