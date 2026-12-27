# Troubleshooting

[Run locally](../../README.md#2-quick-start) · [Checkpoint setup](deployment.md#checkpoints) · [Data layout](../guides/dataset.md)

| Symptom | What to check |
|---|---|
| Community Cloud shows “Error running app” | Check the latest **Manage app** logs for a startup error. If a deployment stalls after installation, [reboot the app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) from the workspace, then try **Banking turn**. |
| “Could not process this photo” | Try **Banking turn**. If the sample also fails, check the server logs for `Detection failed`. This happens before SAM starts. After a dependency update, use **Manage app → ⋮ → Reboot app** to restart the server. Refreshing the page leaves the server running. |
| Missing detector | Check `models/best.pt` and the value of `YOLO_MODEL_PATH`. Use the actual checkpoint file. An HTML download or a Git LFS pointer cannot load. |
| Incompatible labels | The detector must use the 77 [ordered class names](../../skywarden/data/common.py) and a detection head. |
| First run waits at Preparing SAM | The default download needs network access to Meta's file server, write access to `models/` and space for a 375 MB file. Follow the [offline instructions](deployment.md#checkpoints) if needed. |
| SAM ViT-B checksum mismatch | Move the existing default `.pth` file aside. Run `python -m skywarden.segmentation --download` to fetch a verified copy. Use a separate `SAM_CHECKPOINT` path for custom weights. |
| SAM could not finish | Review the server logs, match the variant and file, and check available RAM. Try `SAM_DEVICE=cpu` if CUDA is unavailable. Check the local file digest before replacing a corrupt download. |
| Photo appears without a box | Lower **Minimum score** to 25%. If no detection remains, SAM has no prompt. A missed detection is possible. |
| Box preview only | The second stage could not complete. Restore the SAM checkpoint or resolve the server error before using the segmented image or binary mask. |
| Different pixel coordinates | Use the oriented dimensions below the photo. The app limits the long edge to 2,048 pixels. The browser scales previews independently. |
| Rejected upload | Use a valid JPEG, PNG, BMP or TIFF of at most 20 MB, 20 megapixels and 8,192 pixels per side. |
| Port in use | Start with `python -m streamlit run app.py --server.port 8502`. |
| Conversion stopped | Check for missing pairs, invalid dimensions, unknown classes, duplicate images across splits and existing outputs. Pick a new destination outside the source tree. |

## Demo playback

- Play the video in the [rendered README](../../README.md#demo-video). If the player is missing or the bare attachment URL returns 404, use the [chapter player](https://arpan01574.github.io/SkyWarden/).
- In a local copy, open [index.html](../assets/demo/index.html) in a browser. Keep `SkyWarden-demo.mp4` beside it. Choose **Fit** to return from a zoomed view.
- If your browser cannot play the MP4, open the [transcript](../guides/walkthrough.md#transcript) or use an H.264-capable video player.

## Installation

Use a clean Python 3.13 environment, install [requirements.txt](../../requirements.txt) and run `python -m pip check`. Install one OpenCV distribution. Linux hosts may need the libraries in [packages.txt](../../packages.txt). For a slow CPU, allow the first segmentation to finish before changing photos. Switching views reuses the current prediction.

## Reporting a problem

Include the command, platform, relevant package versions, step that failed and a redacted traceback. Use one of the [public samples](../../samples/) when possible. Follow the [private reporting instructions](../../SECURITY.md) for vulnerabilities.
