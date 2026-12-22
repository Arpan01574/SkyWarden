# Troubleshooting

[Run locally](../../README.md#quick-start) · [Checkpoint setup](deployment.md#checkpoints) · [Data layout](../guides/dataset.md)

| Symptom | What to check |
|---|---|
| Community Cloud shows “Error running app” | Check the latest **Manage app** logs for a startup error. If a deployment stalls after installation, [reboot the app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) from the workspace, then upload [a test photo](../../samples/f16.jpg). |
| “Could not process this photo” | Upload [a known photo](../../samples/be200.jpg). If it also fails, check the server logs for `Detection failed`. This happens before SAM starts. After a dependency update, use **Manage app → ⋮ → Reboot app** to restart the server. Refreshing the page leaves the server running. |
| Missing detector | Check `models/best.pt` and the value of `YOLO_MODEL_PATH`. Use the actual checkpoint file. An HTML download or a Git LFS pointer cannot load. |
| Incompatible labels | The detector must use the 77 [ordered class names](../../data/common.py) and a detection head. |
| First run waits at Preparing SAM | The default download needs network access to Meta's file server, write access to `models/` and space for a 375 MB file. Follow the [offline instructions](deployment.md#checkpoints) if needed. |
| SAM ViT-B checksum mismatch | Move the existing default `.pth` file aside. Run `python -m core.segmentation --download` to fetch a verified copy. Use a separate `SAM_CHECKPOINT` path for custom weights. |
| SAM could not finish | Review the server logs, match the variant and file, and check available RAM. Try `SAM_DEVICE=cpu` if CUDA is unavailable. Check the local file digest before replacing a corrupt download. |
| Photo appears without a box | Lower **Minimum score** to 25%. If no detection remains, SAM has no prompt. A missed detection is possible. |
| The warning changes when the slider moves | The banner counts only visible boxes. Try [paired.png](../../samples/paired.png) at 25%, 80% and 100%. With no qualifying prediction, the app hides the warning and all exports. |
| The label differs from the filename | The model sees image pixels. Look up the predicted type in the [class table](../guides/dataset.md#friend-and-enemy-categories). A mapped category cannot establish real affiliation. |
| Box preview only | The second stage could not complete. Restore the SAM checkpoint or resolve the server error before using the segmented image or binary mask. |
| Different pixel coordinates | Use the oriented dimensions below the photo. The app limits the long edge to 2,048 pixels. The browser scales previews independently. |
| Rejected upload | Use a valid JPEG, PNG, BMP or TIFF of at most 20 MB, 20 megapixels and 8,192 pixels per side. |
| **+** clears the first photo and the second never appears | Try [the two sample photos](deployment.md#verify-a-deployment) in a fresh session. If this only happens on Community Cloud after an update, confirm the deployed branch and [reboot the app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) to reload the Python modules. A reboot interrupts active sessions. |
| Port in use | Start with `python -m streamlit run app.py --server.port 8502`. |
| Conversion stopped | Check for missing pairs, invalid dimensions, unknown classes, duplicate images across splits and existing outputs. Pick a new destination outside the source tree. |

## Demo playback

- Open the [rendered README](../../README.md#demo-video) on GitHub. The bare attachment URL may return 404 even when the embedded player works. Use the [chapter player](https://arpan01574.github.io/SkyWarden/) if your Markdown viewer shows only text.
- A [timestamp link](https://arpan01574.github.io/SkyWarden/#t=51) opens at the selected time. Press **Play** to start with sound. Check **Unmute** and your browser’s audio settings if needed.
- If the README and Pages show different recordings, check the [latest workflow](https://github.com/Arpan01574/SkyWarden/actions/workflows/verify.yml) and reload after the player job finishes.
- In a local copy, open [index.html](../assets/demo/index.html) in a browser. Keep `SkyWarden-demo.mp4` and `poster.jpg` beside it. Choose **Fit** to return from a zoomed view.
- If your browser cannot play the MP4, open the [transcript](../guides/walkthrough.md#transcript) or use an H.264-capable video player.

## Installation

Use a clean Python 3.13 environment, install [requirements.txt](../../requirements.txt) and run `python -m pip check`. Install one OpenCV distribution. Linux hosts may need the libraries in [packages.txt](../../packages.txt). For a slow CPU, allow the first segmentation to finish before changing photos. Switching views reuses the current prediction.

## Reporting a problem

Include the command, platform, relevant package versions, step that failed and a redacted traceback. Use one of the [public samples](../../samples/) when possible. Follow the [private reporting instructions](../../SECURITY.md) for vulnerabilities.
