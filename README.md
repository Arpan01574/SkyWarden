# SkyWarden

[Open the Streamlit app](https://skywarden.streamlit.app/) · [Verification workflow](.github/workflows/verify.yml)

SkyWarden uses YOLOv8m to locate aircraft and predict one of 77 types. Each box prompts Segment Anything (SAM) to outline the aircraft. Compare the original photo with its overlay, inspect the mask and export the measurements.

![Banking turn sample](samples/f16.jpg)

## Run locally

Use Python 3.13. Start in a fresh terminal.

```bash
git clone https://github.com/Arpan01574/SkyWarden.git
cd SkyWarden
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements.txt
python -m skywarden.segmentation --download
python -m streamlit run app.py
```

The [detector](models/best.pt) ships with this repository. The preparation command downloads and verifies SAM ViT-B. For offline use, place the verified file in `models/sam_vit_b_01ec64.pth`. No API key is needed.

## Try the samples

Select **Banking turn**. Move **Minimum score** from 25% to 50% and back. Choose **Mask** to see the selected pixels or **Compare** to inspect the outline. **Explore mask coverage** shows the fraction of the frame selected by SAM. Overlapping pixels count once.

## Verify the installation

```bash
python -m pip check
python -m unittest discover -s tests -v
```

Tests cover image handling, detector loading, dataset preparation, mask prompts and exports. The evaluation fixtures use synthetic inputs. For independent testing, see the [detector](skywarden/evaluate.py) and [mask](skywarden/evaluate_masks.py) commands.

## Results and limits

The bundled checkpoint records 81.434% precision and 67.908% recall on its historical validation split. Independent detection and mask quality remain unmeasured. A type prediction cannot establish affiliation or intent.

Based on the [original SkyWarden project](https://github.com/ashishsps20/SkyWarden).
