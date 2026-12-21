"""Streamlit UI for still-image aircraft type detection."""

from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def launch():
    """Support python app.py without starting a server on import."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx(suppress_warning=True) is not None:
            return
    except ImportError:
        pass
    local = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(local) if local.is_file() else sys.executable
    raise SystemExit(subprocess.call([python, "-m", "streamlit", "run", str(ROOT / "app.py"),
                                      *sys.argv[1:]]))


if __name__ == "__main__":
    launch()

import streamlit as st

from detector import CONFIDENCE, LOG, MAX_MB, detect, read_image


def show_prediction(file):
    try:
        image = read_image(file)
    except ValueError as error:
        st.error(str(error))
        return
    except Exception:
        LOG.exception("Image decoding failed")
        st.error("This image could not be decoded. Try another file.")
        return

    try:
        annotated, rows = detect(image)
    except FileNotFoundError:
        st.error("Model weights are missing. Check models/best.pt or YOLO_MODEL_PATH.")
        return
    except Exception:
        LOG.exception("Detection failed")
        st.error("Detection failed. Check the 77-class model and the server logs.")
        return

    st.image(annotated, width="stretch",
             alt="Aircraft type predictions" if rows else "Image with no detections")
    if rows:
        st.table(rows, hide_index=True, alt="Aircraft types and model scores")
    else:
        st.info("No aircraft detected in this image. The model may miss aircraft.")
    st.caption(f"Boxes show predictions with a score of at least {CONFIDENCE:.0%}. "
               "Colors distinguish predicted types.")


if __name__ == "__main__":
    st.set_page_config(page_title="SkyWarden · Aircraft detection", page_icon="✈️")
    st.title("SkyWarden")
    st.subheader("Aircraft type detection")
    st.write("Upload a photo to explore 77 aircraft types. The model can make mistakes "
             "and cannot determine allegiance or intent.")
    upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                              max_upload_size=MAX_MB, help="Up to 20 megapixels, 8,192 pixels per side.")
    if upload is not None:
        show_prediction(upload)
    elif st.button("Try a sample image"):
        sample = ROOT / "images" / "sample_f16.jpg"
        if sample.is_file():
            show_prediction(BytesIO(sample.read_bytes()))
        else:
            st.warning("The example image is missing. Upload your own photo to continue.")
