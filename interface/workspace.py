"""Render the aircraft explorer, mask analysis and exports."""

from base64 import b64encode
from pathlib import Path

import streamlit as st

from core.detector import LOG, MAX_MB, MIN_SCORE, summarize_allegiance
from core.render import annotate, export_csv, export_png
from core.segmentation import combine_masks

from .session import prediction, segment_photo

ASSETS = Path(__file__).resolve().parent / "assets"


def on_upload_change(key):
    # A rejected replacement must not leave the previous photo or exports in the session.
    for name in ("prediction", "segments", "download_failed"):
        st.session_state.pop(name, None)
    if st.session_state[key] is None:
        # Remount the browser file input so selecting the same photo fires a new change.
        st.session_state.upload_number = st.session_state.get("upload_number", 0) + 1


def upload_photo():
    key = f"photo_upload_{st.session_state.get('upload_number', 0)}"
    upload = st.file_uploader(
        "Upload an aircraft photo",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        max_upload_size=MAX_MB,
        help="One photo at a time. Up to 20 megapixels and 8,192 pixels per side.",
        key=key,
        on_change=on_upload_change,
        args=(key,),
    )
    if upload is None:
        st.caption("Photos are processed in memory. For private images, run SkyWarden locally.")
        return None
    return upload.getvalue()


def show_mask_analysis(image, visible, segments, mask):
    """Measure the visible union once so overlapping masks never inflate coverage."""
    total = image.width * image.height
    area = mask.histogram()[255]
    with st.expander("Explore mask coverage", icon=":material/layers:"):
        preview, details = st.columns([1, 2], vertical_alignment="center")
        preview.image(mask, alt="White pixels in the combined SAM mask", width="stretch")
        with details:
            st.markdown("**Pixels selected by Segment Anything**")
            covered, pixels, background = st.columns(3)
            covered.metric("Frame coverage", f"{area / total:.1%}")
            pixels.metric("Selected pixels", f"{area:,}")
            background.metric("Background", f"{1 - area / total:.1%}")
            st.progress(area / total)
            st.caption(
                "White pixels count once, even where masks overlap. The score slider changes "
                "which masks contribute to this total."
            )
        st.table(
            [
                {
                    "ID": number,
                    "Type": box.label,
                    "Allegiance": box.allegiance,
                    "YOLO score": f"{box.score:.1%}",
                    "Mask pixels": f"{item.pixels:,}",
                    "Frame share": f"{item.pixels / total:.1%}",
                    "SAM quality": f"{item.predicted_iou:.3f}",
                }
                for number, (box, item) in enumerate(zip(visible, segments, strict=True), 1)
            ],
            hide_index=True,
            alt="Mask statistics by detection",
        )
        st.caption(
            "SAM quality is the model’s raw overlap estimate and can exceed 1. "
            "Measuring actual overlap requires a labeled mask."
        )


def show_results(image, boxes):
    mask = None
    left, right = st.columns([2.05, 1], gap="medium")
    photo = left.empty()
    with right.container(border=True, key="results"):
        st.subheader("Aircraft classification", anchor=False)
        minimum = st.slider(
            "Minimum score",
            int(100 * MIN_SCORE),
            100,
            step=1,
            format="%d%%",
            key="threshold",
        )
        visible = [box for box in boxes if box.score >= minimum / 100]
        counts = summarize_allegiance(visible)
        if visible:
            if counts["Enemy"]:
                parts = [f"{counts['Enemy']} enemy"]
                if counts["Friend"]:
                    parts.append(f"{counts['Friend']} friend")
                if counts["Unknown"]:
                    parts.append(f"{counts['Unknown']} unknown")
                st.error(
                    f"Enemy aircraft detected ({', '.join(parts)}).",
                    icon=":material/warning:",
                )
            elif counts["Unknown"]:
                st.warning(
                    "Unclassified aircraft detected. No known enemy aircraft above this cutoff.",
                    icon=":material/help:",
                )
            else:
                st.success(
                    "All clear — friendly aircraft only.",
                    icon=":material/check_circle:",
                )
            badges = []
            if counts["Enemy"]:
                badges.append(f":red-badge[Enemy · {counts['Enemy']}]")
            if counts["Friend"]:
                badges.append(f":green-badge[Friend · {counts['Friend']}]")
            if counts["Unknown"]:
                badges.append(f":gray-badge[Unknown · {counts['Unknown']}]")
            st.markdown(" ".join(badges))
            count = "prediction" if len(boxes) == 1 else "predictions"
            st.caption(
                f"Step 1 · YOLO + Friend/Enemy   /   Showing {len(visible)} of {len(boxes)} {count}"
            )
            for number, box in enumerate(visible[:5], 1):
                status = box.allegiance if box.allegiance in ("Friend", "Enemy") else "Unknown"
                with st.container(key=f"det-{status.lower()}-{number}"):
                    st.progress(
                        box.score,
                        text=f"**{number}   ·   {box.label}   ·   {status}**   /   {box.score:.1%}",
                    )
            if len(visible) > 5:
                st.caption(
                    "Top five scores shown here. The image and CSV include every visible box."
                )
        elif boxes:
            st.info("No boxes meet this cutoff. Lower the minimum score to see more.")
        else:
            st.info("No aircraft detected above the model’s 25% cutoff. Try another photo.")
        overlay = annotate(image, visible)
        if visible:
            if "segments" not in st.session_state:
                photo.image(
                    overlay,
                    caption="YOLO box preview · preparing SAM",
                    width="stretch",
                    alt="Box preview while Segment Anything prepares the mask",
                )
            segments = segment_photo(image, boxes)
            selected = None if segments is None else segments[: len(visible)]
            if selected:
                mask, tinted = combine_masks(image, selected, visible)
                overlay = annotate(tinted, visible)
                if counts["Unknown"]:
                    st.caption(
                        "Green marks Friend, red marks Enemy and gray marks Unknown. "
                        "Open Mask to isolate the combined silhouette."
                    )
                else:
                    st.caption(
                        "Green marks Friend and red marks Enemy. "
                        "Open Mask to isolate the combined silhouette."
                    )
                st.download_button(
                    "Save segmented image",
                    export_png(overlay),
                    "skywarden.png",
                    "image/png",
                    icon=":material/download:",
                    width="stretch",
                    type="primary",
                    on_click="ignore",
                )
                st.download_button(
                    "Download mask · PNG",
                    export_png(mask),
                    "skywarden-mask.png",
                    "image/png",
                    width="stretch",
                    on_click="ignore",
                )
            else:
                st.download_button(
                    "Save box preview",
                    export_png(overlay),
                    "skywarden-boxes.png",
                    "image/png",
                    icon=":material/download:",
                    width="stretch",
                    type="primary",
                    on_click="ignore",
                )
            st.download_button(
                "Download boxes · CSV",
                export_csv(visible, image.size, selected),
                "skywarden.csv",
                "text/csv",
                width="stretch",
                on_click="ignore",
            )
            with st.expander("Box coordinates"):
                st.caption("Left, top, right and bottom in pixels, measured from the top left.")
                st.table(
                    [
                        {
                            "ID": i,
                            "Type": box.label,
                            "Allegiance": box.allegiance,
                            "Score": f"{box.score:.1%}",
                            "Bounds": ", ".join(map(str, box.xyxy)),
                        }
                        for i, box in enumerate(visible, 1)
                    ],
                    hide_index=True,
                    alt="Box coordinates in displayed image pixels",
                )
    with photo.container(border=True, key="photo"):
        modes = ["Annotated", "Original", "Compare"]
        if mask is not None:
            modes.append("Mask")
        mode = st.segmented_control(
            "View",
            modes,
            default="Annotated",
            required=True,
            label_visibility="collapsed",
        )
        if mode == "Mask":
            st.image(mask, width="stretch", alt="Binary SAM mask of visible detections")
        elif mode == "Compare":
            before, after = st.columns(2)
            before.image(image, caption="Original", alt="Original photo", width="stretch")
            after.image(
                overlay,
                caption="Annotated",
                alt="Photo with predictions",
                width="stretch",
            )
        elif mode == "Original":
            st.image(image, width="stretch", alt="Original photo")
        else:
            st.image(
                overlay,
                width="stretch",
                alt="Model predictions" if visible else "Photo without boxes",
            )
        st.caption(
            f"{image.width:,} × {image.height:,} px   ·   RGB   ·   YOLOv8m   ·   "
            "77 aircraft types   ·   Friend / Enemy"
        )
    if mask is not None:
        show_mask_analysis(image, visible, selected, mask)
    if visible:
        with st.expander("How to read the scores", icon=":material/insights:"):
            st.markdown(
                "**YOLO score** expresses confidence in the predicted type for one box. "
                "A high score can still accompany an incorrect prediction."
            )
            st.markdown(
                "**Allegiance** maps each predicted aircraft type to **Friend** (42 types) or "
                "**Enemy** (35 types). Because it depends on YOLO’s predicted class, a misclassified "
                "aircraft can receive the wrong Friend or Enemy label."
            )
            if mask is not None:
                st.markdown(
                    "**Frame coverage** measures the share of image pixels in the mask. "
                    "It says nothing about whether the predicted type is correct."
                )


def main():
    st.set_page_config(
        page_title="SkyWarden · Aircraft detection & Friend/Enemy",
        page_icon="✈️",
        layout="wide",
    )
    header = (ASSETS / "header.html").read_text(encoding="utf-8")
    for name in ("mark", "flight"):
        encoded = b64encode((ASSETS / f"{name}.svg").read_bytes()).decode("ascii")
        header = header.replace("{" + name + "}", "data:image/svg+xml;base64," + encoded)
    st.html(header)
    data = upload_photo()
    if data is None:
        return
    try:
        image, boxes = prediction(data)
    except FileNotFoundError:
        st.error("Missing model weights. Check models/best.pt or YOLO_MODEL_PATH.")
    except ValueError as error:
        st.error(str(error))
    except Exception:  # noqa: BLE001 - keep model errors in the server log
        LOG.exception("Detection failed")
        st.error("Could not process this photo. Check the image, checkpoint and server logs.")
    else:
        show_results(image, boxes)
