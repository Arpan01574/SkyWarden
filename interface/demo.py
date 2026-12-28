"""Play the README recording at a linked chapter in the same Streamlit app."""

import streamlit as st

from core import ROOT

VIDEO = ROOT / "docs" / "assets" / "demo" / "SkyWarden-demo.mp4"
WALKTHROUGH = "https://github.com/Arpan01574/SkyWarden/blob/main/docs/guides/walkthrough.md"
DURATION_SECONDS = 108


def start_time(value):
    if value.isascii() and value.isdigit() and len(value) <= 3:
        seconds = int(value)
        if seconds < DURATION_SECONDS:
            return seconds
    return 0


def open_explorer():
    st.query_params.pop("demo", None)


def main():
    st.set_page_config(page_title="SkyWarden · Demo", page_icon="✈️", layout="wide")
    seconds = start_time(st.query_params["demo"])
    with st.container(horizontal_alignment="center"):
        with st.container(width=1000):
            st.title("SkyWarden walkthrough", anchor=False)
            st.caption(
                f"Start at {seconds // 60}:{seconds % 60:02d} of 1:48 · "
                "Recorded demo with narration and English captions"
            )
            if VIDEO.is_file():
                st.video(VIDEO, start_time=seconds, alt="SkyWarden aircraft detection and mask demo")
            else:
                st.warning("The video is missing from this checkout. Open the transcript below.")
            with st.container(horizontal=True, vertical_alignment="center"):
                st.button("Try a photo", type="primary", on_click=open_explorer)
                st.link_button("Chapters", WALKTHROUGH + "#follow-the-recording")
                st.link_button("Transcript", WALKTHROUGH + "#transcript")
