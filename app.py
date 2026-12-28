"""Streamlit interface for aircraft detection and box-prompted segmentation."""

import os
import subprocess
import sys
from pathlib import Path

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
    command = [python, "-m", "streamlit", "run", str(ROOT / "app.py"), *sys.argv[1:]]
    # Streamlit looks for .streamlit/config.toml in the working directory.
    raise SystemExit(subprocess.call(command, cwd=ROOT))


if __name__ == "__main__":
    launch()
    import streamlit as st

    # The recording needs no model imports or downloads.
    if "demo" in st.query_params:
        from interface.demo import main
    else:
        from interface.workspace import main

    main()
