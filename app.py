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
    raise SystemExit(
        subprocess.call([python, "-m", "streamlit", "run", str(ROOT / "app.py"), *sys.argv[1:]])
    )


if __name__ == "__main__":
    launch()
    from skywarden.ui.workspace import main

    main()
