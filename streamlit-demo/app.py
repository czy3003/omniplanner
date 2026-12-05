"""Community Cloud entrypoint: public Sandbox with a visible, unavailable Live tab.

Choose this file as the app entrypoint and Python 3.12 in Community Cloud.
The adjacent requirements.txt installs only the Demo's runtime dependencies.
"""

from pathlib import Path
from runpy import run_path

run_path(
    str(Path(__file__).resolve().parents[1] / "frontend-demo-neo.py"),
    run_name="__main__",
    init_globals={"_PUBLIC_STREAMLIT_ENTRY": True},
)
