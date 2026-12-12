"""Start the desktop shell without a console or a slow model import."""

import ctypes
import os
import runpy
import sys
import traceback
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root / "src"))
try:
    with open(os.devnull, "w") as output:
        sys.stdout = sys.stderr = output
        runpy.run_path(str(root / "src" / "cloudex" / "studio.py"), run_name="__main__")
except Exception:  # noqa: BLE001 - show launch errors when no console is attached
    ctypes.windll.user32.MessageBoxW(0, traceback.format_exc()[-1200:], "Cloudex startup", 16)
