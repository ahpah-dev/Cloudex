"""Start the desktop shell without a console or a slow model import."""

import ctypes
import os
import runpy
import subprocess
import sys
import traceback
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
# A .pyw file association may point at a system interpreter without PyTorch.
for folder in [".venv/compat", ".venv"]:
    python = root / folder / "Scripts" / "pythonw.exe"
    if python.is_file():
        if Path(sys.prefix).resolve() != (root / folder).resolve():
            subprocess.Popen([str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
            sys.exit(0)
        break
sys.path.insert(0, str(root / "src"))
try:
    with open(os.devnull, "w") as output:
        sys.stdout = sys.stderr = output
        runpy.run_path(str(root / "src" / "cloudex" / "studio.py"), run_name="__main__")
except Exception:  # noqa: BLE001 - show launch errors when no console is attached
    ctypes.windll.user32.MessageBoxW(0, traceback.format_exc()[-1200:], "Cloudex startup", 16)
