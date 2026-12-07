import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = ROOT_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

base = os.path.abspath(os.path.join(str(ROOT_DIR), "python", "tcl"))
tcl = os.path.join(base, "tcl8.6")
tk = os.path.join(base, "tk8.6")
if os.path.isdir(tcl):
    os.environ["TCL_LIBRARY"] = tcl
if os.path.isdir(tk):
    os.environ["TK_LIBRARY"] = tk
