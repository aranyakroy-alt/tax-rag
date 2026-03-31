# config/__init__.py — re-export shim
# ---------------------------------------------------------------------------
# The root config.py is the authoritative source of all constants.
# This package shadows config.py in sys.path, so any module that does
#   from config import SOME_CONSTANT
# hits this file.  We load root config.py and re-export everything so
# that both import styles work identically.
# ---------------------------------------------------------------------------
import importlib.util as _ilu
from pathlib import Path as _Path

_ROOT = _Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config_shim", str(_ROOT / "config.py"))
_mod  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Re-export every public name from root config.py into this namespace
from typing import Any as _Any
import sys as _sys
_sys.modules[__name__].__dict__.update(
    {k: v for k, v in _mod.__dict__.items() if not k.startswith("_")}
)
