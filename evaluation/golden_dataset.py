"""
evaluation/golden_dataset.py — re-exports the root golden_dataset module
so tests can import via `from evaluation.golden_dataset import GOLDEN_DATASET`.
"""
import importlib.util as _ilu
from pathlib import Path

_root = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_golden", str(_root / "golden_dataset.py"))
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

GOLDEN_DATASET   = _mod.GOLDEN_DATASET
DATASET_META     = _mod.DATASET_META
get_situation_by_id  = _mod.get_situation_by_id
get_regime_traps     = _mod.get_regime_traps
get_amendment_sensitive = _mod.get_amendment_sensitive
