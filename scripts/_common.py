"""Shared helpers for the entry-point scripts: import path, data and output
directories. Scripts run from a clone without installation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def pt_data_dir(arg=None, must_exist=True):
    d = arg or os.environ.get("PT_DATA_DIR")
    if not d:
        raise SystemExit("PT data directory not set: pass --pt-data DIR or set "
                         "PT_DATA_DIR (generate it with scripts/generate_pt_data.py).")
    d = Path(d)
    if must_exist and not d.is_dir():
        raise SystemExit(f"PT data directory does not exist: {d}")
    return d


def out_dir(arg=None):
    d = Path(arg or os.environ.get("OUT_DIR", "outputs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_list(s, typ=int):
    return [typ(x) for x in str(s).split(",") if str(x).strip()]


def write_json(path, obj):
    import numpy as np

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o
    Path(path).write_text(json.dumps(clean(obj), indent=1))
