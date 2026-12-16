"""MD input loading and slip-event enumeration.

No MD data are distributed with this code. The loader expects, for each
material NAME (default: Graphene, MoS2), in the directory given by
--md-data or the MD_DATA_DIR environment variable, ONE of:

  NAME.npz                     arrays F and T
  NAME_F.csv  + NAME_T.csv     comma-separated, no header
  NAME_F.xlsx + NAME_T.xlsx    first worksheet, no header (needs openpyxl)

F : lateral force on the support spring [nN], shape (n_samples, n_traj),
    one column per independent MD trajectory.
T : support displacement [nm], same shape. The support moves at V = 1 m/s,
    so the sampling interval is dt = median(diff(T)) / (1e9 nm/s).
Shorter trajectories may be padded with NaN (or blank cells); samples where
F is NaN are dropped per trajectory. Non-numeric cells (e.g. a header row)
are read as NaN and dropped the same way.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .detection import (GAUSSIAN_WINDOW, MIN_GAP, MIN_SMOOTHED_DROP,
                        MSD_WINDOW, SEARCH_WINDOW, detect_slips_v4)

VELOCITY_NM_PER_S = 1e9           # MD support velocity, 1 m/s
DEFAULT_MATERIALS = ("Graphene", "MoS2")
SEG_KEEP = 1300                   # samples of post-slip segment kept per event


def md_data_dir(arg=None):
    d = arg or os.environ.get("MD_DATA_DIR")
    if not d:
        raise SystemExit("MD data directory not set: pass --md-data DIR or set "
                         "MD_DATA_DIR (see README, 'MD input format').")
    d = Path(d)
    if not d.is_dir():
        raise SystemExit(f"MD data directory does not exist: {d}")
    return d


def _read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        import pandas as pd
        return pd.read_csv(path, header=None).apply(
            lambda c: c.map(_to_float)).to_numpy(float)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(filename=str(path), read_only=True, data_only=True)
        rows = [r for r in wb.active.iter_rows(values_only=True)]
        wb.close()
        width = max(len(r) for r in rows)
        out = np.full((len(rows), width), np.nan)
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                out[i, j] = _to_float(v)
        return out
    raise ValueError(f"unsupported table format: {path}")


def _to_float(v):
    if v is None or v == "":
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load_material_arrays(name, data_dir):
    """Return (F, T) float arrays of shape (n_samples, n_traj)."""
    data_dir = Path(data_dir)
    npz = data_dir / f"{name}.npz"
    if npz.exists():
        d = np.load(npz)
        F, T = np.asarray(d["F"], float), np.asarray(d["T"], float)
    else:
        for ext in (".csv", ".xlsx"):
            fF, fT = data_dir / f"{name}_F{ext}", data_dir / f"{name}_T{ext}"
            if fF.exists() and fT.exists():
                F, T = _read_table(fF), _read_table(fT)
                break
        else:
            raise FileNotFoundError(
                f"no input for material '{name}' in {data_dir}: expected "
                f"{name}.npz, or {name}_F.csv + {name}_T.csv, or "
                f"{name}_F.xlsx + {name}_T.xlsx")
    if F.ndim == 1:
        F, T = F[:, None], T[:, None]
    if F.shape != T.shape:
        raise ValueError(f"{name}: F shape {F.shape} != T shape {T.shape}")
    return F, T


def trajectory(F_all, T_all, j):
    """Column j with NaN samples (by F) dropped; returns (F, T, dt_s)."""
    F = np.asarray(F_all[:, j], float)
    v = ~np.isnan(F)
    F = F[v]
    T = np.asarray(T_all[:, j], float)[v]
    dt = float(np.median(np.diff(T)) / VELOCITY_NM_PER_S)
    return F, T, dt


def detect(F, min_gap=MIN_GAP):
    return detect_slips_v4(F, gaussian_window=GAUSSIAN_WINDOW,
                           msd_window=MSD_WINDOW, min_gap=min_gap,
                           search_window=SEARCH_WINDOW,
                           min_smoothed_drop=MIN_SMOOTHED_DROP)


def enumerate_events(data_dir, materials=DEFAULT_MATERIALS, min_gap=MIN_GAP,
                     seg_keep=SEG_KEEP):
    """Detect slips on every trajectory and cut the post-slip segments.

    Returns (events, slip_tables, segments, traces):
      events      list of dicts: material, traj_id (1-based), slip_idx
                  (1-based), e (slip end), avail (= next slip start - e - 20),
                  dt_s, key
      slip_tables {f"{mat}_t{tj}_S"/"_E": index arrays}
      segments    {key: F[e : e + min(avail, seg_keep)]}
      traces      {(mat, tj): dict(F=force, M=Gaussian-smoothed force, dt=dt)}
    """
    events, slip_tables, segments, traces = [], {}, {}, {}
    for name in materials:
        F_all, T_all = load_material_arrays(name, data_dir)
        for j in range(F_all.shape[1]):
            F, T, dt = trajectory(F_all, T_all, j)
            S, E, M = detect(F, min_gap=min_gap)
            tj = j + 1
            slip_tables[f"{name}_t{tj}_S"] = S
            slip_tables[f"{name}_t{tj}_E"] = E
            traces[(name, tj)] = dict(F=F, M=M, dt=dt)
            for k in range(len(S)):
                e = int(E[k])
                nxt = int(S[k + 1]) if k + 1 < len(S) else len(F)
                avail = nxt - e - 20
                key = f"{name}_t{tj}_s{k + 1}"
                segments[key] = F[e:e + max(min(avail, seg_keep), 0)].copy()
                events.append(dict(material=name, traj_id=tj, slip_idx=k + 1,
                                   e=e, avail=avail, dt_s=dt, key=key))
        print(f"[{name}] {sum(1 for ev in events if ev['material'] == name)} "
              f"detected slips", flush=True)
    return events, slip_tables, segments, traces
