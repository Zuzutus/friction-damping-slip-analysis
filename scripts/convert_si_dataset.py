"""Convert the MD lateral-force dataset of the Supporting Information into the
input of the MD scripts (Graphene.npz and MoS2.npz with arrays F and T).

The SI workbook has one worksheet per trajectory, named "T<k> graphene" or
"T<k> MoS2", with columns: displacement of the substrate [A], probe x position
[A], probe y position [A]. The lateral force on the support spring is
F = k_s * x_probe; the article's numbers were obtained with
k_s = 8 nN/A (80 N/m). The worksheets quote k = 8.11 nN/A; a different k_s
rescales F only and leaves gamma and omega_0 unchanged. Each trajectory is
oriented so that its median force is positive (trajectory T2 of graphene
slides in -x).

    python scripts/convert_si_dataset.py SI_WORKBOOK.xlsx --out MD_DATA_DIR
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

MATERIALS = {"graphene": "Graphene", "mos2": "MoS2"}


def read_workbook(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    out = {}
    for ws in wb.worksheets:
        m = re.fullmatch(r"\s*T(\d+)\s+(\S+)\s*", ws.title)
        if not m or m.group(2).lower() not in MATERIALS:
            continue
        rows = []
        for r in ws.iter_rows(min_row=2, max_col=2, values_only=True):
            if isinstance(r[0], (int, float)) and isinstance(r[1], (int, float)):
                rows.append((float(r[0]), float(r[1])))
        out.setdefault(MATERIALS[m.group(2).lower()], {})[int(m.group(1))] = np.array(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k-nN-per-A", type=float, default=8.0,
                    help="support spring constant (default 8, as in the article)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, trajs in read_workbook(a.workbook).items():
        keys = sorted(trajs)
        n = max(len(trajs[k]) for k in keys)
        F = np.full((n, len(keys)), np.nan)
        T = np.full((n, len(keys)), np.nan)
        for j, k in enumerate(keys):
            d, x = trajs[k][:, 0], trajs[k][:, 1]
            f = a.k_nN_per_A * x
            if np.median(f) < 0:
                f = -f
            F[:len(f), j] = f
            T[:len(d), j] = d / 10.0          # A -> nm
        np.savez(a.out / f"{name}.npz", F=F, T=T)
        print(f"{name}: {len(keys)} trajectories, up to {n} samples -> {a.out / (name + '.npz')}")


if __name__ == "__main__":
    main()
