"""Slip-phase gamma recovery on the PT dataset: the regime x eta grid of
gamma_fit / gamma_sim (SI recovery table; main-text per-regime summary and
the recovery figure).

Per regime (src/slipdamp/pt_fits.py):
  under  free Eq. (6) on the amplitude-gated ring window; eta >= 8 read from
         the peak-amplitude log-decrement            -> column "best"
  crit   free Eq. (6), single-site slips, anchor-start window -> "best"
  over   omega_vr-pinned two-exponential: raw -> "best", calibrated -> "cal"
Cell value = median over realizations of the per-realization median; yield =
passing slips / analysed slips.

    python scripts/pt_gamma_recovery.py --pt-data PT_DATA_DIR [--out outputs]
Writes <out>/pt_gamma_recovery.csv.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

import _common  # noqa: F401
from slipdamp.constants import ETAS, REGIME_MU
from slipdamp.pt_fits import cell_crit, cell_over, cell_under
from slipdamp.pt_sim import load_cell
from slipdamp.pt_windows import cfg_for
from _common import out_dir, parse_list, pt_data_dir

RUNNER = {"under": cell_under, "crit": cell_crit}


def run_condition(d, regime, eta, ncols):
    F = np.asarray(d["FFF"])
    X = np.asarray(d["X"])
    V = np.asarray(d["V_X"]) if "V_X" in d.files else None
    dt = float(d["save_dt"])
    gt = float(d["gamma"])
    cfg = cfg_for(dt)
    pr, be, ca, nt, npass = [], [], [], 0, 0
    for c in range(min(ncols, F.shape[1])):
        try:
            if regime == "over":
                r = cell_over(F[:, c], X[:, c], V[:, c] if V is not None else None,
                              dt, gt, eta, cfg)
            else:
                r = RUNNER[regime](F[:, c], X[:, c], dt, gt, eta, cfg)
        except Exception as ex:                                   # noqa: BLE001
            print(f"    ! {regime}/eta{eta} col{c}: {type(ex).__name__}: {ex}")
            r = None
        if r is None:
            continue
        nt += r["n_teeth"]
        npass += r["n_pass"]
        if r.get("prod"):
            pr.append(r["prod"]["median"])
        if r.get("best"):
            be.append(r["best"]["median"])
        if r.get("cal"):
            ca.append(r["cal"]["median"])
    med = lambda v: float(np.median(v)) if v else None             # noqa: E731
    return dict(regime=regime, eta=eta, gamma_true=gt, n_teeth=nt, n_pass=npass,
                yield_=npass / max(1, nt), best_med=med(be), cal_med=med(ca),
                prod_med=med(pr), n_cols=len(be) or len(ca) or len(pr))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt-data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--regimes", default=",".join(REGIME_MU))
    ap.add_argument("--etas", default=",".join(map(str, ETAS)))
    ap.add_argument("--ncols", type=int, default=6, help="realizations used")
    a = ap.parse_args()
    data = pt_data_dir(a.pt_data)
    out = out_dir(a.out)
    rows = []
    for regime in parse_list(a.regimes, str):
        for eta in parse_list(a.etas):
            try:
                d = load_cell(data, regime, eta)
            except FileNotFoundError as ex:
                print(f"  skip: {ex}")
                continue
            r = run_condition(d, regime, eta, a.ncols)
            rows.append(r)
            f = lambda x: f"{x:.3f}" if x is not None else "  -- "  # noqa: E731
            print(f"  {regime:5s} eta{eta:<3d} slips={r['n_teeth']:5d} "
                  f"yield={r['yield_']:.2f} best={f(r['best_med'])} "
                  f"cal={f(r['cal_med'])}", flush=True)
    path = out / "pt_gamma_recovery.csv"
    keys = ["regime", "eta", "gamma_true", "n_teeth", "n_pass", "yield_",
            "best_med", "cal_med", "prod_med", "n_cols"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print("\nper-regime summary over eta >= 5 (median of condition values, [range]):")
    for regime, col in (("under", "best_med"), ("crit", "best_med"),
                        ("over", "best_med"), ("over", "cal_med")):
        v = [r[col] for r in rows if r["regime"] == regime and r["eta"] >= 5
             and r[col] is not None]
        if v:
            tag = regime + (" (calibrated)" if col == "cal_med" else
                            " (raw)" if regime == "over" else "")
            print(f"  {tag:18s} {np.median(v):.3f} [{min(v):.2f}, {max(v):.2f}] "
                  f"n_conditions={len(v)}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
