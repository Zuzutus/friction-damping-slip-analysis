"""As-critical fit on every slip of the nominally critical PT traces:
Eq. (6) with omega_0 fixed at omega_S = sqrt(K_S/m), linear detrend, A,
alpha, lambda free; standard slope-anchored window, no end sweep, no gates.
Reports per eta the median lambda, Psi = lambda/omega_S and
gamma/gamma_sim = 2 lambda / gamma_sim (the "as-critical" column).

    python scripts/pt_as_critical.py --pt-data PT_DATA_DIR [--out outputs]
Writes <out>/pt_as_critical_per_slip.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import _common  # noqa: F401
from slipdamp.constants import ETAS, OMEGA_S
from slipdamp.detection import detect_slips_sawtooth, estimate_period
from slipdamp.pt_fits import fit_ascrit
from slipdamp.pt_sim import load_cell
from slipdamp.pt_windows import (P, cfg_for, fine_derivative, slip_window,
                                 snap_period, tooth_peak)
from _common import out_dir, parse_list, pt_data_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt-data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--etas", default=",".join(map(str, ETAS)))
    ap.add_argument("--ncols", type=int, default=6)
    a = ap.parse_args()
    data, out = pt_data_dir(a.pt_data), out_dir(a.out)
    rows = []
    for eta in parse_list(a.etas):
        d = load_cell(data, "crit", eta)
        dt, gt = float(d["save_dt"]), float(d["gamma"])
        cfg = cfg_for(dt)
        for col in range(min(a.ncols, d["FFF"].shape[1])):
            F = np.asarray(d["FFF"])[:, col].astype(float)
            n = len(F)
            per, _ = snap_period(estimate_period(F), cfg)
            S, E, _ = detect_slips_sawtooth(F, period=per)
            dMf = fine_derivative(F)
            for si in range(1, len(S) - 1):
                s, e = int(S[si]), int(E[si])
                peak = tooth_peak(F, s, e)
                ow = slip_window(dMf, n, peak, e, P)
                rec = dict(eta=eta, col=col, si=si)
                if ow is None or ow[1] - ow[0] < 20:
                    rec["status"] = "no_window"
                else:
                    r = fit_ascrit(F[ow[0]:ow[1] + 1], dt, OMEGA_S)
                    if r is None:
                        rec["status"] = "fit_failed"
                    else:
                        rec.update(status="ok", lam=r["lam"], gamma=2 * r["lam"],
                                   zeta=r["lam"] / OMEGA_S, r2=r["r2"],
                                   rail=r["rail"], ws=int(ow[0]), we=int(ow[1]),
                                   ratio=2 * r["lam"] / gt)
                rows.append(rec)
        ok = [r for r in rows if r["eta"] == eta and r.get("status") == "ok"]
        lam = np.array([r["lam"] for r in ok])
        print(f"eta{eta:>2}: {len(ok)} fits  lambda med={np.median(lam):.3e}  "
              f"Psi med={np.median(lam) / OMEGA_S:.3f}  "
              f"gamma/gamma_sim med={2 * np.median(lam) / gt:.4f}  "
              f"rail={sum(r['rail'] for r in ok)}/{len(ok)}", flush=True)
    path = out / "pt_as_critical_per_slip.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
