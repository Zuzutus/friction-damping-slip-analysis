"""Multi-site slips (SI S6): original vs corrected window on the nominally
critical traces at high corrugation (default eta = 15, 20), every slip of
every realization.

Per slip:
  jump multiplicity nj = dX / a from the tip trace;
  ORIGINAL : the single-slip window applied verbatim (70% walk-back start,
             80-100% end sweep, free Eq. (6));
  CORRECTED: single-site slips refitted from the steepest-descent anchor;
             multi-site slips (round(nj) >= 2) re-anchored at the steepest
             descent after the last crossing of x0 + (m - 1/2) a, free Eq. (6)
             over 3 periods of omega_eq.
Acceptance: R^2 >= 0.90 and Psi < 0.97.

    python scripts/pt_multisite.py --pt-data PT_DATA_DIR [--out outputs]
Writes <out>/pt_multisite_per_slip.csv and prints, per eta, the pass counts
and the median omega_0 and gamma_fit/gamma_sim of the corrected multi-site
fits.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import _common  # noqa: F401
from slipdamp.detection import detect_slips_sawtooth, estimate_period
from slipdamp.pt_fits import dho_free, fit_windowed, gate_ok
from slipdamp.pt_sim import load_cell
from slipdamp.pt_windows import (P, equip_omega0, fine_derivative,
                                 jump_multiplicity, slip_window,
                                 slip_window_final_x, tooth_peak)
from _common import out_dir, parse_list, pt_data_dir


def load_col(d, real):
    F = d["FFF"][:, real].astype(float)
    X = d["X"][:, real].astype(float)
    S, E, _ = detect_slips_sawtooth(F, period=estimate_period(F))
    w_eq = equip_omega0(X, S, E, 300)
    return dict(F=F, X=X, S=S, E=E, w_eq=w_eq, dMf=fine_derivative(F), n=len(F))


def tooth_ctx(col, si):
    F, dMf, n = col["F"], col["dMf"], col["n"]
    s, e = int(col["S"][si]), int(col["E"][si])
    nxt = int(col["S"][si + 1]) if si + 1 < len(col["S"]) else n - 1
    peak = tooth_peak(F, s, e)
    ow = slip_window(dMf, n, peak, e, P)
    if ow is None:
        return None
    ws, we, ds, de, anchor = ow
    return dict(si=si, s=s, e=e, nxt=nxt, peak=peak, ws=ws, we=we, anchor=anchor)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt-data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--etas", default="15,20")
    a = ap.parse_args()
    data, out = pt_data_dir(a.pt_data), out_dir(a.out)
    rows = []
    for eta in parse_list(a.etas):
        d = load_cell(data, "crit", eta)
        dt = float(d["save_dt"])
        gt = float(d["gamma"])
        for real in range(d["FFF"].shape[1]):
            col = load_col(d, real)
            F, X, n, w_eq = col["F"], col["X"], col["n"], col["w_eq"]
            for si in range(len(col["S"]) - 1):
                th = tooth_ctx(col, si)
                if th is None:
                    continue
                nj, _ = jump_multiplicity(X, th["peak"], th["e"], n)
                m = int(round(nj))
                rec = dict(eta=eta, real=real, si=si, nj=round(float(nj), 3),
                           m=m, w_eq=float(w_eq), gamma_true=gt)
                rs = fit_windowed(F, max(0, th["ws"]), min(th["we"], th["nxt"] - 5),
                                  dt, w_eq, P)
                if rs is not None:
                    rec.update(std_w=float(rs["omega_0"]), std_z=float(rs["zeta"]),
                               std_g=float(rs["gamma_LE"]), std_r2=float(rs["r2"]))
                if m >= 2:
                    fx = slip_window_final_x(X, col["dMf"], n, th["peak"], th["e"],
                                             w_eq, dt)
                    anc = fx[2] if fx is not None else th["anchor"]
                    Tw = 2 * np.pi / (w_eq * dt)
                    rf = dho_free(F[anc:anc + int(round(3 * Tw)) + 1], dt, w_eq)
                    if rf is not None:
                        rec.update(fix_w=rf["omega"], fix_z=rf["zeta"],
                                   fix_g=rf["gamma"], fix_r2=rf["r2"],
                                   fix_anchor=int(anc))
                else:
                    rc = fit_windowed(F, max(0, th["anchor"]),
                                      min(th["we"], th["nxt"] - 5), dt, w_eq, P)
                    if rc is not None:
                        rec.update(fix_w=float(rc["omega_0"]), fix_z=float(rc["zeta"]),
                                   fix_g=float(rc["gamma_LE"]), fix_r2=float(rc["r2"]))
                rows.append(rec)
        print(f"eta{eta}: swept", flush=True)
    df = pd.DataFrame(rows)
    path = out / "pt_multisite_per_slip.csv"
    df.to_csv(path, index=False)

    def ok(r, p):
        return gate_ok(r.get(p + "_r2", np.nan), r.get(p + "_z", np.nan))

    for eta, sub in df.groupby("eta"):
        recs = sub.to_dict("records")
        n_std = sum(ok(r, "std") for r in recs)
        n_fix = sum(ok(r, "fix") for r in recs)
        multi = [r for r in recs if r["m"] >= 2 and ok(r, "fix")]
        print(f"eta {eta}: {len(recs)} slips ({sum(r['m'] >= 2 for r in recs)} multi-site); "
              f"pass original {n_std}/{len(recs)}, corrected {n_fix}/{len(recs)}")
        if multi:
            print(f"   corrected multi-site: n={len(multi)}  "
                  f"median omega_0={np.median([r['fix_w'] for r in multi]) / 1e6:.2f} Mrad/s "
                  f"(omega_eq {np.median(sub.w_eq) / 1e6:.2f})  "
                  f"median gamma_fit/gamma_sim={np.median([r['fix_g'] / r['gamma_true'] for r in multi]):.3f}")
        allfix = [r["fix_g"] / r["gamma_true"] for r in recs
                  if ok(r, "fix")]
        if allfix:
            print(f"   corrected, all passing slips: median gamma_fit/gamma_sim="
                  f"{np.median(allfix):.3f} (n={len(allfix)})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
