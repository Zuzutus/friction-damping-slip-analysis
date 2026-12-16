"""Per-slip descriptive sweep of the PT grid (SI stick-phase and prefactor
figures): for every slip of every realization in the three regimes,

  F_max     force at the slip onset [nN]
  K_stick   stick-phase slope dF/dX (linear fit, 10-80% of the stick,
            F vs support position) [N/m]
  eta_exp   (2 pi / a) F_max / K_stick - 1   (Eq. S2)
and, on single-site slips only, the prefactors of the display fits:
  under/crit  free Eq. (6) (A, phase, R^2): under on 10 periods starting
              2 periods after the anchor, crit on 3 periods from the anchor
  crit        exact critical form (A + B t) e^{-lambda_c t} + C,
              lambda_c = omega_S (A, B/A, R^2)
  over        free two-exponential A1 e^{-r1 t} + A2 e^{-r2 t} + C on
              6 slow time constants (fast-mode amplitude B, R^2)

    python scripts/pt_stick_phase.py --pt-data PT_DATA_DIR [--out outputs]
Writes <out>/pt_stick_phase_sweep.csv and prints per regime and eta the
median [IQR] of F_max, eta_exp and K_stick (K_stick and eta_exp restricted
to resolvable loading ramps, 1 < K_stick < 15 N/m).
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.optimize import least_squares

import _common  # noqa: F401
from slipdamp.constants import A_NM, ETAS, KS, M_KG, REGIME_MU
from slipdamp.detection import detect_slips_sawtooth, estimate_period
from slipdamp.pt_fits import _r2, dho_free
from slipdamp.pt_sim import load_cell
from slipdamp.pt_windows import (P, equip_omega0, fine_derivative,
                                 jump_multiplicity, slip_window, tooth_peak)
from _common import out_dir, parse_list, pt_data_dir

LAM_C = np.sqrt(KS / M_KG)
K_LAT = 2 * np.pi / A_NM
KEYS = ["regime", "eta", "real", "si", "m", "F_max", "slope", "eta_exp",
        "A_ud", "phi_ud", "r2_ud", "A_ac", "aB_ac", "r2_ac", "B_od", "r2_od"]


def sweep_condition(d, regime, eta, n_real):
    rows = []
    dt = float(d["save_dt"])
    xs = d["x_sup"].astype(float)
    for real in range(min(n_real, d["FFF"].shape[1])):
        F = d["FFF"][:, real].astype(float)
        X = d["X"][:, real].astype(float)
        S, E, _ = detect_slips_sawtooth(F, period=estimate_period(F))
        w_eq = equip_omega0(X, S, E, 300)
        dMf = fine_derivative(F)
        n = len(F)
        for si in range(2, len(S) - 1):
            s, e = int(S[si]), int(E[si])
            nxt = int(S[si + 1]) if si + 1 < len(S) else n - 1
            peak = tooth_peak(F, s, e)
            ow = slip_window(dMf, n, peak, e, P)
            if ow is None:
                continue
            anc = ow[4]
            prev_e = int(E[si - 1])
            st0, st1 = prev_e + 60, peak - 5
            if st1 - st0 < 200:
                continue
            Lst = st1 - st0
            a0, a1 = st0 + int(0.10 * Lst), st0 + int(0.80 * Lst)
            slope = float(np.polyfit(xs[a0:a1], F[a0:a1], 1)[0])
            F_max = float(F[peak])
            eta_exp = (K_LAT * F_max / slope - 1.0) if slope > 0 else np.nan
            nj, _ = jump_multiplicity(X, peak, e, n)
            m = int(round(nj))
            rec = dict(regime=regime, eta=eta, real=real, si=si, m=m,
                       F_max=F_max, slope=slope, eta_exp=eta_exp)
            Tw = 2 * np.pi / (w_eq * dt)
            if m < 2 and regime in ("under", "crit"):
                if regime == "under":
                    a0f, L = anc + int(round(2.0 * Tw)), int(round(10 * Tw))
                else:
                    a0f, L = anc, int(round(3 * Tw))
                if a0f + L + 1 < nxt - 5:
                    r = dho_free(F[a0f:a0f + L + 1], dt, w_eq)
                    if r is not None:
                        b, ph = r["params"][0], r["params"][1]
                        if b < 0:
                            b, ph = -b, ph + np.pi
                        ph = (ph + np.pi) % (2 * np.pi) - np.pi
                        rec.update(A_ud=float(b), phi_ud=float(ph), r2_ud=r["r2"])
                if regime == "crit":
                    seg = F[anc:anc + L + 1].astype(float)
                    ts = np.arange(len(seg)) * dt
                    C0g = float(np.median(seg[-6:]))

                    def resid(q):
                        A, B, C0 = q
                        return seg - ((A + B * ts) * np.exp(-LAM_C * ts) + C0)
                    try:
                        res = least_squares(resid, [seg[0] - C0g, 0.0, C0g],
                                            max_nfev=3000)
                        A_, B_, C0_ = res.x
                        yp = (A_ + B_ * ts) * np.exp(-LAM_C * ts) + C0_
                        rec.update(A_ac=float(A_),
                                   aB_ac=float(B_ / A_ / 1e6) if abs(A_) > 1e-9 else np.nan,
                                   r2_ac=float(_r2(seg, yp)))
                    except Exception:
                        pass
            if m < 2 and regime == "over":
                gam = float(d["gamma"])
                w_slip = np.sqrt(KS * (1 + eta) / M_KG)
                tau_slow = gam / w_slip ** 2
                L = int(round(6 * tau_slow / dt))
                if anc + L + 1 < nxt - 5:
                    seg = F[anc:anc + L + 1].astype(float)
                    ts = np.arange(len(seg)) * dt
                    C0g = float(np.median(seg[-6:]))
                    dF0 = float(seg[0] - C0g)

                    def resid_od(q):
                        A1, A2, r1, r2q, C0 = q
                        return seg - (A1 * np.exp(-r1 * ts) + A2 * np.exp(-r2q * ts) + C0)
                    try:
                        res = least_squares(resid_od, [0.3 * dF0, 0.7 * dF0, gam,
                                                       1.0 / tau_slow, C0g],
                                            bounds=([0, 0, 1e6, 1e5, -60],
                                                    [60, 60, 5e8, 5e7, 60]),
                                            max_nfev=6000)
                        A1, A2, r1f, r2f, C0_ = res.x
                        Bfast = A1 if r1f >= r2f else A2
                        yp = A1 * np.exp(-r1f * ts) + A2 * np.exp(-r2f * ts) + C0_
                        rec.update(B_od=float(Bfast), r2_od=float(_r2(seg, yp)))
                    except Exception:
                        pass
            rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt-data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--regimes", default=",".join(REGIME_MU))
    ap.add_argument("--etas", default=",".join(map(str, ETAS)))
    ap.add_argument("--n-real", type=int, default=6)
    a = ap.parse_args()
    data, out = pt_data_dir(a.pt_data), out_dir(a.out)
    rows = []
    for regime in parse_list(a.regimes, str):
        for eta in parse_list(a.etas):
            rows += sweep_condition(load_cell(data, regime, eta), regime, eta, a.n_real)
            print(f"{regime} eta{eta}: cumulative rows {len(rows)}", flush=True)
    path = out / "pt_stick_phase_sweep.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KEYS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in KEYS})

    def stat(vals):
        vals = [v for v in vals if np.isfinite(v)]
        if not vals:
            return "   --"
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        return f"{q50:7.3f} [{q25:.3f}, {q75:.3f}]"

    print(f"\n{'regime':6s} {'eta':>3s}  {'F_max [nN]':26s} {'eta_exp':26s} K_stick [N/m]")
    for regime in parse_list(a.regimes, str):
        for eta in parse_list(a.etas):
            sub = [r for r in rows if r["regime"] == regime and r["eta"] == eta]
            ramp = [r for r in sub if np.isfinite(r["slope"]) and 1.0 < r["slope"] < 15.0]
            print(f"{regime:6s} {eta:3d}  {stat([r['F_max'] for r in sub]):26s} "
                  f"{stat([r['eta_exp'] for r in ramp]):26s} "
                  f"{stat([r['slope'] for r in ramp])}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
