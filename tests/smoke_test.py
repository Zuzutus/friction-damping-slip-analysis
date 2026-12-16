"""Smoke test (no external data):

1. Simulate short PT-Langevin traces with the shipped BAOAB generator
   (eta = 12; gamma/gamma_cS = 1 and 0.1; one realization; a few slips),
   detect the slips and run the free Eq. (6) fits; print gamma_fit/gamma_sim.
2. Fit the MD ramp-augmented damped oscillator to a synthetic damped
   oscillation on a rising ramp with noise; print recovered / planted gamma.

    python tests/smoke_test.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import numpy as np                                                   # noqa: E402

import slipdamp                                                      # noqa: E402
from slipdamp.constants import DT_REGIME, SAVE_DT                    # noqa: E402
from slipdamp.detection import detect_slips_sawtooth, estimate_period  # noqa: E402
from slipdamp.md_fit import VARIANTS, fit_banded, fit_ringdown        # noqa: E402
from slipdamp.pt_fits import cell_crit, cell_under                    # noqa: E402
from slipdamp.pt_sim import diagnostics, simulate_cell               # noqa: E402
from slipdamp.pt_windows import cfg_for                              # noqa: E402


def pt_trace(regime, eta=12, t_total=4e-3):
    t0 = time.time()
    res = simulate_cell(regime, eta, n_real=1, dt=DT_REGIME[regime],
                        t_total=t_total)
    F = (res["F"][:, 0] * 1e9).astype(np.float32)        # nN, as stored on disk
    X = (res["X"][:, 0] * 1e9).astype(np.float32)        # nm
    print(f"[PT {regime} eta={eta}] {diagnostics(res)}  ({time.time() - t0:.1f}s)")
    return F, X, res["gamma"]


def main():
    print(f"slipdamp from {Path(slipdamp.__file__).resolve().parent}")
    dt = SAVE_DT
    cfg = cfg_for(dt)

    # ---- 1a. nominally critical, free Eq. (6) on single-site slips
    F, X, g_sim = pt_trace("crit")
    S, E, _ = detect_slips_sawtooth(F, period=estimate_period(F))
    print(f"  detected {len(S)} slips; onsets at t = "
          + ", ".join(f"{s * dt * 1e3:.3f}" for s in S) + " ms")
    r = cell_crit(F, X, dt, g_sim, 12, cfg, return_rows=True)
    for row in r["rows"]:
        print(f"  slip {row['si']}: window {row['ws']}-{row['we']}  "
              f"omega_0={row['omega_0']:.3e} rad/s  Psi={row['zeta']:.3f}  "
              f"R2={row['r2']:.3f}  gamma_fit/gamma_sim={row['ratio']:.3f}")
    print(f"  crit: omega_eq={r['w_eq']:.3e} rad/s, {r['n_pass']}/{r['n_teeth']} slips fitted, "
          f"median gamma_fit/gamma_sim = {np.median([x['ratio'] for x in r['rows']]):.3f}")

    # ---- 1b. underdamped, ring-window free Eq. (6) / peak-decay
    #      (cell medians need >= 4 passing slips: simulate 10 ms)
    F, X, g_sim = pt_trace("under", t_total=10e-3)
    r = cell_under(F, X, dt, g_sim, 12, cfg)
    if r is None:
        print("  under: too few slips")
    else:
        med = lambda a: a["median"] if a else float("nan")          # noqa: E731
        print(f"  under: {r['n_pass']}/{r['n_teeth']} slips pass; median gamma_fit/gamma_sim: "
              f"Eq.(6) 4-cycle {med(r['prod']):.3f}, peak-decay (method used for "
              f"eta >= 8) {med(r['best']):.3f}")

    # ---- 2. MD ramp-DHO fitter on a synthetic damped oscillation
    rng = np.random.default_rng(1)
    dt_md = 1e-13
    g_true, w0 = 1.2e11, 1.0e12
    lam = g_true / 2
    t = np.arange(200) * dt_md
    y = (3.0 + 0.04e12 * t + 2.0 * np.exp(-lam * t)
         * np.cos(np.sqrt(w0 ** 2 - lam ** 2) * t + 0.4)
         + rng.normal(0, 0.15, t.size))
    rb = fit_banded(y, VARIANTS["multi"], wlo=5e11)
    rf = fit_ringdown(y, dt_md)
    print(f"[MD synthetic] planted gamma={g_true:.3e} 1/s, omega_0={w0:.3e} rad/s, "
          f"window {t.size} samples")
    print(f"  banded multi-start fit: gamma={rb['gamma_LE']:.4e} (ratio {rb['gamma_LE'] / g_true:.3f}), "
          f"omega_0={rb['omega_0']:.4e}, Psi={rb['zeta']:.4f}, R2={rb['r2']:.4f}, "
          f"passed={rb['passed']}, best start={rb['source']}")
    print(f"  free-omega fit:         gamma={rf['gamma_LE']:.4e} (ratio {rf['gamma_LE'] / g_true:.3f}), "
          f"omega_0={rf['omega_0']:.4e}, R2={rf['r2']:.4f}")
    print("SMOKE TEST DONE")


if __name__ == "__main__":
    main()
