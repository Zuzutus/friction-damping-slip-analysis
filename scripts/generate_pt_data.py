"""Generate the 1D PT-Langevin dataset (BAOAB) used for the gamma-recovery
validation: regimes gamma/gamma_cS in {0.1, 1, 10} x eta grid x 6
realizations, 16.92 ms of support travel each (about 30 slips), integrated at
20 ns (2 ns overdamped) and saved every 40 ns.

Writes <out>/<regime>/eta<N>.npz (format: src/slipdamp/pt_sim.py). Seeds are
deterministic per condition, so the dataset is regenerated identically.
Existing files are skipped (restartable).

    python scripts/generate_pt_data.py --out PT_DATA_DIR
    python scripts/generate_pt_data.py --out D --regimes crit --etas 12 --n-real 1 --t-total-ms 4
Runtime: pure-Python loop over time steps; the full grid takes hours
(the overdamped cells, at 2 ns, dominate).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import _common  # noqa: F401  (import path)
from slipdamp.constants import DT_REGIME, ETAS, N_REAL, REGIME_MU, T_TOTAL
from slipdamp.pt_sim import diagnostics, save_cell, simulate_cell
from _common import parse_list, pt_data_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None,
                    help="output directory (default: $PT_DATA_DIR)")
    ap.add_argument("--regimes", default=",".join(REGIME_MU))
    ap.add_argument("--etas", default=",".join(map(str, ETAS)),
                    help="comma list; the manuscript grid is 3,5,8,10,12,15,20 "
                         "(add 2 for the signal-to-noise wall)")
    ap.add_argument("--n-real", type=int, default=N_REAL)
    ap.add_argument("--t-total-ms", type=float, default=T_TOTAL * 1e3)
    a = ap.parse_args()
    out = Path(a.out) if a.out else pt_data_dir(None, must_exist=False)
    t_total = a.t_total_ms * 1e-3
    t_all = time.time()
    for regime in parse_list(a.regimes, str):
        for eta in parse_list(a.etas):
            fp = out / regime / f"eta{eta}.npz"
            if fp.exists():
                print(f"[{regime} eta{eta}] exists, skip", flush=True)
                continue
            t0 = time.time()
            res = simulate_cell(regime, eta, a.n_real, DT_REGIME[regime], t_total)
            path = save_cell(res, regime, eta, out)
            print(f"[{regime:>5} eta{eta:>2}] gamma={res['gamma']:.3e} "
                  f"seed={res['seed']} | {diagnostics(res)} | "
                  f"{time.time() - t0:.1f}s -> {path}", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.2f} min")


if __name__ == "__main__":
    main()
