"""PT-Langevin control at the MD operating point: BAOAB PT traces with
imposed gamma in {5e10, 1e11, 2e11} 1/s at K_S = 80 N/m, V = 1 m/s,
a = 2.5 A, eta = 5, ring frequency 1.15e12 rad/s, T = 450 K, dt = 1e-13 s
(4 trajectories x 1e5 samples per gamma), processed by the complete MD
chain (MSD detection, amplitude gate, two-pass window, banded fit, flags).
Output: median fitted / imposed gamma per imposed gamma.

The fit band starts at the omega basin split of the MD data. Give it with
--split (value printed by md_extract_gamma.py), or let the script read it
from <out>/md_summary_multi.json.

    python scripts/md_pt_control.py --split SPLIT [--ks 80] [--out outputs]
"""
from __future__ import annotations

import argparse
import json

import _common  # noqa: F401
from slipdamp.md_controls import PT_MD, pt_control
from _common import out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=float, default=None,
                    help="omega basin split [rad/s] from the MD analysis")
    ap.add_argument("--ks", type=float, default=PT_MD["KS"], help="support stiffness [N/m]")
    ap.add_argument("--temperature", type=float, default=PT_MD["T"])
    ap.add_argument("--gammas", default=",".join(f"{g:g}" for g in PT_MD["GAMMAS"]))
    ap.add_argument("--n-traj", type=int, default=PT_MD["N_TRAJ"])
    ap.add_argument("--n-samp", type=int, default=PT_MD["N_SAMP"])
    ap.add_argument("--variant", default="multi")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = out_dir(a.out)
    split = a.split
    if split is None:
        p = out / "md_summary_multi.json"
        if not p.exists():
            raise SystemExit("--split not given and md_summary_multi.json not found in "
                             f"{out}: run md_extract_gamma.py first or pass --split")
        split = float(json.loads(p.read_text())["split"])
    params = dict(KS=a.ks, T=a.temperature, N_TRAJ=a.n_traj, N_SAMP=a.n_samp,
                  GAMMAS=tuple(float(g) for g in a.gammas.split(",")))
    print(f"PT control: K_S={a.ks} N/m, T={a.temperature} K, split={split:.4e} rad/s",
          flush=True)
    df = pt_control(split, params, variant=a.variant)
    path = out / f"md_pt_control_ks{a.ks:g}.csv"
    df.to_csv(path, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
