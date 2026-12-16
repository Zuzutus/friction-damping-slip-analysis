"""MD slip-phase damping: detection, ramp-augmented fits, acceptance, ratio
and bootstrap confidence intervals (main-text MD results, MD figures,
trajectory-level table).

Steps (src/slipdamp/md_fit.py):
  1. MSD slip detection on every trajectory; post-slip segments.
  2. Free-omega fits at every window length -> omega basin split.
  3. Per-trajectory noise floors; amplitude gate (>= 3 x floor).
  4. Two-pass decay-time window per material (pilot at 150 samples).
  5. Banded ramp-DHO fit (variant "multi": best of 13 starts, Tukey IRLS).
  6. Acceptance (R^2 >= 0.85, 0.01 < Psi < 0.7) and flags (Psi > 0.3,
     omega_0 at the basin edge).
  7. Ratio of medians with iid / cluster / hierarchical bootstrap CIs,
     leave-one-trajectory-out range, derived quantities.

    python scripts/md_extract_gamma.py --md-data MD_DATA_DIR [--out outputs]
Options: --variant default reproduces the earlier single-start optimizer;
--materials A,B sets the material names (ratio = B / A); --split VALUE fixes
the basin split [rad/s] instead of recomputing it (the free-omega fits that
locate it are ill-conditioned in the slow basin, so library versions can move
the recomputed split slightly); --reuse-sweep reads <out>/md_sweep_free.csv
from an earlier run instead of refitting.
Writes to <out>: md_events.csv, md_sweep_free.csv, md_<variant>_all_fits.csv,
md_<variant>_accepted.csv, md_summary_<variant>.json. These files are derived
from the MD trajectories: do not redistribute them without the MD authors'
consent.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import _common  # noqa: F401
from slipdamp.md_fit import (DT_MD, VARIANTS, basin_split, derived_numbers,
                             run_recipe, summarize, sweep_free,
                             trajectory_floors)
from slipdamp.md_io import DEFAULT_MATERIALS, enumerate_events, md_data_dir
from _common import out_dir, parse_list, write_json


def check_dt(events, dt):
    dts = np.array([ev["dt_s"] for ev in events])
    if np.any(np.abs(dts / dt - 1) > 1e-6):
        raise SystemExit(f"data sampling interval {np.unique(dts)} differs from "
                         f"--dt {dt}; pass the correct --dt")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--materials", default=",".join(DEFAULT_MATERIALS))
    ap.add_argument("--variant", default="multi", choices=list(VARIANTS))
    ap.add_argument("--dt", type=float, default=DT_MD, help="MD sampling interval [s]")
    ap.add_argument("--ks-md", type=float, default=80.0,
                    help="MD support stiffness [N/m] for the ramp criterion")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--split", type=float, default=None,
                    help="basin split [rad/s]; default: recompute from the sweep")
    ap.add_argument("--reuse-sweep", action="store_true",
                    help="read <out>/md_sweep_free.csv instead of refitting")
    a = ap.parse_args()
    mats = tuple(parse_list(a.materials, str))
    if len(mats) != 2:
        raise SystemExit("--materials needs exactly two names (ratio = second / first)")
    out = out_dir(a.out)
    t0 = time.time()

    events, slip_tables, segments, traces = enumerate_events(md_data_dir(a.md_data), mats)
    check_dt(events, a.dt)
    pd.DataFrame(events).drop(columns="key").to_csv(out / "md_events.csv", index=False)

    sw_path = out / "md_sweep_free.csv"
    if a.split is not None:
        split = a.split
        print(f"{len(events)} events; basin split given: {split:.6e} rad/s")
    else:
        if a.reuse_sweep and sw_path.exists():
            sw = pd.read_csv(sw_path)
            print(f"{len(events)} events; read {sw_path}")
        else:
            print(f"{len(events)} events; free-omega window sweep ...", flush=True)
            sw = sweep_free(events, segments)
            sw.to_csv(sw_path, index=False)
        split = basin_split(sw)
    floors = trajectory_floors(events, segments, split, dt=a.dt)
    print(f"basin split = {split:.6e} rad/s ({time.time() - t0:.0f}s)")
    print("noise floors [nN]: " + ", ".join(f"{m} t{t}: {v:.3f}"
                                            for (m, t), v in floors.items()))

    print(f"recipe, variant '{a.variant}' ...", flush=True)
    df, info = run_recipe(events, segments, split, floors, VARIANTS[a.variant],
                          mats, dt=a.dt)
    df.to_csv(out / f"md_{a.variant}_all_fits.csv", index=False)
    s, acc = summarize(df, info, mats, n_boot=a.n_boot)
    s_nf, _ = summarize(df, info, mats, flags=False, n_boot=a.n_boot)
    s["ratio_no_flags"] = s_nf["ratio"]
    s["n_no_flags"] = [s_nf[m]["n"] for m in mats]
    s["split"] = split
    s["floors"] = {f"{m}_t{t}": v for (m, t), v in floors.items()}
    acc.to_csv(out / f"md_{a.variant}_accepted.csv", index=False)
    dn = derived_numbers(acc, info, mats, slip_tables, traces, ks_md=a.ks_md)
    for m in mats:
        dn[m].pop("_rows")
    s["derived"] = dn
    write_json(out / f"md_summary_{a.variant}.json", s)

    print(f"\n=== {a.variant} ({time.time() - t0:.0f}s) ===")
    for m in mats:
        i, q = info[m], s[m]
        print(f"{m:9s} detected {i['n_detected']}, amplitude-gate {i['n_amp']}, "
              f"accepted {q['n']}; L* = {i['L_star']} ({i['window_ps']:.1f} ps; "
              f"pilot gamma {i['gamma_pilot']:.3e}, n_pilot {i['n_pilot']})")
        print(f"          gamma {q['gamma'][1]:.3e} [{q['gamma'][0]:.2e}, {q['gamma'][2]:.2e}] 1/s; "
              f"omega_0 {q['omega0'][1]:.3e} rad/s; Psi {q['zeta'][1]:.4f} "
              f"[{q['zeta'][0]:.3f}, {q['zeta'][2]:.3f}]")
        print("          per trajectory (n, gamma, omega_0, 2/gamma [ps], 2pi/omega_0 [ps]): "
              + "; ".join(f"t{tj}: {d['n']}, {d['gamma']:.2e}, {d['omega0']:.2e}, "
                          f"{d['decay_ps']:.1f}, {d['period_ps']:.2f}"
                          for tj, d in dn[m]["per_traj"].items()))
    print(f"ratio {mats[1]}/{mats[0]} = {s['ratio']:.3f}; 95% CI hierarchical "
          f"[{s['ci_hier'][0]:.2f}, {s['ci_hier'][1]:.2f}], cluster "
          f"[{s['ci_cluster'][0]:.2f}, {s['ci_cluster'][1]:.2f}], iid "
          f"[{s['ci_iid'][0]:.2f}, {s['ci_iid'][1]:.2f}]; leave-one-trajectory-out "
          f"{s['loo'][0]:.2f}-{s['loo'][1]:.2f}")
    print(f"without flags: ratio {s['ratio_no_flags']:.3f} (n {s['n_no_flags']}); "
          f"omega_0 ratio {s['omega_ratio']:.3f}; Psi ratio {s['zeta_ratio']:.2f}; "
          f">= 1.5 cycles in window: ratio {dn['sens_cycles_ge_1p5']['ratio']:.3f} "
          f"(n {dn['sens_cycles_ge_1p5']['n']})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
