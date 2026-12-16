"""Controls for the MD extraction, built on planted twins of the MD events
(smoothed real baseline + planted damped cosine + same-mode thermal floor):

  noise   noise-only control: twins with NO planted ring, windows 125/200/250
          samples; fraction passing the R^2 and Psi criteria alone, and the
          signature of those false passes.
  grid    synthetic window test: fitted / planted gamma vs window length in
          units of the decay time 2/gamma (planted gamma = 0.5, 1, 1.5 x ref).
  recipe  the complete recipe (amplitude gate, two-pass window, flags) on the
          planted twins.

Inputs computed from the MD data at run time: per-trajectory stick-phase
frequency (Welch PSD peak), fast-band stick noise, per-material ring
amplitude, basin split and noise floors. The free-omega sweep is read from
md_extract_gamma.py output in --out if present, else recomputed; --split
fixes the basin split instead of taking it from the sweep.

    python scripts/md_controls.py --md-data MD_DATA_DIR [--out outputs] [--parts noise,grid,recipe]
--g-ref sets the planted reference damping per material (default: the SI
values, Graphene=8e10,MoS2=1.6e11 1/s).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import _common  # noqa: F401
from slipdamp.md_controls import (build_twins, noise_only_control,
                                  ring_amplitude, stick_noise_fast,
                                  stick_psd_peak, window_test_grid,
                                  window_test_recipe)
from slipdamp.md_fit import (DT_MD, basin_split, sweep_free,
                             trajectory_floors)
from slipdamp.md_io import DEFAULT_MATERIALS, enumerate_events, md_data_dir
from _common import out_dir, parse_list


def parse_gref(s):
    out = {}
    for item in s.split(","):
        k, v = item.split("=")
        out[k.strip()] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--materials", default=",".join(DEFAULT_MATERIALS))
    ap.add_argument("--parts", default="noise,grid,recipe")
    ap.add_argument("--variant", default="multi")
    ap.add_argument("--g-ref", default="Graphene=8e10,MoS2=1.6e11")
    ap.add_argument("--dt", type=float, default=DT_MD)
    ap.add_argument("--split", type=float, default=None,
                    help="basin split [rad/s]; default: from the free-omega sweep")
    a = ap.parse_args()
    mats = tuple(parse_list(a.materials, str))
    parts = set(parse_list(a.parts, str))
    g_ref = parse_gref(a.g_ref)
    out = out_dir(a.out)
    t0 = time.time()

    events, slip_tables, segments, traces = enumerate_events(md_data_dir(a.md_data), mats)
    w0 = stick_psd_peak(traces, slip_tables, dt=a.dt)
    sig = stick_noise_fast(traces, slip_tables, dt=a.dt)
    print("stick-phase omega: " + ", ".join(f"{k[0]} t{k[1]}: {v:.3e}"
                                            for k, v in w0.items()))
    split, floors, a0 = a.split, {}, {}
    if parts & {"grid", "recipe"}:
        # the free-omega sweep gives the planted ring amplitude and the split
        sw_path = out / "md_sweep_free.csv"
        if sw_path.exists():
            sw = pd.read_csv(sw_path)
            print(f"read {sw_path}")
        else:
            print("free-omega window sweep ...", flush=True)
            sw = sweep_free(events, segments)
            sw.to_csv(sw_path, index=False)
        if split is None:
            split = basin_split(sw)
        floors = trajectory_floors(events, segments, split, dt=a.dt)
        a0 = ring_amplitude(sw, segments, mats)
        print(f"split {split:.4e} rad/s; planted ring amplitude {a0}")

    if "noise" in parts:
        print("\n=== noise-only control ===", flush=True)
        df = noise_only_control(events, segments, w0, sig, g_ref, variant=a.variant, dt=a.dt)
        df.to_csv(out / "md_noise_only_control.csv", index=False)
        for (mat, L), d in df.groupby(["material", "L"]):
            p = d[d.status == "pass"]
            print(f"  {mat:9s} L={L}: {len(p)}/{len(d)} pass R^2 and Psi "
                  f"({100 * len(p) / len(d):.0f}%)  Psi med="
                  f"{p.zeta.median() if len(p) else float('nan'):.3f}  "
                  f"edge%={100 * p.edge.mean() if len(p) else 0:.0f}  gamma med="
                  f"{p.gamma_LE.median() if len(p) else float('nan'):.3g}")
        p = df[df.status == "pass"]
        for thr in (0.15, 0.20, 0.25, 0.30):
            kill = p[(p.zeta > thr) | p.edge]
            print(f"  'edge OR Psi>{thr}' removes {len(kill)}/{len(p)} false passes")

    if parts & {"grid", "recipe"}:
        twins, meta = build_twins(events, segments, w0, sig, a0, g_ref)
        print(f"\n{len(meta)} planted twins ({time.time() - t0:.0f}s)", flush=True)
    if "grid" in parts:
        print("=== window test: fitted / planted gamma vs window ===", flush=True)
        pa, sm = window_test_grid(twins, meta, variant=a.variant, dt=a.dt)
        pa.to_csv(out / "md_window_test_per_fit.csv", index=False)
        sm.to_csv(out / "md_window_test_summary.csv", index=False)
        for (mat, gf), d in sm.groupby(["material", "gf"]):
            print(f"  [{mat} gf={gf}] " + "  ".join(
                f"L{int(r.L)} ({r.L_over_decay:.2f}): {r.ratio:.2f} (n {r.n_pass})"
                for r in d.itertuples()))
    if "recipe" in parts:
        print("=== complete recipe on planted twins ===", flush=True)
        rc = window_test_recipe(twins, meta, split, floors, g_ref, variant=a.variant, dt=a.dt)
        rc.to_csv(out / "md_window_test_recipe.csv", index=False)
        for r in rc.itertuples():
            print(f"  {r.material:9s} gf={r.gf:3.1f}: amp {r.n_amp}/{r.n_twins}  "
                  f"L*={r.L_star} ({r.L_over_decay:.2f} decay times)  n={r.n_pass}  "
                  f"ratio={r.ratio:.3f} [{r.q25:.2f}, {r.q75:.2f}]")
    (out / "md_controls_inputs.json").write_text(json.dumps(dict(
        parts=sorted(parts), split=split, g_ref=g_ref,
        floors={f"{m}_t{t}": v for (m, t), v in floors.items()},
        stick_omega={f"{m}_t{t}": v for (m, t), v in w0.items()},
        stick_noise={f"{m}_t{t}": v for (m, t), v in sig.items()},
        ring_amplitude=a0), indent=1))
    print(f"done ({time.time() - t0:.0f}s); wrote {out}")


if __name__ == "__main__":
    main()
