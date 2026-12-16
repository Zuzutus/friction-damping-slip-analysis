"""Ramp-augmented damped-oscillator fit of MD slips and the MD recipe.

Model (Eq. S15), t from the window start:
    F(t) = c0 + c1 t + A e^{-lambda t} cos(omega_d t + phi),
    omega_d = sqrt(omega_0^2 - lambda^2),  gamma = 2 lambda,  Psi = lambda / omega_0
Loss: Tukey bisquare (k = 4.685) by iteratively reweighted least squares
(5 passes, MAD scale), scipy.optimize.least_squares inside.

Recipe (run_recipe):
  1. basin split: the free-omega fits of every event at every window length
     (sweep_free) give a bimodal omega population; the split is the histogram
     minimum between 3e11 and 9e11 rad/s (40 log bins).
  2. per-trajectory noise floor: median over events of the fast-band
     (split .. 1.6e12 rad/s) std of the post-slip tail, samples [450:650].
  3. amplitude gate: fast-band ring amplitude of the first 100 samples
     >= 3 x floor.
  4. two-pass window: pilot fits at L0 = 150 samples give gamma_pilot
     (median of accepted pilots); final window L* = clip(2/(gamma_pilot dt),
     125, 400) samples, per material.
  5. banded fit (omega in [split, 5e12]) at L*, variant "multi": the best SSE
     of 13 starts (default optimizer, tight optimizer, tight polish of the
     default solution, and 10 tight starts omega in {0.55, 0.7, 0.9, 1.15,
     1.4}e12 x phase {0, pi/2}).
  6. acceptance: R^2 >= 0.85 and 0.01 < Psi < 0.7; flags (rejected):
     Psi > 0.3 or omega_0 <= 1.05 x split (frequency edge). The amplitude
     criterion is step 3.
  7. ratio of medians (second material / first) with iid, trajectory-cluster
     and hierarchical bootstrap CIs (10^4 resamples) and leave-one-trajectory-
     out range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


DT_MD = 1e-13                # MD sampling interval [s]
R2_GATE = 0.85
ZMIN, ZMAX = 0.01, 0.7
ZFLAG = 0.3                  # flag: Psi above this
EDGE = 1.05                  # flag: omega_0 <= EDGE x split
L_CLIP = (125, 400)
L0 = 150
L_GRID = [80, 100, 125, 150, 200, 250, 325, 400, 500, 650, 800, 1000, 1300]
W_HI_BAND = 1.6e12           # upper edge of the fast band for floors/amplitudes

VARIANTS = {
    # single start, default optimizer settings
    "default": dict(x_scale=None, tol=None, max_nfev=400),
    "xscale": dict(x_scale=[1, 1, 1e12, 1e10, 1, 1e10], tol=None, max_nfev=400),
    "tight": dict(x_scale=[1, 1, 1e12, 1e10, 1, 1e10], tol=1e-12, max_nfev=5000),
    "best": dict(best_of=True),
    # primary: best SSE over 13 starts
    "multi": dict(best_of=True, multistart=True),
}


def r2_score(y, y_pred):
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - y_pred) ** 2)) / sst if sst > 0 else 0.0


def dho(t, b, e, w, f):
    """b cos(sqrt(w^2 - f^2) t + e) exp(-f t).

    Written with w**2 (not w*w as in pt_fits): for numpy scalars the two can
    differ in the last bit, and the fits of the slow basin are ill-conditioned
    enough for that to change the fitted omega. This form reproduces the MD
    analysis bit for bit."""
    return b * np.cos(np.sqrt(np.abs(w**2 - f**2)) * t + e) * np.exp(-f * t)


def dho_ramp(t, b, e, w, f, c0, c1):
    return dho(t, b, e, w, f) + c0 + c1 * t


def fft_w(ys, dt):
    """Angular frequency of the largest non-DC bin of the Hann-windowed FFT."""
    win = ys * np.hanning(len(ys))
    mag = np.abs(np.fft.rfft(win))
    fr = 2 * np.pi * np.fft.rfftfreq(len(ys), dt)
    if len(fr) < 3:
        return None
    return float(fr[1 + int(np.argmax(mag[1:]))])


def bisquare_irls(t, y, p0, bounds, opt=VARIANTS["default"], n_iter=5,
                  k=4.685, model=dho_ramp):
    """Tukey-bisquare IRLS around least_squares; returns (popt, nfev, status)."""
    kw = dict(bounds=bounds, max_nfev=opt["max_nfev"])
    if opt.get("x_scale") is not None:
        kw["x_scale"] = np.asarray(opt["x_scale"], float)
    if opt.get("tol") is not None:
        kw.update(ftol=opt["tol"], xtol=opt["tol"], gtol=opt["tol"])
    w_obs = np.ones(len(y))
    popt = np.asarray(p0, dtype=float)
    nfev = 0
    status = None
    for _ in range(n_iter):
        res = least_squares(lambda p: np.sqrt(w_obs) * (y - model(t, *p)), popt, **kw)
        popt, nfev, status = res.x, nfev + res.nfev, res.status
        r = y - model(t, *popt)
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if s <= 0:
            break
        u = r / (k * s)
        w_obs = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    return popt, nfev, status


def _seeds(y, dt):
    t = np.arange(len(y)) * dt
    c1_seed = (np.mean(y[-len(y) // 5:]) - np.mean(y[:len(y) // 5])) / (t[-1] or 1)
    detr = y - (y[0] + c1_seed * t)
    return t, c1_seed, detr


def fit_ringdown(y, dt):
    """Free-omega ramp fit (omega in [1e10, 5e12]), default optimizer; used
    for the window-length sweep that locates the basin split."""
    y = np.asarray(y, float)
    if len(y) < 40:
        return None
    t, c1_seed, detr = _seeds(y, dt)
    w0 = fft_w(detr, dt)
    if not w0 or w0 <= 0:
        return None
    a = float(np.std(detr)) or 1.0
    lo = [-100, -20, 1e10, 1e6, -200, -1e15]
    hi = [100, 20, 5e12, 5e12, 200, 1e15]
    p0 = list(np.clip([a, 0.0, w0, max(0.1 * w0, 1e8), float(y[0]), c1_seed], lo, hi))
    try:
        popt, _, _ = bisquare_irls(t, y, p0, (lo, hi))
    except Exception:
        return None
    b, e, w, f = popt[0], popt[1], popt[2], popt[3]
    if not (f > 0 and w > abs(f)):
        return None
    return dict(gamma_LE=2 * f, omega_0=w, zeta=f / w,
                r2=r2_score(y, dho_ramp(t, *popt)), popt=popt)


def fit_banded(y, opt, wlo, whi=5e12, dt=DT_MD):
    """Ramp fit with omega restricted to [wlo, whi]. opt: a VARIANTS entry.
    Returns dict(gamma_LE, omega_0, zeta, r2, A, phi, c0, c1, nfev, status,
    sse, source, passed) or None. 'passed' = R^2 and Psi criteria only."""
    y = np.asarray(y, float)
    if len(y) < 40:
        return None
    t, c1_seed, detr = _seeds(y, dt)
    w0 = fft_w(detr, dt)
    if not w0 or w0 <= 0 or not (wlo < w0 < whi):
        w0 = np.sqrt(wlo * whi) if not w0 or w0 <= 0 else np.clip(w0, wlo * 1.05, whi * 0.95)
    a = float(np.std(detr)) or 1.0
    lo = [-100, -20, wlo, 1e6, -200, -1e15]
    hi = [100, 20, whi, 5e12, 200, 1e15]
    p0 = list(np.clip([a, 0.0, float(w0), max(0.1 * float(w0), 1e8), float(y[0]), c1_seed], lo, hi))
    if opt.get("best_of"):
        cands = []
        for o, start in ((VARIANTS["default"], p0), (VARIANTS["tight"], p0)):
            try:
                cands.append(bisquare_irls(t, y, start, (lo, hi), o) + (o is VARIANTS["tight"],))
            except Exception:
                pass
        if cands:
            try:
                pol = np.clip(cands[0][0], lo, hi)
                cands.append(bisquare_irls(t, y, pol, (lo, hi), VARIANTS["tight"]) + ("polish",))
            except Exception:
                pass
        names = ["default", "tight", "polish"][:len(cands)]
        if opt.get("multistart"):
            for ws in (0.55e12, 0.7e12, 0.9e12, 1.15e12, 1.4e12):
                for ph in (0.0, np.pi / 2):
                    st = list(np.clip([a, ph, ws, 0.05 * ws, float(y[0]), c1_seed], lo, hi))
                    try:
                        cands.append(bisquare_irls(t, y, st, (lo, hi), VARIANTS["tight"]) + (None,))
                        names.append(f"w{ws:.2g}p{ph:.1f}")
                    except Exception:
                        pass
        if not cands:
            return None
        sse = [float(np.sum((y - dho_ramp(t, *c[0])) ** 2)) for c in cands]
        ib = int(np.argmin(sse))
        popt, nfev, status, _ = cands[ib]
        src = names[ib] if len(names) == len(cands) else str(ib)
    else:
        try:
            popt, nfev, status = bisquare_irls(t, y, p0, (lo, hi), opt)
        except Exception:
            return None
        src = "single"
    b, e, w_, f = popt[0], popt[1], popt[2], popt[3]
    if not (f > 0 and w_ > abs(f)):
        return None
    r2 = r2_score(y, dho_ramp(t, *popt))
    return dict(gamma_LE=2 * f, omega_0=w_, zeta=f / w_, r2=r2,
                A=b, phi=e, c0=popt[4], c1=popt[5], nfev=nfev, status=status,
                sse=float(np.sum((y - dho_ramp(t, *popt)) ** 2)), source=src,
                passed=bool(r2 >= R2_GATE and ZMIN < f / w_ < ZMAX))


# ------------------------------------------------------------- recipe steps --
def sweep_free(events, segments, l_grid=L_GRID, progress=True):
    """Free-omega fit of every event at every window length L <= avail."""
    rows = []
    for k, ev in enumerate(events):
        seg = segments[ev["key"]]
        for L in l_grid:
            if L > ev["avail"] or L > len(seg) or L < 80:
                continue
            r = fit_ringdown(seg[:L], ev["dt_s"])
            row = dict(material=ev["material"], traj_id=ev["traj_id"],
                       slip_idx=ev["slip_idx"], e=ev["e"], avail=ev["avail"],
                       L=L, dt_s=ev["dt_s"])
            if r is None:
                row.update(status="no_fit", gamma_LE=np.nan, omega_0=np.nan,
                           zeta=np.nan, r2=np.nan)
            else:
                ok = (r["r2"] >= R2_GATE) and (ZMIN < r["zeta"] < ZMAX)
                row.update(status="pass" if ok else "gated",
                           gamma_LE=r["gamma_LE"], omega_0=r["omega_0"],
                           zeta=r["zeta"], r2=r["r2"])
            rows.append(row)
        if progress and (k + 1) % 20 == 0:
            print(f"  sweep: {k + 1}/{len(events)} events", flush=True)
    return pd.DataFrame(rows)


def basin_split(sweep_df, bins=40, search=(3e11, 9e11)):
    """Histogram minimum of log10(omega) between the slow and fast basins."""
    d = sweep_df
    w = d[(d.status.isin(["pass", "gated"])) & np.isfinite(d.omega_0)
          & (d.omega_0 > 5e10) & (d.omega_0 < 3e12)].omega_0.values
    hist, edges = np.histogram(np.log10(w), bins=bins)
    centers = 0.5 * (edges[1:] + edges[:-1])
    mask = (centers > np.log10(search[0])) & (centers < np.log10(search[1]))
    return float(10 ** centers[mask][np.argmin(hist[mask])])


def fastband_std(y, wlo, whi=W_HI_BAND, dt=DT_MD):
    y = np.asarray(y, float)
    t = np.arange(len(y))
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    X = np.fft.rfft(y)
    om = 2 * np.pi * np.fft.rfftfreq(len(y), dt)
    X[(om < wlo) | (om > whi)] = 0.0
    return float(np.std(np.fft.irfft(X, n=len(y))))


def fast_amp(y, split, n=100, dt=DT_MD):
    """Fast-band ring amplitude (sqrt(2) x std) of the first n samples."""
    y = np.asarray(y[:n], float)
    X = np.fft.rfft(y - y.mean())
    om = 2 * np.pi * np.fft.rfftfreq(len(y), dt)
    X[(om < split) | (om > W_HI_BAND)] = 0.0
    return float(np.sqrt(2) * np.std(np.fft.irfft(X, n=len(y))))


def trajectory_floors(events, segments, split, dt=DT_MD):
    """Per-(material, traj) noise floor from the post-slip tails [450:650]."""
    vals = {}
    for ev in events:
        seg = segments[ev["key"]]
        k = (ev["material"], ev["traj_id"])
        vals.setdefault(k, [])
        if ev["avail"] >= 650 and len(seg) >= 650:
            vals[k].append(fastband_std(seg[450:650], split, dt=dt))
    return {k: float(np.median(v)) if v else np.nan for k, v in vals.items()}


def run_recipe(events, segments, split, floors, opt, materials, dt=DT_MD):
    """Steps 3-6 of the recipe. Returns (per-event DataFrame, info dict)."""
    per_mat, info = {}, {}
    for mat in materials:
        evm = [ev for ev in events if ev["material"] == mat]
        keep = {}
        for ev in evm:
            y = segments[ev["key"]]
            if fast_amp(y, split, dt=dt) >= 3.0 * floors[(mat, ev["traj_id"])]:
                keep[ev["key"]] = (y, int(ev["avail"]), int(ev["traj_id"]),
                                   int(ev["slip_idx"]))
        pilots = []
        for k, (y, av, tj, si) in keep.items():
            if av >= L0:
                rr = fit_banded(y[:L0], opt, split, dt=dt)
                if rr is not None and rr["passed"]:
                    pilots.append(rr["gamma_LE"])
        gp = float(np.median(pilots))
        Ls = int(np.clip(round(2.0 / (gp * dt)), *L_CLIP))
        rows = []
        for k, (y, av, tj, si) in keep.items():
            row = dict(key=k, material=mat, traj_id=tj, slip_idx=si, L=Ls,
                       fitted=False, passed=False, flagged=False)
            if av >= Ls:
                rr = fit_banded(y[:Ls], opt, split, dt=dt)
                if rr is not None:
                    row.update(rr, fitted=True)
                    row["flagged"] = bool(rr["passed"] and (rr["zeta"] > ZFLAG
                                          or rr["omega_0"] <= EDGE * split))
            rows.append(row)
        per_mat[mat] = pd.DataFrame(rows)
        info[mat] = dict(n_detected=len(evm), n_amp=len(keep),
                         n_pilot=len(pilots), gamma_pilot=gp, L_star=Ls,
                         window_ps=Ls * dt * 1e12)
    return pd.concat(per_mat.values(), ignore_index=True), info


# ----------------------------------------------------------- statistics --
def boot_cis(comp, materials, n_boot=10000, seed=2026):
    """95% CIs of median(materials[1]) / median(materials[0]):
    iid over events; cluster (resample trajectories); hierarchical
    (trajectories, then events within them). Seeds 2026 / 2026 / 2027."""
    den, num = materials
    rng = np.random.default_rng(seed)
    g = comp[comp.material == den].gamma_LE.values
    m = comp[comp.material == num].gamma_LE.values
    iid = np.empty(n_boot)
    for k in range(n_boot):
        iid[k] = (np.median(rng.choice(m, len(m), True))
                  / np.median(rng.choice(g, len(g), True)))
    groups = {mat: {tj: gg.gamma_LE.values for tj, gg in
                    comp[comp.material == mat].groupby("traj_id")}
              for mat in materials}
    res = {}
    for kind, hier in (("cluster", False), ("hier", True)):
        rng = np.random.default_rng(seed + hier)
        arr = np.empty(n_boot)
        for k in range(n_boot):
            med = {}
            for mat in materials:
                tjs = list(groups[mat])
                pick = rng.choice(tjs, len(tjs), True)
                pool = [rng.choice(groups[mat][tj], len(groups[mat][tj]), True)
                        if hier else groups[mat][tj] for tj in pick]
                med[mat] = np.median(np.concatenate(pool))
            arr[k] = med[num] / med[den]
        res[kind] = np.percentile(arr, [2.5, 97.5])
    return np.percentile(iid, [2.5, 97.5]), res["cluster"], res["hier"]


def summarize(df, info, materials, flags=True, n_boot=10000):
    """Accepted set (passed and, if flags, not flagged) and summary numbers."""
    den, num = materials
    acc = df[df.passed & (~df.flagged if flags else True)].copy()
    s = dict(info=info)

    def q(x):
        return [float(np.percentile(x, 25)), float(np.median(x)),
                float(np.percentile(x, 75))]

    for mat in materials:
        a = acc[acc.material == mat]
        s[mat] = dict(n=len(a), n_detected=info[mat]["n_detected"],
                      n_amp=info[mat]["n_amp"],
                      gamma=q(a.gamma_LE), omega0=q(a.omega_0), zeta=q(a.zeta),
                      c1_nN_per_ps=q(a.c1 * 1e-12), r2=q(a.r2),
                      per_traj={int(tj): dict(n=len(g), gamma=float(g.gamma_LE.median()),
                                              omega0=float(g.omega_0.median()))
                                for tj, g in a.groupby("traj_id")})
    G, M = s[den], s[num]
    s["ratio"] = M["gamma"][1] / G["gamma"][1]
    s["omega_ratio"] = M["omega0"][1] / G["omega0"][1]
    s["zeta_ratio"] = M["zeta"][1] / G["zeta"][1]
    s["n_total"] = G["n"] + M["n"]
    (il, ih), (cl, ch), (hl, hh) = boot_cis(acc, materials, n_boot=n_boot)
    s["ci_iid"], s["ci_cluster"], s["ci_hier"] = [il, ih], [cl, ch], [hl, hh]
    loo = []
    for mat in materials:
        for tj in sorted(acc[acc.material == mat].traj_id.unique()):
            sub = acc[~((acc.material == mat) & (acc.traj_id == tj))]
            loo.append(sub[sub.material == num].gamma_LE.median()
                       / sub[sub.material == den].gamma_LE.median())
    s["loo"] = [float(min(loo)), float(max(loo))]
    return s, acc


def derived_numbers(acc, info, materials, slip_tables, traces, ks_md=80.0,
                    v_md=1.0):
    """Per-material derived quantities and the trajectory-level table.

    ks_md [N/m], v_md [m/s]: support stiffness and speed of the MD model,
    for the ramp criterion K_S V tau (nN) over the fit window.
    """
    from scipy.stats import spearmanr
    ksv_nN_per_ps = ks_md * v_md * 1e-3          # N/m * m/s = nN/ns -> nN/ps

    def f_peak(mat, tj, si):
        S = slip_tables[f"{mat}_t{tj}_S"].astype(int)
        s = int(S[si - 1])
        M = traces[(mat, tj)]["M"]
        return float(M[max(0, s - 50):s + 1].max())

    out = {}
    for mat in materials:
        a = acc[acc.material == mat].copy()
        a["F_peak"] = [f_peak(mat, int(r.traj_id), int(r.slip_idx))
                       for _, r in a.iterrows()]
        g, w, z = np.median(a.gamma_LE), np.median(a.omega_0), np.median(a.zeta)
        delta = 2 * np.pi * z / np.sqrt(1 - z * z)
        rho_F, p_F = spearmanr(a.gamma_LE, a.F_peak)
        rho_w, p_w = spearmanr(a.gamma_LE, a.omega_0)
        win_ps = info[mat]["window_ps"]
        top6 = a.sort_values("r2", ascending=False).head(6)
        cyc = a.omega_0 * win_ps * 1e-12 / (2 * np.pi)
        out[mat] = dict(
            n_detected=info[mat]["n_detected"], n_amp=info[mat]["n_amp"],
            n_acc=len(a), acc_rate=len(a) / info[mat]["n_detected"],
            gamma_med=g, gamma_iqr=[float(np.percentile(a.gamma_LE, 25)),
                                    float(np.percentile(a.gamma_LE, 75))],
            omega_med=w, omega_iqr=[float(np.percentile(a.omega_0, 25)),
                                    float(np.percentile(a.omega_0, 75))],
            zeta_med=z, zeta_iqr=[float(np.percentile(a.zeta, 25)),
                                  float(np.percentile(a.zeta, 75))],
            decay_time_ps=2 / g * 1e12, period_ps=2 * np.pi / w * 1e12,
            amp_loss_per_cycle=1 - np.exp(-delta),
            energy_loss_per_cycle=1 - np.exp(-2 * delta),
            window_ps=win_ps, ks_v_tau_nN=ksv_nN_per_ps * win_ps,
            c1_nN_per_ps=[float(np.percentile(a.c1 * 1e-12, qq)) for qq in (0, 25, 50, 75, 100)],
            n_c1_above_KSV=int((np.abs(a.c1 * 1e-12) > ksv_nN_per_ps).sum()),
            r2_range=[float(a.r2.min()), float(a.r2.max())],
            spearman_gamma_Fpeak=[float(rho_F), float(p_F)],
            F_peak_range=[float(a.F_peak.min()), float(a.F_peak.max())],
            spearman_gamma_omega=[float(rho_w), float(p_w)],
            top6_r2=[f"t{int(r.traj_id)} s{int(r.slip_idx)} R2={r.r2:.3f} g={r.gamma_LE:.3g}"
                     for _, r in top6.iterrows()],
            n_cycles_in_window=[float(qq) for qq in np.percentile(cyc, [0, 50, 100])],
            per_traj={int(tj): dict(n=len(d), gamma=float(d.gamma_LE.median()),
                                    omega0=float(d.omega_0.median()),
                                    decay_ps=2 / float(d.gamma_LE.median()) * 1e12,
                                    period_ps=2 * np.pi / float(d.omega_0.median()) * 1e12)
                      for tj, d in a.groupby("traj_id")},
            _cycles=cyc, _rows=a,
        )
    den, num = materials
    k15 = {mat: out[mat]["_rows"][out[mat]["_cycles"] >= 1.5] for mat in materials}
    out["sens_cycles_ge_1p5"] = dict(
        n=[len(k15[den]), len(k15[num])],
        ratio=float(k15[num].gamma_LE.median() / k15[den].gamma_LE.median()))
    for mat in materials:
        out[mat].pop("_cycles")
    return out
