"""Controls for the MD extraction.

1. Planted twins (build_twins): for each MD event, Gaussian-smoothed (sigma =
   30 samples) post-slip segment + planted damped cosine at gamma_true and the
   trajectory's stick-phase frequency + a same-mode thermal floor (stationary
   underdamped Langevin process scaled to the measured fast-band stick noise).
   The smoothing removes the real ring but keeps the slow baseline.
2. Synthetic window test (window_test_grid / window_test_recipe): fitted /
   planted gamma vs window length, and the complete recipe on the twins.
3. Noise-only control (noise_only_control): the same twins with NO planted
   ring; fraction that passes the R^2 and Psi criteria alone.
4. PT control at the MD operating point (pt_control): BAOAB PT-Langevin
   traces with imposed gamma at the MD parameters (K_S, V = 1 m/s, a = 2.5 A,
   ring frequency 1.15e12 rad/s, dt = 1e-13 s), processed by the complete MD
   chain (MSD detection, amplitude gate, two-pass window, banded fit, flags).

Everything that depends on the MD data (stick frequencies, noise floors,
ring amplitudes, basin split) is computed at run time from the user's MD
input; nothing MD-derived is stored in this file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

from .detection import (GAUSSIAN_WINDOW, MSD_WINDOW, SEARCH_WINDOW,
                        detect_slips_v4)
from .md_fit import (DT_MD, L0, L_CLIP, R2_GATE, VARIANTS, ZMAX, ZMIN,
                     fast_amp, fit_banded)

SMOOTH_SIG = 30
TWIN_L_GRID = [80, 100, 125, 150, 200, 250, 325, 400, 500, 650]
G_FACTORS = [0.5, 1.0, 1.5]
TWIN_SEED = 20260729
NOISE_SEED = 60729
NOISE_L_LIST = [125, 200, 250]
W_BAND = (6e11, 1.6e12)       # fast band for stick noise


def fit_conv(y, dt=DT_MD, wlo=6e11, whi=5e12, variant="multi"):
    """Banded fit with the frequency-edge diagnostic."""
    r = fit_banded(np.asarray(y, float), VARIANTS[variant], wlo, whi, dt=dt)
    if r is None:
        return None
    r["w_at_lo_edge"] = bool(r["omega_0"] < wlo * 1.02)
    return r


# ------------------------------------------------- MD-derived twin inputs --
def _stick_segments(F, S, E):
    for j in range(len(S) - 1):
        a, b = int(E[j]) + 400, int(S[j + 1]) - 100
        if b - a >= 400:
            yield F[a:b]


def stick_psd_peak(traces, slip_tables, dt=DT_MD):
    """Per-trajectory in-well frequency: peak of the averaged Welch PSD of
    poly2-detrended stick segments in (6e11, 2e12) rad/s."""
    out = {}
    for (mat, tj), tr in traces.items():
        S, E = slip_tables[f"{mat}_t{tj}_S"], slip_tables[f"{mat}_t{tj}_E"]
        pxx_acc, f_acc, n_used = None, None, 0
        for s in _stick_segments(tr["F"], S, E):
            t = np.arange(len(s))
            d = s - np.polyval(np.polyfit(t, s, 2), t)
            f, pxx = welch(d, fs=1.0 / dt, nperseg=min(len(d), 2048),
                           detrend="linear")
            if f_acc is None or len(f) == len(f_acc):
                pxx_acc = pxx if pxx_acc is None else pxx_acc + pxx
                f_acc = f
                n_used += 1
        if pxx_acc is None:
            continue
        pxx_acc /= max(n_used, 1)
        w = 2 * np.pi * f_acc
        fastm = (w > 6e11) & (w < 2e12)
        out[(mat, tj)] = float(w[fastm][np.argmax(pxx_acc[fastm])])
    return out


def bandpass_std(x, wlo=W_BAND[0], whi=W_BAND[1], dt=DT_MD):
    X = np.fft.rfft(x - x.mean())
    w = 2 * np.pi * np.fft.rfftfreq(len(x), dt)
    X[(w < wlo) | (w > whi)] = 0.0
    return float(np.std(np.fft.irfft(X, n=len(x))))


def stick_noise_fast(traces, slip_tables, dt=DT_MD):
    """Per-trajectory fast-band std of the poly2-detrended stick segments."""
    out = {}
    for (mat, tj), tr in traces.items():
        S, E = slip_tables[f"{mat}_t{tj}_S"], slip_tables[f"{mat}_t{tj}_E"]
        vals = []
        for s in _stick_segments(tr["F"], S, E):
            t = np.arange(len(s))
            d = s - np.polyval(np.polyfit(t, s, 2), t)
            vals.append(bandpass_std(d, dt=dt))
        out[(mat, tj)] = float(np.median(vals)) if vals else 0.3
    return out


def ring_amplitude(sweep_df, segments, materials):
    """Per-material planted ring amplitude: median sqrt(2) x std of the
    linearly detrended first 100 samples of events whose short-window
    (L <= 125) free fit passed in the fast basin (omega > 6e11)."""
    out = {}
    d0 = sweep_df
    for mat in materials:
        d = d0[(d0.material == mat) & (d0.L <= 125) & (d0.status == "pass")
               & (d0.omega_0 > 6e11)]
        amps = []
        for _, r in d.iterrows():
            s = segments[f"{mat}_t{r.traj_id}_s{r.slip_idx}"][:100].astype(float)
            t = np.arange(len(s))
            det = s - np.polyval(np.polyfit(t, s, 1), t)
            amps.append(np.sqrt(2) * det.std())
        out[mat] = float(np.median(amps))
    return out


# ------------------------------------------------------------------ twins --
def thermal_floor(n, w0, gamma, rng, dt=DT_MD, n_sub=8):
    """Stationary underdamped Langevin x(t) at (w0, gamma), unit std."""
    h = dt / n_sub
    n_tot = n * n_sub + 4000
    x = 0.0
    v = 0.0
    out = np.empty(n_tot)
    a = np.sqrt(2 * gamma * (w0 ** 2)) * np.sqrt(h)
    kicks = rng.normal(0, 1, n_tot)
    for i in range(n_tot):
        v += (-(w0 ** 2) * x - gamma * v) * h + a * kicks[i]
        x += v * h
        out[i] = x
    y = out[4000::n_sub][:n]
    sd = y.std()
    return y / sd if sd > 0 else y


def make_twin(seg, w0, gamma_true, sig_fast, a0, rng, dt=DT_MD):
    n = len(seg)
    base = gaussian_filter1d(np.asarray(seg, float), sigma=SMOOTH_SIG)
    t = np.arange(n) * dt
    f = gamma_true / 2.0
    wd = w0 * np.sqrt(max(1 - (f / w0) ** 2, 0.01))
    phi = rng.uniform(-np.pi, np.pi)
    ring = a0 * np.cos(wd * t + phi) * np.exp(-f * t)
    floor = thermal_floor(n, w0, gamma_true, rng, dt=dt) * sig_fast
    return base + ring + floor


def build_twins(events, segments, w0_traj, sig_fast, a0_mat, g_ref,
                seed=TWIN_SEED, g_factors=G_FACTORS, min_avail=250):
    """Planted twins for every event with avail >= min_avail, for each
    gamma_true = gf x g_ref[material]. Stored as float32 (as fitted)."""
    rng = np.random.default_rng(seed)
    twins, meta = {}, []
    for ev in events:
        if ev["avail"] < min_avail:
            continue
        mat, tj = ev["material"], ev["traj_id"]
        seg = segments[ev["key"]]
        for gf in g_factors:
            gt = gf * g_ref[mat]
            tw = make_twin(seg, w0_traj[(mat, tj)], gt, sig_fast[(mat, tj)],
                           a0_mat[mat], rng)
            key = f"{ev['key']}_g{gf:g}"
            twins[key] = tw.astype(np.float32)
            meta.append(dict(key=key, material=mat, traj_id=tj,
                             slip_idx=ev["slip_idx"], gf=gf, gamma_true=gt,
                             avail=ev["avail"]))
    return twins, pd.DataFrame(meta)


def window_test_grid(twins, meta, l_grid=TWIN_L_GRID, wlo=6e11,
                     variant="multi", dt=DT_MD):
    """Banded fit of every twin at every window length L (<= len, <= avail);
    criteria R^2 and Psi. Returns (per-fit DataFrame, summary DataFrame)."""
    rows = []
    for m in meta.itertuples():
        tw = twins[m.key]
        for L in l_grid:
            if L > len(tw) or L > m.avail:
                continue
            r = fit_conv(np.asarray(tw[:L], float), dt, wlo, 5e12, variant)
            row = dict(material=m.material, traj_id=m.traj_id,
                       slip_idx=m.slip_idx, gf=m.gf, gamma_true=m.gamma_true, L=L)
            if r is None:
                row.update(status="no_fit", gamma_LE=np.nan, omega_0=np.nan,
                           zeta=np.nan, r2=np.nan)
            else:
                ok = r["r2"] >= R2_GATE and ZMIN < r["zeta"] < ZMAX
                row.update(status="pass" if ok else "gated",
                           gamma_LE=r["gamma_LE"], omega_0=r["omega_0"],
                           zeta=r["zeta"], r2=r["r2"])
            rows.append(row)
    pa = pd.DataFrame(rows)
    summ = []
    for (mat, gf, L), d in pa.groupby(["material", "gf", "L"]):
        pc = d[d.status == "pass"]
        gt = d.gamma_true.iloc[0]
        summ.append(dict(material=mat, gf=gf, L=L, gamma_true=gt,
                         L_over_decay=L * dt * gt / 2, n_pass=len(pc),
                         ratio=float((pc.gamma_LE / gt).median()) if len(pc) else np.nan))
    return pa, pd.DataFrame(summ)


def _recipe_passed(r):
    return (r is not None and r["r2"] >= R2_GATE and ZMIN < r["zeta"] < ZMAX
            and r["zeta"] <= 0.3 and not r["w_at_lo_edge"])


def window_test_recipe(twins, meta, split, floors, g_ref, variant="multi",
                       dt=DT_MD, g_factors=G_FACTORS):
    """Complete recipe on the twins: amplitude gate >= 3 x floor, pilot at
    L0, L* = clip(2/(gamma_pilot dt), 125, 400), banded at the split,
    criteria + flags (Psi <= 0.3, not at the band edge)."""
    out = []
    mats = list(dict.fromkeys(meta.material))
    for mat in mats:
        for gf in g_factors:
            gt = gf * g_ref[mat]
            sub = meta[(meta.material == mat) & (meta.gf == gf)]
            keep = [m.key for m in sub.itertuples()
                    if fast_amp(twins[m.key], split, dt=dt) >= 3.0 * floors[(mat, m.traj_id)]]
            pil = [fit_conv(np.asarray(twins[k][:L0], float), dt, split, 5e12, variant)
                   for k in keep if L0 <= len(twins[k])]
            pilots = [r["gamma_LE"] for r in pil if _recipe_passed(r)]
            if not pilots:
                continue
            gp = float(np.median(pilots))
            Ls = int(np.clip(round(2.0 / (gp * dt)), *L_CLIP))
            fin = [fit_conv(np.asarray(twins[k][:Ls], float), dt, split, 5e12, variant)
                   for k in keep if Ls <= len(twins[k])]
            got = [r["gamma_LE"] for r in fin if _recipe_passed(r)]
            out.append(dict(variant=variant, material=mat, gf=gf, gamma_true=gt,
                            n_twins=len(sub), n_amp=len(keep), L_star=Ls,
                            L_over_decay=Ls * dt * gt / 2, n_pass=len(got),
                            ratio=float(np.median(got) / gt) if got else np.nan,
                            q25=float(np.percentile(got, 25) / gt) if got else np.nan,
                            q75=float(np.percentile(got, 75) / gt) if got else np.nan))
    return pd.DataFrame(out)


def noise_only_control(events, segments, w0_traj, sig_fast, g_ref,
                       seed=NOISE_SEED, l_list=NOISE_L_LIST, variant="multi",
                       dt=DT_MD, min_avail=250):
    """Twins with NO planted ring (a0 = 0); fraction passing R^2 and Psi."""
    rng = np.random.default_rng(seed)
    rows = []
    for ev in events:
        if ev["avail"] < min_avail:
            continue
        mat, tj = ev["material"], ev["traj_id"]
        twin = make_twin(segments[ev["key"]], w0_traj[(mat, tj)], g_ref[mat],
                         sig_fast[(mat, tj)], 0.0, rng, dt=dt)
        for L in l_list:
            if L > len(twin) or L > ev["avail"]:
                continue
            fr = fit_conv(twin[:L], dt, 6e11, 5e12, variant)
            if fr is None:
                rows.append(dict(material=mat, L=L, status="no_fit", gamma_LE=np.nan,
                                 omega_0=np.nan, zeta=np.nan, r2=np.nan, edge=False))
                continue
            ok = (fr["r2"] >= R2_GATE) and (ZMIN < fr["zeta"] < ZMAX)
            rows.append(dict(material=mat, L=L, status="pass" if ok else "gated",
                             gamma_LE=fr["gamma_LE"], omega_0=fr["omega_0"],
                             zeta=fr["zeta"], r2=fr["r2"], edge=fr["w_at_lo_edge"]))
    return pd.DataFrame(rows)


# -------------------------------------------- PT control at the MD point --
PT_MD = dict(
    KS=80.0,            # MD support spring [N/m]
    A_LAT=2.5e-10,      # lattice period [m]
    V=1.0,              # support speed [m/s]
    ETA=5.0,            # corrugation parameter
    W_RING=1.15e12,     # ring frequency sqrt(K_eff/m) [rad/s]
    T=450.0,            # temperature [K]
    N_SAMP=100_000,     # samples per trajectory
    N_TRAJ=4,           # trajectories per gamma
    GAMMAS=(5e10, 1e11, 2e11),
)


def baoab_md(gamma, n, seed, ks, a_lat, v, eta, w_ring, temp, dt=DT_MD):
    """BAOAB on U(x) = -U0 cos(2 pi x / a) + K_S (V t - x)^2 / 2; returns the
    lateral force K_S (V t - x) in nN at every step."""
    rng = np.random.default_rng(seed)
    k_corr = eta * ks
    k_eff = ks + k_corr
    m = k_eff / w_ring ** 2
    kt = 1.380649e-23 * temp
    U0 = k_corr * a_lat ** 2 / (2 * np.pi) ** 2
    k_wave = 2 * np.pi / a_lat
    c1 = np.exp(-gamma * dt)
    sigma_v = np.sqrt(kt / m)
    c3 = sigma_v * np.sqrt(1 - c1 ** 2)
    half = 0.5 * dt
    x = 0.0
    vv = rng.normal(0, sigma_v)
    F = np.empty(n)
    kicks = rng.normal(0, 1, n)

    def force(x, t):
        return -U0 * k_wave * np.sin(k_wave * x) + ks * (v * t - x)

    t = 0.0
    f = force(x, t)
    for i in range(n):
        vv += half * f / m
        x += vv * half
        vv = c1 * vv + c3 * kicks[i]
        x += vv * half
        t = (i + 1) * dt
        f = force(x, t)
        vv += half * f / m
        F[i] = ks * (v * t - x) * 1e9
    return F


def tail_floor(segs, split, dt=DT_MD):
    vals = []
    for s in segs:
        if len(s) >= 900:
            y = np.asarray(s[-500:-100], float)
            t = np.arange(len(y))
            y = y - np.polyval(np.polyfit(t, y, 1), t)
            X = np.fft.rfft(y)
            om = 2 * np.pi * np.fft.rfftfreq(len(y), dt)
            X[(om < split) | (om > 1.6e12)] = 0.0
            vals.append(float(np.std(np.fft.irfft(X, n=len(y)))))
    return float(np.median(vals)) if vals else 0.4


def pt_control(split, params=None, variant="multi", dt=DT_MD, log=print):
    """Complete single-cosine chain on BAOAB traces with imposed gamma.
    Returns a DataFrame: gamma_true, n_events, n_amp, floor, L_star, n_1cos,
    ratio_1cos (median fitted / imposed)."""
    p = dict(PT_MD, **(params or {}))

    def fit_ok(y, L):
        if L > len(y):
            return None
        r = fit_conv(np.asarray(y[:L], float), dt, split, 5e12, variant)
        if r is None:
            return None
        r["pass"] = _recipe_passed(r)
        return r

    rows = []
    for gamma in p["GAMMAS"]:
        segs = []
        for tj in range(p["N_TRAJ"]):
            F = baoab_md(gamma, p["N_SAMP"], seed=1000 * int(gamma / 1e9) + tj,
                         ks=p["KS"], a_lat=p["A_LAT"], v=p["V"], eta=p["ETA"],
                         w_ring=p["W_RING"], temp=p["T"], dt=dt)
            S, E, Msm = detect_slips_v4(F, gaussian_window=GAUSSIAN_WINDOW,
                                        msd_window=MSD_WINDOW, min_gap=1000,
                                        search_window=SEARCH_WINDOW,
                                        min_smoothed_drop=5.0)
            for j in range(len(S)):
                e = int(E[j])
                nxt = int(S[j + 1]) if j + 1 < len(S) else len(F)
                avail = nxt - e - 20
                if avail >= 125:
                    segs.append(F[e:e + min(avail, 1300)])
            log(f"  gamma={gamma:.0e} traj{tj + 1}: {len(S)} slips")
        floor = tail_floor(segs, split, dt)
        keep = [s for s in segs if len(s) >= 100 and fast_amp(s, split, dt=dt) >= 3.0 * floor]
        pilots = [r["gamma_LE"] for s in keep if len(s) >= L0
                  for r in [fit_ok(s, L0)] if r is not None and r["pass"]]
        gp = float(np.median(pilots)) if pilots else np.nan
        Ls = int(np.clip(round(2.0 / (gp * dt)), *L_CLIP)) if pilots else 200
        got = [r["gamma_LE"] for s in keep if len(s) >= Ls
               for r in [fit_ok(s, Ls)] if r is not None and r["pass"]]
        rows.append(dict(gamma_true=gamma, n_events=len(segs), n_amp=len(keep),
                         floor=floor, L_star=Ls, n_1cos=len(got),
                         ratio_1cos=float(np.median(got) / gamma) if got else np.nan))
        log(f"[gamma={gamma:.0e}] events={len(segs)} amp-pass={len(keep)} "
            f"floor={floor:.2f} L*={Ls} ratio={rows[-1]['ratio_1cos']:.3f} (n={len(got)})")
    return pd.DataFrame(rows)
