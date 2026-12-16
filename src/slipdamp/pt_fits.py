"""Regime fits on single PT slips and the per-condition gamma recovery.

Models (t measured from the window start):
  Eq. (6)  underdamped    F(t) = A e^{-lambda t} cos(omega_d t + alpha) + F_inf,
                          omega_d = sqrt(omega_0^2 - lambda^2), gamma = 2 lambda
                          (matlab_model(t, A, alpha, omega_0, lambda) + offset)
  as-critical             Eq. (6) with omega_0 fixed at omega_S = sqrt(K_S/m)
                          (fit_ascrit; linear detrend, A, alpha, lambda free)
  overdamped              F(t) = A1 e^{-r1 t} + A2 e^{-r2 t} + F_inf with
                          r1 r2 = omega_vr^2 (variance-ratio pin),
                          gamma = r1 + r2 (over_fit_tooth), then divided by the
                          calibration bias(omega_vr) = OD_CAL_K omega_vr^OD_CAL_P

Per-regime recipes (one per regime, no per-eta tuning):
  under   amplitude-gated ring window (4 cycles, linear detrend, free Eq. (6));
          for eta >= 8 gamma is read from the log-decrement of the half-cycle
          peak amplitudes over an 8-cycle window (peak_decay).
  crit    free Eq. (6) on single-site slips, window started at the
          steepest-descent anchor, end swept over 80-100% (fit_windowed).
  over    omega_vr-pinned two-exponential, then the calibration.
Cell value = median over realizations of the per-realization median of
gamma_fit / gamma_sim.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from .constants import OMEGA_S
from .detection import detect_slips_sawtooth, estimate_period
from .pt_windows import (P, ZRAIL, equip_omega0, fine_derivative,
                         jump_multiplicity, sigma_F_sticks, slip_window,
                         snap_period, tooth_peak, varratio_omega0)

# Overdamped calibration: bias(omega_vr) = OD_CAL_K * omega_vr ** OD_CAL_P,
# fitted once on a training subset of the BAOAB realizations (SI S4.4) and
# applied unchanged.
OD_CAL_K, OD_CAL_P = 19546950.482612044, -1.034766297440674
UNDER_PEAK_ETA = 8          # peak-decay envelope read for eta >= this


def od_bias(w_vr):
    """Overdamped raw-gamma inflation factor at the pinned omega_vr."""
    return OD_CAL_K * w_vr ** OD_CAL_P


# ------------------------------------------------------------------ models --
def matlab_model(t, b, e, w, f):
    """b cos(sqrt(|w^2 - f^2|) t + e) exp(-f t): Eq. (6) without offset."""
    return b * np.cos(np.sqrt(np.abs(w * w - f * f)) * t + e) * np.exp(-f * t)


def _r2(y, yp):
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - yp) ** 2)) / sst if sst > 0 else -np.inf


def fit_dho(seg, dt, w_seed):
    """Free Eq. (6) fit; offset F_inf = mean of the last 20% of the window.
    Bounds omega in [0.3, 3] w_seed, lambda in [1e-3, 0.97] w_seed;
    multistart omega in (1.0, 0.7, 1.5) w_seed; best R^2 kept."""
    n = len(seg)
    t = np.arange(n) * dt
    off = float(np.mean(seg[-max(4, n // 5):]))
    ys = seg - off
    lo = [-1e4, -2 * np.pi, 0.3 * w_seed, 1e-3 * w_seed]
    hi = [1e4, 2 * np.pi, 3.0 * w_seed, 0.97 * w_seed]
    b0 = float(ys[0]) or 1.0
    best = None
    for wf in (1.0, 0.7, 1.5):
        try:
            res = least_squares(lambda q: ys - matlab_model(t, *q),
                                np.clip([b0, 0.0, wf * w_seed, 0.2 * w_seed], lo, hi),
                                bounds=(lo, hi), max_nfev=2000)
        except Exception:
            continue
        b, e, w, f = res.x
        if f > 0 and w > abs(f):
            r2 = _r2(ys, matlab_model(t, *res.x))
            if best is None or r2 > best[1]:
                best = (res.x, r2)
    if best is None:
        return None
    b, e, w, f = best[0]
    return dict(gamma_LE=2.0 * f, omega_0=w, zeta=f / w, r2=best[1],
                y_pred=matlab_model(t, *best[0]) + off, params=tuple(best[0]),
                off=off)


def fit_windowed(F, ws, we, dt, w_seed, p=P):
    """End sweep: best-R^2 free Eq. (6) fit over end in [0.8, 1.0](we - ws)."""
    Lf = we - ws
    best = None
    for frac in np.linspace(p["sweep_lo"], p["sweep_hi"], p["sweep_n"]):
        en = ws + int(round(frac * Lf))
        if en - ws < 12 or en > len(F) - 1:
            continue
        r = fit_dho(F[ws:en + 1], dt, w_seed)
        if r and np.isfinite(r["r2"]) and (best is None or r["r2"] > best["r2"]):
            r = dict(r)
            r["ws"] = ws
            r["we"] = en
            r["frac"] = float(frac)
            best = r
    return best


def dho_free(seg, dt, w_seed, w_lo=0.25, w_hi=3.0):
    """Free Eq. (6) fit with a 3 x 2 multistart (used for the corrected
    multi-site window and the display fits)."""
    n = len(seg)
    t = np.arange(n) * dt
    off = float(np.mean(seg[-max(4, n // 5):]))
    ys = seg - off
    lo = [-1e4, -2 * np.pi, w_lo * w_seed, 1e-3 * w_seed]
    hi = [1e4, 2 * np.pi, w_hi * w_seed, 0.97 * w_seed]
    b0 = float(ys[0]) or 1.0
    best = None
    for wf in (1.0, 0.6, 1.4):
        for ff in (0.2, 0.5):
            try:
                res = least_squares(
                    lambda q: ys - matlab_model(t, *q),
                    np.clip([b0, 0.0, wf * w_seed, ff * w_seed], lo, hi),
                    bounds=(lo, hi), max_nfev=2000)
            except Exception:
                continue
            b, e_, w, f = res.x
            if f > 0 and w > abs(f):
                r2 = _r2(ys, matlab_model(t, *res.x))
                if best is None or r2 > best[1]:
                    best = (res.x, r2)
    if best is None:
        return None
    b, e_, w, f = best[0]
    return dict(omega=float(w), zeta=float(f / w), gamma=float(2 * f),
                b=float(abs(b)), r2=float(best[1]), off=off,
                params=tuple(float(v) for v in best[0]))


def gate_ok(r2, zeta):
    """Acceptance used for the multi-site comparison: R^2 >= 0.90, zeta < 0.97."""
    return (r2 is not None and np.isfinite(r2) and r2 >= 0.90
            and zeta is not None and np.isfinite(zeta) and zeta < 0.97)


def fft_omega(seg, dt):
    """Dominant angular frequency, Hann window + parabolic 3-bin interpolation."""
    tt = np.arange(len(seg))
    seg = seg - np.polyval(np.polyfit(tt, seg, 1), tt)
    w = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    if len(w) < 4:
        return np.nan
    fr = np.fft.rfftfreq(len(seg), dt)
    k = 1 + int(np.argmax(w[1:]))
    delta = 0.0
    if 1 <= k < len(w) - 1:
        a, b, c = w[k - 1], w[k], w[k + 1]
        if (a - 2 * b + c) != 0:
            delta = 0.5 * (a - c) / (a - 2 * b + c)
    return 2 * np.pi * (fr[k] + delta * (fr[1] - fr[0]))


def peak_decay(seg, dt, late=False):
    """gamma = -2 * slope of ln(half-cycle peak amplitudes) of the
    cubic-detrended ring (logarithmic decrement of the envelope)."""
    n = len(seg)
    tt = np.arange(n)
    y = seg - np.polyval(np.polyfit(tt, seg, 3), tt)
    a = np.abs(y)
    idx = np.where((a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:]))[0] + 1
    if len(idx) < 5:
        return None
    amp = a[idx]
    tk = idx * dt
    keep = amp > 0.05 * amp.max()
    amp, tk = amp[keep], tk[keep]
    if late:
        h = len(amp) // 2
        amp, tk = amp[h:], tk[h:]
    if len(amp) < 4:
        return None
    sl = np.polyfit(tk, np.log(amp), 1)[0]
    return (-2.0 * sl) if sl < 0 else None


def fit_ascrit(seg, dt, w0ref=OMEGA_S):
    """As-critical fit: Eq. (6) with omega_0 fixed at omega_S; linear detrend;
    A, alpha, lambda free with lambda in [1e-3, 0.97] omega_S. Returns
    dict(lam, r2, rail, params) or None."""
    tt = np.arange(len(seg))
    trend = np.polyval(np.polyfit(tt, seg, 1), tt)
    segd = seg - trend
    t = tt * dt
    lo = [-1e4, -2 * np.pi, 1e-3 * w0ref]
    hi = [1e4, 2 * np.pi, 0.97 * w0ref]
    b0 = float(segd[0]) or 1.0
    best = None
    for ff in (0.2, 0.5, 0.9):
        try:
            res = least_squares(
                lambda q: segd - matlab_model(t, q[0], q[1], w0ref, q[2]),
                np.clip([b0, 0.0, ff * w0ref], lo, hi),
                bounds=(lo, hi), max_nfev=2000)
        except Exception:
            continue
        lam = float(res.x[2])
        r2v = _r2(segd, matlab_model(t, res.x[0], res.x[1], w0ref, lam))
        if best is None or r2v > best["r2"]:
            best = dict(lam=lam, r2=float(r2v),
                        rail=bool(lam >= 0.97 * w0ref * 0.999),
                        params=(float(res.x[0]), float(res.x[1]), lam),
                        curve=matlab_model(t, res.x[0], res.x[1], w0ref, lam) + trend)
    return best


# ------------------------------------------------------ per-slip branches --
def under_fit_tooth(F, X, n, peak, e, nxt, dt, w_eq, sigF, cfg):
    """Underdamped branch: amplitude-gated ring window, free Eq. (6).

    Start at the drop bottom (single-site) or at the capture point in the
    final well (multi-site, from the tip trace); advance by one period while
    the first-period detrended amplitude exceeds K_S * 0.32 a; FFT omega seed;
    4-cycle window (>= 2.5); linear detrend. Gates: no omega-floor or zeta
    rail, R^2 >= 0.70, amplitude / sigma_F >= 3."""
    a_nm = cfg["a_nm"]
    amp_ceil = cfg["KS"] * cfg["amp_ceil_frac"] * a_nm
    nj, x0 = jump_multiplicity(X, peak, e, n, a_nm)
    m = int(round(nj))
    if m >= 2:
        xf = float(np.median(X[e:min(n, e + 40)]))
        dev = np.abs(X[peak:nxt - 5] - xf) > cfg["capture_frac"] * a_nm
        idx = np.where(dev)[0]
        start = max(peak + (int(idx[-1]) + 1 if len(idx) else 0), e)
    else:
        start = e
    lim = nxt - 5
    if lim - start < 60:
        return dict(status="too_short", njump=float(nj))
    w_f = fft_omega(F[start:min(lim, start + 1500)], dt)
    if not np.isfinite(w_f) or not (0.3 * w_eq <= w_f <= 3.0 * w_eq):
        w_f = w_eq
    T = 2 * np.pi / (w_f * dt)
    skipped = 0
    while skipped < cfg["ring_max_skip"]:
        L = int(round(cfg["ring_fit_cyc"] * T))
        if start + L > lim:
            break
        seg = F[start:start + L]
        tt = np.arange(len(seg))
        segd = seg - np.polyval(np.polyfit(tt, seg, 1), tt)
        if float(np.max(np.abs(segd[:max(4, int(T))]))) <= amp_ceil:
            break
        start += int(round(T))
        skipped += 1
    L = min(int(round(cfg["ring_fit_cyc"] * T)), lim - start)
    if L < cfg["ring_min_cyc"] * T:
        return dict(status="too_few_cycles", njump=float(nj), skipped=skipped)
    seg = F[start:start + L]
    tt = np.arange(len(seg))
    segd = seg - np.polyval(np.polyfit(tt, seg, 1), tt)
    amp = float(np.max(np.abs(segd[:max(4, int(T))])))
    r = fit_dho(segd, dt, w_f)
    if r is None:
        return dict(status="fit_failed", njump=float(nj), skipped=skipped)
    flags = []
    if r["omega_0"] / w_f <= 0.31:
        flags.append("omega_floor")
    if r["zeta"] >= ZRAIL:
        flags.append("zeta_rail")
    snr = amp / sigF if (sigF and np.isfinite(sigF) and sigF > 0) else np.nan
    passed = (not flags and r["r2"] >= cfg["ring_r2_gate"]
              and (not np.isfinite(snr) or snr >= cfg["ring_snr_gate"]))
    return dict(status="ok", passed=bool(passed), njump=float(nj),
                skipped=skipped, ws=int(start), we=int(start + L),
                gamma=float(r["gamma_LE"]), zeta=float(r["zeta"]),
                omega=float(r["omega_0"]), r2=float(r["r2"]),
                snr=float(snr), flags=flags)


def _two_exp(t, A, B, r1, r2):
    return A * np.exp(-r1 * t) + B * np.exp(-r2 * t)


def over_fit_tooth(F, dMf, n, peak, e, nxt, dt, w0, cfg):
    """Overdamped branch: two-exponential with r1 r2 = w0^2 (w0 = omega_vr),
    gamma = w0^2 / r + r, on the slope-anchored window with a minimum tail."""
    ow = slip_window(dMf, n, peak, e, P)
    if ow is None:
        return dict(status="no_window")
    ws = ow[0]
    we = min(nxt - 5, max(ow[1], e + cfg["over_min_tail"]))
    seg = F[ws:we + 1]
    npts = len(seg)
    if npts < 60 or not np.isfinite(w0) or w0 <= 0:
        return dict(status="too_short")
    t = np.arange(npts) * dt
    off = float(np.mean(seg[-max(4, npts // 5):]))
    ys = seg - off
    b0 = float(ys[0]) or 1.0
    lo = [-1e4, -1e4, 1e-4 * w0]
    hi = [1e4, 1e4, w0]
    best = None
    for rf in (0.2, 0.05, 0.5):
        try:
            res = least_squares(
                lambda q: ys - _two_exp(t, q[0], q[1], w0 * w0 / q[2], q[2]),
                np.clip([0.0, b0, rf * w0], lo, hi), bounds=(lo, hi),
                max_nfev=2000)
        except Exception:
            continue
        A, B, rr = res.x
        if not rr > 0:
            continue
        r2v = _r2(ys, _two_exp(t, A, B, w0 * w0 / rr, rr))
        if best is None or r2v > best["r2"]:
            best = dict(rr=float(rr), r2=float(r2v))
    if best is None:
        return dict(status="fit_failed")
    gamma = w0 * w0 / best["rr"] + best["rr"]
    flags = []
    if best["rr"] >= 0.95 * w0:
        flags.append("rr_rail")
    passed = (not flags) and best["r2"] >= cfg["over_r2_gate"]
    return dict(status="ok", passed=bool(passed), ws=int(ws), we=int(we),
                gamma=float(gamma), rr=best["rr"], r2=best["r2"],
                w0=float(w0), flags=flags)


# ------------------------------------------------- per-realization cells --
def agg(ratios):
    v = np.array([x for x in ratios if x is not None and np.isfinite(x)], float)
    if len(v) < 4:
        return None
    return dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                q75=float(np.percentile(v, 75)), n=int(len(v)))


def detect_snapped(F, cfg):
    """Sawtooth detection with the FFT period snapped to m * (a/V)."""
    per, _ = snap_period(estimate_period(F), cfg)
    S, E, _ = detect_slips_sawtooth(F, period=per)
    return S, E


def cell_under(F, X, dt, gt, eta, cfg):
    S, E = detect_snapped(F, cfg)
    if len(S) < 4:
        return None
    n = len(F)
    w_eq = equip_omega0(X, S, E, cfg["settle"])
    sigF = sigma_F_sticks(F, S, E, cfg["settle"])
    if not np.isfinite(w_eq):
        return None
    prod, best, nteeth = [], [], 0
    for si in range(1, len(S) - 1):
        nteeth += 1
        s, e = int(S[si]), int(E[si])
        peak = tooth_peak(F, s, e)
        nxt = int(S[si + 1])
        rp = under_fit_tooth(F, X, n, peak, e, nxt, dt, w_eq, sigF, cfg)
        if rp.get("status") != "ok" or not rp.get("passed"):
            continue
        gp = rp["gamma"] / gt
        prod.append(gp)
        if eta >= UNDER_PEAK_ETA:
            ws = int(rp["ws"])
            w_f = rp["omega"] if rp["omega"] > 0 else w_eq
            T = 2 * np.pi / (w_f * dt)
            weL = min(nxt - 5, ws + int(round(8 * T)))
            pa = peak_decay(F[ws:weL + 1], dt) if weL - ws >= 12 else None
            best.append(pa / gt if pa else gp)
        else:
            best.append(gp)
    return dict(n_teeth=nteeth, n_pass=len(prod),
                yield_=len(prod) / max(1, nteeth),
                prod=agg(prod), best=agg(best),
                method=("peak-decay" if eta >= UNDER_PEAK_ETA else "Eq6(4cyc)"))


def cell_crit(F, X, dt, gt, eta, cfg, return_rows=False):
    """Free Eq. (6) on single-site slips, window from the steepest-descent
    anchor (no walk-back), end swept over 80-100%."""
    S, E = detect_snapped(F, cfg)
    if len(S) < 4:
        return None
    n = len(F)
    w_eq = equip_omega0(X, S, E, cfg["settle"])
    if not np.isfinite(w_eq):
        return None
    dMf = fine_derivative(F)
    budget = cfg.get("crit_budget_s", float("inf"))
    t0 = time.time()
    best, rows, nteeth, n1a, trunc = [], [], 0, 0, False
    for si in range(1, len(S) - 1):
        if time.time() - t0 > budget:
            trunc = True
            break
        nteeth += 1
        s, e = int(S[si]), int(E[si])
        peak = tooth_peak(F, s, e)
        nxt = int(S[si + 1])
        nj, _ = jump_multiplicity(X, peak, e, n, cfg["a_nm"])
        if int(round(nj)) != 1:
            continue
        ow = slip_window(dMf, n, peak, e, P)
        if ow is None:
            continue
        _, we, _, _, anchor = ow
        we = min(we, nxt - 5)
        ws = max(0, anchor)
        if we - ws < 12:
            continue
        r = fit_windowed(F, ws, we, dt, w_eq, P)
        if r and r["zeta"] < ZRAIL:
            n1a += 1
            best.append(r["gamma_LE"] / gt)
            if return_rows:
                rows.append(dict(si=si, peak=peak, ws=r["ws"], we=r["we"],
                                 gamma=r["gamma_LE"], omega_0=r["omega_0"],
                                 zeta=r["zeta"], r2=r["r2"],
                                 ratio=r["gamma_LE"] / gt))
    out = dict(n_teeth=nteeth, n_pass=n1a, yield_=n1a / max(1, nteeth),
               n_1a=n1a, prod=None, best=agg(best), w_eq=w_eq,
               method="Eq6 free, anchor start (single-site)", truncated=trunc)
    if return_rows:
        out["rows"] = rows
    return out


def cell_over(F, X, V, dt, gt, eta, cfg):
    S, E = detect_snapped(F, cfg)
    if len(S) < 4:
        return None
    n = len(F)
    w_eq = equip_omega0(X, S, E, cfg["settle"])
    w_vr = varratio_omega0(X, V, S, E, cfg["settle"]) if V is not None else np.nan
    w0 = w_vr if np.isfinite(w_vr) else w_eq
    if not np.isfinite(w0):
        return None
    dMf = fine_derivative(F)
    raw, nteeth = [], 0
    for si in range(1, len(S) - 1):
        nteeth += 1
        s, e = int(S[si]), int(E[si])
        peak = tooth_peak(F, s, e)
        nxt = int(S[si + 1])
        rr = over_fit_tooth(F, dMf, n, peak, e, nxt, dt, w0, cfg)
        if rr.get("status") == "ok" and rr.get("passed"):
            raw.append(rr["gamma"] / gt)
    a = agg(raw)
    cal = None
    if a is not None and np.isfinite(w_vr) and w_vr > 0:
        bias = od_bias(w_vr)
        cal = dict(a)
        cal["median"] = a["median"] / bias
        cal["q25"] = a["q25"] / bias
        cal["q75"] = a["q75"] / bias
    return dict(n_teeth=nteeth, n_pass=len(raw),
                yield_=len(raw) / max(1, nteeth),
                w_vr=float(w_vr) if np.isfinite(w_vr) else None,
                best=a, cal=cal, method="raw -> omega_vr-calibrated")
