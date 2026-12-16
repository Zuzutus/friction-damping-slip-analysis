"""Fit-window construction and stick-phase frequency estimators (PT traces).

Units: F in nN, X in nm, V in nm/s, dt in s, indices in samples.

Window rule (slip_window): the window opens inside the force drop, at the
first sample where |dF/dt| (of the sigma=4 smoothed force) reaches 70% of its
peak value, with a three-sample lead; it ends past the drop bottom plus a
tail and an extension; the end is then swept over 80-100% (pt_fits).

Multi-site slips (slip_window_final_x): the jump multiplicity m = round(dX/a)
comes from the tip trace; for m >= 2 the window is re-anchored at the
steepest force descent after the last crossing of x0 + (m - 1/2) a, i.e. on
the relaxation in the final well.

Stick-phase omega_0:
  equip_omega0     equipartition, omega_eq = sqrt(kT / (m var x))
  varratio_omega0  variance ratio, omega_vr = sqrt(var v / var x)
both on the early-stick window [E_k + settle : S_{k+1} - 30] (first third).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .constants import A_NM, KB_J_PER_K, KS, M_KG, T_K, V_PULL_NMS

KT = KB_J_PER_K * T_K
NM = 1e-9

# window-construction parameters
P = dict(fine_sigma=4.0, frac_start=0.70, frac_end=0.50, lead=3, tail=5,
         end_extend=30, sweep_lo=0.80, sweep_hi=1.00, sweep_n=11, settle=300,
         r2_gate=0.90)

# per-regime extraction parameters
CFG = dict(
    a_nm=A_NM, V_pull_nms=V_PULL_NMS, KS=KS,
    # detection: snap the FFT period to m * (a / V)
    period_snap_tol=0.15, max_snap_m=6, settle=300,
    # underdamped branch
    ring_fit_cyc=4.0, ring_min_cyc=2.5, amp_ceil_frac=0.32, ring_max_skip=10,
    ring_r2_gate=0.70, ring_snr_gate=3.0, capture_frac=0.45,
    # overdamped branch
    over_min_tail=40, over_r2_gate=0.30,
)

ZRAIL = 0.97      # zeta at the fit bound: a dirty-window diagnostic


def cfg_for(dt, **over):
    """CFG with the sampling interval and the single-site tooth period set."""
    cfg = dict(CFG, **over)
    cfg["_dt"] = dt
    cfg["_period_1a"] = cfg["a_nm"] / cfg["V_pull_nms"] / dt
    return cfg


def snap_period(per, cfg):
    """Snap the FFT period estimate to m * (a/V) (m-site sawtooths are
    genuine); fall back to the single-site period."""
    p1a = cfg["_period_1a"]
    for m in range(1, cfg["max_snap_m"] + 1):
        if abs(per - m * p1a) / (m * p1a) < cfg["period_snap_tol"]:
            return per, m
    return p1a, 1


def _stick_windows(S, E, settle):
    for k in range(len(S) - 1):
        a = int(E[k]) + settle
        b = int(S[k + 1]) - 30
        if b - a < 200:
            continue
        yield a, a + max(100, (b - a) // 3)


def equip_omega0(X, S, E, settle=300):
    """Equipartition omega_0 from the cubic-detrended early-stick position
    variance (median over sticks)."""
    out = []
    for a, b in _stick_windows(S, E, settle):
        seg = X[a:b]
        tt = np.arange(len(seg))
        dX = seg - np.polyval(np.polyfit(tt, seg, 3), tt)
        if np.var(dX) > 0:
            out.append(np.sqrt(KT / (M_KG * np.var(dX) * NM ** 2)))
    return float(np.median(out)) if out else np.nan


def varratio_omega0(X, V, S, E, settle=300):
    """Variance-ratio omega_vr = sqrt(var dV / var dX), trace-internal."""
    out = []
    for a, b in _stick_windows(S, E, settle):
        segX = X[a:b]
        tt = np.arange(len(segX))
        dX = segX - np.polyval(np.polyfit(tt, segX, 3), tt)
        dV = V[a:b] - np.mean(V[a:b])
        if np.var(dX) > 0:
            out.append(float(np.sqrt(np.var(dV) / np.var(dX))))
    return float(np.median(out)) if out else np.nan


def sigma_F_sticks(F, S, E, settle=300):
    """Thermal force-noise floor: cubic-detrended early-stick std (median)."""
    out = []
    for a, b in _stick_windows(S, E, settle):
        seg = F[a:b]
        tt = np.arange(len(seg))
        out.append(float(np.std(seg - np.polyval(np.polyfit(tt, seg, 3), tt))))
    return float(np.median(out)) if out else np.nan


def slip_window(dMf, n, peak, trough, p=P):
    """Start inside the slip (|slope| >= frac_start * peak slope, minus lead);
    end past the trough + tail + extension. dMf = derivative of the
    fine-smoothed force. Returns (ws, we, ds, de, anchor) or None."""
    b = min(trough + 5, n - 1)
    if b - peak < 3:
        return None
    anchor = peak + int(np.argmin(dMf[peak:b + 1]))
    thr_s = p["frac_start"] * abs(dMf[anchor])
    thr_e = p["frac_end"] * abs(dMf[anchor])
    ds = anchor
    while ds > peak and abs(dMf[ds - 1]) > thr_s:
        ds -= 1
    de = anchor
    while de < b and abs(dMf[de]) > thr_e:
        de += 1
    ws = max(0, ds - p["lead"])
    we = min(n - 1, de + p["tail"] + p["end_extend"])
    return int(ws), int(we), int(ds), int(de), int(anchor)


def jump_multiplicity(X, peak, trough, n, a_nm=A_NM):
    """Slip jump size in lattice units from the tip trace (median plateaus
    before the apex and after the trough). Returns (njump, x0)."""
    x0 = float(np.median(X[max(0, peak - 40):peak + 1]))
    x1 = float(np.median(X[trough:min(n, trough + 40)]))
    return (x1 - x0) / a_nm, x0


def slip_window_final_x(X, dMf, n, peak, trough, w_eq, dt, p=P, a_nm=A_NM):
    """Final-well window for multi-site slips (SI S6).

    m = round(njump) >= 2: the last crossing of x0 + (m - 1/2) a in the
    (lightly smoothed) tip trace marks entry into the final well; anchor at
    the steepest force descent after it. Returns (ws, we, anchor, njump), or
    None for single-site slips.
    """
    njump, x0 = jump_multiplicity(X, peak, trough, n, a_nm)
    m = int(round(njump))
    if m < 2:
        return None
    b = min(trough + 5, n - 1)
    lo = max(0, peak - 20)
    Xl = gaussian_filter1d(np.asarray(X[lo:b + 1], float), 2.0)
    boundary = x0 + (m - 0.5) * a_nm
    below = np.where(Xl[peak - lo:] < boundary)[0]
    if len(below) == 0:
        return None
    t_cross = peak + int(below[-1])
    if trough - t_cross < 4:
        t_cross = max(peak, trough - 8)
    anchor = t_cross + int(np.argmin(dMf[t_cross:trough + 1]))
    Tr = 2 * np.pi / w_eq / dt if (w_eq and np.isfinite(w_eq) and w_eq > 0) else 30.0
    ws = max(0, anchor - p["lead"])
    we = min(n - 1, trough + max(p["end_extend"], int(p.get("end_k", 12) * Tr)))
    return int(ws), int(we), int(anchor), float(njump)


def tooth_peak(F, s, e):
    """Refine the slip onset to the force maximum in [s-10, e]."""
    return max(0, s - 10) + int(np.argmax(F[max(0, s - 10):e + 1]))


def fine_derivative(F, sigma=P["fine_sigma"]):
    """Derivative of the sigma-smoothed force (computed once per trace)."""
    return np.gradient(gaussian_filter1d(F, sigma))
