"""Slip detectors.

1. Sawtooth-native detector for the 1D PT Langevin traces
   (estimate_period, detect_slips_sawtooth). The stick period is estimated
   from the dominant Fourier harmonic of the trace (cross-checked against a
   pilot detection pass); prominence-gated maxima of the smoothed force are
   the slip onsets (loading maxima), the following minima are the slip ends.

2. Moving-standard-deviation (MSD) detector for the MD lateral-force traces
   (detect_slips_v4): Gaussian-smoothed force, 20-point moving std, peaks
   above the 95th percentile of MSD peaks are candidate slips; the slip start
   is the steepest descent near the MSD peak and the end is found by walking
   forward until the smoothed force stops falling.

Both return (S, E, M): slip-start indices, slip-end indices, smoothed force.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

# =========================================================================
# 1. Sawtooth-native detector (PT traces)
# =========================================================================
_PILOT_PERIOD = 1500.0    # pilot pass: smoothing sigma caps at 30 samples


def _pilot_spacing(F):
    """Median onset spacing from a pilot detection at _PILOT_PERIOD. None
    when the pilot cannot resolve (<3 slips, or spacing at the distance
    floor)."""
    S, _, _ = detect_slips_sawtooth(F, period=_PILOT_PERIOD)
    if len(S) < 3:
        return None
    sp = float(np.median(np.diff(S)))
    if sp < _PILOT_PERIOD:
        return None
    return sp


def estimate_period(F, min_period=20, min_cycles=3):
    """Stick period in samples: dominant FFT harmonic, pilot-cross-checked.

    If the FFT pick disagrees with the pilot onset spacing by more than 30%,
    the FFT bin is re-picked inside the +-30% pilot band and the period that
    detects more slips is kept (ties keep the FFT pick).
    """
    F = np.asarray(F, float)
    n = len(F)
    x = np.arange(n)
    f0 = (F - np.polyval(np.polyfit(x, F, 1), x)) * np.hanning(n)
    mag = np.abs(np.fft.rfft(f0))
    if len(mag) < 4:
        return float(max(min_period, n // 10))
    mag[0] = 0.0
    kmax = max(min_cycles + 1, n // min_period)
    kmax = min(kmax, len(mag) - 1)
    kmin = max(1, int(min_cycles))
    if kmax <= kmin:
        return float(max(min_period, n // 10))
    k = kmin + int(np.argmax(mag[kmin:kmax + 1]))
    P0 = float(n) / float(k)
    sp = _pilot_spacing(F)
    if sp is None or abs(np.log(P0 / sp)) <= np.log(1.3):
        return P0
    k_lo = max(kmin, int(np.ceil(n / (1.3 * sp))))
    k_hi = min(kmax, int(np.floor(1.3 * n / sp)))
    P1 = float(n) / float(k_lo + int(np.argmax(mag[k_lo:k_hi + 1]))) \
        if k_hi >= k_lo else sp
    n0 = len(detect_slips_sawtooth(F, period=P0)[0])
    n1 = len(detect_slips_sawtooth(F, period=P1)[0])
    return P1 if n1 > n0 else P0


def detect_slips_sawtooth(F, period=None, smooth_frac=1.0 / 50.0,
                          smooth_cap=30.0, light_sigma=2.0, distance_frac=0.5,
                          prom_frac=0.25, min_drop_frac=0.30, settle=300):
    """Detect sawtooth slips. Returns (S, E, M).

    S[k] = loading maximum (slip onset); E[k] = following drop bottom;
    M = smoothed force. Peaks/troughs of the smoothed force are separated by
    >= distance_frac * period and have prominence >= prom_frac * (95-5
    percentile span of M), so thermal fluctuations cannot register; each
    onset->bottom pair must drop >= min_drop_frac of that span.
    """
    F = np.asarray(F, float)
    n = len(F)
    if n < 64:
        return np.array([], int), np.array([], int), F.copy()
    if period is None:
        period = estimate_period(F)
    sigma = float(np.clip(smooth_frac * period, 3.0, smooth_cap))
    M = gaussian_filter1d(F, sigma=sigma)
    Ml = gaussian_filter1d(F, sigma=light_sigma)

    amp = float(np.percentile(M, 95) - np.percentile(M, 5))
    if not np.isfinite(amp) or amp <= 0:
        return np.array([], int), np.array([], int), M
    prom = prom_frac * amp
    dist = max(5, int(distance_frac * period))
    min_drop = min_drop_frac * amp

    pk, _ = find_peaks(M, distance=dist, prominence=prom)
    tr, _ = find_peaks(-M, distance=dist, prominence=prom)
    if len(pk) == 0 or len(tr) == 0:
        return np.array([], int), np.array([], int), M

    W = int(max(10, round(sigma)))

    def refine(idx, kind):
        a = max(0, idx - W)
        b = min(n, idx + W + 1)
        loc = np.argmax(Ml[a:b]) if kind == "max" else np.argmin(Ml[a:b])
        return a + int(loc)

    pk = np.unique([refine(p, "max") for p in pk])
    tr = np.unique([refine(t, "min") for t in tr])
    pk_sorted = np.sort(pk)
    troughs = np.sort(tr)

    S, E = [], []
    for i, p in enumerate(pk_sorted):
        if p < settle:
            continue
        j = int(np.searchsorted(troughs, p, side="right"))
        if j >= len(troughs):
            continue
        t = int(troughs[j])
        nxt = pk_sorted[i + 1] if i + 1 < len(pk_sorted) else n
        if t >= nxt:                       # malformed tooth
            continue
        if t > p + 2 and (Ml[p] - Ml[t]) >= min_drop:
            S.append(int(p))
            E.append(t)
    return np.array(S, int), np.array(E, int), M


# =========================================================================
# 2. Moving-standard-deviation detector (MD traces)
# =========================================================================
GAUSSIAN_WINDOW = 10
MSD_WINDOW = 20
SEARCH_WINDOW = 100
MIN_SMOOTHED_DROP = 5.0      # nN
MIN_GAP = 1000               # samples


def moving_std(data, window_size):
    pad_size = window_size // 2
    padded = np.pad(data, pad_size, mode="edge")
    msd = np.zeros(len(data))
    for i in range(len(data)):
        msd[i] = np.std(padded[i:i + window_size])
    return msd


def detect_slips_v4(trajectory, gaussian_window=GAUSSIAN_WINDOW,
                    msd_window=MSD_WINDOW, min_gap=MIN_GAP,
                    search_window=SEARCH_WINDOW,
                    min_smoothed_drop=MIN_SMOOTHED_DROP):
    """MSD slip detector. Returns (S, E, M): steepest-descent slip start,
    slip end (where the smoothed force stops falling), smoothed force."""
    M = gaussian_filter1d(trajectory, sigma=gaussian_window)
    dM = np.diff(M)
    dM = np.append(dM, dM[-1])
    MMM = moving_std(M, msd_window)
    peaks_all, _ = find_peaks(MMM)
    if len(peaks_all) > 0:
        threshold = np.percentile(MMM[peaks_all], 95)
    else:
        threshold = np.percentile(MMM, 99)
    TC = MMM > threshold
    peaks, _ = find_peaks(MMM)
    TF = np.zeros(len(MMM), dtype=bool)
    TF[peaks] = True
    FT = TF & TC
    peak_indices = np.where(FT)[0]
    FT_clean = np.zeros(len(FT), dtype=bool)
    stick_noise = np.median(np.abs(dM))
    i = 0
    while i < len(peak_indices):
        current_peak = peak_indices[i]
        group = [current_peak]
        j = i + 1
        while j < len(peak_indices) and peak_indices[j] - current_peak < min_gap:
            group.append(peak_indices[j])
            j += 1
        valid_peaks = []
        for p in group:
            ns = 50
            start = max(0, p - ns)
            end = min(len(M), p + ns)
            if np.min(dM[start:end]) < 0:
                valid_peaks.append(p)
        if valid_peaks:
            best_peak = max(valid_peaks, key=lambda x: MMM[x])
            FT_clean[best_peak] = True
        i = j
    S_list = []
    E_list = []
    ss = len(trajectory)
    counter1 = min_gap // 2
    while counter1 < ss - 50:
        if FT_clean[counter1]:
            search_start = max(0, counter1 - search_window)
            search_end = min(len(dM), counter1 + search_window)
            search_region = dM[search_start:search_end]
            steepest_offset = np.argmin(search_region)
            slip_start = search_start + steepest_offset
            if dM[slip_start] < -stick_noise * 3:
                char_slope = dM[slip_start]
                slope_based = np.abs(char_slope) * 0.03
                noise_floor = stick_noise * 1.5
                stop_threshold = max(slope_based, noise_floor)
                counter2 = 0
                scan_start = slip_start
                while scan_start + counter2 + 1 < ss:
                    current_diff = M[scan_start + counter2 + 1] - M[scan_start + counter2]
                    if current_diff > -stop_threshold:
                        break
                    counter2 += 1
                slip_end = scan_start + counter2
                if slip_end > slip_start + 10:
                    lookback = 50
                    local_max_region = M[max(0, slip_start - lookback):slip_start + 1]
                    local_max_value = np.max(local_max_region)
                    smoothed_drop = local_max_value - M[slip_end]
                    segment = M[slip_start:slip_end + 1]
                    if len(segment) > 1:
                        x_seg = np.arange(len(segment))
                        slope = np.polyfit(x_seg, segment, 1)[0]
                        is_decreasing = slope < 0
                    else:
                        is_decreasing = False
                    if smoothed_drop >= min_smoothed_drop and is_decreasing:
                        S_list.append(slip_start)
                        E_list.append(slip_end)
                counter1 = slip_end + 200
            else:
                counter1 += 1
        else:
            counter1 += 1
    return np.array(S_list), np.array(E_list), M
