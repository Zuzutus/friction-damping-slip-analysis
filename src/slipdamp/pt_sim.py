"""1D Prandtl-Tomlinson Langevin model and the BAOAB integrator.

SDE (state x, v in SI units):
    dx = v dt
    dv = [F_total(x, t) / m - gamma v] dt + sqrt(2 gamma kT / m) dW
    F_total(x, t) = -dU/dx - K_S (x - V t),   U(x) = -U0 cos(2 pi x / a)

The measured lateral force is the support-spring force F_L = -K_S (x - V t).
BAOAB: Leimkuhler & Matthews, Appl. Math. Res. Express 2013, 34 (2013).

simulate_cell() integrates n_real independent realizations of one condition
(regime, eta) in chunks and keeps every SAVE_DT; save_cell() writes the
trace file format read by the analysis scripts:

    <out>/<regime>/eta<N>.npz
        FFF    lateral force [nN], float32, shape (n_saved, n_real)
        X      tip position [nm], float32, same shape
        V_X    tip velocity [nm/s], float32, same shape
        x_sup  support position [nm], float32, shape (n_saved,)
        scalars: regime, eta, mu, gamma (planted, 1/s), gamma_c, dt_integrate,
                 save_dt, U0_eV, m, KS, T, V_pull, a, engine, n_real, seed
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .constants import (A_M, EV_J, GAMMA_CS, KB_J_PER_K, KS, M_KG,
                        REGIME_MU, SAVE_DT, T_K, V_PULL)

CHUNK_STEPS = 400_000          # bounds memory: (CHUNK_STEPS, n_real) float64
SEED_BASE = 20260610           # deterministic per-condition seeds
SEED_REGIME = {"under": 0, "crit": 100_000, "over": 200_000}


def kBT(p):
    return KB_J_PER_K * p["T"]


def force_total(x, t, p):
    """Net deterministic force: -dU/dx - K_S (x - V t)."""
    k = 2.0 * np.pi / p["a"]
    return -p["U0"] * k * np.sin(k * x) - p["KS"] * (x - p["V_pull"] * t)


def F_lateral(x, t, p):
    """Measured lateral force = support-spring force only."""
    return -p["KS"] * (x - p["V_pull"] * t)


def integrate_baoab(p, gamma, dt, n_steps, dW, x0=0.0, v0=0.0, t0=0.0):
    """BAOAB splitting, vectorised over realizations.

    Per step: B(dt/2) A(dt/2) O(dt) A(dt/2) B(dt/2), with
        O: v <- exp(-gamma dt) v + sqrt((1 - exp(-2 gamma dt)) kT/m) R,
    R = dW / sqrt(dt). dW has shape (n_steps, ...); returns x, v of shape
    (n_steps + 1, ...).
    """
    shp = (n_steps + 1,) + dW.shape[1:]
    x = np.empty(shp)
    v = np.empty(shp)
    x[0] = x0
    v[0] = v0
    inv_m = 1.0 / p["m"]
    c_o = np.exp(-gamma * dt)
    sigma_o = np.sqrt((1.0 - np.exp(-2.0 * gamma * dt)) * kBT(p) / p["m"])
    inv_sqrt_dt = 1.0 / np.sqrt(dt)
    for i in range(n_steps):
        t = t0 + i * dt
        F = force_total(x[i], t, p)
        v_b1 = v[i] + 0.5 * dt * F * inv_m                 # B
        x_a1 = x[i] + 0.5 * dt * v_b1                      # A
        v_o = c_o * v_b1 + sigma_o * dW[i] * inv_sqrt_dt   # O
        x_a2 = x_a1 + 0.5 * dt * v_o                       # A
        F_new = force_total(x_a2, t + dt, p)
        x[i + 1] = x_a2
        v[i + 1] = v_o + 0.5 * dt * F_new * inv_m          # B
    return x, v


def u0_joules(eta: float, ks: float = KS, a_m: float = A_M) -> float:
    """Invert eta = U0 (2 pi / a)^2 / K_S."""
    return eta * ks * a_m ** 2 / (4.0 * np.pi ** 2)


def make_params(eta: float) -> dict:
    return dict(m=M_KG, KS=KS, T=T_K, V_pull=V_PULL, a=A_M, U0=u0_joules(eta))


def cell_seed(regime: str, eta: float) -> int:
    return SEED_BASE + SEED_REGIME[regime] + int(eta)


def simulate_cell(regime: str, eta: float, n_real: int, dt: float,
                  t_total: float, save_dt: float = SAVE_DT, seed: int = None,
                  mu: float = None):
    """Chunked BAOAB integration with strided saving.

    regime selects gamma = mu * gamma_cS (mu from REGIME_MU unless given).
    Returns a dict of SI arrays: X, V (n_saved, n_real), t, x_sup (n_saved,),
    F (Newtons), gamma, p, dt, stride, n_total.
    """
    p = make_params(eta)
    mu = REGIME_MU[regime] if mu is None else mu
    gamma = mu * GAMMA_CS
    seed = cell_seed(regime, eta) if seed is None else seed
    n_total = int(round(t_total / dt))
    stride = max(1, int(round(save_dt / dt)))
    chunk = (CHUNK_STEPS // stride) * stride
    rng = np.random.default_rng(seed)

    xs_keep, vs_keep, ts_keep = [], [], []
    last_x = np.zeros(n_real)
    last_v = np.zeros(n_real)
    g = 0
    while g < n_total:
        nc = min(chunk, n_total - g)
        t0 = g * dt
        dW = rng.normal(0.0, np.sqrt(dt), size=(nc, n_real))
        x, v = integrate_baoab(p, gamma, dt, nc, dW, x0=last_x, v0=last_v,
                               t0=t0)
        offset = (-g) % stride
        idx = np.arange(offset, nc, stride)
        if idx.size:
            xs_keep.append(x[idx].astype(np.float64))
            vs_keep.append(v[idx].astype(np.float64))
            ts_keep.append(t0 + idx * dt)
        last_x, last_v = x[nc].copy(), v[nc].copy()
        g += nc

    X = np.concatenate(xs_keep, axis=0)
    V = np.concatenate(vs_keep, axis=0)
    t = np.concatenate(ts_keep, axis=0)
    x_sup = V_PULL * t
    F = F_lateral(X, t[:, None], p)
    return dict(X=X, V=V, t=t, x_sup=x_sup, F=F, gamma=gamma, p=p, dt=dt,
                stride=stride, n_total=n_total, seed=seed, mu=mu)


def diagnostics(res: dict) -> str:
    """One-line physics check: force range and equipartition <v^2>/(kT/m)."""
    p = res["p"]
    F_nN = res["F"] * 1e9
    v2 = float(np.mean(res["V"] ** 2))
    v2_eq = kBT(p) / p["m"]
    return (f"F[nN] range=[{F_nN.min():+.2f},{F_nN.max():+.2f}] "
            f"<v^2>/eq={v2 / v2_eq:.3f} finite={bool(np.all(np.isfinite(F_nN)))} "
            f"saved={res['F'].shape}")


def save_cell(res: dict, regime: str, eta: float, out_dir) -> Path:
    cell_dir = Path(out_dir) / regime
    cell_dir.mkdir(parents=True, exist_ok=True)
    out = cell_dir / f"eta{int(eta)}.npz"
    n_real = res["X"].shape[1]
    np.savez_compressed(
        out,
        FFF=(res["F"] * 1e9).astype(np.float32),
        X=(res["X"] * 1e9).astype(np.float32),
        V_X=(res["V"] * 1e9).astype(np.float32),
        x_sup=(res["x_sup"] * 1e9).astype(np.float32),
        regime=regime, eta=int(eta), mu=res["mu"],
        gamma=res["gamma"], gamma_c=GAMMA_CS, dt_integrate=res["dt"],
        save_dt=SAVE_DT, U0_eV=res["p"]["U0"] / EV_J,
        m=M_KG, KS=KS, T=T_K, V_pull=V_PULL, a=A_M,
        engine="BAOAB", n_real=n_real, seed=res["seed"],
    )
    return out


def load_cell(pt_data_dir, regime: str, eta: int):
    """Open <pt_data_dir>/<regime>/eta<N>.npz (as written by save_cell)."""
    fp = Path(pt_data_dir) / regime / f"eta{int(eta)}.npz"
    if not fp.exists():
        raise FileNotFoundError(f"PT trace file not found: {fp} "
                                f"(generate it with scripts/generate_pt_data.py)")
    return np.load(fp, allow_pickle=False)
