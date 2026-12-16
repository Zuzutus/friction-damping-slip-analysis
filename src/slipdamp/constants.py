"""Physical parameters of the 1D Prandtl-Tomlinson (PT) Langevin simulations.

SI units unless noted. Trace files store force in nN, positions in nm,
velocities in nm/s.
"""
import numpy as np

KB_J_PER_K = 1.380649e-23        # Boltzmann constant [J/K]
EV_J = 1.602176634e-19           # 1 eV [J]

M_KG = 1.0e-12                   # effective mass [kg]
KS = 10.0                        # support (cantilever) stiffness K_S [N/m]
T_K = 300.0                      # temperature [K]
V_PULL = 1.0e-6                  # support velocity [m/s] (1000 nm/s)
A_M = 0.562e-9                   # lattice periodicity a [m]
A_NM = 0.562                     # lattice periodicity a [nm]
V_PULL_NMS = 1000.0              # support velocity [nm/s]

OMEGA_S = float(np.sqrt(KS / M_KG))   # bare support frequency sqrt(K_S/m) [rad/s]
# gamma_cS = 2 sqrt(K_S/m). The value below (7 significant figures) is the one
# the published dataset was generated with; keep it to regenerate bit-identical
# traces.
GAMMA_CS = 6.324555e6

# damping regimes: gamma / gamma_cS
REGIME_MU = {"under": 0.1, "crit": 1.0, "over": 10.0}
# corrugation grid (eta = U0 (2 pi / a)^2 / K_S) used in the manuscript;
# eta = 2 can be added on the command line (signal-to-noise wall).
ETAS = [3, 5, 8, 10, 12, 15, 20]

SWEEP_NM = 16.92                       # support travel per realization [nm]
T_TOTAL = (SWEEP_NM * 1e-9) / V_PULL   # 16.92 ms
SAVE_DT = 40e-9                        # output sampling interval [s]
DT_REGIME = {"under": 20e-9, "crit": 20e-9, "over": 2e-9}   # integration step
N_REAL = 6                             # realizations per condition
