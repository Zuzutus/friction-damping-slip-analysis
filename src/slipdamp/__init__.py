"""slipdamp: slip-phase damping analysis for atomic-scale friction.

Code accompanying the manuscript "Connecting Phenomenological Damping to
Atomistic Relaxation in Atomic-Scale Friction".

Modules
-------
constants    physical parameters of the 1D Prandtl-Tomlinson (PT) simulations
pt_sim       PT Langevin model, BAOAB integrator, dataset generator
detection    slip detectors: sawtooth-native (PT) and moving-std (MD)
pt_windows   fit-window construction and stick-phase omega_0 estimators (PT)
pt_fits      regime fits on PT slips, as-critical fit, overdamped calibration
md_io        MD input loading and slip-event enumeration
md_fit       ramp-augmented damped-oscillator fit and the MD recipe
md_controls  noise-only control, synthetic window test, PT control at the
             MD operating point
"""

__version__ = "1.0.0"
