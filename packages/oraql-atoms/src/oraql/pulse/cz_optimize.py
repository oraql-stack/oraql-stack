# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Optimise a phase-modulated CZ protocol at finite blockade V/Omega (for profiles where the V >> Omega gates fail).

Noiseless model, exact for the twirl's Hamiltonian (oraql.pulse.twirl.drive_h1, two_atom_h): |01> evolves in {|1>,|r>}
with coupling Omega/2 e^{i phi}; |11> evolves in {|11>, |W>, |rr>} with coupling sqrt(2) Omega/2 e^{i phi} and
energies 0, -D, -2D + V. Phase profile (units of Omega):
    phi(t) = A cos(w t - phi0) + d0 t + sum_k (a_k cos(k w t) + b_k sin(k w t)),  k = 2..K,
discretised into n constant pieces exactly as twirl.SmoothPhaseProtocol does. The gauge-free average gate
fidelity to CZ up to single-qubit Z phases is the same objective as twirl.search_two_pulse.
`python -m oraql.pulse.cz_optimize <V_over_Omega>` prints the best parameters.
"""
from __future__ import annotations
import math, sys
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from oraql.pulse.twirl import CZ_PHASE


def phase_profile(x, n, K):
    A, w, phi0, d0, omT = x[:5]
    h = x[5:]
    t = (np.arange(n) + 0.5) * omT / n
    phi = A * np.cos(w * t - phi0) + d0 * t
    for k in range(2, K + 1):
        a, b = h[2 * (k - 2)], h[2 * (k - 2) + 1]
        phi = phi + a * np.cos(k * w * t) + b * np.sin(k * w * t)
    return t, phi, omT / n


def amplitudes(x, v, n=240, K=1):
    """<01|U|01> and <11|U|11> (|00> is untouched, amplitude 1). Omega = 1, D = 0."""
    _, phi, dt = phase_profile(x, n, K)
    a = np.array([1, 0], complex)
    b = np.array([1, 0, 0], complex)
    s2 = math.sqrt(2) / 2
    for p in phi:
        e = np.exp(1j * p)
        H1 = np.array([[0, 0.5 * np.conj(e)], [0.5 * e, 0]])
        H2 = np.array([[0, s2 * np.conj(e), 0], [s2 * e, 0, s2 * np.conj(e)], [0, s2 * e, v]])
        a = expm(-1j * H1 * dt) @ a
        b = expm(-1j * H2 * dt) @ b
    return a[0], b[0]


def fidelity(x, v, n=240, K=1, target=CZ_PHASE):
    """Noiseless F_avg against the gate with conditional phase `target` (pi: the CZ), single-atom phase removed."""
    a01, a11 = amplitudes(x, v, n, K)
    th = np.angle(a01)
    c = np.array([1, a01, a01, a11])
    tgt = np.array([1, np.exp(1j * th), np.exp(1j * th), np.exp(1j * (2 * th + target))])
    return (np.sum(abs(c) ** 2) + abs(np.sum(np.conj(tgt) * c)) ** 2) / 20


def optimise(v, K=3, restarts=12, n=240, seed=7, T_max=None, target=CZ_PHASE):
    """Best (infidelity, x) over random restarts for the conditional phase `target`; T_max caps Omega T (time in units of
    1/Omega). Register the result with `twirl.HarmonicPhaseProtocol`, setting its `target_cphase` when it is not pi."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        x0 = np.concatenate([[rng.uniform(0.3, 1.2), rng.uniform(0.6, 1.4), rng.uniform(-math.pi, math.pi),
                              rng.uniform(-0.3, 0.3), rng.uniform(7.0, 12.0)], rng.normal(0, 0.1, 2 * (K - 1))])
        def cost(x):
            pen = 0.0 if T_max is None else max(0.0, x[4] - T_max) ** 2
            return 1 - fidelity(x, v, n, K, target) + pen
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-12, adaptive=True))
        r = minimize(cost, r.x, method="BFGS", options=dict(gtol=1e-10))
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x)
    return best


if __name__ == "__main__":
    v = float(sys.argv[1]) if len(sys.argv) > 1 else 10.3 / 3.0
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    target = float(sys.argv[3]) if len(sys.argv) > 3 else CZ_PHASE      # conditional phase in rad
    err, x = optimise(v, K=K, target=target)
    print(f"V/Omega = {v:.4f}, K = {K}, target {target:.4f} rad: 1-F = {err:.3e}, Omega T = {x[4]:.4f}")
    print("x =", np.array2string(x, precision=8, separator=", "))
