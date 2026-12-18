"""Time-optimal-style CZ pulse in the ideal blockade limit (Jandura-Pupillo ansatz).

Laser phase xi(t) = A cos(w t + phi) + d0 t, constant Rabi frequency Omega.
H_1atom = Omega/2 (e^{i xi}|r><1| + h.c.), the |11> input couples to |W> with sqrt(2) Omega.
All times in units of 1/Omega. Used by src/m3_p1.py for the Lindblad leak per input.
"""
import numpy as np
from scipy.optimize import minimize

N_STEP = 200


def xi_of_t(t, p):
    w, A, phi, d0 = p
    return A * np.cos(w * t + phi) + d0 * t


def amp(p, T, enh):
    """Amplitude <start|U|start> for a two-level (|1>,|r>) system with Rabi enhancement enh."""
    dt = T / N_STEP
    c = np.cos(enh * dt / 2); s = np.sin(enh * dt / 2)
    psi0, psi1 = 1.0 + 0j, 0j
    for k in range(N_STEP):
        x = xi_of_t((k + 0.5) * dt, p)
        e = np.exp(1j * x)
        psi0, psi1 = c * psi0 - 1j * s * np.conj(e) * psi1, c * psi1 - 1j * s * e * psi0
    return psi0


def cost(p, T):
    a = amp(p, T, 1.0); b = amp(p, T, np.sqrt(2))
    return abs(b + a * a) ** 2 + (1 - abs(a)) ** 2 + (1 - abs(b)) ** 2


def optimize(T=7.6127, seeds=30, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(seeds):
        x0 = [rng.uniform(0.5, 2.0), rng.uniform(0, 2), rng.uniform(-np.pi, np.pi), rng.uniform(-1, 1)]
        r = minimize(cost, x0, args=(T,), method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-14, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return best


if __name__ == "__main__":
    r = optimize()
    print(r.x, r.fun)
