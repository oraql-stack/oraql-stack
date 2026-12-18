"""P1: leak and loss probability per computational input of a CZ, from a two-atom Lindblad model.

Per atom 5 levels: 0, 1, r, G (radiative decay to non-qubit ground sublevels = leaked),
R (black-body transfer to a neighbouring Rydberg state = ejected = lost; blockades the partner).
Pulse: Jandura-Pupillo ansatz phase xi(t) = A cos(w t + phi) + d0 t found by src/m3_pulse.py,
Omega T = 7.6127, T = 0.297 us (Omega = 25.63 rad/us). Blockade V = 2 pi 450 MHz, full |rr> kept.
Decay of the Rydberg state: total rate 1/88 us, branching r->0 0.053, r->1 0.053,
r->G 0.894-0.57 = 0.324, r->R 0.57 (brief section 1). Atoms in r or R at the end of the gate
are ejected (rydberg_ejection_us = 0), so counted lost. Atoms in G are leaked.
The model has no intermediate-state scattering and no laser noise: absolute levels
are checked against the brief's marginals (leak 4.47e-4, gone 1.26e-3), see the CSV.
"""
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

OMEGA_T = 7.6127
T_US = 0.297
PULSE = dict(w=1.24470363, A=0.61281731, phi=-0.02538861, d0=0.08775199)   # in units of Omega
OMEGA = OMEGA_T / T_US
V = 2 * np.pi * 450.0
GAMMA = 1 / 88.0
BR = dict(to0=0.053, to1=0.053, toG=0.894 - 0.57, toR=0.57)
D = 5  # 0, 1, r, G, R


def _e(i, j, d=D):
    m = sp.lil_matrix((d, d)); m[i, j] = 1; return m.tocsr()


def build():
    I = sp.identity(D, format="csr"); I2 = sp.identity(D * D, format="csr")
    sig = _e(2, 1) ; n_r = _e(2, 2); n_R = _e(4, 4); n_b = n_r + n_R
    # H = Omega/2 (e^{i xi} |r><1| + h.c.) per atom, split into cos and sin parts
    def one(op):
        return sp.kron(op, I) + sp.kron(I, op)
    Hc = 0.5 * OMEGA * one(sig + sig.T)                     # cos xi
    Hs = 0.5 * OMEGA * one(1j * (sig - sig.T))              # sin xi : e^{ix}|r><1| + e^{-ix}|1><r|
    H0 = V * sp.kron(n_b, n_b)
    jumps = []
    for tgt, key in ((0, "to0"), (1, "to1"), (3, "toG"), (4, "toR")):
        L = np.sqrt(GAMMA * BR[key]) * _e(tgt, 2)
        jumps.append(sp.kron(L, I)); jumps.append(sp.kron(I, L))
    return H0, Hc, Hs, jumps


def liou(H):
    d = H.shape[0]; I = sp.identity(d, format="csr")
    return -1j * (sp.kron(H, I) - sp.kron(I, H.T))


def diss(jumps):
    d = jumps[0].shape[0]; I = sp.identity(d, format="csr"); out = 0
    for L in jumps:
        LdL = (L.conj().T @ L)
        out = out + sp.kron(L, L.conj()) - 0.5 * sp.kron(LdL, I) - 0.5 * sp.kron(I, LdL.T)
    return out


_cache = {}


def _ops():
    if not _cache:
        H0, Hc, Hs, jumps = build()
        _cache["L0"] = (liou(H0) + diss(jumps)).tocsr()
        _cache["Lc"] = liou(Hc).tocsr(); _cache["Ls"] = liou(Hs).tocsr()
    return _cache["L0"], _cache["Lc"], _cache["Ls"]


def run_input(a, b, rtol=1e-10, atol=1e-14):
    """Final two-atom populations for input |a b>, as a 5x5 array P[level_a, level_b]."""
    L0, Lc, Ls = _ops()
    w, A, ph, d0 = (PULSE[k] for k in ("w", "A", "phi", "d0"))
    def xi(t): return A * np.cos(w * OMEGA * t + ph) + d0 * OMEGA * t
    def L(t):
        x = xi(t); return L0 + np.cos(x) * Lc + np.sin(x) * Ls
    psi = np.zeros(D * D, complex); psi[a * D + b] = 1
    rho0 = np.outer(psi, psi.conj()).reshape(-1)
    sol = solve_ivp(lambda t, y: L(t) @ y, (0, T_US), rho0, method="BDF", jac=lambda t, y: L(t),
                    rtol=rtol, atol=atol)
    rho = sol.y[:, -1].reshape(D * D, D * D)
    return np.real(np.diag(rho)).reshape(D, D)


def status_joint(P):
    """Collapse level populations to the 3x3 status table (q, k, l) x (q, k, l)."""
    grp = {0: [0, 1], 1: [3], 2: [2, 4]}
    out = np.zeros((3, 3))
    for i, gi in grp.items():
        for j, gj in grp.items():
            out[i, j] = P[np.ix_(gi, gj)].sum()
    return out


if __name__ == "__main__":
    import csv, os
    rows = []
    tab = {}
    for a in (0, 1):
        for b in (0, 1):
            J = status_joint(run_input(a, b)); tab[(a, b)] = J
            la = J[1, :].sum(); lb = J[:, 1].sum(); ga = 1 - J[0, :].sum(); gb = 1 - J[:, 0].sum()
            print(a, b, "trace", J.sum(), "leak_a %.3e leak_b %.3e gone_a %.3e gone_b %.3e" % (la, lb, ga, gb))


def write_table(path="results/p1_inputs.csv"):
    import pandas as pd
    BRIEF_LEAK, BRIEF_GONE = 4.47e-4, 1.26e-3
    tab = {(a, b): status_joint(run_input(a, b)) for a in (0, 1) for b in (0, 1)}
    f = lambda J: dict(leak_a=J[1, :].sum(), leak_b=J[:, 1].sum(), lost_a=J[2, :].sum(), lost_b=J[:, 2].sum(),
                       leak_any=1 - J[0, 0] - J[0, 2] - J[2, 0] - J[2, 2] - J[0, 1] * 0 - 0 + 0)
    rows = []
    for (a, b), J in tab.items():
        # P(at least one atom leaks) = 1 - P(neither is k)
        any_leak = 1 - (J[[0, 2]][:, [0, 2]].sum())
        any_lost = 1 - (J[[0, 1]][:, [0, 1]].sum())
        rows.append(dict(input=f"{a}{b}", leak_a=J[1, :].sum(), leak_b=J[:, 1].sum(), leak_any=any_leak,
                         lost_a=J[2, :].sum(), lost_b=J[:, 2].sum(), lost_any=any_lost))
    df = pd.DataFrame(rows)
    avg_atom = (df.leak_a.mean() + df.leak_b.mean()) / 2
    avg_any = df.leak_any.mean()
    avg_lost = (df.lost_a.mean() + df.lost_b.mean()) / 2
    df["ratio_leak_a"] = df.leak_a / avg_atom
    df["ratio_leak_b"] = df.leak_b / avg_atom
    df["ratio_leak_any"] = df.leak_any / avg_any
    df["ratio_lost_a"] = df.lost_a / avg_lost
    df["leak_any_calibrated"] = df.leak_any * BRIEF_LEAK / avg_atom
    df["twirled_avg_atom_leak_model"] = avg_atom
    df["twirled_avg_pair_leak_model"] = avg_any
    df["brief_atom_leak"] = BRIEF_LEAK
    df["calibration_factor_leak"] = BRIEF_LEAK / avg_atom
    df["calibration_factor_gone"] = BRIEF_GONE / (avg_atom + avg_lost)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__" and False:
    pass
