"""Exact density-matrix reference with a leaked level.

Each atom has 4 levels: 0, 1 (qubit), K (leaked, index 2), L (lost, index 3).
The full state is a tensor rho[r_0..r_{n-1}, c_0..c_{n-1}]; every operation is a
CPTP map written from Kraus operators following the same semantics as src/leak_ref.py.
Independent of the Stim-based code: no shared simulation code, only parameters.
"""
import itertools
import numpy as np
from .leak_model import TrackParams, subsets, PAULI2_NAMES

D = 4
P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]], complex),
     "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0]).astype(complex)}


def E(i, j):
    m = np.zeros((D, D), complex); m[i, j] = 1; return m


def embed(u2):
    m = np.eye(D, dtype=complex); m[:2, :2] = u2; return m


PQ = E(0, 0) + E(1, 1)           # projector on the qubit space
PG = E(2, 2) + E(3, 3)           # projector on the gone space


def superop(kraus):
    d = kraus[0].shape[0]
    return sum(np.kron(k, k.conj()) for k in kraus).reshape(d, d, d, d)  # [X',Y',X,Y]


def apply(rho, kraus, atoms, n):
    """rho -> sum_k K rho K^dag, K acting on `atoms` (1 or 2 atoms)."""
    m = len(atoms)
    S = superop(kraus)
    d = D ** m
    rax = list(atoms); cax = [n + a for a in atoms]
    t = np.moveaxis(rho, rax + cax, list(range(2 * m)))
    sh = t.shape
    t = t.reshape(d * d, -1)
    t = S.reshape(d * d, d * d) @ t
    t = t.reshape(sh)
    return np.moveaxis(t, list(range(2 * m)), rax + cax)


def kron2(a, b): return np.kron(a, b)


def h_kraus(): return [embed((P["X"] + P["Z"]) / np.sqrt(2))]


def leak1_kraus(p):
    return [np.sqrt(1 - p) * PQ + PG, np.sqrt(p) * E(2, 0), np.sqrt(p) * E(2, 1)]


def reset_kraus():
    return [E(0, 0), E(0, 1), E(0, 2), E(3, 3)]


def cz_pauli_kraus(p2):
    PQQ = kron2(PQ, PQ)
    # CZ acting only on the qubit-qubit block
    U = np.eye(16, dtype=complex)
    for i, j in itertools.product(range(2), range(2)):
        U[i * D + j, i * D + j] = (-1) ** (i * j)
    ks = [np.sqrt(1 - p2.sum()) * PQQ @ U + (np.eye(16) - PQQ)]
    for pr, p in zip(PAULI2_NAMES, p2):
        A = embed(P[pr[0]]); B = embed(P[pr[1]])
        ks.append(np.sqrt(p) * kron2(A, B) @ PQQ @ U)
    return ks


def cz_cells_kraus(cells, alone):
    """Joint leak/loss channel after a CZ, as Kraus operators on the (a,b) pair."""
    PQQ = kron2(PQ, PQ)
    ks = [np.sqrt(1 - cells.sum()) * PQQ]
    st = {"q": None, "k": 2, "l": 3}
    # build explicitly
    for name, c in zip(("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll"), cells):
        x, y = st[name[0]], st[name[1]]
        if x is None:                      # a stays qubit, b leaves
            for j in range(2):
                ks.append(np.sqrt(c) * kron2(PQ, E(y, j)))
        elif y is None:
            for i in range(2):
                ks.append(np.sqrt(c) * kron2(E(x, i), PQ))
        else:
            for i in range(2):
                for j in range(2):
                    ks.append(np.sqrt(c) * kron2(E(x, i), E(y, j)))
    # partner already gone: the live atom leaks or is lost with p_out_alone, otherwise unchanged
    pl, pL = alone
    for g in (2, 3):
        # a live, b in state g
        ks.append(np.sqrt(1 - pl - pL) * kron2(PQ, E(g, g)))
        ks.append(np.sqrt(1 - pl - pL) * kron2(E(g, g), PQ))
        for i in range(2):
            ks.append(np.sqrt(pl) * kron2(E(2, i), E(g, g)))
            ks.append(np.sqrt(pL) * kron2(E(3, i), E(g, g)))
            ks.append(np.sqrt(pl) * kron2(E(g, g), E(2, i)))
            ks.append(np.sqrt(pL) * kron2(E(g, g), E(3, i)))
    # both gone: unchanged
    for g1 in (2, 3):
        for g2 in (2, 3):
            ks.append(kron2(E(g1, g1), E(g2, g2)))
    return ks


def run_dm(n, ops, prm: TrackParams):
    rho = np.zeros((D,) * (2 * n), complex)
    rho[(0,) * (2 * n)] = 1.0
    cz_k = cz_pauli_kraus(prm.pauli2)
    cells_k = cz_cells_kraus(prm.s_cells(), prm.s_alone())
    # sanity: trace preservation of the Kraus sets
    for ks in (cz_k, cells_k, leak1_kraus(prm.s_leak1()), reset_kraus()):
        d = ks[0].shape[0]
        assert np.allclose(sum(k.conj().T @ k for k in ks), np.eye(d)), "not TP"
    for op in ops:
        if op[0] == "H":
            rho = apply(rho, h_kraus(), [op[1]], n)
            rho = apply(rho, leak1_kraus(prm.s_leak1()), [op[1]], n)
        elif op[0] == "RESET":
            rho = apply(rho, reset_kraus(), [op[1]], n)
        elif op[0] == "CZ":
            rho = apply(rho, cz_k, [op[1], op[2]], n)
            rho = apply(rho, cells_k, [op[1], op[2]], n)
    return rho


def zproducts(rho, n, prm: TrackParams):
    """Expectation of prod_S s_i with s=+-a for qubit (readout flip, readout loss),
    1-2p_one for leaked, 0 for lost."""
    diag = np.real(rho.reshape(D ** n, D ** n).diagonal()).reshape((D,) * n)
    a = (1 - 2 * prm.readout_flip) * (1 - prm.s_rloss())
    # trace-weight vectors per atom: identity (not in subset) and s (in subset)
    ident = np.ones(D)
    s = np.array([a, -a, 1 - 2 * prm.p_one, 0.0])
    out = {}
    for sub in subsets(n):
        t = diag
        for ax in reversed(range(n)):
            t = np.tensordot(t, s if ax in sub else ident, axes=([ax], [0]))
        out[sub] = float(t)
    return out
