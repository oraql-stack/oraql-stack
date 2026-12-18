"""M1/M2 machinery: per-history evaluators, the M2 lemma, and the stabilizer-coset test.

Everything is a dense density-matrix calculation on n <= 4 qubits, independent of the
4-level reference in leak_dm.py (only the parameters in leak_model.py are shared).

Evaluators (all return {subset: Z-product expectation}, same convention as leak_dm.zproducts)
  history_parked  M1 per-history map: leak = trace out the atom and park it in |0>,
                  gates touching a gone atom are skipped.
  history_frozen  M2 encoding: leak = Z-collapse of the atom to |m> (m recorded), later
                  CZ is executed physically, optionally followed by Z_partner^m.
                  Variants select the correction, the treatment of H on a dark atom, and an
                  unconditional collapse (the naive shared circuit).
"""
import itertools
import numpy as np
from .leak_model import TrackParams, PAULI2_NAMES, subsets

Q, K, L = 0, 1, 2
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}
CELL_STATES = [(Q, K), (Q, L), (K, Q), (K, K), (K, L), (L, Q), (L, K), (L, L)]


def full1(u, q, n):
    m = np.array([[1.0 + 0j]])
    for i in range(n):
        m = np.kron(m, u if i == q else I2)
    return m


def fullcz(a, b, n):
    d = np.ones(2 ** n)
    for idx in range(2 ** n):
        if (idx >> (n - 1 - a)) & 1 and (idx >> (n - 1 - b)) & 1:
            d[idx] = -1
    return np.diag(d).astype(complex)


def conj(rho, u):
    return u @ rho @ u.conj().T


def trace_park(rho, q, n):
    """Trace out qubit q and prepare |0> there (reset; identical to measure-and-discard
    followed by relabelling the collapsed value)."""
    e0 = np.array([[1, 0], [0, 0]], complex)
    k0 = full1(e0, q, n)
    k1 = full1(np.array([[0, 1], [0, 0]], complex), q, n)
    return conj(rho, k0) + conj(rho, k1)


def zexp(rho, qubits, n):
    u = np.eye(2 ** n, dtype=complex)
    for q in qubits:
        u = u @ full1(Z, q, n)
    return float(np.real(np.trace(rho @ u)))


def readout_weights(status, rho, n, prm):
    """z-product for every subset from a status-labelled unnormalised rho."""
    a = (1 - 2 * prm.readout_flip) * (1 - prm.s_rloss())
    out = {}
    for sub in subsets(n):
        if any(status[q] == L for q in sub):
            out[sub] = 0.0
            continue
        live = [q for q in sub if status[q] == Q]
        nk = sum(1 for q in sub if status[q] == K)
        out[sub] = (a ** len(live)) * ((1 - 2 * prm.p_one) ** nk) * zexp(rho, live, n)
    return out


def _start(n):
    rho = np.zeros((2 ** n, 2 ** n), complex)
    rho[0, 0] = 1
    return rho


def _accumulate(d, key, rho):
    if key in d:
        d[key] = d[key] + rho
    else:
        d[key] = rho


def history_parked(n, ops, prm: TrackParams):
    """M1: sum over status histories of per-history Clifford maps (dark atom parked in |0>)."""
    leak1, cells, alone = prm.s_leak1(), prm.s_cells(), prm.s_alone()
    pauli = [(nm, p) for nm, p in zip(PAULI2_NAMES, prm.pauli2)]
    br = {(Q,) * n: _start(n)}
    for op in ops:
        new = {}
        for st, rho in br.items():
            if op[0] == "H":
                q = op[1]
                if st[q] == Q:
                    r = conj(rho, full1(H, q, n))
                    _accumulate(new, st, (1 - leak1) * r)
                    s2 = list(st); s2[q] = K
                    _accumulate(new, tuple(s2), leak1 * trace_park(r, q, n))
                else:
                    _accumulate(new, st, rho)
            elif op[0] == "RESET":
                q = op[1]
                if st[q] == L:
                    _accumulate(new, st, rho)
                else:
                    s2 = list(st); s2[q] = Q
                    _accumulate(new, tuple(s2), trace_park(rho, q, n))
            elif op[0] == "CZ":
                a, b = op[1], op[2]
                if st[a] == Q and st[b] == Q:
                    r = conj(rho, fullcz(a, b, n))
                    rp = (1 - sum(p for _, p in pauli)) * r
                    for nm, p in pauli:
                        u = full1(PAULI[nm[0]], a, n) @ full1(PAULI[nm[1]], b, n)
                        rp = rp + p * conj(r, u)
                    _accumulate(new, st, (1 - cells.sum()) * rp)
                    for (sa, sb), c in zip(CELL_STATES, cells):
                        r2 = rp; s2 = list(st)
                        if sa != Q: r2 = trace_park(r2, a, n); s2[a] = sa
                        if sb != Q: r2 = trace_park(r2, b, n); s2[b] = sb
                        _accumulate(new, tuple(s2), c * r2)
                elif st[a] == Q or st[b] == Q:
                    live = a if st[a] == Q else b
                    _accumulate(new, st, (1 - alone.sum()) * rho)
                    for k, pk in zip((K, L), alone):
                        s2 = list(st); s2[live] = k
                        _accumulate(new, tuple(s2), pk * trace_park(rho, live, n))
                else:
                    _accumulate(new, st, rho)
        br = new
    return _collect(br, n, prm)


def _collect(br, n, prm):
    tot = {sub: 0.0 for sub in subsets(n)}
    for st, rho in br.items():
        if isinstance(st[0], tuple):          # (status, m) key
            st = st[0]
        w = readout_weights(st, rho, n, prm)
        for sub in tot:
            tot[sub] += w[sub]
    return tot


def _project(rho, q, m, n):
    pm = np.array([[1, 0], [0, 0]], complex) if m == 0 else np.array([[0, 0], [0, 1]], complex)
    return conj(rho, full1(pm, q, n))


def history_frozen(n, ops, prm: TrackParams, correction="m", h_dark="skip", uncond=False):
    """M2 encoding. A gone atom is Z-collapsed to |m> and stays physical.

    correction: "m" (Z_partner^m after the physical CZ, the lemma), "none", "wrong" (Z^(1-m)),
                "skip" (do not execute the CZ at all).
    h_dark:     "skip" (H on a dark atom not executed) or "apply" (executed physically).
    uncond:     also Z-collapse every live atom after each CZ, the naive shared circuit.
    """
    leak1, cells, alone = prm.s_leak1(), prm.s_cells(), prm.s_alone()
    pauli = [(nm, p) for nm, p in zip(PAULI2_NAMES, prm.pauli2)]
    br = {((Q,) * n, (-1,) * n): _start(n)}

    def go(rho, st, mm, q, new_state, n):
        """atom q leaves: collapse in Z, record m, keep physical."""
        out = []
        for m in (0, 1):
            s2 = list(st); m2 = list(mm); s2[q] = new_state; m2[q] = m
            out.append(((tuple(s2), tuple(m2)), _project(rho, q, m, n)))
        return out

    for op in ops:
        new = {}
        for (st, mm), rho in br.items():
            if op[0] == "H":
                q = op[1]
                if st[q] == Q:
                    r = conj(rho, full1(H, q, n))
                    _accumulate(new, (st, mm), (1 - leak1) * r)
                    for key, r2 in go(r, st, mm, q, K, n):
                        _accumulate(new, key, leak1 * r2)
                elif h_dark == "apply":
                    _accumulate(new, (st, mm), conj(rho, full1(H, q, n)))
                else:
                    _accumulate(new, (st, mm), rho)
            elif op[0] == "RESET":
                q = op[1]
                if st[q] == L:
                    _accumulate(new, (st, mm), rho)      # lost atom stays frozen and lost
                else:
                    s2 = list(st); m2 = list(mm); s2[q] = Q; m2[q] = -1
                    _accumulate(new, (tuple(s2), tuple(m2)), trace_park(rho, q, n))
            elif op[0] == "CZ":
                a, b = op[1], op[2]
                if st[a] == Q and st[b] == Q:
                    r = conj(rho, fullcz(a, b, n))
                    rp = (1 - sum(p for _, p in pauli)) * r
                    for nm, p in pauli:
                        u = full1(PAULI[nm[0]], a, n) @ full1(PAULI[nm[1]], b, n)
                        rp = rp + p * conj(r, u)
                    stay = (1 - cells.sum()) * rp
                    if uncond:
                        for q in (a, b):
                            stay = 0.5 * (stay + conj(stay, full1(Z, q, n)))
                    _accumulate(new, (st, mm), stay)
                    for (sa, sb), c in zip(CELL_STATES, cells):
                        parts = [((st, mm), rp)]
                        for q, sq in ((a, sa), (b, sb)):
                            if sq != Q:
                                nxt = []
                                for (s_, m_), r_ in parts:
                                    nxt += go(r_, s_, m_, q, sq, n)
                                parts = nxt
                        for key, r2 in parts:
                            _accumulate(new, key, c * r2)
                elif st[a] == Q or st[b] == Q:
                    live, dark = (a, b) if st[a] == Q else (b, a)
                    r = rho
                    if correction != "skip":
                        r = conj(r, fullcz(a, b, n))
                        m = mm[dark]
                        if correction == "m" and m == 1:
                            r = conj(r, full1(Z, live, n))
                        elif correction == "wrong" and m == 0:
                            r = conj(r, full1(Z, live, n))
                    _accumulate(new, (st, mm), (1 - alone.sum()) * r)
                    for k, pk in zip((K, L), alone):
                        for key, r2 in go(r, st, mm, live, k, n):
                            _accumulate(new, key, pk * r2)
                else:
                    _accumulate(new, (st, mm), rho)    # both dark: a phase only
        br = new
    return _collect(br, n, prm)


# ---------------------------------------------------------------- M2 lemma on states
def rand_state(dim, rng):
    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return v / np.linalg.norm(v)


def ket(m):
    v = np.zeros(2, complex); v[m] = 1; return v


# ---------------------------------------------------------------- stabilizer-coset test
def pauli_from_bits(x, z):
    n = len(x)
    m = np.array([[1.0 + 0j]])
    ph = 1
    for i in range(n):
        op = I2
        if x[i] and z[i]: op = Y
        elif x[i]: op = X
        elif z[i]: op = Z
        m = np.kron(m, op)
    return m


def _symp(u, v, n):
    return (bin((u >> n) & ((1 << n) - 1) & v & ((1 << n) - 1)).count("1")
            + bin(u & ((1 << n) - 1) & (v >> n)).count("1")) % 2


def isotropic_subspaces(n):
    """All isotropic subspaces of F_2^{2n}, as lists of basis vectors (x bits low n, z bits high n)."""
    vecs = range(1, 4 ** n)
    seen = {frozenset([0]): []}
    frontier = [(frozenset([0]), [])]
    while frontier:
        nxt = []
        for elems, basis in frontier:
            for v in vecs:
                if v in elems or any(_symp(v, b, n) for b in basis):
                    continue
                e2 = frozenset(list(elems) + [e ^ v for e in elems])
                if e2 not in seen:
                    seen[e2] = basis + [v]
                    nxt.append((e2, basis + [v]))
        frontier = nxt
    return list(seen.values())


def _op_from_vec(v, n):
    x = [(v >> i) & 1 for i in range(n)]
    z = [(v >> (n + i)) & 1 for i in range(n)]
    return pauli_from_bits(x, z)


def coset_residual(rho, n, subspaces=None):
    """min over isotropic stabilizer groups S of the distance of rho from
    span{Pi_{S,s}} (sum_s c_s Pi_{S,s}/tr), the form of any Pauli-translate mixture of a
    stabilizer state. 0 (to rounding) means rho has that form."""
    subspaces = subspaces or isotropic_subspaces(n)
    best = (np.inf, None)
    dim = 2 ** n
    for basis in subspaces:
        if len(basis) == 0:
            # S trivial: rho must be maximally mixed
            res = np.linalg.norm(rho - np.trace(rho) * np.eye(dim) / dim)
        else:
            gens = [_op_from_vec(v, n) for v in basis]
            res2 = 0.0
            blocks = np.zeros_like(rho)
            for s in itertools.product([1, -1], repeat=len(gens)):
                Pi = np.eye(dim, dtype=complex)
                for sg, g in zip(s, gens):
                    Pi = Pi @ (np.eye(dim) + sg * g) / 2
                blk = Pi @ rho @ Pi
                t = np.trace(Pi).real
                blocks = blocks + blk
                res2 += np.linalg.norm(blk - np.trace(blk) / t * Pi) ** 2
            res = np.sqrt(res2 + np.linalg.norm(rho - blocks) ** 2)
        if res < best[0]:
            best = (res, basis)
    return best
