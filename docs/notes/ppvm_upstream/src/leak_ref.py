"""Per-shot reference of the brief's section 3 `track` semantics.

One Stim TableauSimulator per shot plus classical bookkeeping, mirroring `_Leaks`:
  state[q] in {Q, K (leaked), L (lost)}
  leak/loss : the atom is measured in Z and discarded (collapse, partners dephase);
              gates skip it afterwards
  reset     : K -> repumped to |0>; L stays lost; Q -> |0>
  readout   : Q -> readout loss (LOST), else Z measure with flip;
              K -> Bernoulli(p_one), never LOST; L -> LOST
  CZ        : both Q -> CZ, then Pauli2 error, then one of the 8 joint cells;
              one gone, other Q -> skipped, partner leaks/lost with p_out_alone, no Pauli;
              both gone -> nothing
"""
import numpy as np
import stim
from .leak_model import TrackParams, subsets, PAULI2_NAMES

Q, K, L = 0, 1, 2
_CELL_STATES = [(Q, K), (Q, L), (K, Q), (K, K), (K, L), (L, Q), (L, K), (L, L)]


def _gone(sim, st, q, new):
    """Atom q leaves the qubit space: collapse it (measurement, outcome discarded)."""
    sim.measure(q)
    st[q] = new


def _pauli(sim, ch, q):
    if ch == "X": sim.x(q)
    elif ch == "Y": sim.y(q)
    elif ch == "Z": sim.z(q)


def run_shot(n, ops, prm: TrackParams, rng):
    """Returns array s of length n with s=+1/-1 for reads 0/1 and 0 for LOST, and the
    per-atom outcome codes (0, 1, 2=LOST)."""
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    st = [Q] * n
    leak1, cells, alone = prm.s_leak1(), prm.s_cells(), prm.s_alone()
    cum_cells = np.cumsum(cells)
    p2cum = np.cumsum(prm.pauli2)
    for op in ops:
        if op[0] == "H":
            q = op[1]
            if st[q] == Q:
                sim.h(q)
                if rng.random() < leak1:
                    _gone(sim, st, q, K)
        elif op[0] == "RESET":
            q = op[1]
            if st[q] != L:
                sim.reset(q)
                st[q] = Q
        elif op[0] == "CZ":
            a, b = op[1], op[2]
            if st[a] == Q and st[b] == Q:
                sim.cz(a, b)
                u = rng.random()
                if u < p2cum[-1]:
                    name = PAULI2_NAMES[int(np.searchsorted(p2cum, u, side="right"))]
                    _pauli(sim, name[0], a); _pauli(sim, name[1], b)
                u = rng.random()
                if u < cum_cells[-1]:
                    sa, sb = _CELL_STATES[int(np.searchsorted(cum_cells, u, side="right"))]
                    if sa != Q: _gone(sim, st, a, sa)
                    if sb != Q: _gone(sim, st, b, sb)
            elif st[a] == Q or st[b] == Q:
                live = a if st[a] == Q else b
                u = rng.random()
                if u < alone[0]:
                    _gone(sim, st, live, K)
                elif u < alone.sum():
                    _gone(sim, st, live, L)
        else:
            raise ValueError(op)
    s = np.zeros(n)
    code = np.full(n, 2)
    for q in range(n):
        if st[q] == Q:
            if rng.random() < prm.s_rloss():
                continue
            m = int(sim.measure(q))
            if rng.random() < prm.readout_flip:
                m ^= 1
            code[q] = m; s[q] = 1 - 2 * m
        elif st[q] == K:
            m = int(rng.random() < prm.p_one)
            code[q] = m; s[q] = 1 - 2 * m
    return s, code


def estimate(n, ops, prm, shots, seed):
    """Z-product expectations over all non-empty subsets, with standard errors."""
    rng = np.random.default_rng(seed)
    S = np.empty((shots, n))
    for i in range(shots):
        S[i] = run_shot(n, ops, prm, rng)[0]
    out = {}
    for sub in subsets(n):
        x = S[:, list(sub)].prod(axis=1)
        out[sub] = (x.mean(), x.std(ddof=1) / np.sqrt(shots))
    return out
