# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Independent density-matrix reference for NativeProgram dicts with Pauli, loss and leakage noise.

No PPVM import. Each atom is a qutrit |0>,|1>,|L> (L = lost), or, when the program has leakage channels, a ququart
with a fourth level |K> (leaked). Conventions, written from the PPVM spec (ppvm_target.md) and the NoiseChannel
contract, not from PPVM source:
  * ideal gates act on {|0>,|1>} and as identity on |L> and |K>; a CZ with a lost or leaked partner does nothing to the
    other atom;
  * rx/ry/rz(theta) = exp(-i theta P/2); r(phi, theta) = exp(-i theta (cos phi X + sin phi Y)/2);
  * reset: the qubit levels go to |0>, a leaked atom is repumped to |0> (or stays leaked with `repump=False`, which is
    what a Stim-text R does in PPVM), a lost atom stays lost;
  * pauli1 p=[px,py,pz]; pauli2 p = 15 probabilities in the order IX,IY,IZ,XI,XX,...,ZZ (first letter = first target);
  * loss p=[p]: |0>,|1>,|K> -> |L> with probability p; correlated_loss p=[p0,p1,p2] (both present: both lost p0,
    exactly the first lost p1, exactly the second lost p1; one already lost or leaked: the other lost with p2);
  * leak p=[p, p_one]: |0>,|1> -> |K> with probability p; correlated_leak_loss p = 8 joint cells qk ql kq kk kl lq lk ll
    (both in the qubit), 2 cells [k, l] (partner already gone), p_one;
  * readout_flip p=[p01, p10]: X on the qubit subspace before the Z measurement, with probability p01 from |0> and p10
    from |1> (equal: an X error);
  * an observable Z_S is the expectation of prod_{i in S} Z_i restricted to the no-atom-lost sector, where a leaked
    atom reads 1 with p_one (Z = 1 - 2 p_one), so S=[] is the probability that no atom is lost (the quantity
    LossyPauliSum.overlap_with_zero returns when there is no leakage).
"""
from __future__ import annotations

import copy
import itertools
import numpy as np

I2 = np.eye(2)
X2 = np.array([[0, 1], [1, 0]], complex)
Y2 = np.array([[0, -1j], [1j, 0]])
Z2 = np.diag([1.0, -1.0]).astype(complex)
PAULI = {"I": I2.astype(complex), "X": X2, "Y": Y2, "Z": Z2}
KEYS2 = ["".join(k) for k in itertools.product("IXYZ", repeat=2)][1:]      # IX, IY, IZ, XI, ... ZZ


Q, L, K, K1 = [0, 1], 2, 3, 4   # qubit levels, lost, leaked (K1: leaked and pinned to 1, only in `pinned` mode, where K is pinned to 0)


def lift(u, d=3):
    """2x2 qubit-subspace operator -> d x d operator, identity on |L> (and |K>)."""
    m = np.eye(d, dtype=complex)
    m[:2, :2] = u
    return m


def rot(axis_vec, theta):
    h = axis_vec[0] * X2 + axis_vec[1] * Y2 + axis_vec[2] * Z2
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * h


def _move(src, dst, d):
    m = np.zeros((d, d), complex)
    m[dst, src] = 1
    return m


def _proj(levels, d):
    m = np.zeros((d, d), complex)
    for j in levels:
        m[j, j] = 1
    return m


class DM:
    def __init__(self, n, leakage=False, pauli2_gone="marginal", dark_pauli=None, pinned=False):
        """`pinned=True` (needs leakage) splits the leaked level in two, pinned to 0 and to 1, with the bit drawn when the
        atom leaks, so a leaked atom read twice gives the same bit twice (what PPVM does). The default draws the bit at
        every readout (the Python runner)."""
        self.leakage, self.pinned = leakage, pinned and leakage
        self.KS = [K, K1] if self.pinned else [K]
        self.n, self.d = n, (3 + len(self.KS)) if leakage else 3
        self.pauli2_gone, self.dark_pauli = pauli2_gone, dark_pauli
        self.rho = np.zeros((self.d,) * (2 * n), complex)
        self.rho[(0,) * (2 * n)] = 1.0
        self.p_one = None

    def kraus(self, ks, targets):
        """rho -> sum_k K rho K^dagger, K a (d^k x d^k) matrix acting on `targets`."""
        n, k, d = self.n, len(targets), self.d
        out = np.zeros_like(self.rho)
        for K_ in ks:
            Kt = K_.reshape((d,) * (2 * k))
            r = np.tensordot(Kt, self.rho, axes=(list(range(k, 2 * k)), list(targets)))
            r = np.moveaxis(r, list(range(k)), list(targets))
            r = np.tensordot(r, Kt.conj(), axes=([n + t for t in targets], list(range(k, 2 * k))))
            r = np.moveaxis(r, list(range(-k, 0)), [n + t for t in targets])
            out += r
        self.rho = out

    # ---- ideal ops
    def u1(self, u, a):
        self.kraus([lift(u, self.d)], [a])

    def cz(self, a, b):
        dg = np.ones((self.d, self.d), complex)
        dg[1, 1] = -1
        self.kraus([np.diag(dg.reshape(-1))], [a, b])

    # ---- noise
    def pauli1(self, p, a):
        d = self.d
        ks = [np.sqrt(max(1 - sum(p), 0)) * np.eye(d, dtype=complex)] + [np.sqrt(q) * lift(PAULI[s], d) for q, s in zip(p, "XYZ") if q > 0]
        self.kraus(ks, [a])

    def pauli2(self, p, a, b):
        """`pauli2_gone="marginal"` (default): when one atom is lost or leaked the other still gets its part of the Pauli
        error, as the runners do (a gate on a gone atom is skipped). `"skip"`: the whole channel is skipped unless both
        atoms are in the qubit, which is what PPVM's own two-qubit Pauli channel does. `"dark"`: with one atom gone the
        live atom gets the single-atom Pauli error `dark_pauli` = [px, py, pz] (the Lindblad model of a CZ whose partner is
        dark, `twirl.cz_partner_channel`), whatever the pair's own distribution says."""
        d = self.d
        ks = [np.sqrt(max(1 - sum(p), 0)) * np.eye(d * d, dtype=complex)]
        for q, key in zip(p, KEYS2):
            if q > 0:
                ks.append(np.sqrt(q) * np.kron(lift(PAULI[key[0]], d), lift(PAULI[key[1]], d)))
        if self.pauli2_gone == "dark":
            pq, pg = _proj(Q, d), _proj([j for j in range(d) if j not in Q], d)
            both = np.kron(pq, pq)
            ks = [np.sqrt(max(1 - sum(p), 0)) * both] + [k @ both for k in ks[1:]]
            px, py, pz = self.dark_pauli
            single = [np.sqrt(max(1 - px - py - pz, 0)) * pq] + [np.sqrt(q) * lift(PAULI[c], d) @ pq for q, c in zip((px, py, pz), "XYZ")]
            ks += [np.kron(k, pg) for k in single] + [np.kron(pg, k) for k in single] + [np.kron(pg, pg)]
        elif self.pauli2_gone == "skip":
            pq = _proj(Q, d)
            both = np.kron(pq, pq)
            ks = [np.sqrt(max(1 - sum(p), 0)) * both + (np.eye(d * d) - both)] + [k @ both for k in ks[1:]]
        self.kraus(ks, [a, b])

    def _present(self):
        """Levels that a loss can act on: the qubit, and a leaked atom."""
        return Q + (self.KS if self.leakage else [])

    def loss(self, p, a):
        d = self.d
        k0 = _proj([L], d) + np.sqrt(1 - p) * _proj(self._present(), d)
        self.kraus([k0] + [np.sqrt(p) * _move(j, L, d) for j in self._present()], [a])

    def correlated_loss(self, p, a, b):
        """PPVM `correlated_loss_channel` (ppvm_target.md): with both atoms in the qubit, both are lost with p0 and each
        named atom alone with p1; with one atom already lost or leaked, the other is lost with p2; a leaked atom itself
        is not lost by it. One Kraus set over the loss sectors (complete: the sector projectors sum to the identity)."""
        p0, p1, p2 = p
        d = self.d
        alive, gone = _proj(Q, d), _proj([j for j in range(d) if j not in Q], d)
        lose = [_move(0, L, d), _move(1, L, d)]
        ks = [np.sqrt(max(1 - p0 - 2 * p1, 0.0)) * np.kron(alive, alive)]
        ks += [np.sqrt(p0) * np.kron(la, lb) for la in lose for lb in lose]
        ks += [np.sqrt(p1) * np.kron(la, alive) for la in lose] + [np.sqrt(p1) * np.kron(alive, lb) for lb in lose]
        ks += [np.sqrt(1 - p2) * np.kron(gone, alive)] + [np.sqrt(p2) * np.kron(gone, lb) for lb in lose]
        ks += [np.sqrt(1 - p2) * np.kron(alive, gone)] + [np.sqrt(p2) * np.kron(la, gone) for la in lose]
        ks += [np.kron(gone, gone)]
        self.kraus(ks, [a, b])

    def _set_p_one(self, p_one):
        if self.p_one is not None and abs(self.p_one - p_one) > 1e-15:
            raise ValueError("reference needs one p_one for all leakage channels")
        self.p_one = p_one

    def leak(self, p, p_one, a):
        self._set_p_one(p_one)
        d = self.d
        k0 = _proj([L, *self.KS], d) + np.sqrt(1 - p) * _proj(Q, d)
        self.kraus([k0] + [w * _move(j, k, d) for j in Q for w, k in self._leak_moves(p, p_one)], [a])

    def _leak_moves(self, p, p_one):
        """(amplitude, leaked level) pairs of a leak with probability p."""
        if self.pinned:
            return [(np.sqrt(p * (1 - p_one)), K), (np.sqrt(p * p_one), K1)]
        return [(np.sqrt(p), K)]

    def correlated_leak_loss(self, p, a, b):
        """Joint departure of a CZ pair: cells qk ql kq kk kl lq lk ll with both atoms in the qubit, [k, l] for the
        atom whose partner is already gone, p_one last. With 17 entries, the last 6 are `p_depart_shape` (see
        `_correlated_leak_loss_state_dependent`)."""
        self._set_p_one(p[10])
        n = len(p)
        if n in (14, 20):                                   # p[n - 3:] is `p_lone_pauli`: the live atom's Pauli error when its partner is gone
            self._lone_pauli(p[n - 3:], a, b)
        if n in (17, 20):
            return self._correlated_leak_loss_state_dependent(p, a, b)
        d = self.d
        alive, gone = _proj(Q, d), _proj([L, *self.KS], d)
        to = {0: [alive], 1: [w * _move(j, k, d) for j in (0, 1) for w, k in self._leak_moves(1.0, p[10])],
              2: [_move(0, L, d), _move(1, L, d)]}
        cells = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        ks = [np.sqrt(max(1 - sum(p[:8]), 0.0)) * np.kron(alive, alive)]
        ks += [np.sqrt(q) * np.kron(ma, mb) for (ca, cb), q in zip(cells, p[:8]) for ma in to[ca] for mb in to[cb]]
        stay = np.sqrt(max(1 - p[8] - p[9], 0.0))
        for first in (True, False):
            pair = lambda g, m: np.kron(g, m) if first else np.kron(m, g)
            ks += [stay * pair(gone, alive)]
            ks += [np.sqrt(p[8 + c - 1]) * pair(gone, m) for c in (1, 2) for m in to[c]]
        ks += [np.kron(gone, gone)]
        self.kraus(ks, [a, b])

    def superop(self, M, a, b):
        """Apply a superoperator on the pair (a, b): `M` is (d^4, d^4) and maps the row-major flattening of the pair operator
        |i_a i_b><j_a j_b| (index ((i_a * d + i_b) * d + j_a) * d + j_b) to the same layout. Used for an untwirled gate map."""
        n, d = self.n, self.d
        rho = np.moveaxis(self.rho, [a, b, n + a, n + b], [0, 1, 2, 3])
        shp = rho.shape
        out = (M @ rho.reshape(d ** 4, -1)).reshape(shp)
        self.rho = np.moveaxis(out, [0, 1, 2, 3], [a, b, n + a, n + b])

    def reset(self, a, repump=True):
        d = self.d
        ks = [_move(0, 0, d), _move(1, 0, d), _proj([L], d)]
        if self.leakage:
            ks += [_move(k, 0, d) for k in self.KS] if repump else [_proj(self.KS, d)]
        self.kraus(ks, [a])

    def _lone_pauli(self, p3, a, b):
        """Pauli error [px, py, pz] on the live atom of a pair whose other atom is lost or leaked, before the pair's departures;
        nothing when both atoms are in the qubit or both are gone."""
        d = self.d
        alive, gone = _proj(Q, d), _proj([L, *self.KS], d)
        single = [np.sqrt(max(1.0 - sum(p3), 0.0)) * alive] + [np.sqrt(q) * lift(PAULI[c], d) @ alive for q, c in zip(p3, "XYZ")]
        ks = [np.kron(alive, alive) + np.kron(gone, gone)]
        ks += [np.kron(k, gone) for k in single] + [np.kron(gone, k) for k in single]
        self.kraus(ks, [a, b])

    def _correlated_leak_loss_state_dependent(self, p, a, b):
        """The same channel with departure probabilities that depend on the qubit state. With the shape w (p[11:17]) the
        probability of a departure from the pair input |ij> is scaled by s = w / mean(w): atom a by w[2i + j], atom b by w[2j + i],
        a lone atom in |i> by w[4 + i] over the mean of the two (a cell in which both depart gets the product). Departures are Z-diagonal:
        each (input, cell) is its own Kraus operator, so a departure collapses the pair in Z, and the no-event operator is one
        diagonal operator that damps the states differently (the survivors' tilt)."""
        d, q = self.d, (0, 1)
        w = np.array(p[11:17], float)
        s2, s1 = w[:4] / w[:4].mean(), w[4:] / w[4:].mean()
        p_one = p[10]
        fates = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        proj = lambda i: _proj([i], d)

        def out(f, i):
            """(amplitude, operator) pairs for an atom with fate f from the qubit state i."""
            if f == 0:
                return [(1.0, proj(i))]
            if f == 1:
                return [(amp, _move(i, k, d)) for amp, k in self._leak_moves(1.0, p_one)]
            return [(1.0, _move(i, L, d))]

        gone = _proj([L, *self.KS], d)
        ks = []
        diag = np.zeros((d * d, d * d), complex)
        for i, j in itertools.product(q, repeat=2):                     # the no-event operator: one diagonal operator
            total = sum(c * (s2[2 * i + j] if fa else 1.0) * (s2[2 * j + i] if fb else 1.0) for (fa, fb), c in zip(fates, p[:8]))
            diag += np.sqrt(max(1.0 - total, 0.0)) * np.kron(proj(i), proj(j))
        ks.append(diag)
        for (fa, fb), c in zip(fates, p[:8]):
            if fa and fb:                                               # both leave: each input state is its own operator
                for i, j in itertools.product(q, repeat=2):
                    wgt = c * s2[2 * i + j] * s2[2 * j + i]
                    ks += [np.sqrt(wgt) * aa * bb * np.kron(A, B) for aa, A in out(fa, i) for bb, B in out(fb, j)]
            elif fa:                                                    # a leaves, b stays: one operator per state of a, b keeps its coherence
                for i in q:
                    for aa, A in out(fa, i):
                        ks.append(aa * sum(np.sqrt(c * s2[2 * i + j]) * np.kron(A, proj(j)) for j in q))
            elif fb:
                for j in q:
                    for bb, B in out(fb, j):
                        ks.append(bb * sum(np.sqrt(c * s2[2 * j + i]) * np.kron(proj(i), B) for i in q))
        for first in (True, False):                                     # one atom gone: the other leaves with the alone rates
            stay = np.zeros((d * d, d * d), complex)
            for i in q:
                scale = s1[i]
                pair = (lambda m: np.kron(m, gone)) if first else (lambda m: np.kron(gone, m))
                stay += np.sqrt(max(1.0 - (p[8] + p[9]) * scale, 0.0)) * pair(proj(i))
                for amp, m in out(1, i):
                    ks.append(np.sqrt(p[8] * scale) * amp * pair(m))
                ks.append(np.sqrt(p[9] * scale) * pair(_move(i, L, d)))
            ks.append(stay)
        ks.append(np.kron(gone, gone))
        self.kraus(ks, [a, b])

    def lost_probability(self, a) -> float:
        """Probability that atom a is lost: the diagonal weight with atom a in |L>."""
        D = self.d ** self.n
        diag = np.real(np.diagonal(self.rho.reshape(D, D))).reshape((self.d,) * self.n)
        return float(np.take(diag, L, axis=a).sum())

    def readout_flip(self, p01, p10, a):
        d = self.d
        if p01 == p10:
            ks = [np.sqrt(1 - p01) * np.eye(d, dtype=complex), np.sqrt(p01) * lift(X2, d)]
        else:                                   # state-dependent: Z-diagonal, so it also dephases the atom it is about to measure
            other = [lv for lv in range(d) if lv not in Q]
            ks = [np.sqrt(1 - p01) * _proj([0], d) + np.sqrt(1 - p10) * _proj([1], d) + _proj(other, d),
                  np.sqrt(p01) * _move(0, 1, d), np.sqrt(p10) * _move(1, 0, d)]
        self.kraus(ks, [a])

    # ---- readout
    def expectation(self, S):
        """<prod_{i in S} Z_i> over the no-atom-lost sector; a leaked atom reads 1 with p_one."""
        D = self.d ** self.n
        p = np.real(self.rho.reshape(D, D).diagonal()).reshape((self.d,) * self.n)
        zk = 1 - 2 * (self.p_one or 0.0)
        w = np.ones((self.d,) * self.n)
        for ax in range(self.n):
            vec = [1.0, -1.0 if ax in S else 1.0, 0.0] + ([zk if ax in S else 1.0] if self.leakage and not self.pinned else [])
            shape = [1] * self.n
            shape[ax] = self.d
            w = w * np.array(vec).reshape(shape)
        return float((p * w).sum())

    def fidelity_to_pure(self, psi):
        """<psi|rho|psi> for a qubit-subspace state psi (length 2^n)."""
        n = self.n
        idx = np.ix_(*([[0, 1]] * n), *([[0, 1]] * n))
        sub = self.rho[idx].reshape(2 ** n, 2 ** n)
        return float(np.real(psi.conj() @ sub @ psi))


LEAKAGE_KINDS = ("leak", "correlated_leak_loss")


def _ideal(dm: DM, op: dict, repump: bool):
    name, tg, prm = op["name"], op["targets"], op.get("params") or []
    if name in ("rx", "ry", "rz"):
        v = {"rx": (1, 0, 0), "ry": (0, 1, 0), "rz": (0, 0, 1)}[name]
        for a in tg:
            dm.u1(rot(v, prm[0]), a)
    elif name in ("r", "global_r"):
        th, phi = prm[0], (prm[1] if len(prm) > 1 else 0.0)
        for a in tg:
            dm.u1(rot((np.cos(phi), np.sin(phi), 0), th), a)
    elif name == "cz":
        dm.cz(*tg)
    elif name == "reset":
        for a in tg:
            dm.reset(a, repump)
    elif name == "superop":
        dm.superop(op["superop"], *tg)
    elif name not in ("idle", "move", "measure"):
        raise ValueError(f"reference does not model op {name}")


def _noise(dm: DM, ch: dict):
    k, t, p = ch["kind"], ch["targets"], ch["p"]
    if k == "pauli1":
        dm.pauli1(p, t[0])
    elif k == "pauli2":
        dm.pauli2(p, *t)
    elif k == "loss":
        dm.loss(p[0], t[0])
    elif k == "correlated_loss":
        dm.correlated_loss(p, *t)
    elif k == "leak":
        dm.leak(p[0], p[1], t[0])
    elif k == "correlated_leak_loss":
        dm.correlated_leak_loss(p, *t)
    elif k == "readout_flip":
        dm.readout_flip(p[0], p[1], t[0])
    else:
        raise ValueError(f"reference does not model channel {k}")


def _new(program: dict, pauli2_gone: str, dark_pauli, pinned=False) -> DM:
    return DM(program["n_atoms"], pauli2_gone=pauli2_gone, dark_pauli=dark_pauli, pinned=pinned,
              leakage=any(ch["kind"] in LEAKAGE_KINDS for op in program["ops"] for ch in op["noise"]) or any(op["name"] == "superop" for op in program["ops"]))


def _ordered(program: dict) -> list:
    return sorted(program["ops"], key=lambda o: (o["start_us"], o["op_id"]))


def run_program(program: dict, repump: bool = True, pauli2_gone: str = "marginal", dark_pauli=None) -> DM:
    """Execute a NativeProgram dict (ops sorted by start time, noise after each ideal op, before a measurement).
    `repump=False` makes a reset leave a leaked atom leaked; `pauli2_gone` as in `DM.pauli2`. Measurements do not
    collapse here (see `run_branching`)."""
    dm = _new(program, pauli2_gone, dark_pauli)
    for op in _ordered(program):
        _ideal(dm, op, repump)
        for ch in op["noise"]:
            _noise(dm, ch)
    return dm


def run_branching(program: dict, repump: bool = True, pauli2_gone: str = "marginal", dark_pauli=None, pinned: bool = False) -> dict:
    """The exact distribution of the measurement record: {(r_1, ..., r_m): probability}, r in 0, 1, 2 (2 = lost), in
    time order. Each measurement splits every branch into its outcomes: the qubit levels collapse to |0> or |1>, a lost
    atom gives 2, and a leaked atom stays leaked and reads 1 with `p_one` (a fresh draw at every readout, as the Python
    runner does). The op's noise (loss, readout flip) acts before the measurement, as in the lowering. Mid-circuit
    outcomes feed nothing back into the circuit. `pinned=True` pins a leaked atom's bit at the leak (see `DM`)."""
    branches = [((), _new(program, pauli2_gone, dark_pauli, pinned))]
    for op in _ordered(program):
        if op["name"] == "measure":
            for ch in op["noise"]:
                for _, dm in branches:
                    _noise(dm, ch)
            for a in op["targets"]:
                nxt = []
                for rec, dm in branches:
                    d, p1 = dm.d, (dm.p_one or 0.0)
                    if dm.pinned:
                        kraus = {0: [_move(0, 0, d), _proj([K], d)], 1: [_move(1, 1, d), _proj([K1], d)], 2: [_proj([L], d)]}
                    else:
                        kraus = {0: [_move(0, 0, d)] + ([np.sqrt(1 - p1) * _proj([K], d)] if dm.leakage else []),
                                 1: [_move(1, 1, d)] + ([np.sqrt(p1) * _proj([K], d)] if dm.leakage else []),
                                 2: [_proj([L], d)]}
                    for outcome, ks in kraus.items():
                        b = copy.copy(dm)
                        b.rho = dm.rho.copy()
                        b.kraus(ks, [a])
                        if np.real(np.trace(b.rho.reshape(d ** b.n, d ** b.n))) > 1e-15:
                            nxt.append((rec + (outcome,), b))
                branches = nxt
        else:
            for _, dm in branches:
                _ideal(dm, op, repump)
                for ch in op["noise"]:
                    _noise(dm, ch)
    return {rec: float(np.real(np.trace(dm.rho.reshape(dm.d ** dm.n, dm.d ** dm.n)))) for rec, dm in branches}
