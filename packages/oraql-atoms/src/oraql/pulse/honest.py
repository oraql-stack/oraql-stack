# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Honest and accurate PPVM records (Setiawan et al., arXiv 2311.09305, Sec. 4.2, Eqs. 13 and 14).

For a pure input psi of a gate with ideal unitary U, phi = U psi is the ideal output and D(psi) = 1 - <phi| Lambda(psi) |phi> its
infidelity (an atom that leaves the qubit counts as an error). A record Lambda' (the Pauli and departure channels PPVM runs) is
* honest when D'(psi) >= D(psi) for every pure psi: it never claims a better gate than the actual channel Lambda, input by input;
* accurate when, among honest records, it is the one closest to Lambda: here the record minimising the Haar average of
  1 - sqrt F(Lambda(psi), Lambda'(psi)) (root fidelity, whose complement is convex in Lambda'; the paper's 1 - F is not convex).

`fit` solves that problem for one channel. The record's Pauli probabilities are the variables (the problem is convex in them for fixed
departures), and the departures are the record's own (twirled) ones times one factor `lam`, searched outside. "Every pure input" is a
semi-infinite constraint; it is met by cutting planes: start from the stabilizer and Bell states, find the most violated pure input by
multi-start local search, add it, repeat until no input violates honesty by more than `FIT_TOL` (a record counts as honest within `TOL`). The record semantics (`pauli_channel`,
`dep_single`, `dep_alone`, `dep_pair`) are those of the CalibrationRecord contract as `oraql.native.noise_for` emits them; the tests check
them against the density-matrix reference of `oraql.backend`.

Also here: the status-space superoperator of the CZ pulse (`status_superop`), the calibration of a protocol on the noisy pulse
(`calibration_offset`: physics, the actual channel, not an approximation) and `diamond_lb`.
Status space, as in the density-matrix reference: per atom levels 0, 1 (qubit), 2 (lost), 3 (leaked); a pair operator in row-major
layout, index ((i_a * 4 + i_b) * 4 + j_a) * 4 + j_b.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from oraql.contracts import idle as IDLE
from oraql.pulse import twirl as T

NL = T.NL
D4 = 4                                                    # density-matrix levels: |0>, |1>, lost, leaked
SECTOR = {0: "Q", 1: "Q", 2: "L", 3: "K"}
MODEL_LEVEL = {0: 0, 1: 1, 3: 3}                          # density-matrix level -> model level (dark = level 3)


def level_weights(pr):
    """Where each non-qubit level of the model ends up: leaked (K), lost (L) or back in the qubit (Q). `"q"` splits the
    return to the qubit between |0> and |1> by L1's Rydberg branches `rydberg_branch_to_0` and `_to_1`."""
    f, rf = pr.get("leak_trapped_fraction"), T.rydberg_fate(pr)
    b0, b1 = pr.get("rydberg_branch_to_0"), pr.get("rydberg_branch_to_1")
    return {3: {"K": f, "L": 1 - f}, 2: {"Q": rf[0], "K": rf[1], "L": rf[2]}, 4: {"Q": rf[0], "K": rf[1], "L": rf[2]},
            "q": (b0 / (b0 + b1), b1 / (b0 + b1)) if b0 + b1 > 0 else (0.5, 0.5)}


def _put(D, xa, xb, ya, yb, v):
    D[(xa * D4 + xb), (ya * D4 + yb)] += v


def to_dm_single(out5, w):
    """5x5 one-atom operator -> 4x4 density-matrix operator (levels 0, 1, lost, leaked)."""
    D = np.zeros((D4, D4), complex)
    D[:2, :2] = out5[:2, :2]
    for lv in (2, 3, 4):
        pop = out5[lv, lv]
        for y, wt in w[lv].items():
            if y == "K":
                D[3, 3] += wt * pop
            elif y == "L":
                D[2, 2] += wt * pop
            else:
                D[0, 0] += wt * pop * w["q"][0]
                D[1, 1] += wt * pop * w["q"][1]
    return D


def to_dm_pair(out25, w):
    """25x25 two-atom operator -> 16x16 density-matrix operator, qubit coherences of the atoms that stay kept."""
    D = np.zeros((D4 * D4, D4 * D4), complex)
    O = out25.reshape(NL, NL, NL, NL)                       # [la, lb, la', lb']
    q = (0, 1)
    for la, lb, ma, mb in itertools.product(range(NL), repeat=4):
        v = O[la, lb, ma, mb]
        if v == 0:
            continue
        a_q, b_q = la in q and ma in q, lb in q and mb in q
        if a_q and b_q:
            _put(D, la, lb, ma, mb, v)
        elif a_q and lb == mb and lb not in q:
            for y, wt in w[lb].items():
                if y == "Q":
                    for k in q:
                        _put(D, la, k, ma, k, wt * v * w["q"][k])
                else:
                    _put(D, la, 3 if y == "K" else 2, ma, 3 if y == "K" else 2, wt * v)
        elif b_q and la == ma and la not in q:
            for y, wt in w[la].items():
                if y == "Q":
                    for k in q:
                        _put(D, k, lb, k, mb, wt * v * w["q"][k])
                else:
                    _put(D, 3 if y == "K" else 2, lb, 3 if y == "K" else 2, mb, wt * v)
        elif la == ma and lb == mb and la not in q and lb not in q:
            for ya, wa in w[la].items():
                for yb, wb in w[lb].items():
                    xs_a = [0, 1] if ya == "Q" else [3 if ya == "K" else 2]
                    xs_b = [0, 1] if yb == "Q" else [3 if yb == "K" else 2]
                    sa = w["q"] if ya == "Q" else (1.0,)
                    sb = w["q"] if yb == "Q" else (1.0,)
                    for xa, fa in zip(xs_a, sa):
                        for xb, fb in zip(xs_b, sb):
                            _put(D, xa, xb, xa, xb, wa * wb * v * fa * fb)
    return D


def build_superop(S2, S1, pr):
    """(256, 256) superoperator of the CZ pulse on a pair of density-matrix atoms (levels 0, 1, lost, leaked), all initial statuses."""
    w = level_weights(pr)
    d2 = NL * NL
    M = np.zeros((D4 ** 4, D4 ** 4), complex)
    for ia, ib, ja, jb in itertools.product(range(D4), repeat=4):
        if SECTOR[ia] != SECTOR[ja] or SECTOR[ib] != SECTOR[jb]:
            continue
        if (SECTOR[ia] != "Q" and ia != ja) or (SECTOR[ib] != "Q" and ib != jb):
            continue
        sa, sb = SECTOR[ia], SECTOR[ib]
        if sa != "L" and sb != "L":
            inp = np.zeros((d2, d2), complex)
            inp[MODEL_LEVEL[ia] * NL + MODEL_LEVEL[ib], MODEL_LEVEL[ja] * NL + MODEL_LEVEL[jb]] = 1
            Dm = to_dm_pair(T.unvec(S2 @ T.vec(inp), d2), w)
        elif sa != "L":                                       # b is lost: the one-atom map on a
            inp = np.zeros((NL, NL), complex)
            inp[MODEL_LEVEL[ia], MODEL_LEVEL[ja]] = 1
            single = to_dm_single(T.unvec(S1 @ T.vec(inp), NL), w)
            Dm = np.zeros((D4 * D4, D4 * D4), complex)
            for xa, ya in itertools.product(range(D4), repeat=2):
                _put(Dm, xa, 2, ya, 2, single[xa, ya])
        elif sb != "L":
            inp = np.zeros((NL, NL), complex)
            inp[MODEL_LEVEL[ib], MODEL_LEVEL[jb]] = 1
            single = to_dm_single(T.unvec(S1 @ T.vec(inp), NL), w)
            Dm = np.zeros((D4 * D4, D4 * D4), complex)
            for xb, yb in itertools.product(range(D4), repeat=2):
                _put(Dm, 2, xb, 2, yb, single[xb, yb])
        else:
            Dm = np.zeros((D4 * D4, D4 * D4), complex)
            _put(Dm, 2, 2, 2, 2, 1.0)
        M[:, ((ia * D4 + ib) * D4 + ja) * D4 + jb] = Dm.reshape(-1)
    return M


status_superop = build_superop


# ------------------------------------------------------------------------------------------------- frames and distances
LOST, LEAK = 2, 3
TOL = 1e-10                         # largest violation of honesty (in fidelity) a record may have to count as honest
FIT_TOL = 1e-10                     # what the fit allows at its cuts and its search (the solver's accuracy)
MARGIN = 1e-8                       # the fitted record is then moved this far towards more error, so inputs it never saw stay honest


def _pair(U):
    return np.kron(U, U.conj())                # row-major vec: vec(U rho U^dag) = (U kron U*) vec(rho)


def frame(theta: float) -> np.ndarray:
    """Status superoperator of the calibrated Z rotation Rz(-theta) on each atom (qubit levels only)."""
    u = np.eye(D4, dtype=complex)
    u[0, 0], u[1, 1] = np.exp(0.5j * theta), np.exp(-0.5j * theta)
    return _pair(np.kron(u, u))


def cz_status(target: float = T.CZ_PHASE) -> np.ndarray:
    """Status superoperator of the ideal gate with conditional phase `target` (the protocol's `target_cphase`; pi: the CZ),
    identity on lost and leaked atoms."""
    v = np.ones(D4 * D4, complex)
    v[1 * D4 + 1] = np.exp(1j * target)
    return _pair(np.diag(v))


def qubit_columns(n: int) -> list:
    """Columns of an n-atom status superoperator whose input lies in the qubit levels, in the row-major order of a 2^n x 2^n input."""
    q = [sum(b * D4 ** (n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product(range(2), repeat=n)]
    S = D4 ** n
    return [i * S + j for i in q for j in q]


def diamond_lb(A, B, n: int = 2, restarts: int = 5, seed: int = 0) -> float:
    """Lower bound on half the diamond distance of two n-atom maps on qubit inputs: `A`, `B` are status superoperators ((4^n)^2 square)
    or their qubit columns ((4^n)^2 x 4^n). Maximum of the trace norm of the output difference over pure inputs with a 2^n-level ancilla."""
    S, d = D4 ** n, 2 ** n
    Dm = A - B
    if Dm.shape[1] != d * d:
        Dm = Dm[:, qubit_columns(n)]

    def f(x):
        psi = (x[:d * d] + 1j * x[d * d:]).reshape(d, d)
        psi = psi / np.linalg.norm(psi)
        out = (Dm @ np.einsum("pc,qe->pqce", psi, psi.conj()).reshape(d * d, d * d)).reshape(S, S, d, d)
        rho = out.transpose(0, 2, 1, 3).reshape(S * d, S * d)
        return -np.abs(np.linalg.eigvalsh((rho + rho.conj().T) / 2)).sum()
    rng = np.random.default_rng(seed)
    starts = [np.concatenate([np.eye(d).reshape(-1), np.zeros(d * d)])] + [rng.normal(size=2 * d * d) for _ in range(restarts - 1)]
    return float(max(-minimize(f, x0, method="L-BFGS-B", options=dict(maxiter=200)).fun for x0 in starts) / 2)


def epsilon_diamond(S2, S1, theta, params, target: float = T.CZ_PHASE) -> float:
    """Half the diamond distance of the calibrated pulse (status space) to its ideal gate (`cz_status(target)`)."""
    return diamond_lb(frame(theta) @ status_superop(S2, S1, params), cz_status(target))


# ------------------------------------------------------------------------------------------------- the actual channel: calibration
def conditional_phase_error(S2, target: float = T.CZ_PHASE) -> float:
    """Conditional phase of a (noisy) two-atom map minus `target` (the protocol's `target_cphase`), wrapped to [-pi, pi)."""
    g = T.ideal_cz_phase(S2)[1] - target
    return float((g + math.pi) % (2 * math.pi) - math.pi)


class _Fixed(T.CZProtocol):
    name = "fixed"

    def __init__(self, segs):
        self._segs = [tuple(s) for s in segs]

    def segments(self, omega):
        return list(self._segs)


@functools.lru_cache(maxsize=32)
def calibration_offset(segs, omega, V, pulse_kw, pr, knob, step, target=T.CZ_PHASE, tol=1e-7, max_iter=10) -> float:
    """Value of the `Miscalibrated` parameter `knob` that zeroes the conditional phase error (against `target`) of the noisy
    two-atom map of the segments `segs`, by the secant method from 0 and `step`. `pulse_kw` are the noise switches of the record
    (`twirl._pulse_kw`)."""
    kw = T._pulse_kw(pulse_kw, pr)

    def err(x):
        return conditional_phase_error(T.seg_superop(T.Miscalibrated(_Fixed(segs), **{knob: x}).segments(omega), 2, V, **kw), target)
    x0, x1 = 0.0, step
    f0, f1 = err(x0), err(x1)
    for _ in range(max_iter):
        if abs(f1) < tol:
            return float(x1)
        if f1 == f0:
            break
        x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
        f1 = err(x1)
    if abs(f1) < tol:
        return float(x1)
    raise RuntimeError(f"calibration of {knob} did not converge: conditional phase error {f1:.2e} rad at {x1:.4g}")


# ------------------------------------------------------------------------------------------------- the record's channels (contract semantics)
def _lift(u):
    m = np.eye(D4, dtype=complex)
    m[:2, :2] = u
    return m


def _proj(levels):
    m = np.zeros((D4, D4), complex)
    for j in levels:
        m[j, j] = 1
    return m


def _move(src, dst):
    m = np.zeros((D4, D4), complex)
    m[dst, src] = 1
    return m


def _kraus(rho, ks):
    return sum(k @ rho @ k.conj().T for k in ks)


ALIVE, GONE = _proj((0, 1)), _proj((LOST, LEAK))


def pauli_channel(rho, p, n: int):
    """Pauli channel with probabilities p (4^n, identity first) on the qubit levels of n atoms; an atom that is gone is untouched."""
    ks = []
    for q, Ps in zip(p, itertools.product(T.PAULI, repeat=n)):
        if q > 0:
            k = np.eye(1)
            for P in Ps:
                k = np.kron(k, _lift(P))
            ks.append(math.sqrt(q) * k)
    return _kraus(rho, ks)


def dep_single(rho, p_loss, p_leak):
    """Departures of a one-atom primitive as `noise_for` emits them: a `loss` of p_loss - p_leak, then a `leak` of p_leak."""
    pl = max(p_loss - p_leak, 0.0)
    present = (0, 1, LEAK)
    rho = _kraus(rho, [_proj([LOST]) + math.sqrt(1 - pl) * _proj(present)] + [math.sqrt(pl) * _move(j, LOST) for j in present])
    return _kraus(rho, [_proj([LOST, LEAK]) + math.sqrt(1 - p_leak) * ALIVE] + [math.sqrt(p_leak) * _move(j, LEAK) for j in (0, 1)])


def dep_alone(rho, k, l, shape=None, lone_pauli=None):
    """One live atom of a CZ whose partner is gone: `p_lone_pauli` (if any), then it leaks with k and is lost with l (each scaled by
    w[4 + i] / mean of the two with `p_depart_shape`, for the atom in |i>)."""
    if lone_pauli is not None:
        rho = pauli_channel(rho, [1 - sum(lone_pauli), *lone_pauli], 1)
    s1 = np.ones(2) if shape is None else np.asarray(shape[4:], float) / np.mean(shape[4:])
    stay = _proj([LOST, LEAK]) + sum(math.sqrt(max(1 - (k + l) * s1[i], 0.0)) * _proj([i]) for i in (0, 1))
    return _kraus(rho, [stay] + [math.sqrt(k * s1[i]) * _move(i, LEAK) for i in (0, 1)] + [math.sqrt(l * s1[i]) * _move(i, LOST) for i in (0, 1)])


def dep_pair(rho, cells, shape=None):
    """Joint departures of a CZ pair with both atoms in the qubit (`correlated_leak_loss`): cells qk ql kq kk kl lq lk ll; with
    `p_depart_shape` each cell is scaled per computational input (atom a of |ij> by w[2i + j] / mean, b by w[2j + i] / mean)."""
    fates = T.JOINT
    if shape is None:
        to = {0: [ALIVE], 1: [_move(j, LEAK) for j in (0, 1)], 2: [_move(j, LOST) for j in (0, 1)]}
        ks = [math.sqrt(max(1 - sum(cells), 0.0)) * np.kron(ALIVE, ALIVE) + np.kron(GONE, GONE) + np.kron(ALIVE, GONE) + np.kron(GONE, ALIVE)]
        ks += [math.sqrt(c) * np.kron(ma, mb) for (ca, cb), c in zip(fates, cells) for ma in to[ca] for mb in to[cb]]
        return _kraus(rho, ks)
    w = np.asarray(shape[:4], float)
    s2 = w / w.mean()
    out = lambda f, i: [_proj([i])] if f == 0 else [_move(i, LEAK if f == 1 else LOST)]
    diag = np.kron(GONE, GONE) + np.kron(ALIVE, GONE) + np.kron(GONE, ALIVE)
    ks = []
    for i, j in itertools.product((0, 1), repeat=2):
        total = sum(c * (s2[2 * i + j] if fa else 1.0) * (s2[2 * j + i] if fb else 1.0) for (fa, fb), c in zip(fates, cells))
        diag = diag + math.sqrt(max(1.0 - total, 0.0)) * np.kron(_proj([i]), _proj([j]))
    ks.append(diag)
    for (fa, fb), c in zip(fates, cells):
        if fa and fb:
            for i, j in itertools.product((0, 1), repeat=2):
                ks += [math.sqrt(c * s2[2 * i + j] * s2[2 * j + i]) * np.kron(A, B) for A in out(fa, i) for B in out(fb, j)]
        elif fa:
            for i in (0, 1):
                ks += [sum(math.sqrt(c * s2[2 * i + j]) * np.kron(A, _proj([j])) for j in (0, 1)) for A in out(fa, i)]
        else:
            for j in (0, 1):
                ks += [sum(math.sqrt(c * s2[2 * j + i]) * np.kron(_proj([i]), B) for i in (0, 1)) for B in out(fb, j)]
    return _kraus(rho, ks)


def qmap(fn, n: int) -> np.ndarray:
    """Qubit columns ((4^n)^2 x 4^n) of the status map rho -> fn(rho), from its action on the basis operators of the qubit levels."""
    d, S = 2 ** n, D4 ** n
    q = [sum(b * D4 ** (n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product(range(2), repeat=n)]
    M = np.zeros((S * S, d * d), complex)
    for a, b in itertools.product(range(d), repeat=2):
        rho = np.zeros((S, S), complex)
        rho[q[a], q[b]] = 1
        M[:, a * d + b] = fn(rho).reshape(-1)
    return M


# ------------------------------------------------------------------------------------------------- one channel and its fit
class Channel:
    """One gate as the honesty problem sees it.
    `actual`: list of qubit-column maps (several when the record holds one channel for several physical situations: a lone atom whose
    partner is leaked or lost); `U`: ideal unitary on the qubits (2^n); `dep(lam)`: qubit-column map of the record's departures, scaled by
    `lam`, applied after the Pauli channel; `k0(lam)`: the record's no-event amplitude on the qubit levels (2^n vector; the qubit block of the
    record's output is K0 Pauli(rho) K0); `pauli`: whether the record has a Pauli channel here; `p0`: the twirl's Pauli probabilities;
    `lam_range`: the factors searched."""

    def __init__(self, name, n, actual, U, dep, k0, pauli, p0, lam_range=(0.5, 3.0)):
        self.name, self.n, self.actual, self.U, self.dep, self.k0, self.pauli = name, n, list(actual), U, dep, k0, pauli
        self.p0, self.lam_range = np.asarray(p0, float), lam_range
        self.d, self.S = 2 ** n, D4 ** n
        q = [sum(b * D4 ** (n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product(range(2), repeat=n)]
        self.qidx = q
        self.paulis = [functools.reduce(np.kron, Ps, np.eye(1)) for Ps in itertools.product(T.PAULI, repeat=n)]

    # fidelities to the ideal output
    def f_actual(self, psi):
        """<phi| Lambda(psi) |phi> for every actual map."""
        phi = self.U @ psi
        v = np.outer(psi, psi.conj()).reshape(-1)
        return [np.real(phi.conj() @ (A @ v).reshape(self.S, self.S)[np.ix_(self.qidx, self.qidx)] @ phi) for A in self.actual]

    def a_record(self, psi, lam):
        """Coefficients a_k with <phi| Lambda'(psi) |phi> = sum_k p_k a_k."""
        phi = self.U @ psi
        k0 = self.k0(lam)
        return np.array([abs(phi.conj() @ (k0 * (P @ phi))) ** 2 for P in self.paulis])


def _sectors(n):
    """Index lists of the status sectors (each atom in the qubit, leaked or lost) of an n-atom status operator."""
    per = {"Q": (0, 1), "L": (LOST,), "K": (LEAK,)}
    out = []
    for labs in itertools.product("QLK", repeat=n):
        idx = [sum(b * D4 ** (n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product(*[per[c] for c in labs])]
        out.append(idx)
    return out


def haar(n, m, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(m, 2 ** n)) + 1j * rng.normal(size=(m, 2 ** n))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def stabilizer_states(n):
    one = [np.array(v, complex) / np.linalg.norm(v) for v in ([1, 0], [0, 1], [1, 1], [1, -1], [1, 1j], [1, -1j])]
    out = [functools.reduce(np.kron, vs, np.eye(1)).reshape(-1) for vs in itertools.product(one, repeat=n)]
    if n == 2:
        s = 1 / math.sqrt(2)
        out += [np.array(v, complex) for v in ([s, 0, 0, s], [s, 0, 0, -s], [0, s, s, 0], [0, s, -s, 0])]
    return out


class _Objective:
    """Haar average over samples and actual maps of 1 - sqrt F(Lambda(psi), Lambda'(psi)), Lambda' = dep(lam) o Pauli(p) o U, as a function
    of p for one lam, with its gradient (root fidelity of the block-diagonal outputs, sector by sector)."""

    def __init__(self, ch: Channel, samples, lam):
        S = ch.S
        Dl = ch.dep(lam)
        V = np.stack([np.stack([np.outer(P @ (ch.U @ s), (P @ (ch.U @ s)).conj()).reshape(-1) for s in samples]) for P in ch.paulis])   # [k, s, d*d]
        Y = np.einsum("oi,ksi->kso", Dl, V).reshape(len(ch.paulis), len(samples), S, S)
        self.blocks = []
        for idx in _sectors(ch.n):
            ix = np.ix_(idx, idx)
            Yb = Y[:, :, ix[0], ix[1]]                                                  # [k, s, b, b]
            for A in ch.actual:
                X = np.einsum("oi,si->so", A, np.stack([np.outer(s, s.conj()).reshape(-1) for s in samples])).reshape(len(samples), S, S)[:, ix[0], ix[1]]
                X = (X + np.conj(np.swapaxes(X, 1, 2))) / 2
                ev, vec = np.linalg.eigh(X)
                sX = np.einsum("sij,sj,skj->sik", vec, np.sqrt(np.clip(ev, 0, None)), vec.conj())
                self.blocks.append((sX, Yb))
        self.norm = len(samples) * len(ch.actual)

    def __call__(self, p):
        val, grad = 0.0, np.zeros(len(p))
        for sX, Yb in self.blocks:
            Yp = np.einsum("k,ksij->sij", p, Yb)
            M = sX @ Yp @ sX
            M = (M + np.conj(np.swapaxes(M, 1, 2))) / 2
            ev, vec = np.linalg.eigh(M)
            pos = ev > 1e-14
            r = np.where(pos, np.sqrt(np.where(pos, ev, 1.0)), 0.0)
            val += r.sum()
            inv = np.where(pos, 1 / np.where(pos, r, 1.0), 0.0)
            G = sX @ np.einsum("sij,sj,skj->sik", vec, inv, vec.conj()) @ sX
            grad += 0.5 * np.real(np.einsum("sji,ksij->k", G, Yb))
        return 1.0 - val / self.norm, -grad / self.norm


def _bloch_grid(nt=200, nf=400):
    t, f = np.meshgrid(np.linspace(0, np.pi, nt), np.linspace(0, 2 * np.pi, nf, endpoint=False))
    return np.stack([np.cos(t / 2), np.exp(1j * f) * np.sin(t / 2)], axis=-1).reshape(-1, 2)


def gaps(ch: Channel, p, lam, states) -> np.ndarray:
    """<phi| Lambda'(psi) |phi> - min over the actual maps of <phi| Lambda(psi) |phi>, for an array of pure states (m, 2^n): positive
    where the record is dishonest."""
    states = np.atleast_2d(states)
    phi = states @ ch.U.T
    k0 = ch.k0(lam)
    Pphi = np.einsum("kij,mj->mki", np.array(ch.paulis), phi)
    a = np.abs(np.einsum("mi,mki->mk", phi.conj(), k0[None, None, :] * Pphi)) ** 2
    rho = np.einsum("mi,mj->mij", states, states.conj()).reshape(len(states), -1)
    q = np.ix_(ch.qidx, ch.qidx)
    fa = np.min([np.real(np.einsum("mi,mij,mj->m", phi.conj(), (rho @ A.T).reshape(len(states), ch.S, ch.S)[:, q[0], q[1]], phi)) for A in ch.actual], axis=0)
    return a @ p - fa


def violation(ch: Channel, p, lam, starts=8, seed=1, extra_starts=(), refine=True, top=1):
    """Largest gap over pure psi and where it is. The fitted record touches the actual fidelity at its cuts and can exceed it in narrow
    regions between them, so the search screens densely first: a 200 x 400 Bloch-sphere grid for one qubit, 20000 Haar states and
    small perturbations of the given states for two; then local refinement from the best points and from `starts` random states."""
    d = ch.d
    rng = np.random.default_rng(seed)
    if d == 2:
        pool = _bloch_grid()
    else:
        base = np.atleast_2d(np.array(list(extra_starts))) if len(extra_starts) else np.zeros((0, d))
        pert = (np.repeat(base, 20, axis=0) + 0.05 * (rng.normal(size=(20 * len(base), d)) + 1j * rng.normal(size=(20 * len(base), d)))) if len(base) else base
        pool = np.concatenate([haar(ch.n, 20000, seed), pert]) if len(pert) else haar(ch.n, 20000, seed)
        pool = pool / np.linalg.norm(pool, axis=1, keepdims=True)
    g = gaps(ch, p, lam, pool)
    order = np.argsort(-g)
    if not refine:                            # the dense screen only; `top` > 1 returns the best few points (for several cuts at once)
        return (float(g[order[0]]), pool[order[0]]) if top == 1 else [(float(g[i]), pool[i]) for i in order[:top]]
    x0s = [pool[i] for i in order[:8]] + list(extra_starts)[:4] + (list(haar(ch.n, starts, seed + 2)) if d > 2 else [])

    def v(x):
        psi = x[:d] + 1j * x[d:]
        return -gaps(ch, p, lam, psi / np.linalg.norm(psi))[0]
    best = (float(g.max()), pool[int(np.argmax(g))])
    for s in x0s:
        r = minimize(v, np.concatenate([s.real, s.imag]), method="L-BFGS-B", options=dict(ftol=1e-16, gtol=1e-13, maxiter=100))
        if -r.fun > best[0]:
            psi = r.x[:d] + 1j * r.x[d:]
            best = (-r.fun, psi / np.linalg.norm(psi))
    return best


def _solve(ch: Channel, obj: _Objective, cuts, lam, p_start):
    if not ch.pauli:
        return np.eye(len(ch.paulis))[0]
    A = np.array([ch.a_record(psi, lam) for psi in cuts])
    b = np.array([min(ch.f_actual(psi)) for psi in cuts]) - FIT_TOL / 100
    cons = [dict(type="eq", fun=lambda p: p.sum() - 1, jac=lambda p: np.ones_like(p)),
            dict(type="ineq", fun=lambda p: b - A @ p, jac=lambda p: -A)]
    r = minimize(obj, p_start, jac=True, method="SLSQP", bounds=[(0, 1)] * len(p_start), constraints=cons,
                 options=dict(maxiter=500, ftol=1e-14))
    p = np.clip(r.x, 0, None)
    return p / p.sum()


def fit_at(ch: Channel, lam, samples, cuts, p_start=None, max_rounds=60, screen=None, refine=True):
    """Closest honest Pauli probabilities for one departure factor `lam`: cutting planes until no pure input violates honesty by more
    than FIT_TOL, neither at the local search's maximum nor on the screening states `screen`. Returns (objective, p, cuts, final violation)."""
    obj = _Objective(ch, samples, lam)
    p = ch.p0.copy() if p_start is None else p_start
    cuts = list(cuts)
    screen = [] if screen is None else screen
    for _ in range(max_rounds):
        p = _solve(ch, obj, cuts, lam, p)
        pts = list(cuts) + list(screen)
        g = gaps(ch, p, lam, np.array(pts))
        worst = [pts[i] for i in np.argsort(-g)[:4]]
        found = violation(ch, p, lam, extra_starts=worst, refine=False, top=4)
        if refine:
            found = [violation(ch, p, lam, extra_starts=worst)] + found
        if g.max() > found[0][0]:
            found = [(float(g.max()), pts[int(np.argmax(g))])] + found
        v = max(f[0] for f in found)
        if v <= FIT_TOL:
            break
        if not ch.pauli:                      # nothing to adjust at this lam: it is not honest
            break
        cuts += [psi for gv, psi in found if gv > FIT_TOL]
    return obj(p)[0], p, cuts, v


def fit(ch: Channel, n_samples=192, seed=0):
    """The accurate honest record of `ch`: the departure factor searched in `lam_range` (bounded scalar search of the inner optimum; a lam at
    which no Pauli channel is honest scores 1), the Pauli probabilities by `fit_at`. Returns dict(p, lam, objective, violation)."""
    samples = haar(ch.n, n_samples, seed)
    cache, cuts0, screen = {}, stabilizer_states(ch.n), list(haar(ch.n, 2048 if ch.n == 1 else 1024, seed + 1))

    def score(lam):                           # the search over lam screens densely but does not refine locally
        val, p, cuts, v = fit_at(ch, lam, samples, cuts0, screen=screen, refine=False)
        cache[lam] = (val, p, v, cuts)
        return val if v <= FIT_TOL else 1.0 + v
    lo, hi = ch.lam_range
    if lo == hi:
        score(lo)
    else:
        minimize_scalar(score, bounds=(lo, hi), method="bounded", options=dict(xatol=3e-3))
    lam = min(cache, key=lambda k: (cache[k][2] > FIT_TOL, cache[k][0]))
    val, p, v, cuts = cache[lam]
    val, p, cuts, v = fit_at(ch, lam, samples, cuts, p_start=p, screen=screen, refine=True)    # the chosen lam, with local refinement
    if v > FIT_TOL and not ch.pauli:
        for _ in range(60):                   # no Pauli channel: raise lam until the refined search finds nothing
            lam *= 1 + 1e-3
            val, p, cuts, v = fit_at(ch, lam, samples, cuts, p_start=p, screen=screen, refine=True)
            if v <= FIT_TOL:
                break
    if v > FIT_TOL:
        raise RuntimeError(f"{ch.name}: no honest record found (violation {v:.2e}). The fit is known to fail for a lone atom when the "
                           "record has no p_lone_pauli: build it with lone_atom=True (the default)")
    if ch.pauli:                              # a fraction MARGIN of uniform non-identity Pauli error: every fidelity drops by about MARGIN
        p = (1 - MARGIN) * p + MARGIN * np.r_[0.0, np.full(len(p) - 1, 1.0 / (len(p) - 1))]
    else:                                     # no Pauli channel: the departures carry the margin
        lam = lam + MARGIN / max(1.0 - ch.k0(lam).min() ** 2, 1e-12) * lam
    return dict(p=p, lam=float(lam), objective=float(_Objective(ch, samples, lam)(p)[0]), violation=float(violation(ch, p, lam)[0]))


def gain_baseline(ch: Channel, g_max=1e4):
    """The paper's family: the twirl's error probabilities times one gain g (departures unchanged), the smallest honest g (bisection)."""
    screen = stabilizer_states(ch.n) + list(haar(ch.n, 512, 1))

    def honest(g):
        p = ch.p0.copy()
        p[1:] *= g
        p[0] = 1 - p[1:].sum()
        if p[0] < 0:
            return False, p
        gaps = [p @ ch.a_record(s, 1.0) - min(ch.f_actual(s)) for s in screen]
        return max(gaps) <= TOL and violation(ch, p, 1.0, extra_starts=[screen[int(np.argmax(gaps))]])[0] <= TOL, p
    lo, hi = 1.0, 2.0
    if honest(lo)[0]:
        return dict(g=1.0, p=honest(lo)[1])
    while not honest(hi)[0]:
        lo, hi = hi, hi * 2
        if hi > g_max:
            return dict(g=None, p=None)
    for _ in range(30):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if honest(mid)[0] else (mid, hi)
    return dict(g=hi, p=honest(hi)[1])


def _sym2_basis(d):
    """Orthonormal basis of the symmetric subspace of C^d (x) C^d, as columns (d^2, d(d+1)/2)."""
    cols = []
    for i in range(d):
        for j in range(i, d):
            v = np.zeros(d * d)
            v[i * d + j] += 1.0
            v[j * d + i] += 1.0
            cols.append(v / np.linalg.norm(v))
    return np.array(cols).T


def sym2_forms(ch: Channel, p, lam) -> list:
    """For each actual map A, the Hermitian matrix W_A on Sym^2(C^d) (in the basis `_sym2_basis`) with
    <psi psi| W_A |psi psi> = <phi| A(psi) |phi> - <phi| Lambda'(psi) |phi> = D_record(psi) - D_A(psi) for every unit psi (phi = U psi):
    the honesty gap of the record against A, minus `gaps`. Both fidelities are quadratic in psi psi^dag, so the gap is a quadratic form
    in psi (x) psi; on pure states only the symmetric part counts."""
    d, U = ch.d, ch.U
    q = np.ix_(ch.qidx, ch.qidx)
    k0 = ch.k0(lam)
    rec = np.zeros((d * d, d * d), complex)
    for pk, P in zip(p, ch.paulis):
        B = U.conj().T @ (k0[:, None] * (P @ U))                # phi^dag K0 P phi = psi^dag B psi
        rec += pk * np.kron(B, B.conj().T)                        # (psi^dag B psi)(psi^dag B^dag psi), rows (e,b), columns (a,f)
    Ps = _sym2_basis(d)
    out = []
    for A in ch.actual:
        Aq = A.reshape(ch.S, ch.S, d, d)[q[0], q[1]]              # [c, d', a, b]: output qubit block of A(|a><b|)
        X = np.einsum("ce,cdab,df->ebaf", U.conj(), Aq, U).reshape(d * d, d * d)
        W = Ps.T @ (X - rec) @ Ps
        out.append((W + W.conj().T) / 2)
    return out


def sym2_certificate(ch: Channel, p, lam) -> dict:
    """Global screen of honesty over all pure inputs (review round 2, I:GUAR-01). The gap D_record - D_actual is
    <psi psi| W |psi psi> (`sym2_forms`, one W per actual map). If the smallest eigenvalue of every W on Sym^2 is >= -TOL the record is
    honest on every pure state, a certificate (`certified`). The converse fails: Sym^2 holds entangled two-copy states that are not
    psi (x) psi, so a negative eigenvalue is only a relaxation bound, and then the finite search (`violation`) stays the evidence.
    `lipschitz_bound` = 4 max ||W||: the gap moves by at most that per unit of |psi - psi'|, which sizes the grid a net argument would need."""
    Ws = sym2_forms(ch, p, lam)
    lo = min(float(np.linalg.eigvalsh(W)[0]) for W in Ws)
    return dict(sym2_dim=int(Ws[0].shape[0]), actual_maps=len(Ws), sym2_min_eig=lo, certified=bool(lo >= -TOL),
                lipschitz_bound=4 * max(float(np.linalg.norm(W, 2)) for W in Ws), margin=MARGIN)


def assess(ch: Channel, p, lam, n_test=None, seed=7):
    """Eq. 13 and 14 diagnostics of the record (p, lam): over stabilizer and Bell states plus Haar states, how many inputs are dishonest, the
    worst ratio D'/D (over inputs with D > 1e-8) and the ratio of the Haar means of D' and D, the paper's accuracy ratio <D(ideal, actual) / D(actual, record)>, the mean infidelity of record to
    actual output, the largest violation found by the local search, and half diamond distances record-actual, record-ideal, actual-ideal."""
    n_test = n_test or (2000 if ch.n == 2 else 1000)
    stab, rnd = stabilizer_states(ch.n), haar(ch.n, n_test, seed)
    D = lambda psi: (1 - min(ch.f_actual(psi)), 1 - p @ ch.a_record(psi, lam))
    rows = np.array([D(s) for s in list(stab) + list(rnd)])
    counted = rows[:, 0] > 1e-8                          # the ratio of an input the gate keeps almost perfectly says nothing
    ratio = np.where(counted, rows[:, 1] / np.where(counted, rows[:, 0], 1.0), np.inf)
    under = rows[:, 1] < rows[:, 0] - TOL
    Dl = ch.dep(lam)
    rec_map = sum(pk * Dl @ _pair(P) for pk, P in zip(p, ch.paulis)) @ _pair(ch.U)
    ideal = np.zeros_like(rec_map)
    q = [sum(b * D4 ** (ch.n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product(range(2), repeat=ch.n)]
    for a, b in itertools.product(range(ch.d), repeat=2):
        E = np.zeros((ch.d, ch.d), complex)
        E[a, b] = 1
        out = np.zeros((ch.S, ch.S), complex)
        out[np.ix_(q, q)] = ch.U @ E @ ch.U.conj().T
        ideal[:, a * ch.d + b] = out.reshape(-1)
    acc, inf, dia = [], [], []
    for psi in rnd[:400]:
        v = np.outer(psi, psi.conj()).reshape(-1)
        Y = (rec_map @ v).reshape(ch.S, ch.S)
        for A in ch.actual:
            X = (A @ v).reshape(ch.S, ch.S)
            F = _uhlmann(X, Y, ch.n)
            phi = ch.U @ psi
            Dia = 1 - np.real(phi.conj() @ X[np.ix_(q, q)] @ phi)
            inf.append(max(1 - F, 0.0))                     # 1 - F can round below 0 where the record is exact
            dia.append(Dia)
            acc.append(Dia / max(1 - F, 1e-15))
    return dict(dishonest=int(under.sum()), inputs=len(rows), dishonest_stabilizer=int(under[:len(stab)].sum()), stabilizer_inputs=len(stab), worst_ratio=float(ratio.min()), worst_input=_label(([*stab, *rnd])[int(np.argmin(ratio))], len(stab), int(np.argmin(ratio))),
                haar_mean_D_actual=float(rows[len(stab):, 0].mean()),
                haar_mean_D_record=float(rows[len(stab):, 1].mean()), haar_mean_ratio=float(rows[len(stab):, 1].mean() / rows[len(stab):, 0].mean()),
                accuracy_ratio=float(np.mean(acc)), accuracy_ratio_of_means=float(np.mean(dia) / max(np.mean(inf), 1e-300)),
                mean_infidelity_to_actual=float(np.mean(inf)), max_violation=float(violation(ch, p, lam)[0]),
                diamond_record_actual=max(diamond_lb(rec_map, A, ch.n) for A in ch.actual), diamond_record_ideal=diamond_lb(rec_map, ideal, ch.n),
                diamond_actual_ideal=max(diamond_lb(A, ideal, ch.n) for A in ch.actual),
                sym2_certificate=sym2_certificate(ch, p, lam))


def _label(psi, n_stab, i):
    return f"stabilizer/Bell #{i}" if i < n_stab else "Haar"


def _uhlmann(X, Y, n):
    """Fidelity (Tr sqrt(sqrt X Y sqrt X))^2 of two block-diagonal status operators (no coherence between sectors)."""
    r = 0.0
    for idx in _sectors(n):
        ix = np.ix_(idx, idx)
        a, b = (X[ix] + X[ix].conj().T) / 2, (Y[ix] + Y[ix].conj().T) / 2
        ev, vec = np.linalg.eigh(a)
        sa = vec @ np.diag(np.sqrt(np.clip(ev, 0, None))) @ vec.conj().T
        r += np.sqrt(np.clip(np.linalg.eigvalsh((sa @ b @ sa + (sa @ b @ sa).conj().T) / 2), 0, None)).sum()
    return float(r ** 2)


# ------------------------------------------------------------------------------------------------- the channels of a record
def cz_unitary(target: float = T.CZ_PHASE) -> np.ndarray:
    """diag(1, 1, 1, e^{i target}): the ideal pair gate of a protocol (pi: the CZ)."""
    return np.diag([1, 1, 1, np.exp(1j * target)]).astype(complex)


def _probs(pauli: dict | list, n: int) -> np.ndarray:
    q = [pauli["px"], pauli["py"], pauli["pz"]] if isinstance(pauli, dict) else list(pauli)
    return np.array([1 - sum(q), *q], float)


def cz_pair_channel(M, cells, shape, pauli15, target: float = T.CZ_PHASE) -> Channel:
    """The CZ with both atoms in the qubit. `M`: the calibrated pulse as a status superoperator; `cells`: the twirl's `p_out_joint`;
    `shape`: `p_depart_shape` or None; `pauli15`: the twirl's `pauli2`; `target`: the protocol's conditional phase."""
    cells = np.asarray(cells, float)
    w = None if shape is None else np.asarray(shape, float)

    def k0(lam):
        if w is None:
            return np.full(4, math.sqrt(max(1 - lam * cells.sum(), 0.0)))
        s2 = w[:4] / w[:4].mean()
        return np.array([math.sqrt(max(1 - sum(lam * c * (s2[2 * i + j] if fa else 1.0) * (s2[2 * j + i] if fb else 1.0)
                                               for (fa, fb), c in zip(T.JOINT, cells)), 0.0)) for i in (0, 1) for j in (0, 1)])
    return Channel("cz", 2, [M[:, qubit_columns(2)]], cz_unitary(target), lambda lam: qmap(lambda r: dep_pair(r, lam * cells, shape), 2), k0, True,
                   _probs(pauli15, 2), lam_range=(0.5, min(3.0, 0.99 / cells.sum())))


def _lone_actual(M, partner):
    """Qubit columns (16 x 4) of the live atom's status map when its partner starts in `partner` (LEAK: dark, LOST: absent)."""
    A = np.zeros((D4 * D4, 4), complex)
    for a, b in itertools.product(range(2), repeat=2):
        out = M[:, ((a * D4 + partner) * D4 + b) * D4 + partner].reshape(D4, D4, D4, D4)
        A[:, a * 2 + b] = np.einsum("ikjk->ij", out).reshape(-1)
    return A


def cz_lone_channel(M, alone, shape, lone_pauli) -> Channel:
    """The live atom of a CZ whose partner is already gone (leaked or lost: one record entry for both). Without `lone_pauli` the record has
    no Pauli channel there (PPVM skips its two-qubit Pauli channel), and only the departures `alone` = [k, l] can make it honest."""
    k, l = alone
    s1 = np.ones(2) if shape is None else np.asarray(shape[4:], float) / np.mean(shape[4:])
    p0 = _probs(lone_pauli, 1) if lone_pauli is not None else np.eye(4)[0]
    return Channel("cz lone", 1, [_lone_actual(M, LEAK), _lone_actual(M, LOST)], np.eye(2, dtype=complex),
                   lambda lam: qmap(lambda r: dep_alone(r, lam * k, lam * l, shape), 1),
                   lambda lam: np.sqrt(np.clip(1 - lam * (k + l) * s1, 0, None)), lone_pauli is not None, p0,
                   lam_range=(0.5, min(50.0, 0.99 / max((k + l) * s1.max(), 1e-12))))


def single_channel(name, S, Ui, eps, rec, params) -> Channel:
    """A one-atom pulse: `S` its five-level superoperator (column stacking, `twirl.single_record`), then the record's residual
    depolarising error `eps` (part of the actual channel: an L1 parameter); `rec` the twirled record entry."""
    w = level_weights(params)
    A = np.zeros((D4 * D4, 4), complex)
    for a, b in itertools.product(range(2), repeat=2):
        E = np.zeros((T.NL, T.NL), complex)
        E[a, b] = 1
        st = to_dm_single(T.unvec(S @ T.vec(E), T.NL), w)
        A[:, a * 2 + b] = pauli_channel(st, [1 - eps, eps / 3, eps / 3, eps / 3], 1).reshape(-1)
    loss, leak = rec["p_loss"][0], rec.get("p_leak", [0.0])[0]
    k0 = lambda lam: np.full(2, math.sqrt(max(1 - lam * max(loss - leak, 0.0), 0.0) * max(1 - lam * leak, 0.0)))
    return Channel(name, 1, [A], Ui, lambda lam: qmap(lambda r: dep_single(r, lam * loss, lam * leak), 1), k0, True,
                   _probs(rec["pauli1"], 1), lam_range=(0.5, 3.0) if loss > 0 else (1.0, 1.0))


def honest_idle(t_us: float, t1_us: float, t2_us: float) -> dict:
    """Honest Pauli channel of an idle of `t_us` with amplitude damping (T1, towards |0>) and dephasing (T2): the twirl's dephasing and
    twice its bit flip, px = py = (1 - e^(-t/T1)) / 2, pz = (1 - e^(-t/T2)) / 2 - (1 - e^(-t/T1)) / 4. On a pure state with Bloch z
    and gamma = 1 - e^(-t/T1), the twirl's fidelity misses gamma z (z + 1) / 2, which is negative for -1 < z < 0; this is the smallest
    change of the twirl that covers it for every z (see scripts/honest_records.py, which also fits it). The formula is the honest
    record's `IdleModel` at t (`oraql.contracts.idle`), which L3 reads too."""
    return dict(zip(("px", "py", "pz"), IDLE.idle_pauli1(t_us, {"t1_us": t1_us, "t2_us": t2_us}, honest=True)))


def idle_channel(t_us: float, t1_us: float, t2_us: float) -> Channel:
    """An idle of `t_us` as an honesty problem: amplitude damping towards |0> (T1) and dephasing (T2) on the qubit (the Lindblad idle of
    `twirl.idle_lindblad_check`), against the record's analytic twirl; no departures (trap loss is state independent and exact)."""
    from scipy.linalg import expm
    sm = np.array([[0, 1], [0, 0]], complex)
    S = expm(T.liouvillian(np.zeros((2, 2), complex), [math.sqrt(1 / t1_us) * sm, math.sqrt(0.5 * (1 / t2_us - 0.5 / t1_us)) * T.Z]) * t_us)
    A = np.zeros((D4 * D4, 4), complex)
    for a, b in itertools.product(range(2), repeat=2):
        E = np.zeros((2, 2), complex)
        E[a, b] = 1
        o = np.zeros((D4, D4), complex)
        o[:2, :2] = T.unvec(S @ T.vec(E), 2)
        A[:, a * 2 + b] = o.reshape(-1)
    p = T.idle_pauli1(t_us, t1_us, t2_us)
    return Channel("idle", 1, [A], np.eye(2, dtype=complex), lambda lam: qmap(lambda r: r, 1), lambda lam: np.ones(2), True,
                   [1 - p["px"] - p["py"] - p["pz"], p["px"], p["py"], p["pz"]], lam_range=(1.0, 1.0))
