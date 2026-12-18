"""Exact classical status machine of PPVM's loss primitives, the `track` spec kernels,
and the shadow-flag encodings (brief M4) built from loss instructions only.

Layout of an encoded atom: tableau qubit `a` (present = in the qubit subspace) and a flag
qubit `f` that never sees a gate.   q = (a present, f present), k (leaked) = (a lost, f present),
l (lost) = (a lost, f lost).

Primitive semantics are copied from ppvm/crates/ppvm-tableau/src/noise.rs (commit 864fd47):
  ("L", q, p)             loss_channel: a present qubit is lost with prob p, a lost one is untouched
  ("C", x, y, p0, p1, p2) correlated_loss_channel
        both present: both lost p0; only x lost p1; only y lost p1; nothing 1-p0-2*p1
        x lost, y present: y lost w.p. p2 (and symmetrically); both lost: nothing
  ("RL", q)               reset_loss_channel (Python API only): Lost -> Live
`Program` allocates fresh helper qubits and records ops, which are then (a) enumerated exactly
by `Machine` and (b) emitted as Stim-text lines (`to_text`) for PPVM's Rust sampler.
"""
from collections import defaultdict
import itertools
import numpy as np
from .leak_model import TrackParams

Q, K, L = "q", "k", "l"


# ------------------------------------------------------------------ exact machine
class Machine:
    """Exact distribution over lost-bit vectors (tuple of 0/1, 1 = lost)."""

    def __init__(self, nq, init):
        self.nq = nq
        self.dist = {tuple(init): 1.0}

    def _apply_loss(self, dist, q, p, out):
        for s, w in dist.items():
            if s[q] or p == 0.0:
                out[s] += w
            else:
                t = list(s); t[q] = 1
                out[tuple(t)] += w * p
                out[s] += w * (1 - p)

    def apply(self, op):
        out = defaultdict(float)
        if op[0] == "L":
            _, q, p = op
            self._apply_loss(self.dist, q, p, out)
        elif op[0] == "C":
            _, x, y, p0, p1, p2 = op
            assert p0 >= 0 and p1 >= 0 and p0 + 2 * p1 <= 1 + 1e-15 and 0 <= p2 <= 1, op
            for s, w in self.dist.items():
                if s[x]:
                    d = defaultdict(float); self._apply_loss({s: w}, y, p2, d)
                    for k2, v in d.items(): out[k2] += v
                elif s[y]:
                    d = defaultdict(float); self._apply_loss({s: w}, x, p2, d)
                    for k2, v in d.items(): out[k2] += v
                else:
                    both = list(s); both[x] = both[y] = 1
                    ox = list(s); ox[x] = 1
                    oy = list(s); oy[y] = 1
                    out[tuple(both)] += w * p0
                    out[tuple(ox)] += w * p1
                    out[tuple(oy)] += w * p1
                    out[s] += w * (1 - p0 - 2 * p1)
        elif op[0] == "D":                      # hypothetical directional loss: y lost w.p. p if x is lost, x untouched
            _, x, y, p = op
            for s, w in self.dist.items():
                if s[x]:
                    d = defaultdict(float); self._apply_loss({s: w}, y, p, d)
                    for k2, v in d.items(): out[k2] += v
                else:
                    out[s] += w
        elif op[0] == "RL":
            for s, w in self.dist.items():
                t = list(s); t[op[1]] = 0
                out[tuple(t)] += w
        else:
            raise ValueError(op)
        self.dist = {k2: v for k2, v in out.items() if v != 0.0}

    def run(self, ops):
        for op in ops:
            self.apply(op)
        return self


def status_of(bits, a, f):
    if not bits[a]:
        assert not bits[f], "invalid encoded state (a present, f lost)"
        return Q
    return L if bits[f] else K


def encoded_bits(sa, sb, nq, a=0, f=1, b=2, g=3):
    s = [0] * nq
    for st, qa, qf in ((sa, a, f), (sb, b, g)):
        if st in (K, L): s[qa] = 1
        if st == L: s[qf] = 1
    return s


# ------------------------------------------------------------------ program builder
class Program:
    """List of loss ops over tableau qubits; `alloc()` hands out fresh helper qubits."""

    def __init__(self, n_fixed):
        self.n = n_fixed
        self.ops = []

    def alloc(self):
        self.n += 1
        return self.n - 1

    def L(self, q, p): self.ops.append(("L", q, float(p)))
    def C(self, x, y, p0=0.0, p1=0.0, p2=0.0): self.ops.append(("C", x, y, float(p0), float(p1), float(p2)))
    def D(self, x, y, p): self.ops.append(("D", x, y, float(p)))

    # NOTE: correlated_loss with p2 > 0 acts in BOTH directions (a lost partner makes the other qubit
    # lost, whichever argument order). A p2 = 1 copy x -> y is therefore only safe when y is a fresh
    # helper that has not been touched, and an input qubit that is still needed must be copied first.
    def copy(self, x):            # fresh y lost iff x lost
        y = self.alloc(); self.C(x, y, 0, 0, 1); return y

    def NOT(self, x):             # fresh z lost iff x present (x is copied, the copy is consumed)
        c = self.copy(x); z = self.alloc(); self.C(c, z, 1, 0, 0); return z

    def OR_into(self, z, x):      # z lost if x lost; x is consumed (may get lost), so pass a private qubit
        self.C(x, z, 0, 0, 1)

    def OR(self, x1, x2_private):  # fresh z lost iff x1 lost or x2 lost; x1 must be safe as the first source
        z = self.alloc(); self.C(x1, z, 0, 0, 1); self.C(x2_private, z, 0, 0, 1); return z


# ------------------------------------------------------------------ section 3 spec kernels
CELL_STATES = [(Q, K), (Q, L), (K, Q), (K, K), (K, L), (L, Q), (L, K), (L, L)]


def spec_cz_kernel(sa, sb, prm: TrackParams):
    """Distribution over (sa', sb') after the *noise* of one CZ, as in leak_ref.run_shot."""
    cells, alone = prm.s_cells(), prm.s_alone()
    out = defaultdict(float)
    if sa == Q and sb == Q:
        out[(Q, Q)] += 1 - cells.sum()
        for c, st in zip(cells, CELL_STATES): out[st] += c
    elif sa == Q:
        out[(K, sb)] += alone[0]; out[(L, sb)] += alone[1]; out[(Q, sb)] += 1 - alone.sum()
    elif sb == Q:
        out[(sa, K)] += alone[0]; out[(sa, L)] += alone[1]; out[(sa, Q)] += 1 - alone.sum()
    else:
        out[(sa, sb)] = 1.0
    return dict(out)


# ------------------------------------------------------------------ encodings of a CZ
def _cond(T, i, order):
    """Stick-breaking conditional probability of event `order[i]` given none of the earlier fired."""
    prev = sum(T[order[j]] for j in range(i))
    return T[order[i]] / (1.0 - prev)


def cz_noise_exact(prog: Program, a, fa, b, fb, prm: TrackParams):
    """Exact encoding of the CZ leak/loss kernel with loss instructions only, using helper qubits.

    Stage 1 (partner already gone, 'alone'): leak with the native p2 branch, loss with a gated event.
    Stage 2 (both present): 8-cell table by stick-breaking; every event removes a or b, so a later
    event is automatically blocked. Fate-l events are gated by proxies built from copy / NOT / OR gadgets.
    """
    cells = prm.s_cells(); ak, al = prm.s_alone()
    T = dict(zip(("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll"), cells))
    assert T["qk"] == T["kq"] and T["ql"] == T["lq"] and T["kl"] == T["lk"], "table must be symmetric"

    # ---- stage 1: alone events (statuses are the pre-CZ ones)
    prog.C(a, b, 0, 0, ak)                                   # leak of the present atom of a (gone, present) pair
    c_al = al / (1 - ak)
    Nb = prog.NOT(b); Na = prog.NOT(a)                      # lost iff that atom is present
    Wa = prog.OR(a, Nb)                                     # present iff a present and b gone (Nb is private)
    Wb = prog.OR(b, Na)
    prog.C(Wa, fa, c_al, 0, 0); prog.C(prog.copy(fa), a, 0, 0, 1)    # a lost together with its flag
    prog.C(Wb, fb, c_al, 0, 0); prog.C(prog.copy(fb), b, 0, 0, 1)

    # ---- stage 2: both present, stick-breaking over the table
    prog.C(a, b, T["kk"], 0, 0)                             # kk: native p0
    prev = T["kk"]
    prog.C(a, b, 0, T["kq"] / (1 - prev), 0)                # qk / kq: native p1 (a alone or b alone)
    prev += 2 * T["kq"]
    R = prog.OR(a, prog.copy(b))                            # present iff both present
    prog.C(R, fa, T["lq"] / (1 - prev), 0, 0); prog.C(prog.copy(fa), a, 0, 0, 1); prev += T["lq"]   # lq
    prog.C(R, fb, T["ql"] / (1 - prev), 0, 0); prog.C(prog.copy(fb), b, 0, 0, 1); prev += T["ql"]   # ql
    for name, tg in (("kl", (a, b, fb)), ("lk", (a, b, fa)), ("ll", (a, b, fa, fb))):
        F = prog.alloc(); prog.C(R, F, T[name] / (1 - prev), 0, 0); prev += T[name]
        for t in tg[:-1]: prog.C(prog.copy(F), t, 0, 0, 1)  # copies: a target that is already lost would damage F
        prog.C(F, tg[-1], 0, 0, 1)                          # last target: F is private and no longer needed


def build_cz_program(prm, encoder=cz_noise_exact):
    prog = Program(4)                                       # a=0 f=1 b=2 g=3
    encoder(prog, 0, 1, 2, 3, prm)
    return prog


def encoded_cz_kernel(prm, encoder=cz_noise_exact):
    """Exact kernel of the encoded CZ noise on all nine (sa, sb) inputs."""
    prog = build_cz_program(prm, encoder)
    res = {}
    for sa, sb in itertools.product((Q, K, L), repeat=2):
        m = Machine(prog.n, encoded_bits(sa, sb, prog.n) + [0] * (prog.n - 4))
        m.run(prog.ops)
        out = defaultdict(float)
        for bits, w in m.dist.items():
            out[(status_of(bits, 0, 1), status_of(bits, 2, 3))] += w
        res[(sa, sb)] = dict(out)
    return res, prog


def max_kernel_diff(prm, encoder=cz_noise_exact):
    res, prog = encoded_cz_kernel(prm, encoder)
    worst, where = 0.0, None
    for (sa, sb), got in res.items():
        want = spec_cz_kernel(sa, sb, prm)
        for st in set(got) | set(want):
            d = abs(got.get(st, 0.0) - want.get(st, 0.0))
            if d > worst: worst, where = d, ((sa, sb), st)
    return worst, where, prog


def cz_noise_directional(prog: Program, a, fa, b, fb, prm: TrackParams):
    """Same kernel with a hypothetical directional primitive D(x -> y, p): y is lost w.p. p if x is lost,
    x is never touched. Every proxy copy of the exact encoder disappears (10 helpers instead of 22)."""
    cells = prm.s_cells(); ak, al = prm.s_alone()
    T = dict(zip(("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll"), cells))
    def fresh_from(*srcs):
        z = prog.alloc()
        for x in srcs: prog.D(x, z, 1.0)
        return z
    def NOT(x):
        c = fresh_from(x); z = prog.alloc(); prog.C(c, z, 1, 0, 0); return z
    prog.C(a, b, 0, 0, ak)
    c_al = al / (1 - ak)
    Nb = NOT(b); Na = NOT(a)
    Wa = fresh_from(a, Nb); Wb = fresh_from(b, Na)
    prog.C(Wa, fa, c_al, 0, 0); prog.D(fa, a, 1.0)
    prog.C(Wb, fb, c_al, 0, 0); prog.D(fb, b, 1.0)
    prog.C(a, b, T["kk"], 0, 0); prev = T["kk"]
    prog.C(a, b, 0, T["kq"] / (1 - prev), 0); prev += 2 * T["kq"]
    R = fresh_from(a, b)
    prog.C(R, fa, T["lq"] / (1 - prev), 0, 0); prog.D(fa, a, 1.0); prev += T["lq"]
    prog.C(R, fb, T["ql"] / (1 - prev), 0, 0); prog.D(fb, b, 1.0); prev += T["ql"]
    for name, tg in (("kl", (a, b, fb)), ("lk", (a, b, fa)), ("ll", (a, b, fa, fb))):
        F = prog.alloc(); prog.C(R, F, T[name] / (1 - prev), 0, 0); prev += T[name]
        for t in tg: prog.D(F, t, 1.0)
