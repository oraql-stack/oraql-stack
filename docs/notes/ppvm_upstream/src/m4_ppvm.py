"""Compile `track` programs (leak_model circuits) into PPVM Stim-text with the shadow-flag encoding and
run them through PPVM's Rust parallel sampler (`sample_stim`), then post-process in numpy.

Encodings (tableau layout: atoms 0..n-1, flags n..2n-1, fresh helper / relocated qubits after):
  H(q)       H a ; I_ERROR[loss](leak1) a                         leak = loss of a only (flag stays present)
  CZ(a,b)    CZ a b ; PAULI_CHANNEL_2 a b ; <cz noise encoder>      gates and Pauli noise skip a gone atom
  RESET(q)   R a_old ; fresh a_new ; I_ERROR[correlated_loss](0,0,1) a_new f
             (fresh qubit instead of reset_loss_channel, which has no text form)
  readout    I_ERROR[correlated_loss](rho,0,0) a f ; M(flip) a ; M f
             a=0/1 -> value, a=2 & f<2 -> leaked: Bernoulli(p_one) drawn here per readout, a=2 & f=2 -> LOST
"""
import numpy as np
from ppvm import StimProgram, sample_stim
from .leak_model import TrackParams, subsets
from .m4_status import Program, cz_noise_exact


def _fmt(p):
    return repr(float(p))


def ops_to_text(ops):
    out = []
    for op in ops:
        if op[0] == "L":
            out.append(f"I_ERROR[loss]({_fmt(op[2])}) {op[1]}")
        elif op[0] == "C":
            out.append(f"I_ERROR[correlated_loss]({_fmt(op[3])},{_fmt(op[4])},{_fmt(op[5])}) {op[1]} {op[2]}")
        else:
            raise ValueError(f"{op[0]} has no text form")
    return out


def cz_encoder_independent(prog, a, fa, b, fb, prm):
    """Ablation of the joint table and the alone rule: independent per-atom channels with the table's
    marginals (P(l) = 8.15e-4, P(k) = 4.47e-4 per atom), applied whether or not the partner is gone."""
    cells = prm.s_cells()
    from .m4_status import CELL_STATES, L as SL, K as SK
    pl = sum(c for st, c in zip(CELL_STATES, cells) if st[0] == SL)
    pk = sum(c for st, c in zip(CELL_STATES, cells) if st[0] == SK)
    for x, fx in ((a, fa), (b, fb)):
        prog.C(x, fx, pl, 0, 0)
        prog.L(x, pk / (1 - pl))


def compile_flags(n, ops, prm: TrackParams, cz_encoder=cz_noise_exact, reset_mode="relocate"):
    pauli2 = ",".join(_fmt(p) for p in prm.pauli2)
    prog = Program(2 * n)
    cur = list(range(n))
    lines = []

    def flush():
        lines.extend(ops_to_text(prog.ops)); prog.ops.clear()

    for op in ops:
        if op[0] == "H":
            q = op[1]
            lines.append(f"H {cur[q]}")
            prog.L(cur[q], prm.s_leak1()); flush()
        elif op[0] == "CZ":
            a, b = op[1], op[2]
            lines.append(f"CZ {cur[a]} {cur[b]}")
            lines.append(f"PAULI_CHANNEL_2({pauli2}) {cur[a]} {cur[b]}")
            cz_encoder(prog, cur[a], n + a, cur[b], n + b, prm); flush()
        elif op[0] == "RESET":
            q = op[1]
            lines.append(f"R {cur[q]}")
            if reset_mode == "relocate":
                new = prog.alloc(); prog.C(new, n + q, 0, 0, 1.0); flush(); cur[q] = new
        else:
            raise ValueError(op)
    for q in range(n):
        prog.C(cur[q], n + q, prm.s_rloss(), 0, 0)
    flush()
    for q in range(n):
        lines.append(f"M({_fmt(prm.readout_flip)}) {cur[q]}")
        lines.append(f"M {n + q}")
    return "\n".join(lines) + "\n", prog.n


def sample_codes(text, shots, seed):
    prog = StimProgram.parse(text)
    return sample_stim(prog, num_shots=shots, as_numpy=True, seed=seed)


def to_s(codes, n, prm, rng):
    """codes: (shots, 2n) with columns a_0 f_0 a_1 f_1 ...; returns s in {+1,-1,0}."""
    a = codes[:, 0::2]; f = codes[:, 1::2]
    s = 1.0 - 2.0 * a.clip(max=1)
    leaked = (a == 2) & (f != 2)
    if leaked.any():
        m = rng.random(leaked.shape) < prm.p_one
        s = np.where(leaked, 1.0 - 2.0 * m, s)
    return np.where((a == 2) & (f == 2), 0.0, s)


class Accum:
    """Running sums for all Z-product subsets."""
    def __init__(self, n):
        self.n = n; self.subs = subsets(n)
        self.s = np.zeros(len(self.subs)); self.s2 = np.zeros(len(self.subs)); self.N = 0

    def add(self, S):
        for i, sub in enumerate(self.subs):
            x = S[:, list(sub)].prod(axis=1)
            self.s[i] += x.sum(); self.s2[i] += (x * x).sum()
        self.N += len(S)

    def result(self):
        mean = self.s / self.N
        var = np.maximum(self.s2 / self.N - mean ** 2, 0) * self.N / (self.N - 1)
        return {sub: (mean[i], np.sqrt(var[i] / self.N)) for i, sub in enumerate(self.subs)}


def run_flags(n, ops, prm, shots, seed=1, chunk=500_000, **kw):
    text, nq = compile_flags(n, ops, prm, **kw)
    acc = Accum(n); rng = np.random.default_rng(seed + 12345)
    done, k = 0, 0
    while done < shots:
        m = min(chunk, shots - done)
        codes = sample_codes(text, m, seed + k)
        acc.add(to_s(codes, n, prm, rng)); done += m; k += 1
    return acc.result(), text, nq
