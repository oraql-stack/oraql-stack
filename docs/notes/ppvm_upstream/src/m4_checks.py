"""Exact checks for M4 (no sampling noise): writes results/m4_table_check.json.

  A. one-CZ kernel of the shadow-flag encoding with helper qubits vs the section 3 table, all 9 inputs
  B. the same for the pair-only encoding (a,b),(a,f_a),(b,f_b): impossibility numbers + numeric search
  C. step-by-step equivalence of single-atom ops (leak, loss, reset, readout class) and of mixed
     two-atom op sequences (channel order) between the encoding and the `_Leaks`-style spec machine
Run from /workspace/files:  python -m src.m4_checks
"""
import itertools, json, sys, time
import numpy as np
from collections import defaultdict
from multiprocessing import Pool
from scipy.optimize import minimize
from .leak_model import TrackParams, JOINT_CELLS, P_OUT_ALONE
from .m4_status import (Machine, Program, Q, K, L, CELL_STATES, status_of, encoded_bits,
                        spec_cz_kernel, encoded_cz_kernel, cz_noise_exact)

ST = (Q, K, L)


# ---------------------------------------------------------------- A: table check
def table_check(scale):
    prm = TrackParams(scale=scale)
    res, prog = encoded_cz_kernel(prm)
    spec_cells = {st: c for st, c in zip(CELL_STATES, prm.s_cells())}
    spec_cells[(Q, Q)] = 1 - prm.s_cells().sum()
    got_qq = res[(Q, Q)]
    cell_rows = [dict(cell="".join(st), table=spec_cells[st], encoded=got_qq.get(st, 0.0),
                      abs_diff=abs(spec_cells[st] - got_qq.get(st, 0.0)))
                 for st in itertools.product(ST, repeat=2)]
    worst_all, where = 0.0, None
    per_input = {}
    for (sa, sb), got in res.items():
        want = spec_cz_kernel(sa, sb, prm)
        d = max(abs(got.get(s, 0) - want.get(s, 0)) for s in set(got) | set(want))
        per_input[sa + sb] = d
        if d > worst_all: worst_all, where = d, (sa + sb)
    return dict(scale=scale, max_abs_diff_qq_table=max(r["abs_diff"] for r in cell_rows),
                max_abs_diff_all_nine_inputs=worst_all, worst_input=where, per_input_max_diff=per_input,
                qq_cells=cell_rows, helper_qubits_per_cz=prog.n - 4, loss_instructions_per_cz=len(prog.ops),
                total_qubits_per_cz=prog.n)


# ---------------------------------------------------------------- B: pair-only encoding
PAIRS = [(0, 2), (2, 0), (0, 1), (1, 0), (2, 3), (3, 2)]           # (a,b) (a,fa) (b,fb), both orders
SINGLES = [0, 1, 2, 3]


def _kernel_pair_only(structure, params, prm):
    """structure: list of ('L',q) or ('C',x,y); params flat. Returns max |got - spec| over nine inputs
    and the sum of squared diffs (scaled by 1e-3)."""
    params = np.clip(params, 0, 1) ** 4              # p = q^4 resolves the 1e-4..1e-3 scale
    ops, i = [], 0
    for s in structure:
        if s[0] == "L":
            ops.append(("L", s[1], params[i])); i += 1
        else:
            p1 = 0.5 * params[i]; p0 = (1 - 2 * p1) * params[i + 1]; p2 = params[i + 2]; i += 3
            ops.append(("C", s[1], s[2], p0, p1, p2))
    sse, mx = 0.0, 0.0
    for sa, sb in itertools.product(ST, repeat=2):
        m = Machine(4, encoded_bits(sa, sb, 4)).run(ops)
        got = defaultdict(float); invalid = 0.0
        for bits, w in m.dist.items():
            if (not bits[0] and bits[1]) or (not bits[2] and bits[3]):
                invalid += w; continue
            got[(status_of(bits, 0, 1), status_of(bits, 2, 3))] += w
        want = spec_cz_kernel(sa, sb, prm)
        for s in set(got) | set(want):
            d = abs(got.get(s, 0) - want.get(s, 0)); mx = max(mx, d); sse += (d / 1e-4) ** 2
        mx = max(mx, invalid); sse += (invalid / 1e-4) ** 2
    return mx, sse


def _search_job(args):
    seed, length = args
    rng = np.random.default_rng(seed)
    prm = TrackParams(scale=1.0)
    structure = []
    for _ in range(length):
        if rng.random() < 0.25: structure.append(("L", int(rng.choice(SINGLES))))
        else:
            x, y = PAIRS[int(rng.integers(len(PAIRS)))]; structure.append(("C", x, y))
    npar = sum(1 if s[0] == "L" else 3 for s in structure)
    best = (np.inf, None)
    for _ in range(6):
        x0 = 0.05 + 0.95 * rng.random(npar)
        f = lambda x: _kernel_pair_only(structure, np.clip(x, 0, 1), prm)[1]
        r = minimize(f, x0, method="L-BFGS-B", bounds=[(0, 1)] * npar, options=dict(maxiter=300))
        mx = _kernel_pair_only(structure, np.clip(r.x, 0, 1), prm)[0]
        if mx < best[0]: best = (mx, structure)
    return best[0], seed, length


def pair_only_study(n_struct=200, workers=4):
    prm = TrackParams(scale=1.0)
    # analytic bound (the patch bundle's derivation): l-rate of an atom with a gone partner vs both present
    qq_gone = sum(c for st, c in zip(CELL_STATES, prm.s_cells()) if st[0] != Q)     # a gone, qq input
    qq_l = sum(c for st, c in zip(CELL_STATES, prm.s_cells()) if st[0] == L)
    alone_l = prm.s_alone()[1]
    X_hi = qq_l / (1 - qq_gone)
    bound = dict(P_gone_qq=qq_gone, P_l_qq=qq_l, P_l_alone=alone_l, X_upper_from_qq=X_hi,
                 contradiction=bool(alone_l > X_hi), min_error_from_bound=(alone_l - X_hi) / 2)
    jobs = [(s, 4 + s % 5) for s in range(n_struct)]
    with Pool(workers) as p:
        out = p.map(_search_job, jobs)
    errs = sorted(o[0] for o in out)
    return dict(analytic=bound, search_structures=n_struct, lengths="4-8 channels",
                best_max_abs_error=errs[0], median_best_error=float(np.median(errs)),
                note="max |encoded - spec| over the nine inputs, L-BFGS from random starts; "
                     "0 would mean an exact pair-only program exists")


# ---------------------------------------------------------------- C: step-by-step equivalence
class SpecAtoms:
    """Exact Markov chain of the `_Leaks` / leak_ref semantics for two atoms (statuses only)."""
    def __init__(self, sa, sb): self.d = {(sa, sb): 1.0}

    def _map(self, f):
        out = defaultdict(float)
        for s, w in self.d.items():
            for t, p in f(s).items(): out[t] += w * p
        self.d = dict(out)

    def leak(self, i, p):        # atom i: q -> k with prob p (loss_channel on a present atom)
        def f(s):
            if s[i] == Q: t = list(s); t[i] = K; return {tuple(t): p, s: 1 - p}
            return {s: 1.0}
        self._map(f)

    def loss(self, i, p):        # atom i: q or k -> l with prob p
        def f(s):
            if s[i] != L: t = list(s); t[i] = L; return {tuple(t): p, s: 1 - p}
            return {s: 1.0}
        self._map(f)

    def rloss(self, i, p):       # readout-style loss: only a qubit-subspace atom is lost
        def f(s):
            if s[i] == Q: t = list(s); t[i] = L; return {tuple(t): p, s: 1 - p}
            return {s: 1.0}
        self._map(f)

    def reset(self, i):          # repump: k -> q; l stays l
        def f(s):
            t = list(s)
            if t[i] != L: t[i] = Q
            return {tuple(t): 1.0}
        self._map(f)

    def cz(self, prm):
        def f(s): return spec_cz_kernel(s[0], s[1], prm)
        self._map(f)


def flag_ops(name, i, prm, prog_state):
    """Encoded op list for a spec op on atom i (tableau qubits a_i=2i, f_i=2i+1 of a 2-atom layout)."""
    a, f = 2 * i, 2 * i + 1
    kind, p = name
    if kind == "leak": return [("L", a, p)]
    if kind == "loss": return [("C", a, f, p, 0, p)]
    if kind == "rloss": return [("C", a, f, p, 0, 0)]
    if kind == "reset_api": return [("RL", a), ("C", a, f, 0, 0, 1.0)]       # brief: reset_loss_channel then re-lose
    raise ValueError(name)


def stepwise_equivalence(max_len=4, seed=0):
    rng = np.random.default_rng(seed)
    prm = TrackParams(scale=30.0)
    pl = {"leak": 0.07, "loss": 0.05, "rloss": 0.04}
    singles = [("leak", 0), ("leak", 1), ("loss", 0), ("loss", 1), ("rloss", 0), ("rloss", 1),
               ("reset", 0), ("reset", 1), ("cz", None)]
    worst, ncases = 0.0, 0
    for L_ in range(1, max_len + 1):
        for seq in itertools.product(singles, repeat=L_):
            if len(seq) > 3 and rng.random() > 0.15: continue          # subsample the long sequences
            for sa, sb in itertools.product(ST, repeat=2):
                spec = SpecAtoms(sa, sb)
                prog = Program(4); ops = []
                for kind, i in seq:
                    if kind == "cz":
                        spec.cz(prm); cz_noise_exact(prog, 0, 1, 2, 3, prm)
                    elif kind == "reset":
                        spec.reset(i); prog.ops += flag_ops(("reset_api", 0), i, prm, None)
                    else:
                        spec_p = pl[kind]
                        getattr(spec, kind)(i, spec_p); prog.ops += flag_ops((kind, spec_p), i, prm, None)
                m = Machine(prog.n, encoded_bits(sa, sb, prog.n) + [0] * (prog.n - 4)).run(prog.ops)
                got = defaultdict(float)
                for bits, w in m.dist.items(): got[(status_of(bits, 0, 1), status_of(bits, 2, 3))] += w
                d = max(abs(got.get(s, 0) - spec.d.get(s, 0)) for s in set(got) | set(spec.d))
                worst = max(worst, d); ncases += 1
    return dict(sequences_checked=ncases, max_abs_diff=worst, op_alphabet=[f"{k}{i}" for k, i in singles],
                max_length=max_len, scale=30.0)


def directional_check():
    from .m4_status import cz_noise_directional, max_kernel_diff
    out = []
    for sc in (1.0, 30.0):
        w, where, prog = max_kernel_diff(TrackParams(scale=sc), cz_noise_directional)
        out.append(dict(scale=sc, max_abs_diff_all_nine_inputs=w, helper_qubits_per_cz=prog.n - 4, instructions_per_cz=len(prog.ops)))
    return out


def main():
    t0 = time.time()
    out = dict(
        directional_primitive=directional_check(),
        table_check=[table_check(1.0), table_check(30.0)],
        stepwise=stepwise_equivalence(),
    )
    out["pair_only"] = pair_only_study()
    out["seconds"] = time.time() - t0
    json.dump(out, open("results/m4_table_check.json", "w"), indent=1, default=float)
    print("directional", out["directional_primitive"])
    for t in out["table_check"]:
        print("scale", t["scale"], "max qq table diff %.2e" % t["max_abs_diff_qq_table"],
              "max over 9 inputs %.2e" % t["max_abs_diff_all_nine_inputs"], "helpers", t["helper_qubits_per_cz"])
    print("stepwise", out["stepwise"])
    print("pair_only", out["pair_only"])


if __name__ == "__main__":
    main()
