"""|R'> as a conditional classical channel: effect on Z-products, paired with and without the channel.

Model of the channel (an extension of `track`, which resolves the manifold at the end of the gate):
  * a black-body-transferred atom is counted as lost in the table. A fraction g = 4.9e-5 / P(l per atom per CZ)
    of those loss events leaves the atom in |R'>, a ghost that blockades.
  * the next CZ (c,d) in program order that has the ghost atom x as a chain neighbour (|c-x|=1 or |d-x|=1,
    c,d != x) is blockaded. Worst-case reading used here: the CZ is replaced by the identity (no phase, no Pauli
    error, no leak or loss noise). The ghost is consumed by that gate.
Both runs use the same random stream (the CZ draws happen before branching), so the difference is paired.
Usage: python -m src.m4_rprime [shots_per_worker]     writes results/m4_rprime.csv"""
import csv, sys
import numpy as np
import stim
from multiprocessing import Pool
from .leak_model import TrackParams, ghz_chain, reset_case, subsets, PAULI2_NAMES
from .leak_ref import Q, K, L, _CELL_STATES, _gone, _pauli

CASES = {"ghz4": ghz_chain(4), "ghz6": ghz_chain(6), "reset3": reset_case()}
P_BLOCK = 4.9e-5


def run_shot(n, ops, prm, rng, rng_g, rprime, g):
    sim = stim.TableauSimulator(); sim.set_num_qubits(n)
    st = [Q] * n; ghost = [False] * n; blocked = 0
    leak1, cells, alone = prm.s_leak1(), prm.s_cells(), prm.s_alone()
    cum_cells = np.cumsum(cells); p2cum = np.cumsum(prm.pauli2)
    for op in ops:
        if op[0] == "H":
            q = op[1]
            u = rng.random()
            if st[q] == Q:
                sim.h(q)
                if u < leak1: _gone(sim, st, q, K)
        elif op[0] == "RESET":
            q = op[1]
            if st[q] != L: sim.reset(q); st[q] = Q
        else:
            a, b = op[1], op[2]
            u1, u2 = rng.random(), rng.random()
            gs = rng_g.random(2)
            blockade = rprime and any((ghost[x] and x not in (a, b)) and (abs(a - x) == 1 or abs(b - x) == 1) for x in range(n))
            if blockade:
                blocked += 1
                for x in range(n):
                    if ghost[x] and x not in (a, b) and (abs(a - x) == 1 or abs(b - x) == 1): ghost[x] = False
                continue
            before = list(st)
            if st[a] == Q and st[b] == Q:
                sim.cz(a, b)
                if u1 < p2cum[-1]:
                    name = PAULI2_NAMES[int(np.searchsorted(p2cum, u1, side="right"))]
                    _pauli(sim, name[0], a); _pauli(sim, name[1], b)
                if u2 < cum_cells[-1]:
                    sa, sb = _CELL_STATES[int(np.searchsorted(cum_cells, u2, side="right"))]
                    if sa != Q: _gone(sim, st, a, sa)
                    if sb != Q: _gone(sim, st, b, sb)
            elif st[a] == Q or st[b] == Q:
                live = a if st[a] == Q else b
                if u2 < alone[0]: _gone(sim, st, live, K)
                elif u2 < alone.sum(): _gone(sim, st, live, L)
            if rprime:
                for j, x in enumerate((a, b)):
                    if before[x] != L and st[x] == L and gs[j] < g: ghost[x] = True
    s = np.zeros(n)
    for q in range(n):
        u = rng.random(3)
        if st[q] == Q:
            if u[0] < prm.s_rloss(): continue
            m = int(sim.measure(q))
            if u[1] < prm.readout_flip: m ^= 1
            s[q] = 1 - 2 * m
        elif st[q] == K:
            s[q] = 1 - 2 * int(u[2] < prm.p_one)
    return s, blocked


def job(args):
    name, shots, seed = args
    n, ops = CASES[name]; prm = TrackParams(scale=30.0)
    pl = sum(c for st_, c in zip(_CELL_STATES, prm.s_cells() / prm.scale) if st_[0] == L)   # scale-1 P(l) per atom
    g = P_BLOCK / pl
    subs = subsets(n)
    out = np.zeros((shots, len(subs)))
    nb = 0
    for i in range(shots):
        r1 = np.random.default_rng([seed, i]); r2 = np.random.default_rng([seed, i, 1])
        s0, _ = run_shot(n, ops, prm, np.random.default_rng([seed, i]), np.random.default_rng([seed, i, 1]), False, g)
        s1, b = run_shot(n, ops, prm, r1, r2, True, g)
        nb += b
        out[i] = [np.prod(s1[list(sub)]) - np.prod(s0[list(sub)]) for sub in subs]
    return name, out.sum(0), (out ** 2).sum(0), shots, nb


def main(shots=40_000, workers=4):
    jobs = [(c, shots, 1000 * w + k) for k, c in enumerate(CASES) for w in range(workers)]
    with Pool(workers) as p: res = p.map(job, jobs)
    rows = []
    for name in CASES:
        n, ops = CASES[name]; subs = subsets(n)
        part = [r for r in res if r[0] == name]
        N = sum(r[3] for r in part); S = sum(r[1] for r in part); S2 = sum(r[2] for r in part); nb = sum(r[4] for r in part)
        mean = S / N; se = np.sqrt(np.maximum(S2 / N - mean ** 2, 0) / N)
        ncz = sum(1 for o in ops if o[0] == "CZ")
        bound = 2 * 30.0 * P_BLOCK * 2 * ncz          # |dE| <= 2 * expected blockaded gates (<= 2 atoms per CZ)
        for sub, m, e in zip(subs, mean, se):
            rows.append(dict(case=name, subset="".join(map(str, sub)), shots=N, delta_mean=m, sigma=e, z=m / e if e > 0 else 0.0,
                             bound_2x_expected_blockades=bound, blockaded_gates_per_shot=nb / N))
        print(name, "blockaded gates per shot %.2e" % (nb / N), "max |delta| %.2e" % np.abs(mean).max(), "bound %.2e" % bound, flush=True)
    with open("results/m4_rprime.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40_000)
