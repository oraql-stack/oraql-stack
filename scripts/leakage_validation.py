# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Physics tests of leakage in PPVM and the patches (docs/ppvm_leakage_test_plan.md): A1-A4 and B1.

Needs a PPVM that has the patched tags (`I_ERROR[reset_leakage]`, `[reset_loss]`, `[leak_loss_joint]`); `scripts/install_ppvm.sh
--with-patches` builds one. Writes design/leakage_validation.json.

  a1  the joint channel's nine-by-nine kernel, random tables and the real table at 100x, chi-square, with controls
  a2  the pinned bit: a leaked atom reads 1 with probability p_one, on every path that leaks it
  a3  a leaked atom that was entangled: the partner is left at random, uncorrelated with the pinned bit
  a4  repump matrix: R, reset_leakage and reset_loss on a qubit, a leaked atom and a lost atom
  b1  random circuits: density matrix against the Python runner and the fast path, with controls

Run: python -m scripts.leakage_validation a1|a2|a3|a4|b1|all
"""
from __future__ import annotations

import itertools
import json
import math
import sys

import numpy as np
from scipy import stats

from oraql.paths import DESIGN
from oraql.testing import provenance as PV

OUT = DESIGN / "leakage_validation.json"
ALPHA = 1e-5            # a test fails below this p-value (about 100 tests per run: a false failure about 1 in 1000)
READ = {0: "q", 1: "k", 2: "l"}


def sample(text: str, n_qubits: int, shots: int, seed: int) -> np.ndarray:
    from ppvm import StimProgram, sample_stim
    return np.asarray(sample_stim(StimProgram.parse(text), n_qubits=n_qubits, num_shots=shots, seed=seed, as_numpy=True)).astype(int)


def chi2_p(counts: dict, probs: dict, shots: int) -> float:
    """p-value of the observed counts against the probabilities; classes expected below 5 are merged; an event with probability 0 must not occur."""
    if any(counts.get(k, 0) and not probs.get(k, 0) for k in counts):
        return 0.0
    big = [k for k, p in probs.items() if p * shots >= 5]
    rest_p = 1 - sum(probs[k] for k in big)
    obs = [counts.get(k, 0) for k in big] + [shots - sum(counts.get(k, 0) for k in big)]
    exp = [probs[k] * shots for k in big] + [rest_p * shots]
    if exp[-1] < 5:                                   # nothing left to merge
        obs, exp = obs[:-1], exp[:-1]
        exp = [e * shots / sum(exp) for e in exp]
    return float(stats.chi2.sf(sum((o - e) ** 2 / e for o, e in zip(obs, exp)), len(obs) - 1))


# ------------------------------------------------------------------------------------------------- A1
def kernel(sa, sb, cells, alone_a, alone_b):
    """Expected probability of each output pair given the input statuses (q, k, l) of atoms a and b."""
    out = {}
    add = lambda k, p: out.__setitem__(k, out.get(k, 0) + p)
    fates = [("q", "k"), ("q", "l"), ("k", "q"), ("k", "k"), ("k", "l"), ("l", "q"), ("l", "k"), ("l", "l")]
    if sa == "q" and sb == "q":
        add(("q", "q"), 1 - sum(cells))
        for f, c in zip(fates, cells):
            add(f, c)
    elif sa == "q":
        add((sa, sb), 1 - sum(alone_a)); add(("k", sb), alone_a[0]); add(("l", sb), alone_a[1])
    elif sb == "q":
        add((sa, sb), 1 - sum(alone_b)); add((sa, "k"), alone_b[0]); add((sa, "l"), alone_b[1])
    else:
        add((sa, sb), 1.0)
    return out


def joint_text(sa, sb, cells, alone_a, alone_b, p_one=1.0):
    pre = {"q": "", "k": "I_ERROR[leakage](0,1) {}\n", "l": "I_ERROR[loss](1) {}\n"}
    args = ",".join(repr(float(x)) for x in [*cells, *alone_a, *alone_b, p_one])
    return pre[sa].format(0) + pre[sb].format(1) + f"I_ERROR[leak_loss_joint]({args}) 0 1\nM 0 1"


def run_kernel(table, shots, seed, label):
    cells, alone_a, alone_b = table
    rows = []
    for i, (sa, sb) in enumerate(itertools.product("qkl", repeat=2)):
        out = sample(joint_text(sa, sb, cells, alone_a, alone_b), 2, shots, seed + i)
        counts = {}
        for r in out:
            counts[(READ[r[0]], READ[r[1]])] = counts.get((READ[r[0]], READ[r[1]]), 0) + 1
        exp = kernel(sa, sb, cells, alone_a, alone_b)
        # controls (a wrong kernel must be rejected): halve a_loss; halve the kl cell
        c_alone = kernel(sa, sb, cells, (alone_a[0], alone_a[1] / 2), alone_b)
        half = list(cells); half[4] /= 2
        c_swap = kernel(sa, sb, half, alone_a, alone_b)
        rows.append(dict(table=label, start=sa + sb, shots=int(shots), p=chi2_p(counts, exp, shots),
                         p_control_alone=chi2_p(counts, c_alone, shots), p_control_swap=chi2_p(counts, c_swap, shots)))
    return rows


def a1(shots=1_000_000):
    rng = np.random.default_rng(7)
    rows = []
    for t in range(8):
        cells = rng.dirichlet(np.ones(9))[:8] * 0.5          # every cell around 0.03-0.07: rare cells are not rare
        alone_a, alone_b = rng.uniform(0.02, 0.3, 2), rng.uniform(0.02, 0.3, 2)
        rows += run_kernel((list(cells), list(alone_a), list(alone_b)), shots, 100 * t, f"random{t}")
    real = [3.67e-4, 7.35e-4, 3.67e-4, 1.8e-7, 7.97e-5, 7.35e-4, 7.97e-5, 1.0e-7]
    rows += run_kernel(([c * 100 for c in real], [5.46e-2, 9.07e-2], [5.46e-2, 9.07e-2]), 4 * shots, 900, "real_x100")
    # a control only has power on starts where its changed entry is used
    used = lambda r, key: r["start"] in {"qk", "ql"} if key == "alone" else r["start"] == "qq"
    ctl = {k: [r[f"p_control_{k}"] for r in rows if used(r, k)] for k in ("alone", "swap")}
    return dict(rows=rows, min_p=min(r["p"] for r in rows), tests=len(rows),
                control_max_p={k: max(v) for k, v in ctl.items()},      # key 'swap' is the halved-kl control
                passed=min(r["p"] for r in rows) > ALPHA and all(max(v) < ALPHA for v in ctl.values()))


# ------------------------------------------------------------------------------------------------- A2
def a2(shots=400_000):
    rows = []
    zero = [0] * 8
    for p_one in (0.0, 1 / 3, 2 / 3, 1.0):
        paths = {
            "leakage": ("I_ERROR[leakage]({},{}) 0\nM 0".format(1 - p_one, p_one), [0]),
            "joint_kq": (f"I_ERROR[leak_loss_joint]({','.join(map(repr, [0, 0, 1, 0, 0, 0, 0, 0] + [0] * 4 + [p_one]))}) 0 1\nM 0 1", [0]),
            "joint_kk": (f"I_ERROR[leak_loss_joint]({','.join(map(repr, [0, 0, 0, 1, 0, 0, 0, 0] + [0] * 4 + [p_one]))}) 0 1\nM 0 1", [0, 1]),
            "alone_leak": (f"I_ERROR[loss](1) 1\nI_ERROR[leak_loss_joint]({','.join(map(repr, zero + [1, 0, 0, 0, p_one]))}) 0 1\nM 0 1", [0]),
        }
        for name, (text, cols) in paths.items():
            for init in ("", "X 0\nX 1\n"):                  # a qubit left alone reads the initial bit; a leaked atom reads p_one
                out = sample(init + text, 2, shots, 11)
                for c in cols:
                    k = int((out[:, c] == 1).sum())
                    rows.append(dict(path=name, p_one=p_one, init=bool(init), atom=c,
                                     p=float(stats.binomtest(k, shots, p_one).pvalue),
                                     p_control=float(stats.binomtest(k, shots, 1 - p_one).pvalue)))
    if True:                                              # atoms of a kk cell read independently
        for p_one in (1 / 3, 2 / 3):
            out = sample(f"I_ERROR[leak_loss_joint]({','.join(map(repr, [0, 0, 0, 1, 0, 0, 0, 0] + [0] * 4 + [p_one]))}) 0 1\nM 0 1", 2, shots, 12)
            tab = np.array([[((out[:, 0] == i) & (out[:, 1] == j)).sum() for j in (0, 1)] for i in (0, 1)])
            rows.append(dict(path="joint_kk_independence", p_one=p_one, init=False, atom=-1,
                             p=float(stats.chi2_contingency(tab)[1]), p_control=0.0))
    ctl = [r["p_control"] for r in rows if r["p_one"] in (1 / 3, 2 / 3) and r["path"] != "joint_kk_independence"]
    return dict(rows=rows, min_p=min(r["p"] for r in rows), tests=len(rows), control_max_p=max(ctl),
                passed=min(r["p"] for r in rows) > ALPHA and max(ctl) < ALPHA)


# ------------------------------------------------------------------------------------------------- A3
def a3(shots=400_000):
    p_one = 2 / 3
    bell = "H 0\nCX 0 1\n"
    leak = f"I_ERROR[leak_loss_joint](0,0,1,0,0,0,0,0,0,0,0,0,{p_one}) 0 1\n"        # cell kq: atom 0 leaks
    out = sample(bell + leak + "M 0 1", 2, shots, 21)
    tab = np.array([[((out[:, 0] == i) & (out[:, 1] == j)).sum() for j in (0, 1)] for i in (0, 1)])
    ctl = sample(bell + "M 0 1", 2, shots, 22)
    ctab = np.array([[((ctl[:, 0] == i) & (ctl[:, 1] == j)).sum() for j in (0, 1)] for i in (0, 1)])
    p_ind = float(stats.chi2_contingency(tab)[1])
    p_half = float(stats.binomtest(int((out[:, 1] == 1).sum()), shots, 0.5).pvalue)
    p_pin = float(stats.binomtest(int((out[:, 0] == 1).sum()), shots, p_one).pvalue)
    p_ctl = float(stats.chi2_contingency(ctab)[1])
    return dict(p_independent=p_ind, p_partner_half=p_half, p_pinned=p_pin, p_control_bell_unleaked=p_ctl,
                passed=min(p_ind, p_half, p_pin) > ALPHA and p_ctl < ALPHA)


# ------------------------------------------------------------------------------------------------- A4
def a4():
    start = {"q": "X 0\n", "k": "I_ERROR[leakage](0,1) 0\n", "l": "I_ERROR[loss](1) 0\n"}
    op = {"R": "R 0\n", "reset_leakage": "I_ERROR[reset_leakage] 0\n", "reset_loss": "I_ERROR[reset_loss] 0\n"}
    # reads of M, X, M. q starts in |1>; k is pinned to 1 and frozen; l is lost.
    want = {("q", "R"): [0, 1], ("k", "R"): [1, 1], ("l", "R"): [2, 2],
            ("q", "reset_leakage"): [1, 0], ("k", "reset_leakage"): [0, 1], ("l", "reset_leakage"): [2, 2],
            ("q", "reset_loss"): [1, 0], ("k", "reset_loss"): [1, 1], ("l", "reset_loss"): [0, 1]}
    rows = []
    for (s, o), expect in want.items():
        got = sample(start[s] + op[o] + "M 0\nX 0\nM 0", 1, 50, 5)
        rows.append(dict(start=s, op=o, expect=expect, got=sorted(map(tuple, got.tolist()))[0], all_equal=bool((got == got[0]).all()),
                         ok=bool((got == expect).all())))
    return dict(rows=rows, passed=all(r["ok"] for r in rows))


# ------------------------------------------------------------------------------------------------- B1
def random_program(rng, n=3, joint=True):
    """A random Clifford NativeProgram with amplified leak, loss, joint and reset channels on `n` atoms."""
    p_one = float(rng.choice([0.25, 0.5, 2 / 3]))
    ops = []
    t = [0.0]

    def op(name, tg, params=None, noise=(), **kw):
        d = dict(op_id=len(ops), name=name, targets=list(tg), start_us=t[0], duration_us=1.0, source_op=len(ops), noise=list(noise), **kw)
        t[0] += 1
        if params:
            d["params"] = params
        ops.append(d)

    def single(a):
        n_ = []
        if rng.random() < .5:
            n_.append(dict(kind="pauli1", targets=[a], p=list(rng.uniform(0, 0.02, 3))))
        n_.append(dict(kind="loss", targets=[a], p=[float(rng.uniform(0, 0.06))]))
        n_.append(dict(kind="leak", targets=[a], p=[float(rng.uniform(0, 0.12)), p_one]))
        return n_

    def pair(a, b):
        out = [dict(kind="pauli2", targets=[a, b], p=list(rng.dirichlet(np.ones(16))[:15] * 0.03))]
        cells = list(rng.dirichlet(np.ones(9))[:8] * 0.25)
        al = list(rng.uniform(0.02, 0.2, 2))        # one alone pair for both atoms, as the record has
        rng.uniform(0.02, 0.2, 2)                   # (draw kept so the programs of the recorded run are unchanged)
        if joint:
            return out + [dict(kind="correlated_leak_loss", targets=[a, b], p=cells + al + [p_one])]
        # independent channels with the same per-atom marginals (the alone rule is not representable)
        qk, ql, kq, kk, kl, lq, lk, ll = cells
        ma, mb = [kq + kk + kl, lq + lk + ll], [qk + kk + lk, ql + kl + ll]
        for atom, (k, l) in ((a, ma), (b, mb)):
            out += [dict(kind="loss", targets=[atom], p=[l]), dict(kind="leak", targets=[atom], p=[k, p_one])]
        return out

    for a in range(n):
        op("ry", [a], [math.pi / 2], single(a))
    for _ in range(int(rng.integers(9, 15))):
        r = rng.random()
        if r < 0.5:
            a, b = rng.choice(n, 2, replace=False)
            op("cz", [a, b], noise=pair(int(a), int(b)))
        elif r < 0.75:
            a = int(rng.integers(n))
            op(str(rng.choice(["rx", "ry"])), [a], [float(rng.choice([math.pi / 2, -math.pi / 2, math.pi]))], single(a))
        else:
            a = int(rng.integers(n))
            op("reset", [a], noise=single(a))
    for a in range(n):
        op("measure", [a], noise=[dict(kind="loss", targets=[a], p=[float(rng.uniform(0, 0.03))])], measure_slot=a)
    return dict(n_atoms=n, ops=ops)


def estimate(out, S):
    ok = (out != 2).all(1)
    est = ok * (-1.0) ** out[:, S].sum(1) if S else ok.astype(float)
    return est.mean(), est.std() / math.sqrt(len(est))


def b1(programs=24, shots_fast=1_000_000, shots_py=60_000, z_max=5.0):
    from oraql.backend import ppvm_lowering as L
    from oraql.backend.dm_reference import run_program
    subsets = [[]] + [list(s) for r in (1, 2, 3) for s in itertools.combinations(range(3), r)]
    rows = []
    for k in range(programs):
        for joint in (True, False):
            prog = random_program(np.random.default_rng(1000 * k + int(joint)), joint=joint)
            dm = {"marginal": run_program(prog), "skip": run_program(prog, pauli2_gone="skip")}
            dm_nr = {"marginal": run_program(prog, repump=False), "skip": run_program(prog, repump=False, pauli2_gone="skip")}
            impl = {"python_runner": (L.Config(emit_mode="python_api"), shots_py)}
            if joint:
                impl["native_tags"] = (L.Config(emit_mode="stim_extended", native_tags=True), shots_fast)
            else:
                impl["fresh_qubit"] = (L.Config(emit_mode="stim_extended"), shots_fast)
                impl["native_tags"] = (L.Config(emit_mode="stim_extended", native_tags=True), shots_fast)
            for name, (cfg, shots) in impl.items():
                low = L.lower(prog, "GT", cfg)
                run = L.run_gt_presampled if name == "python_runner" else L.run_gt_stim
                out = run(low, shots, seed=k)
                rule = "marginal" if name == "python_runner" else "skip"      # the Pauli rule each path implements
                z = [(estimate(out, S)[0] - dm[rule].expectation(S)) / estimate(out, S)[1] for S in subsets]
                z_nr = [(estimate(out, S)[0] - dm_nr[rule].expectation(S)) / estimate(out, S)[1] for S in subsets]
                z_other = [(estimate(out, S)[0] - dm["marginal" if rule == "skip" else "skip"].expectation(S)) / estimate(out, S)[1] for S in subsets]
                rows.append(dict(program=k, joint=joint, impl=name, rule=rule, max_abs_z=float(np.max(np.abs(z))),
                                 max_abs_z_if_no_repump=float(np.max(np.abs(z_nr))),
                                 max_abs_z_if_other_pauli_rule=float(np.max(np.abs(z_other))),
                                 pauli_rule_shift=float(max(abs(dm["marginal"].expectation(S) - dm["skip"].expectation(S)) for S in subsets))))
    worst = max(r["max_abs_z"] for r in rows)
    flagged = sum(r["max_abs_z_if_no_repump"] > z_max for r in rows)
    other = sum(r["max_abs_z_if_other_pauli_rule"] > z_max for r in rows if r["impl"] != "python_runner")
    return dict(rows=rows, worst_abs_z=worst, comparisons=len(rows) * len(subsets), control_flagged=flagged, runs=len(rows),
                stim_paths_flagged_by_the_other_pauli_rule=other, stim_runs=sum(r["impl"] != "python_runner" for r in rows),
                largest_pauli_rule_shift=max(r["pauli_rule_shift"] for r in rows),
                passed=worst < z_max and flagged >= 0.5 * len(rows))


# ------------------------------------------------------------------------------------------------- C-Pauli
def c_pauli(rounds=(1, 2, 4), scales=(1, 30)):
    """How much does the Pauli rule for a pair with one atom gone matter? An X-type memory: ancilla 1 is reset and reused
    for `rounds` rounds of CX(1->0), CX(1->2) on data atoms 0 and 2 (all in |+>), then <X0 X2> is read. A Z error on a data
    atom flips it, and Z is the error a dark partner leaves on its neighbour. Four models of the CZ pair error when one
    atom is gone: `dark` (the untwirled Lindblad channel, taken as the truth), `marginal` (the pair's own share for the
    live atom), `skip` (PPVM's rule), `none` (leakage counted as loss, no pair rule needed)."""
    from oraql.backend.dm_reference import run_program
    from oraql.lab.programs import scale_classes
    from oraql.native import noise as NZ
    from oraql.native import record as RC
    from oraql.pulse import twirl as T
    rec = RC.load()
    truth = T.cz_partner_channel(3)
    dark = truth["pauli"]
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    keys = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
    marg = [sum(p for k, p in zip(keys, cz["pauli2"]["p"]) if k[1] == c) for c in "XYZ"]
    cx = lambda c, t: [("ry", [t], -math.pi / 2), ("cz", [c, t], None), ("ry", [t], math.pi / 2)]

    def build(r, scale, leakage, sign):
        seq = [("ry", [a], math.pi / 2) for a in range(3)]
        for k in range(r):
            seq += (cx(1, 0) + cx(1, 2) + ([("reset", [1], None), ("ry", [1], math.pi / 2)] if k < r - 1 else []))
        seq += [("ry", [a], sign * math.pi / 2) for a in range(3)] + [("measure", [a], None) for a in range(3)]
        ops = []
        for name, tg, th in seq:
            op = dict(op_id=len(ops), name=name, targets=tg, start_us=float(len(ops)), duration_us=1.0, source_op=len(ops),
                      noise=NZ.noise_for(name, tg, rec, leakage=leakage))
            if th is not None:
                op["params"] = [th]
            if name == "measure":
                op["measure_slot"] = tg[0]
            ops.append(op)
        prog = dict(n_atoms=3, ops=ops)
        return scale_classes(prog, {"loss": scale}) if scale != 1 else prog

    quiet = run_program(build(1, 1e-9, "track", 1), pauli2_gone="marginal")           # which sign of the final rotation reads X?
    sign = 1 if quiet.expectation([0, 2]) > 0 else -1
    rows = []
    for scale in scales:
        for r in rounds:
            dms = {rule: run_program(build(r, scale, "track", sign), pauli2_gone=rule, dark_pauli=dark) for rule in ("dark", "marginal", "skip")}
            dms["none"] = run_program(build(r, scale, "as_loss", sign), pauli2_gone="marginal")
            for obs, S in (("data parity X0X2", [0, 2]), ("ancilla X1", [1])):
                val = {k: dm.expectation(S) for k, dm in dms.items()}
                shots = lambda d: (3 / d) ** 2 if d else math.inf
                rows.append(dict(observable=obs, scale=scale, rounds=r, **val, skip_minus_dark=val["skip"] - val["dark"],
                                 marginal_minus_dark=val["marginal"] - val["dark"],
                                 shots_to_see_skip=shots(val["skip"] - val["dark"]), shots_to_see_marginal=shots(val["marginal"] - val["dark"])))
    return dict(rows=rows, partner_dark_pauli_XYZ=dark, pair_marginal_pauli_XYZ=marg, partner_departures=truth["departures"],
                partner_rydberg_pauli_XYZ=T.cz_partner_channel(2)["pauli"], noiseless_sign=sign, passed=True)


# ------------------------------------------------------------------------------------------------- B2
def rep_code(rounds, scale, joint, leakage="track", reset=True, record=None, ones=False):
    """Repetition code on data atoms 0 and 2 with ancilla 1 reused for `rounds` rounds: CX(0->1), CX(2->1), measure the
    ancilla, reset it (a repump). Then the data are measured. The record is rounds + 2 readouts in time order."""
    from oraql.lab.programs import scale_classes
    from oraql.native import noise as NZ
    from oraql.native import record as RC
    rec = record or RC.load()
    cx = lambda c, t: [("ry", [t], -math.pi / 2), ("cz", [c, t], None), ("ry", [t], math.pi / 2)]
    seq = [("rx", [0], math.pi), ("rx", [2], math.pi)] if ones else []         # data start in |11> instead of |00>
    for _ in range(rounds):
        seq += cx(0, 1) + cx(2, 1) + [("measure", [1], None)] + ([("reset", [1], None)] if reset else [])
    seq += [("measure", [0], None), ("measure", [2], None)]
    ops = []
    for name, tg, th in seq:
        op = dict(op_id=len(ops), name=name, targets=tg, start_us=float(len(ops)), duration_us=1.0, source_op=len(ops),
                  noise=NZ.noise_for(name, tg, rec, corr_loss=joint, leakage=leakage, params=None if th is None else [th]))
        if th is not None:
            op["params"] = [th]
        if name == "measure":
            op["measure_slot"] = sum(o["name"] == "measure" for o in ops)
        ops.append(op)
    prog = dict(n_atoms=3, ops=ops)
    return scale_classes(prog, {"loss": scale}) if scale != 1 else prog


def records(out) -> dict:
    vals, counts = np.unique(out, axis=0, return_counts=True)
    return {tuple(int(x) for x in v): int(c) for v, c in zip(vals, counts)}


def b2(rounds=3, scales=(30, 5), shots_fast=3_000_000, shots_py=300_000):
    from oraql.backend import ppvm_lowering as L
    from oraql.backend.dm_reference import run_branching
    rows = []
    for scale in scales:
        for joint in (True, False):
            prog = rep_code(rounds, scale, joint)
            exact = {"marginal": run_branching(prog), "skip": run_branching(prog, pauli2_gone="skip")}
            no_repump = {"marginal": run_branching(prog, repump=False), "skip": run_branching(prog, repump=False, pauli2_gone="skip")}
            as_loss = run_branching(rep_code(rounds, scale, joint, "as_loss"))
            impl = {"python_runner": (L.Config(emit_mode="python_api"), shots_py)}
            if not joint:
                impl["fresh_qubit"] = (L.Config(emit_mode="stim_extended"), shots_fast)
            impl["native_tags"] = (L.Config(emit_mode="stim_extended", native_tags=True), shots_fast)
            for name, (cfg, shots) in impl.items():
                rule = "marginal" if name == "python_runner" else "skip"
                run = L.run_gt_presampled if name == "python_runner" else L.run_gt_stim
                out = run(L.lower(prog, "GT", cfg), shots, seed=3)
                counts = records(out)
                tv = lambda d: 0.5 * sum(abs(counts.get(k, 0) / shots - d.get(k, 0)) for k in set(counts) | set(d))
                rows.append(dict(scale=scale, joint=joint, impl=name, shots=shots, records=len(exact[rule]),
                                 p=chi2_p(counts, exact[rule], shots), tv=tv(exact[rule]),
                                 p_control_no_repump=chi2_p(counts, no_repump[rule], shots), tv_no_repump=tv(no_repump[rule]),
                                 p_control_as_loss=chi2_p(counts, as_loss, shots), tv_as_loss=tv(as_loss)))
    ctl = [r["p_control_no_repump"] for r in rows if r["scale"] == max(scales)]
    return dict(rows=rows, min_p=min(r["p"] for r in rows), control_max_p_no_repump_at_top_scale=max(ctl),
                passed=min(r["p"] for r in rows) > ALPHA and max(ctl) < ALPHA)


# ------------------------------------------------------------------------------------------------- C5
def c5(rounds=4, exact_scales=(1, 5, 30), sampled_scales=(30, 5), shots_fast=3_000_000, shots_py=300_000):
    """A leaked atom read more than once. The ancilla is read every round and never reset, so a leaked ancilla is read
    `rounds` times. The Python runner and the reference draw the bit afresh at each read ("fresh"); PPVM fixes it at the
    leak ("pinned"). Exact record distributions of both models (the pinned one from a five-level density matrix), the
    distance between them, and a check that each path matches its own model and not the other."""
    from oraql.backend import ppvm_lowering as L
    from oraql.backend.dm_reference import run_branching
    rows = []
    for scale in exact_scales:
        prog = rep_code(rounds, scale, True, reset=False)
        fresh, pinned = run_branching(prog), run_branching(prog, pinned=True)
        tv = 0.5 * sum(abs(fresh.get(k, 0) - pinned.get(k, 0)) for k in set(fresh) | set(pinned))
        rows.append(dict(kind="model_distance", scale=scale, tv_fresh_vs_pinned=tv, records=len(fresh)))
    for scale in sampled_scales:
        prog = rep_code(rounds, scale, True, reset=False)
        models = {"fresh": run_branching(prog, pauli2_gone="marginal"), "pinned": run_branching(prog, pinned=True, pauli2_gone="marginal")}
        models_skip = {"fresh": run_branching(prog, pauli2_gone="skip"), "pinned": run_branching(prog, pinned=True, pauli2_gone="skip")}
        for name, cfg, shots, run in (("python_runner", L.Config(emit_mode="python_api"), shots_py, L.run_gt_presampled),
                                      ("native_tags", L.Config(emit_mode="stim_extended", native_tags=True), shots_fast, L.run_gt_stim)):
            counts = records(run(L.lower(prog, "GT", cfg), shots, seed=5))
            ref = models if name == "python_runner" else models_skip
            rows.append(dict(kind="path", scale=scale, impl=name, shots=shots,
                             p_fresh=chi2_p(counts, ref["fresh"], shots), p_pinned=chi2_p(counts, ref["pinned"], shots)))
    paths = [r for r in rows if r["kind"] == "path"]
    own = {"python_runner": "p_fresh", "native_tags": "p_pinned"}
    other = {"python_runner": "p_pinned", "native_tags": "p_fresh"}
    top = max(sampled_scales)
    return dict(rows=rows, min_p_own_model=min(r[own[r["impl"]]] for r in paths),
                max_p_other_model_top_scale=max(r[other[r["impl"]]] for r in paths if r["scale"] == top),
                passed=min(r[own[r["impl"]]] for r in paths) > ALPHA and max(r[other[r["impl"]]] for r in paths if r["scale"] == top) < ALPHA)


TESTS = {"c5": c5, "b2": b2, "c_pauli": c_pauli, "a1": a1, "a2": a2, "a3": a3, "a4": a4, "b1": b1}


def main(argv):
    which = list(TESTS) if argv[0] == "all" else argv
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for w in which:
        r = TESTS[w]()
        res[w] = r
        res["provenance"] = PV.block(seeds="fixed per test in this script (a1: 100 t + i per table and start; real_x100: 900 + i)",
                                     options={"alpha": ALPHA, "tests_run_with_this_build": which}, ppvm=True)
        summary = {k: v for k, v in r.items() if k != "rows"}
        print(w, "PASS" if r["passed"] else "FAIL", json.dumps(summary, default=float)[:400], flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
