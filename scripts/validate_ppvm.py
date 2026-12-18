# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Validation of the PPVM lowering against the independent density-matrix reference, plus a noise sweep and a
truncation study. Run from the repo root (needs PPVM, docs/ppvm.md):
    python -m scripts.validate_ppvm [shots]
Writes design/validation/{validation_table.csv, sweep_ghz.csv, truncation.csv, *.png, validation_summary.json}."""
from __future__ import annotations

import math
import sys
import time

import numpy as np
import pandas as pd

from scripts import ghz_prototype as G
from oraql.contracts.schema import validator
from oraql.contracts.versions import version
from oraql.backend import ppvm_lowering as L
from oraql.backend.dm_reference import run_program

OUT = G.D / "validation"
OUT.mkdir(exist_ok=True)
HALF = math.pi / 2


# ------------------------------------------------------------------------------------------ program builder
class Prog:
    def __init__(self, n):
        self.n, self.ops, self.t = n, [], 0.0

    def add(self, name, tg, params=None, noise=(), slot=None):
        o = dict(op_id=len(self.ops), name=name, targets=list(tg), start_us=self.t, duration_us=1.0, source_op=0,
                 noise=list(noise))
        if params is not None:
            o["params"] = list(params)
        if slot is not None:
            o["measure_slot"] = slot
        self.ops.append(o)
        self.t += 1.0
        return self

    def measure_all(self, p_loss=0.0, p_flip=0.0):
        for a in range(self.n):
            ch = ([dict(kind="loss", targets=[a], p=[p_loss])] if p_loss else []) + \
                 ([dict(kind="readout_flip", targets=[a], p=[p_flip, p_flip])] if p_flip else [])
            self.add("measure", [a], None, ch, slot=a)
        return self

    def program(self):
        return dict(schema_version=version("native_program.json"), n_atoms=self.n, calibration_ref="0" * 16, ops=self.ops, total_duration_us=self.t)


def p1(a, p):
    return dict(kind="pauli1", targets=[a], p=list(p))


def p2(a, b, p):
    return dict(kind="pauli2", targets=[a, b], p=list(p))


def loss(a, p):
    return dict(kind="loss", targets=[a], p=[p])


def rand_p2(rng, total):
    v = rng.random(15)
    return list(v / v.sum() * total)


def circuit_ghz(n, scale, with_loss=True):
    return G.ghz_native_program(n=n, basis="z", noise_scale=scale, with_loss=with_loss)


def circuit_random(n, depth, seed, with_loss, p_loss=0.04, corr=False):
    """Non-Clifford: random rx/ry/rz angles, CZ brickwork, random Pauli1/Pauli2 noise (non-trivial 15-vectors)."""
    rng = np.random.default_rng(seed)
    P = Prog(n)
    for d in range(depth):
        for a in range(n):
            g = ["rx", "ry", "rz"][rng.integers(3)]
            noise = [p1(a, rng.random(3) * 0.02)] + ([loss(a, p_loss)] if with_loss else [])
            P.add(g, [a], [float(rng.uniform(0.2, 2.8))], noise)
        for a in range(d % 2, n - 1, 2):
            noise = [p2(a, a + 1, rand_p2(rng, 0.05))]
            if with_loss:
                noise += [loss(a, p_loss), loss(a + 1, p_loss)]
                if corr:
                    noise.append(dict(kind="correlated_loss", targets=[a, a + 1], p=[0.02, 0.01, 0.0]))
            P.add("cz", [a, a + 1], None, noise)
    P.add("global_r", list(range(n)), [0.9, 0.4], [p1(a, [0.01, 0.0, 0.01]) for a in range(n)])
    P.measure_all(p_loss=0.02 if with_loss else 0.0, p_flip=0.01)
    return P.program()


def circuit_midloss(n=3):
    """Heavy loss before a CZ chain: tests that a lost partner leaves the other atom untouched."""
    P = Prog(n)
    for a in range(n):
        P.add("ry", [a], [HALF], [p1(a, [0, 0, 0.01]), loss(a, 0.25)])
    for a in range(n - 1):
        P.add("cz", [a, a + 1], None, [p2(a, a + 1, [0.003] * 15), loss(a, 0.1)])
    for a in range(n):
        P.add("ry", [a], [-HALF], [p1(a, [0.01, 0, 0])])
    P.measure_all()
    return P.program()


CASES = [
    ("GHZ-3, Clifford, calibrated noise x10, loss", lambda: circuit_ghz(3, 10.0), 3),
    ("GHZ-5, Clifford, calibrated noise x10, loss", lambda: circuit_ghz(5, 10.0), 5),
    ("4q random non-Clifford, Pauli only", lambda: circuit_random(4, 3, 1, False), 4),
    ("4q random non-Clifford, Pauli + loss", lambda: circuit_random(4, 3, 2, True), 4),
    ("5q random non-Clifford, Pauli + loss + correlated loss", lambda: circuit_random(5, 3, 3, True, corr=True), 5),
    ("3q heavy mid-circuit loss, CZ chain", circuit_midloss, 3),
]


def observables(n):
    return [[]] + [[a] for a in range(n)] + [[a, a + 1] for a in range(n - 1)] + [list(range(n))]


def label(S_):
    return "I" if not S_ else "Z" + "".join(str(a) for a in S_)


def validate(shots=20000, seed=7):
    rows = []
    for name, build, n in CASES:
        prog = build()
        errs = list(validator("native_program.json").iter_errors(prog))
        assert not errs, (name, errs[0].message)
        has_loss = any(c["kind"] in ("loss", "correlated_loss") for o in prog["ops"] for c in o["noise"])
        dm = run_program(prog)
        backend = "LPS" if has_loss else "PS"
        low_ps = L.lower(prog, backend)
        low_gt = L.lower(prog, "GT", L.Config(emit_mode="python_api"))
        out = L.run_gt_api(low_gt, shots, seed)
        for S_ in observables(n):
            ref = dm.expectation(S_)
            ex, rep = L.run_ps(low_ps, S_)
            m, se = L.parity_estimate(out, S_)
            rows.append(dict(case=name, n_atoms=n, observable=label(S_), reference=ref,
                             exact_backend=backend, exact=ex, exact_diff=ex - ref, exact_pass=abs(ex - ref) < 1e-6,
                             sampled=m, std_error=se, sampled_diff=m - ref,
                             n_sigma=(m - ref) / se if se > 0 else 0.0, sampled_pass=abs(m - ref) < 3 * se if se > 0 else abs(m - ref) < 1e-12,
                             shots=shots, ps_terms=rep["n_terms"]))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "validation_table.csv", index=False)
    return df


# ------------------------------------------------------------------------------------------ sweep
def ghz_variant(n, t2_us, cz_scale, loss_scale, basis="z"):
    """The calibrated GHZ program with idle dephasing from t2_us, CZ Pauli error x cz_scale, every loss x loss_scale."""
    prog = G.ghz_native_program(n=n, basis=basis, noise_scale=1.0, with_loss=True)
    for o in prog["ops"]:
        for ch in o["noise"]:
            if ch["kind"] == "loss":
                ch["p"] = [min(1.0, ch["p"][0] * loss_scale)]
            elif ch["kind"] == "correlated_loss":           # p0, p1 scale; p2 is conditional
                ch["p"] = [ch["p"][0] * loss_scale, ch["p"][1] * loss_scale, ch["p"][2]]
            elif ch["kind"] == "pauli2":
                ch["p"] = [min(1.0, v * cz_scale) for v in ch["p"]]
            elif o["name"] == "idle" and ch["kind"] == "pauli1":
                ch["p"] = [0.0, 0.0, (1 - math.exp(-o["duration_us"] / t2_us)) / 2]
    return prog


def ghz_fidelity_ppvm(prog, prog_x):
    """GHZ fidelity estimate from LossyPauliSum, F = (P0 + P1)/2 + <X^n>/2, with P0 + P1 = 2^(1-n) sum_{even S} <Z_S>.
    `prog_x` is the same program with a global Ry(-pi/2) before measurement so that Z^n parity of the outcomes is X^n.
    Lost atoms count as failures (all expectations live in the no-loss sector)."""
    import itertools
    n = prog["n_atoms"]
    low = L.lower(prog, "LPS")
    pops = sum(L.run_ps(low, list(S_))[0] for r in range(0, n + 1, 2) for S_ in itertools.combinations(range(n), r))
    pops *= 2.0 ** (1 - n)
    xn = L.run_ps(L.lower(prog_x, "LPS"), list(range(n)))[0]
    return 0.5 * pops + 0.5 * xn


def sweep(n=4):
    rows = []
    t2s = [1e2, 3e2, 1e3, 3e3, 1e4, 1e5, 1e6, 1e7]       # us: 0.1 ms ... 10 s
    for t2 in t2s:
        prog = ghz_variant(n, t2, 1.0, 1.0)
        rows.append(dict(axis="T2", value=t2 / 1e6, unit="s", F_ppvm=ghz_fidelity_ppvm(prog, ghz_variant(n, t2, 1.0, 1.0, 'x')), F_dm=ghz_fidelity_dm(prog, ghz_variant(n, t2, 1.0, 1.0, 'x')), F_true_premeasure=_dm_fid(prog)))
    for cs in [0.0, 0.5, 1, 2, 4, 8, 16]:
        prog = ghz_variant(n, G.CAL["idle"]["t2_us"], cs, 1.0)
        rows.append(dict(axis="CZ Pauli error x", value=cs, unit="x calibrated", F_ppvm=ghz_fidelity_ppvm(prog, ghz_variant(n, G.CAL["idle"]["t2_us"], cs, 1.0, 'x')), F_dm=ghz_fidelity_dm(prog, ghz_variant(n, G.CAL["idle"]["t2_us"], cs, 1.0, 'x')), F_true_premeasure=_dm_fid(prog)))
    for ls in [0.0, 0.5, 1, 2, 4, 8, 16]:
        prog = ghz_variant(n, G.CAL["idle"]["t2_us"], 1.0, ls)
        rows.append(dict(axis="loss x", value=ls, unit="x calibrated", F_ppvm=ghz_fidelity_ppvm(prog, ghz_variant(n, G.CAL["idle"]["t2_us"], 1.0, ls, 'x')), F_dm=ghz_fidelity_dm(prog, ghz_variant(n, G.CAL["idle"]["t2_us"], 1.0, ls, 'x')), F_true_premeasure=_dm_fid(prog)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sweep_ghz.csv", index=False)
    return df


def ghz_fidelity_dm(prog, prog_x):
    """Same estimator as ghz_fidelity_ppvm, with every expectation taken from the density-matrix reference."""
    import itertools
    n = prog["n_atoms"]
    dm = run_program(prog)
    pops = sum(dm.expectation(list(S_)) for r in range(0, n + 1, 2) for S_ in itertools.combinations(range(n), r)) * 2.0 ** (1 - n)
    return 0.5 * pops + 0.5 * run_program(prog_x).expectation(list(range(n)))


def _dm_fid(prog):
    """True GHZ-state fidelity of the pre-measurement density matrix (measure ops removed) from the reference."""
    n = prog["n_atoms"]
    p = dict(prog)
    p["ops"] = [o for o in prog["ops"] if o["name"] != "measure"]
    dm = run_program(p)
    psi = np.zeros(2 ** n, complex)
    psi[0] = psi[-1] = 2 ** -0.5
    return dm.fidelity_to_pure(psi)


# ------------------------------------------------------------------------------------------ truncation
def truncation(n=5, depth=6, seed=11):
    prog = circuit_random(n, depth, seed, with_loss=True)
    dm = run_program(prog)
    S_ = [0, 1, 2]
    ref = dm.expectation(S_)
    rows = []
    for mac in [1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
        for mw in [1, 2, 3, 4, 5]:
            if mw not in (2, 3, 5) and mac != 1e-10:
                continue
            cfg = L.Config(min_abs_coeff=mac, max_pauli_weight=mw)
            v, rep = L.run_ps(L.lower(prog, "LPS", cfg), S_)
            rows.append(dict(min_abs_coeff=mac, max_pauli_weight=mw, value=v, reference=ref, abs_error=abs(v - ref),
                             n_terms=rep["n_terms"]))
    for mw in [1, 2, 3, 4, 5]:                                  # weight sweep at the default coefficient cutoff
        cfg = L.Config(min_abs_coeff=1e-10, max_pauli_weight=mw)
        v, rep = L.run_ps(L.lower(prog, "LPS", cfg), S_)
        rows.append(dict(min_abs_coeff=1e-10, max_pauli_weight=mw, value=v, reference=ref, abs_error=abs(v - ref), n_terms=rep["n_terms"]))
    df = pd.DataFrame(rows).drop_duplicates(["min_abs_coeff", "max_pauli_weight"])
    df.to_csv(OUT / "truncation.csv", index=False)
    return df


if __name__ == "__main__":
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    t0 = time.time()
    v = validate(shots)
    print(v.groupby("case")[["exact_pass", "sampled_pass"]].all())
    print("max |exact diff|", v.exact_diff.abs().max(), "max |n_sigma|", v.n_sigma.abs().max())
