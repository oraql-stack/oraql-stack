# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""End-to-end equivalence of the stack on random Clifford circuits (overnight A2; needs PPVM).

Run: python -m scripts.check_random_circuits [n_circuits] [--seed S]
Each random circuit (2-6 qubits, layers of H/S/X/Y/Z, CX/CZ on disjoint pairs, mid-circuit M/MX, R/RX, final M; every
second circuit with 1-3 SLM data atoms that pair with mobile atoms in zone E2) goes
through stim_doc -> L3 compile -> backend lowering with all noise removed, and is sampled with PPVM sample_stim and
with PPVM GeneralizedTableau (Python API). A noiseless Clifford circuit's outcomes are uniform over an affine subspace
of GF(2)^m, so the lowered program is equivalent exactly when its samples lie in the original circuit's subspace and
span the same dimension. The subspace comes from Stim samples of the original circuit (enough shots that a missed
direction has probability below 2^-40). Failures are minimised (layers dropped while the failure persists) and written
to design/repro/. Writes design/check_random_circuits.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.backend.ppvm_env import require_ppvm
from oraql.circuit import stim_doc
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.testing.checks import REPORTED
from scripts.sweep import by_slot, keep_classes

ONE_Q = ("H", "S", "S_DAG", "X", "Y", "Z")


def random_layers(rng: random.Random, with_slm: bool = False) -> tuple[int, list[str], int]:
    """Random layers on n qubits. With `with_slm`, qubits 0..k-1 are SLM (data) atoms: a 2q layer then either pairs every
    SLM atom with a distinct mobile atom (zone E2) or pairs mobile atoms only (zone E1); the compiler places one zone
    per layer."""
    n = rng.randint(2, 6)
    k = rng.randint(1, n // 2) if with_slm else 0
    layers = []
    for _ in range(rng.randint(3, 10)):
        kind = rng.choice(["1q", "1q", "2q", "2q", "meas", "reset"])
        qs = list(range(n))
        rng.shuffle(qs)
        if kind == "1q":
            layers.append("\n".join(f"{rng.choice(ONE_Q)} {q}" for q in qs[:rng.randint(1, n)]))
        elif kind == "2q" and k and rng.random() < 0.5:                  # E2: every SLM atom with a mobile partner
            g = rng.choice(["CX", "CY", "CZ"])
            mob = rng.sample(range(k, n), k)
            pairs = [(d, m) if rng.random() < 0.5 else (m, d) for d, m in zip(range(k), mob)]
            layers.append(f"{g} " + " ".join(f"{a} {b}" for a, b in pairs))
        elif kind == "2q" and n - k >= 2:                                 # E1: mobile atoms only
            mob = [q for q in qs if q >= k]
            m = rng.randint(1, len(mob) // 2)
            g = rng.choice(["CX", "CY", "CZ"])
            layers.append(f"{g} " + " ".join(str(q) for q in mob[:2 * m]))
        elif kind == "meas":
            layers.append(f"{rng.choice(['M', 'MX'])} " + " ".join(map(str, sorted(qs[:rng.randint(1, n)]))))
        else:
            layers.append(f"{rng.choice(['R', 'RX'])} " + " ".join(map(str, sorted(qs[:rng.randint(1, n)]))))
    layers.append("M " + " ".join(map(str, range(n))))
    return n, layers, k


def text(layers):
    return "\nTICK\n".join(layers)


def affine_basis(samples: np.ndarray):
    """(offset, row-reduced basis) of the affine span of the rows of a 0/1 matrix over GF(2)."""
    off = samples[0].astype(bool)
    rows = (samples[1:].astype(bool) ^ off)
    basis = []
    pivots = []
    for r in rows:
        v = r.copy()
        for b, p in zip(basis, pivots):
            if v[p]:
                v ^= b
        if v.any():
            p = int(np.argmax(v))
            for i, b in enumerate(basis):            # keep the basis fully reduced
                if b[p]:
                    basis[i] = b ^ v
            basis.append(v)
            pivots.append(p)
    return off, basis, pivots


def in_span(x: np.ndarray, off, basis, pivots) -> bool:
    v = x.astype(bool) ^ off
    for b, p in zip(basis, pivots):
        if v[p]:
            v ^= b
    return not v.any()


def check(n: int, layers: list[str], shots: int = 400, k: int = 0) -> dict:
    c = stim.Circuit(text(layers))
    m = c.num_measurements
    ref = c.compile_sampler(seed=11).sample(m + 40).astype(np.int8)
    off, basis, piv = affine_basis(ref)
    out = CP.compile_program(stim_doc.to_document(c), RC.load(), CP.Layout(n, slm=list(range(k))))
    res = {"n": n, "layers": len(layers), "measurements": m, "dimension": len(basis), "diagnostics": out["diagnostics"]}
    prog = keep_classes(out["native_program"], set())                       # all noise removed
    for name, mode in (("sample_stim", "auto"), ("gt_api", "python_api")):
        low = L.lower(prog, "GT", L.Config(emit_mode=mode))
        raw = L.run_gt_stim(low, shots, 5) if low.emit_mode == "stim_text" else L.run_gt_api(low, shots, 5)
        s = by_slot(raw, low)
        inside = all(in_span(x, off, basis, piv) for x in s)
        dim = len(affine_basis(s)[1])
        res[name] = {"inside": bool(inside), "dimension": dim, "ok": bool(inside and dim == len(basis))}
    res["ok"] = res["sample_stim"]["ok"] and res["gt_api"]["ok"] and not [d for d in out["diagnostics"] if d["code"] not in REPORTED]
    return res


def minimise(n, layers, k=0):
    """Drop layers (keeping the final M) while the check still fails."""
    cur = list(layers)
    changed = True
    while changed:
        changed = False
        for i in range(len(cur) - 1):
            trial = cur[:i] + cur[i + 1:]
            try:
                if not check(n, trial, k=k)["ok"]:
                    cur, changed = trial, True
                    break
            except Exception:
                cur, changed = trial, True
                break
    return cur


def one(seed: int, with_slm: bool = False) -> dict:
    rng = random.Random(seed)
    n, layers, k = random_layers(rng, with_slm)
    try:
        r = check(n, layers, k=k)
    except Exception as ex:                                                  # a crash is a failure too
        r = {"n": n, "ok": False, "error": f"{type(ex).__name__}: {ex}"}
    r["seed"], r["slm"] = seed, k
    if not r["ok"]:
        small = minimise(n, layers, k)
        r["reproducer"] = text(small)
        (DESIGN / "repro").mkdir(parents=True, exist_ok=True)
        (DESIGN / "repro" / f"random_circuit_{seed}_slm{k}.stim").write_text(text(small) + "\n")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261014)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    require_ppvm()
    seeds = list(range(a.seed, a.seed + a.n))
    with ProcessPoolExecutor(a.workers) as ex:              # half the circuits without SLM atoms, half with data atoms in E2
        res = list(ex.map(one, seeds, [i % 2 == 1 for i in range(a.n)]))
    bad = [r for r in res if not r["ok"]]
    dims = [r.get("dimension", 0) for r in res]
    summary = dict(n=a.n, seed=a.seed, failures=len(bad), max_qubits=max(r["n"] for r in res), with_slm=sum(r["slm"] > 0 for r in res),
                   measurements=sum(r.get("measurements", 0) for r in res), random_dimension_total=sum(dims),
                   failed=[{k: r.get(k) for k in ("seed", "error", "reproducer", "sample_stim", "gt_api", "diagnostics")} for r in bad])
    (DESIGN / "check_random_circuits.json").write_text(json.dumps(summary, indent=1))
    print(f"{a.n} random circuits ({summary['with_slm']} with SLM atoms in E2), {summary['measurements']} measurements, total random dimension {sum(dims)}: {len(bad)} failures")
    for r in bad[:5]:
        print("  seed", r["seed"], "slm", r["slm"], r.get("error", ""), r.get("diagnostics", "")[:1] if r.get("diagnostics") else "", "reproducer:\n", r.get("reproducer"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
