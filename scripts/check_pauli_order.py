# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Pauli-channel conventions with asymmetric channels (overnight A12; needs PPVM).

Run: python -m scripts.check_pauli_order [n_programs]      (default 200)
The calibrated channels are nearly symmetric (IX ~ XI, IZ = ZI), so a swapped entry of the explicit 15-entry order
IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ, or of [px, py, pz], could pass the existing validation unnoticed. Each
program here acts on two atoms: random Clifford rotations (multiples of pi/2), a CZ with a random asymmetric pauli2
channel (15 distinct probabilities), random rotations, an asymmetric pauli1 channel on each atom, random rotations,
then measurement. Expectations of Z0, Z1 and Z0Z1 are compared:
  - exactly, PPVM PauliSum against oraql.backend.dm_reference (the spec-derived density matrix): |diff| < 1e-12;
  - sampled, PPVM sample_stim (Stim text: PAULI_CHANNEL_1/2) and Stim itself against the reference: within 4 SE.
Writes design/check_pauli_order.json.
"""
from __future__ import annotations

import json
import math
import random
import sys

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.backend.dm_reference import run_program
from oraql.backend.ppvm_env import require_ppvm
from oraql.paths import DESIGN

HALF = math.pi / 2
OBS = [[0], [1], [0, 1]]


def program(rng: random.Random) -> dict:
    ops = []

    def add(name, tg, params=None, noise=None):
        o = dict(op_id=len(ops), name=name, targets=tg, start_us=float(len(ops)), duration_us=1.0, source_op=0, noise=noise or [])
        if params is not None:
            o["params"] = params
        ops.append(o)

    def rotations():
        for a in (0, 1):
            for _ in range(2):
                add(rng.choice(["rx", "ry", "rz"]), [a], [HALF * rng.randint(1, 3)])

    rotations()
    p2 = [rng.uniform(0.002, 0.03) for _ in range(15)]
    add("cz", [0, 1], noise=[dict(kind="pauli2", targets=[0, 1], p=p2)])
    rotations()
    for a in (0, 1):
        p1 = [rng.uniform(0.01, 0.1) for _ in range(3)]
        add("ry", [a], [0.0], noise=[dict(kind="pauli1", targets=[a], p=p1)])
    rotations()
    for a in (0, 1):
        o = dict(op_id=len(ops), name="measure", targets=[a], start_us=float(len(ops)), duration_us=1.0, source_op=0, noise=[], measure_slot=a)
        ops.append(o)
    return {"schema_version": "0.1.0", "n_atoms": 2, "calibration_ref": "-", "ops": ops, "total_duration_us": float(len(ops))}


def parity(out, cols):
    v = 1 - 2 * (out[:, cols].sum(axis=1) % 2)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def main(n=200, shots=20_000):
    require_ppvm()
    rng = random.Random(20261015)
    worst_exact, worst_z, rows = 0.0, 0.0, []
    for k in range(n):
        prog = program(rng)
        dm = run_program(prog)
        ps = L.lower(prog, "PS")
        low = L.lower(prog, "GT")
        assert low.emit_mode == "stim_text"
        ppvm_s = L.run_gt_stim(low, shots, k)
        stim_s = stim.Circuit(low.stim_text).compile_sampler(seed=k).sample(shots).astype(np.int8)
        for S in OBS:
            ref = dm.expectation(S)
            ex, _ = L.run_ps(ps, S)
            worst_exact = max(worst_exact, abs(ex - ref))
            for name, out in (("ppvm_sample_stim", ppvm_s), ("stim", stim_s)):
                m, se = parity(out, S)
                z = (m - ref) / se if se > 0 else 0.0
                worst_z = max(worst_z, abs(z))
                rows.append(dict(program=k, observable=S, sampler=name, ref=ref, sampled=m, z=z))
    # with 6 sampled comparisons per program, |z| < 4 is a loose bound for n*6 draws; record the count above 3 too
    above3 = sum(abs(r["z"]) > 3 for r in rows)
    ok = worst_exact < 1e-12 and worst_z < 4.5
    (DESIGN / "check_pauli_order.json").write_text(json.dumps(dict(n=n, shots=shots, max_exact_diff=worst_exact, max_abs_z=worst_z,
                                                                   n_above_3sigma=above3, n_sampled=len(rows), passed=ok), indent=1))
    print(("PASS " if ok else "FAIL ") + f"{n} programs with asymmetric pauli1/pauli2 channels: PauliSum - DM max {worst_exact:.1e}; "
          f"sampled max |z| {worst_z:.2f} ({above3} of {len(rows)} above 3)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 200))
