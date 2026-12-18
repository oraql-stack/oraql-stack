# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""GHZ through the L3 compiler, checked against the independent density-matrix reference (overnight A6; needs PPVM).

Run: python -m scripts.check_ghz_compiled [shots]      (default 200000)
The 4-atom GHZ chain is written as a Stim circuit (H, CX chain, then M or MX on every atom), compiled by L3 with the
Rb-87 CalibrationRecord (moves, CZ, Raman, idle, readout noise and loss), and evaluated three ways:
  - oraql.backend.dm_reference (density matrix, no PPVM, written from the PPVM spec): exact expectations;
  - PPVM LossyPauliSum: exact, must equal the reference to 1e-9;
  - PPVM GeneralizedTableau: sampled parities, within 3 SE of the reference.
Expectations are in the no-loss sector (07 spec): S = [] is the survival of all four atoms.
Writes design/check_ghz_compiled.json.
"""
from __future__ import annotations

import json
import sys

import stim

from oraql.backend import ppvm_lowering as L
from oraql.backend.dm_reference import run_program
from oraql.backend.ppvm_env import require_ppvm
from oraql.circuit import stim_doc
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import DESIGN

OBS = {"z": [[], [0, 3], [0, 1], [0, 1, 2, 3]], "x": [[0, 1, 2, 3], [0, 1]]}


def main(shots=200_000):
    require_ppvm()
    rows, fails = [], []
    for basis in "zx":
        c = stim.Circuit("H 0\nTICK\nCX 0 1\nTICK\nCX 1 2\nTICK\nCX 2 3\nTICK\n" + ("M" if basis == "z" else "MX") + " 0 1 2 3")
        out = CP.compile_program(stim_doc.to_document(c), RC.load(), CP.Layout(4, slm=[]))
        assert not out["diagnostics"], out["diagnostics"]
        prog = out["native_program"]
        dm = run_program(prog)
        lps = L.lower(prog, "LPS")
        low = L.lower(prog, "GT", L.Config(emit_mode="python_api"))
        raw = L.run_gt_api(low, shots, 0 if basis == "z" else 1)
        slot_atom = dict(zip(low.measure_slots, low.measure_atoms))
        for S in OBS[basis]:
            ref = dm.expectation(S)
            exact, _ = L.run_ps(lps, S)
            cols = [low.measure_slots.index(s) for s in sorted(slot_atom) if slot_atom[s] in S]
            m, se = L.parity_estimate(raw, cols)
            z = (m - ref) / se
            row = dict(basis=basis, observable="".join(("Z" if basis == "z" else "X") + str(a) for a in S) or "survival",
                       dm=ref, lps=exact, lps_minus_dm=exact - ref, sampled=m, se=se, z=z, moves=sum(o["name"] == "move" for o in prog["ops"]),
                       duration_us=prog["total_duration_us"])
            rows.append(row)
            ok = abs(exact - ref) < 1e-9 and abs(z) < 3
            print(("PASS " if ok else "FAIL ") + f"{basis} {row['observable']:>14}: DM {ref:.6f}  LPS-DM {exact - ref:+.1e}  GT {m:.5f} ± {se:.5f} (z {z:+.2f})")
            if not ok:
                fails.append(row)
    (DESIGN / "check_ghz_compiled.json").write_text(json.dumps(dict(shots=shots, rows=rows, failures=len(fails)), indent=1))
    print("ALL OK" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 200_000))
