# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""`run_gt_presampled` against `run_gt_api` on programs with loss (needs PPVM).

Run: python -m scripts.check_presampled [shots]      (default 20000)
The presampled runner draws the independent channels (Pauli, two-qubit Pauli, readout flip, loss) for all shots with
numpy and applies only those that fire; it must sample the same distribution as run_gt_api. Compared on the [[4,2,2]]
memory (2 rounds, verifier on) and the Bacon-Shor memory (1 round), both with loss: per measurement column the LOST
and ONE fractions (max |z| < 4 over all columns), and the decoded acceptance and logical error (|z| < 3).
Writes design/check_presampled.json.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from oraql.backend import ppvm_lowering as L
from oraql.backend.ppvm_env import require_ppvm
from oraql.logical import bacon_shor as B
from oraql.logical import memory_422 as M
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.lab import pipeline as P
from scripts.sweep import by_slot


def column_z(a: np.ndarray, b: np.ndarray, value: int) -> float:
    pa, pb = (a == value).mean(axis=0), (b == value).mean(axis=0)
    se = np.sqrt(np.maximum(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b), 1e-12))
    return float(np.abs((pa - pb) / se).max())


def main(shots=20_000):
    require_ppvm()
    rows, fails = [], []
    for name, e, dec in (("422_r2", P.memory_422(2, "z", True, RC.load()), "422"),
                         ("bacon_shor_r1", P.bacon_shor(1, "z", RC.load()), "bs")):
        low = L.lower(e["native_program"], "GT", L.Config(emit_mode="python_api"))
        a = L.run_gt_api(low, shots, 101)
        b = L.run_gt_presampled(low, shots, 202)
        row = dict(program=name, shots=shots, columns=a.shape[1], lost_max_z=column_z(a, b, 2), one_max_z=column_z(a, b, 1))
        if dec == "422":
            da, db = M.decode(by_slot(a, low), e["circuit"]), M.decode(by_slot(b, low), e["circuit"])
            row["decode_z"] = {k: (da[k] - db[k]) / math.hypot(da[k + "_se"], db[k + "_se"]) for k in ("acceptance", "logical_error")}
        else:
            from oraql.testing.sweep import decoder_ready_text
            from scripts.sweep import CLASSES, keep_classes
            lf = L.lower(keep_classes(e["native_program"], set(CLASSES) - {"loss"}), "GT")
            text = decoder_ready_text(lf, e["circuit"])
            da = B.decode(by_slot(a, low), e["circuit"], text, lf.measure_slots)
            db = B.decode(by_slot(b, low), e["circuit"], text, lf.measure_slots)
            row["decode_z"] = {k: (da[k] - db[k]) / math.hypot(da[k + "_se"], db[k + "_se"]) for k in ("logical_error",)}
        ok = row["lost_max_z"] < 4 and row["one_max_z"] < 4 and all(abs(z) < 3 for z in row["decode_z"].values())
        print(("PASS " if ok else "FAIL ") + f"{name}: {row['columns']} columns, LOST max|z| {row['lost_max_z']:.2f}, ONE max|z| "
              f"{row['one_max_z']:.2f}; decoded z {', '.join(f'{k} {v:+.2f}' for k, v in row['decode_z'].items())}", flush=True)
        rows.append(row)
        fails += [] if ok else [name]
    (DESIGN / "check_presampled.json").write_text(json.dumps(dict(rows=rows, failures=fails), indent=1))
    print("ALL OK" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000))
