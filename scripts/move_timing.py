# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""What does timing moves by their distance change? (compile option move_timing; no PPVM needed, level fast.)

Every move pass lasts move_duration_us (200 us) by default, whatever its distance. With move_timing="distance" a pass
lasts as long as its longest move, T = sqrt(2 pi d / a_max) for a sine-acceleration profile, and its moves dephase over
that time. This compares the two for the [[4,2,2]], [[16,1,4]] and [[5,1,3]] memories (flags on and off), and sweeps
the peak acceleration a_max (L1 move_max_accel_um_us2, assumed) to see where unflagged [[5,1,3]] extraction beats
flagged, a claim of the manuscript. Level fast (Stim, no loss), scale 1, 3 rounds. Writes design/move_timing.json.

Run: python -m scripts.move_timing
"""
from __future__ import annotations

import json
import math

import sinter

from oraql.lab import experiment as X
from oraql.lab.sinter_ppvm import PPVMSampler
from oraql.paths import DESIGN

ROUNDS = 3
CODES = (("css_4_2_2", {}), ("bacon_shor", {}), ("five_qubit", {"flags": True}), ("five_qubit", {"flags": False}))
ACCELS = (1e-3, 2.2e-3, 1e-2, 1e-1)              # um/us^2; 2.2e-3 is the profile's assumed value
STOP = dict(max_shots=400_000, max_errors=500)


def _label(code: str, opts: dict) -> str:
    return code + "".join(f",{k}={v}" for k, v in opts.items())


def main():
    variants, rows = [], []
    for code, opts in CODES:
        base = {"code": code, "code_options": opts, "rounds": ROUNDS}
        variants.append({"label": f"{_label(code, opts)} fixed", **base})
        for a in ACCELS:
            variants.append({"label": f"{_label(code, opts)} distance a={a:g}", **base, "compile": {"move_timing": "distance"},
                             "overrides": {"move_max_accel_um_us2": a}})
    for v in variants:
        rep = X.compile_report({k: x for k, x in v.items() if k != "label"})
        v["round_time_us"] = rep["round_time_us"]
    tasks = X.tasks_for({"variants": [{k: x for k, x in v.items() if k != "round_time_us"} for v in variants], "level": "fast"})
    stats = sinter.collect(num_workers=6, tasks=tasks, custom_decoders={"ppvm": PPVMSampler()}, **STOP)
    by_label = {r["label"]: r for r in X.summarize(stats)}
    for v in variants:
        r = by_label[v["label"]]
        rows.append(dict(label=v["label"], code=v["code"], options=v["code_options"],
                         move_timing=(v.get("compile") or {}).get("move_timing", "fixed"),
                         max_accel_um_us2=(v.get("overrides") or {}).get("move_max_accel_um_us2"),
                         round_time_us=v["round_time_us"], shots=r["shots"], errors=r["errors"],
                         logical_error=r["logical_error"], logical_error_ci=r["logical_error_ci"]))
        print(f"{v['label']:45s} round {v['round_time_us']:8.0f} us  P_L {r['logical_error']:.3e} "
              f"[{r['logical_error_ci'][0]:.2e}, {r['logical_error_ci'][1]:.2e}]")
    flags = {}
    for a in (None, *ACCELS):
        pick = lambda f: next(r for r in rows if r["code"] == "five_qubit" and r["options"]["flags"] == f
                              and r["max_accel_um_us2"] == a)
        on, off = pick(True), pick(False)
        flags["fixed" if a is None else f"{a:g}"] = dict(flagged=on["logical_error"], unflagged=off["logical_error"],
                                                         unflagged_over_flagged=off["logical_error"] / on["logical_error"]
                                                         if on["logical_error"] else math.nan)
    (DESIGN / "move_timing.json").write_text(json.dumps({"rounds": ROUNDS, "level": "fast", "stop": STOP, "rows": rows,
                                                         "five_qubit_flags": flags}, indent=1))


if __name__ == "__main__":
    main()
