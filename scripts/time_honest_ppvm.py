# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""PPVM fast-path time of a plain and an honest record: the same memory experiment lowered and sampled with each.

The honest record changes probabilities only (same channel kinds and lengths), so the lowering and the cost should be the same. This lowers
the [[4,2,2]] memory (2 rounds, Z basis, default compile options) with each record to PPVM's Stim-text fast path (`emit_mode="stim_extended"`)
and samples it. Needs a PPVM build (scripts/install_ppvm.sh).

Run: python -m scripts.time_honest_ppvm      (writes design/time_honest_ppvm.json)
"""
from __future__ import annotations

import json
import time

from oraql.backend import ppvm_env
from oraql.backend import ppvm_lowering as L
from oraql.lab import pipeline as P
from oraql.lab import sinter_ppvm as SP
from oraql.paths import DESIGN
from oraql.pulse import twirl as T

SHOTS, REPEATS = 20000, 3


def main():
    ppvm_env.require_ppvm()
    recs = {"plain": T.build_record(generated_at="t")[0], "honest": T.build_record(generated_at="t", honest=True)[0]}
    out = dict(code="css_4_2_2", rounds=2, shots=SHOTS, repeats=REPEATS)
    for name, rec in recs.items():
        prog = P.memory_experiment(SP.code_spec("css_4_2_2"), 2, "z", rec)["native_program"]
        low = L.lower(prog, "GT", L.Config(emit_mode="stim_extended", policy="ignore"))
        L.run_gt_stim(low, 100)                               # warm up
        times = []
        for k in range(REPEATS):
            t0 = time.perf_counter()
            L.run_gt_stim(low, SHOTS, seed=k)
            times.append(time.perf_counter() - t0)
        out[name] = dict(seconds=min(times), shots_per_s=SHOTS / min(times), n_steps=len(low.steps))
        print(f"{name}: {SHOTS / min(times):.3g} shots/s ({len(low.steps)} steps)", flush=True)
    out["ratio_honest_over_plain"] = out["honest"]["seconds"] / out["plain"]["seconds"]
    (DESIGN / "time_honest_ppvm.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
