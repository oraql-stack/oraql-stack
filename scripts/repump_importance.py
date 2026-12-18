# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""How much do the two leakage features PPVM's Stim text lacks matter at physical rates? (no PPVM needed)

Exact density-matrix expectations (`oraql.backend.dm_reference`, four levels per atom) of GHZ-3 with the middle atom reset
and reused, for the compiled record's leak and loss channels scaled by 1 (physical) and 30 (the upstream request's
scale). Four models of the same circuit:

  full         leakage tracked: joint CZ table and alone rule, a reset repumps a leaked atom    (the physics)
  no_repump    as full, but a reset leaves a leaked atom leaked                                  (PPVM Stim-text `R`)
  indep        as full, but independent leak and loss per atom after a CZ                        (no joint table)
  neither      both of the above
  as_loss      leakage counted as loss (the compiler's default)                                  (for reference)

Reported per Z-product: the shift from `full` and the shots a sampler needs to see it at 3 sigma, (3 / shift)^2 (a
Z-product estimated from N shots has a standard error of about 1 / sqrt(N)). Writes design/repump_importance.json.

Run: python -m scripts.repump_importance
"""
from __future__ import annotations

import itertools
import json
import math

from oraql.backend.dm_reference import run_program
from oraql.lab.programs import scale_classes
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.paths import DESIGN

SCALES = (1, 30)
MODELS = {"full": dict(corr=True, repump=True), "no_repump": dict(corr=True, repump=False),
          "indep": dict(corr=False, repump=True), "neither": dict(corr=False, repump=False)}


def circuit(reuses: int) -> list[tuple]:
    """GHZ-3 by CX(0,1), CX(1,2), then `reuses` times: reset atom 1, CX(0,1), CX(1,2). CX = ry(pi/2) CZ ry(-pi/2) on the target."""
    ops = [("ry", [0], math.pi / 2)]
    cx = lambda c, t: [("ry", [t], -math.pi / 2), ("cz", [c, t], None), ("ry", [t], math.pi / 2)]
    ops += cx(0, 1) + cx(1, 2)
    for _ in range(reuses):
        ops += [("reset", [1], None)] + cx(0, 1) + cx(1, 2)
    return ops + [("measure", [0, 1, 2], None)]


def program(reuses: int, record: dict, scale: float, corr: bool, leakage: str = "track") -> dict:
    ops = []
    for name, tg, theta in circuit(reuses):
        for t in ([[a] for a in tg] if name == "measure" else [tg]):     # one measure op per atom, slot = atom
            i = len(ops)
            op = dict(op_id=i, name=name, targets=t, start_us=float(i), duration_us=1.0, source_op=i,
                      noise=NZ.noise_for(name, t, record, corr_loss=corr, leakage=leakage))
            if theta is not None:
                op["params"] = [theta]
            if name == "measure":
                op["measure_slot"] = t[0]
            ops.append(op)
    prog = dict(n_atoms=3, ops=ops)
    return scale_classes(prog, {"loss": scale}) if scale != 1 else prog


def zproducts(dm) -> dict:
    return {"".join(map(str, S)) or "survival": dm.expectation(list(S))
            for r in range(4) for S in itertools.combinations(range(3), r)}


def study(reuses: int, scale: float, record: dict) -> dict:
    out = {}
    for name, m in MODELS.items():
        out[name] = zproducts(run_program(program(reuses, record, scale, m["corr"]), repump=m["repump"]))
    out["as_loss"] = zproducts(run_program(program(reuses, record, scale, True, "as_loss")))
    return out


def main():
    record = RC.load()
    rows, report = [], {}
    for reuses in (1, 2):
        for scale in SCALES:
            res = study(reuses, scale, record)
            report[f"reuses{reuses}_scale{scale}"] = res
            for obs in res["full"]:
                for model in list(MODELS) + ["as_loss"]:
                    if model == "full":
                        continue
                    d = res[model][obs] - res["full"][obs]
                    rows.append((reuses, scale, obs, model, res["full"][obs], d, (3 / d) ** 2 if abs(d) > 1e-12 else math.inf))
    DESIGN.mkdir(exist_ok=True)
    (DESIGN / "repump_importance.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("reuses scale observable model          full        shift   shots to see at 3 sigma")
    for reuses, scale, obs, model, full, d, n in rows:
        if model in ("no_repump", "indep", "neither") and obs != "survival":
            print(f"{reuses:>6} {scale:>5} {obs:>10} {model:<10} {full:>10.5f} {d:>+12.2e} {n:>14.3g}")


if __name__ == "__main__":
    main()
