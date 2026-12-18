# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""What is left of the twirl error once the state-dependent departures are in? The untwirled Lindblad CZ against three twirled records.

`leakage_twirl` compared the untwirled CZ with the *averaged* twirled record and found 2e-3 to 9e-3 on single observables, with
survival equal. The suspect is the survivor bias of state-dependent departures (an atom that leaves from |1> but not from |0>
leaves the survivors biased towards |0>), which the averaged record cannot show. Here the same circuits run with
  * `averaged`: the record as in `leakage_twirl`;
  * `state_dependent`: `build_record(state_dependent=True)` (`p_depart_shape`);
  * `sd_lone`: with `lone_atom=True` as well (the Lindblad model's own Pauli error on a lone atom).
The remaining difference to the untwirled map is the part of the twirl that these options do not represent.
Also the postselected logical error rate of the repetition-code memory (data in |00> and |11>), for scale: untwirled against each.

Run: python -m scripts.leakage_twirl_residual      (writes design/leakage_twirl_residual.json)
"""
from __future__ import annotations

import json

from oraql.backend.dm_reference import run_branching, run_program
from oraql.paths import DESIGN
from oraql.pulse import twirl as T
from oraql.contracts.estimands import P_FAIL_ANY
from scripts.leakage_state_dependent import postselected
from scripts.leakage_twirl import ghz_program, memory_program, model_maps, normalised, untwirled, zproducts
from scripts.leakage_validation import rep_code
from scripts.repump_importance import program as reuse_program


def records():
    return {"averaged": T.build_record(generated_at="t", lone_atom=False)[0],
            "state_dependent": T.build_record(generated_at="t", state_dependent=True, lone_atom=False)[0],
            "sd_lone": T.build_record(generated_at="t", state_dependent=True, lone_atom=True)[0]}


def study():
    recs = records()
    _, theta, M = model_maps(noise=True)
    out = dict(circuits={}, logical={})
    circuits = {
        "GHZ-3 chain": (lambda r: ghz_program(3, r), lambda dm: zproducts(dm, 3)),
        "GHZ-3 with a reset and reuse": (lambda r: reuse_program(1, r, 1, True), lambda dm: zproducts(dm, 3)),
        "ancilla-reuse X memory, 2 rounds": (lambda r: memory_program(2, r), lambda dm: {"X0X2": dm.expectation([0, 2]), "X1": dm.expectation([1]), "survival": dm.expectation([])}),
        "ancilla-reuse X memory, 4 rounds": (lambda r: memory_program(4, r), lambda dm: {"X0X2": dm.expectation([0, 2]), "X1": dm.expectation([1]), "survival": dm.expectation([])}),
    }
    for name, (build, obs) in circuits.items():
        un = obs(run_program(untwirled(build(recs["averaged"]), M, theta)))
        nun = normalised(un)
        row = {}
        for rn, rec in recs.items():
            tw = obs(run_program(build(rec)))
            nt = normalised(tw)
            diff = {o: nun[o] - nt[o] for o in nun}
            worst = max(diff.items(), key=lambda kv: abs(kv[1]))
            row[rn] = dict(largest_normalised=dict(observable=worst[0], value=worst[1]), survival_diff=un["survival"] - tw["survival"])
        out["circuits"][name] = row
        print(f"{name:<34} " + "  ".join(f"{rn}: {v['largest_normalised']['value']:+.1e} ({v['largest_normalised']['observable']})" for rn, v in row.items()), flush=True)
    for ones, lab in ((False, "|00>"), (True, "|11>")):
        un_acc, un_pl = postselected(run_branching(untwirled(rep_code(3, 1, True, record=recs["averaged"], ones=ones), M, theta)), 3)
        r = dict(untwirled={"acceptance": un_acc, P_FAIL_ANY: un_pl})
        for rn, rec in recs.items():
            acc, pl = postselected(run_branching(rep_code(3, 1, True, record=rec, ones=ones)), 3)
            r[rn] = {"acceptance": acc, P_FAIL_ANY: pl, "relative_to_untwirled": (pl - un_pl) / un_pl if un_pl else None}
        out["logical"][lab] = r
        print(f"P_fail, data {lab}: untwirled {un_pl:.3e}; " + "; ".join(f"{rn} {r[rn][P_FAIL_ANY]:.3e} ({r[rn]['relative_to_untwirled']:+.0%})" for rn in recs), flush=True)
    (DESIGN / "leakage_twirl_residual.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    study()
