# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""State-dependent departures on a small code, exactly and by sampling (docs/ppvm_leakage_report.md, section 4.4).

The code is the two-data-atom parity check of B2 (data atoms 0 and 2, ancilla 1 reused for `rounds` rounds, ancilla readout and
reset every round). It detects but does not correct, so the logical error rate is the postselected one: among shots in which
no atom is lost and every ancilla readout is 0, the fraction in which the final data parity is 1. It is computed

  * exactly from the density matrix that branches on every readout, with the departures averaged over the qubit state (the
    compiled record) and with them depending on the state (`p_depart_shape`, the Lindblad departures by input state, with the
    survivors' back-action);
  * by sampling the Python runner with the state-dependent record, which draws the departures with the exact state-dependent
    probability but cannot apply the survivors' back-action (a stabilizer shot cannot).

Run: python -m scripts.leakage_state_dependent    (writes design/leakage_state_dependent.json)
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np

from oraql.backend import ppvm_lowering as L
from oraql.backend.dm_reference import run_branching, run_program
from oraql.lab.programs import scale_classes
from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.pulse import twirl as T
from oraql.contracts.estimands import P_FAIL_ANY
from scripts.leakage_validation import estimate, rep_code
from scripts.repump_importance import program as reuse_program


def postselected(records: dict, rounds: int):
    """P(accepted), P(logical error | accepted) from a distribution over records (ancilla readouts, then the two data readouts)."""
    acc = err = 0.0
    for rec, p in records.items():
        if 2 in rec or any(rec[:rounds]):
            continue
        acc += p
        err += p * (rec[rounds] ^ rec[rounds + 1])
    return acc, err / acc


def sampled(out: np.ndarray, rounds: int):
    ok = (out != 2).all(1) & ~out[:, :rounds].any(1)
    n = int(ok.sum())
    k = int((out[ok][:, rounds] ^ out[ok][:, rounds + 1]).sum())
    return n / len(out), k / n, math.sqrt(max(k / n * (1 - k / n), 1e-30) / n)


def eigenstate_check(rec_sd, scale=30, shots=400_000) -> dict:
    """A CZ on atoms in definite states |00>, |01>, |10>, |11>: the sampling is exact there, so the runner must match the density matrix."""
    out = {}
    for prep, label in (([], "00"), ([1], "01"), ([0], "10"), ([0, 1], "11")):
        seq = [("rx", [a], math.pi) for a in prep] + [("cz", [0, 1], None), ("measure", [0], None), ("measure", [1], None)]
        ops = []
        for name, tg, th in seq:
            op = dict(op_id=len(ops), name=name, targets=tg, start_us=float(len(ops)), duration_us=1.0, source_op=len(ops),
                      noise=NZ.noise_for("cz", tg, rec_sd, leakage="track") if name == "cz" else [])
            if th is not None:
                op["params"] = [th]
            if name == "measure":
                op["measure_slot"] = tg[0]
            ops.append(op)
        prog = scale_classes(dict(n_atoms=2, ops=ops), {"loss": scale})
        exact = run_program(prog).expectation([])
        m, se = estimate(L.run_gt_presampled(L.lower(prog, "GT", L.Config(emit_mode="python_api")), shots, seed=3), [])
        out[label] = dict(survival_exact=exact, survival_runner=m, se=se, z=(m - exact) / se)
    return out


def entangled_check(rec_avg, rec_sd, scale=30, shots=400_000) -> dict:
    """GHZ-3 with a reset and reuse, where atoms are in superposition and entangled: the runner leaves out the survivors' tilt."""
    subs = [[]] + [list(c) for r in (1, 2, 3) for c in itertools.combinations(range(3), r)]
    p_sd, p_avg = reuse_program(1, rec_sd, scale, True), reuse_program(1, rec_avg, scale, True)
    dm_sd, dm_avg = run_program(p_sd), run_program(p_avg)
    out_sd = L.run_gt_presampled(L.lower(p_sd, "GT", L.Config(emit_mode="python_api")), shots, seed=7)
    rows = {}
    for S in subs:
        m, se = estimate(out_sd, S)
        e_sd, e_avg = dm_sd.expectation(S), dm_avg.expectation(S)
        key = "".join(map(str, S)) or "survival"
        rows[key] = dict(averaged=e_avg, exact_state_dependent=e_sd, runner=m, se=se, exact_shift=e_sd - e_avg, runner_shift=m - e_avg,
                         fraction_captured=(m - e_avg) / (e_sd - e_avg) if abs(e_sd - e_avg) > 5 * se else None)
    return rows


def main(rounds=3, exact_scales=(1, 5, 30), sampled_scales=(5, 30), shots=1_000_000):
    rec_avg, _ = T.build_record(generated_at="t", lone_atom=False)
    rec_sd, _ = T.build_record(generated_at="t", state_dependent=True, lone_atom=False)
    res = dict(rounds=rounds, rows=[], eigenstate_check=eigenstate_check(rec_sd), entangled_check=entangled_check(rec_avg, rec_sd))
    print("definite states, survival probability, runner against density matrix: z =", {k: round(v["z"], 1) for k, v in res["eigenstate_check"].items()})
    print("entangled GHZ-3 with reuse at 30x: shift of each product from the averaged model, exact | runner")
    for k, v in res["entangled_check"].items():
        print(f"  {k:<8} {v['exact_shift']:+.2e} | {v['runner_shift']:+.2e}" + (f"   ({v['fraction_captured']:.0%})" if v["fraction_captured"] is not None else ""))
    print(f"{rounds} rounds. Postselected logical error rate P_L (acceptance in brackets), data starting in |00> or |11>")
    print("scale  data   exact, averaged       exact, state-dependent    runner, state-dependent (sampled)")
    for sc in exact_scales:
        row = dict(scale=sc)
        for ones, lab in ((False, "|00>"), (True, "|11>")):
            a_acc, a_pl = postselected(run_branching(rep_code(rounds, sc, True, record=rec_avg, ones=ones)), rounds)
            s_acc, s_pl = postselected(run_branching(rep_code(rounds, sc, True, record=rec_sd, ones=ones)), rounds)
            r = dict(averaged={"acceptance": a_acc, P_FAIL_ANY: a_pl}, state_dependent_exact={"acceptance": s_acc, P_FAIL_ANY: s_pl})
            txt = ""
            if sc in sampled_scales:
                low = L.lower(rep_code(rounds, sc, True, record=rec_sd, ones=ones), "GT", L.Config(emit_mode="python_api"))
                acc, pl, se = sampled(L.run_gt_presampled(low, shots, seed=11), rounds)
                r["runner_state_dependent"] = {"acceptance": acc, P_FAIL_ANY: pl, "se": se, "shots": shots}
                txt = f"{pl:.3e} ± {se:.1e} ({acc:.4f})"
            row[lab] = r
            print(f"{sc:>5}  {lab}  {a_pl:.3e} ({a_acc:.4f})   {s_pl:.3e} ({s_acc:.4f})       {txt}")
        row["mean_of_00_and_11"] = dict(averaged=0.5 * (row["|00>"]["averaged"][P_FAIL_ANY] + row["|11>"]["averaged"][P_FAIL_ANY]),
                                        state_dependent_exact=0.5 * (row["|00>"]["state_dependent_exact"][P_FAIL_ANY] + row["|11>"]["state_dependent_exact"][P_FAIL_ANY]))
        print(f"{sc:>5}  mean   {row['mean_of_00_and_11']['averaged']:.3e}                {row['mean_of_00_and_11']['state_dependent_exact']:.3e}")
        res["rows"].append(row)
    (DESIGN / "leakage_state_dependent.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
