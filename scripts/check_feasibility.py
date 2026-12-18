# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""AOD and heating feasibility of the [[4,2,2]] memory schedules (overnight A9; no PPVM).

Run: python -m scripts.check_feasibility
With aod_split off and on (the default), verifier on and off, under the default motion compiler (lane routing): move passes per round, passes
breaking rule (a) or (b) of 04 section 4, round time, and the mean added motional quanta per atom per round with no
recooling. Checks that aod_split leaves no infeasible pass and that its programs meet the NativeProgram invariants.
Writes design/check_feasibility.json.
"""
import json
import sys
from collections import Counter

from oraql.native import compile as CP
from oraql.native import feasibility as F
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.lab import pipeline as P


def main():
    rows, fails = [], []
    q = ph.get("move_heating_quanta")
    for verify in (True, False):
        for split in (False, True):
            e1 = P.memory_422(1, "z", verify, RC.load(), aod_split=split)
            e4 = P.memory_422(4, "z", verify, RC.load(), aod_split=split)
            rep = F.aod_report(e1["positions"])
            kinds = Counter("intersection pickup" if "intersection" in v else v.split(" ", 2)[-1] for r in rep for v in r["violations"])
            h = F.heating(e4["native_program"], q)
            hr = F.heating(e4["native_program"], q, recool_on_reset=True)
            row = dict(verify=verify, aod_split=split, passes_round1=len(rep), infeasible_round1=sum(bool(r["violations"]) for r in rep),
                       violation_kinds=dict(kinds),
                       round_time_us=(e4["native_program"]["total_duration_us"] - e1["native_program"]["total_duration_us"]) / 3,
                       moves_per_atom_4_rounds=h["moves_per_atom"], nbar_per_round_max=h["max_nbar"] / 4,
                       nbar_peak_recool_on_reset=hr["max_nbar"],
                       invariants=CP.check_native_program(e4["native_program"]))
            rows.append(row)
            print(f"verify={verify!s:5} aod_split={split!s:5}: {row['infeasible_round1']}/{row['passes_round1']} passes infeasible, "
                  f"round {row['round_time_us']:.1f} us, max n-bar per round {row['nbar_per_round_max']:.2f} "
                  f"(peak {row['nbar_peak_recool_on_reset']:.2f} if reset recools)")
            if split and (row["infeasible_round1"] or row["invariants"]):
                fails.append(f"aod_split verify={verify}: {row['infeasible_round1']} infeasible, {row['invariants']}")
    (DESIGN / "check_feasibility.json").write_text(json.dumps(dict(quanta_per_move=q, rows=rows, failures=fails), indent=1))
    print("ALL OK" if not fails else f"FAILURES {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
