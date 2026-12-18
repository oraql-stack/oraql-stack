# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Worked 4-atom schedule of 04 section 8; writes design/native_worked_example.json.

Run: python -m scripts.native_schedule"""
import json
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.native.native_schedule import schedule, analyse
from scripts import native_example as EX
from oraql.paths import DESIGN

def main():
    cal = RC.load(); dur = RC.durations(cal)
    rec = schedule(dur, EX.OPS, EX.GROUPS, EX.AFTER)
    total, busy, idle = analyse(rec, EX.AFTER)
    print("exact durations (us):", {k: round(v, 7) for k, v in dur.items() if k in ('global_r','rx','move','cz','measure')})
    for r in rec:
        print(f"op{r['op_id']} {r['name']:8s} {str(r['targets']):14s} start={r['start_us']:.7f} dur={r['duration_us']:.7f} slack={r['slack_us']:.7f}")
    print("total_duration_us", total)
    # rounded durations as used in the hand calculation
    hand = dict(dur); hand["cz"] = 0.297
    rec_h = schedule(hand, EX.OPS, EX.GROUPS, EX.AFTER); th, bh, ih = analyse(rec_h, EX.AFTER)
    print("hand-rounded cz=0.297: total", round(th, 6), "busy", {a: round(v, 3) for a, v in bh.items()}, "idle", {a: round(v, 3) for a, v in ih.items()})
    print("idle pz:", {a: f"{NZ.idle_pauli1(ih[a], cal)[2]:.3e}" for a in ih}, "idle loss:", {a: f"{NZ.idle_loss(ih[a], cal):.3e}" for a in ih})
    out = dict(total_duration_us=total, ops=rec)
    (DESIGN / "native_worked_example.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
