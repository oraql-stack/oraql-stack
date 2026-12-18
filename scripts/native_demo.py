# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Build the worked 4-atom NativeProgram (04 spec), validate it against the schema and check invariants."""
import json, math, sys, hashlib
from oraql.contracts.schema import errors
from oraql.contracts.versions import version
from oraql.native import native_schedule as S
from oraql.native import record as RC
from scripts import native_example as EX
from oraql.native import noise as N

from oraql.paths import DESIGN as D
cal = RC.load()


def noise_for(name, tg):
    return N.noise_for(name, tg, cal)

def build():
    rec = S.schedule(RC.durations(cal), EX.OPS, EX.GROUPS, EX.AFTER); total, busy, idle = S.analyse(rec, EX.AFTER)
    ops = []
    for r in rec:
        i = r["op_id"]; name = r["name"]; tg = r["targets"]
        if name == "measure":
            continue
        o = dict(op_id=i, name=name, targets=tg, start_us=r["start_us"], duration_us=r["duration_us"], source_op=i)
        if i in EX.ZONE: o["zone"] = EX.ZONE[i]
        if i in EX.GROUPS: o["parallel_group"] = EX.GROUPS[i]
        if name in ("rx", "global_r"): o["params"] = [math.pi / 2]
        if name == "move": o["params"] = list(EX.MOVE_VEC[i])
        o["noise"] = noise_for(name, tg)
        ops.append(o)
    m = [r for r in rec if r["name"] == "measure"][0]
    nid = max(o["op_id"] for o in ops) + 1
    for slot, a in enumerate(range(4)):          # one measure op per atom, unique slot
        ops.append(dict(op_id=nid + slot, name="measure", targets=[a], start_us=m["start_us"], duration_us=m["duration_us"],
                        source_op=10, measure_slot=slot, parallel_group=3, noise=noise_for("measure", [a])))
    N.fill_idle(ops, total, 4, lambda a, g: N.idle_channels(a, g, cal))
    ops.sort(key=lambda o: (o["start_us"], o["op_id"]))
    sha = hashlib.sha256(json.dumps(cal, sort_keys=True).encode()).hexdigest()[:16]
    return dict(schema_version=version("native_program.json"), n_atoms=4, calibration_ref=sha, ops=ops, total_duration_us=total), idle

START = {0: (0.0, 0.0), 1: (14.0, 0.0), 2: (30.0, 0.0), 3: (44.0, 0.0)}   # um
C6 = 28800.0   # MHz um^6, physical parameters c6_ghz_um6 = 28.8 GHz um^6 (2 pi factor dropped, V/2pi in MHz)

def geometry():
    """Track positions through the moves and return, at each cz, the pair separation, V/2pi and the nearest
    non-participant atom that is in the same zone."""
    pos = dict(START); out = []
    ops = sorted(build()[0]["ops"], key=lambda o: o["start_us"] + o["duration_us"])
    for o in ops:
        if o["name"] == "move":
            a = o["targets"][0]; pos[a] = (pos[a][0] + o["params"][0], pos[a][1] + o["params"][1])
        if o["name"] == "cz":
            a, b = o["targets"]
            d = math.dist(pos[a], pos[b])
            zone_y = 30.0 if o["zone"] == "E2" else 0.0
            others = [c for c in pos if c not in o["targets"] and abs(pos[c][1] - zone_y) < 5.0]
            # nearest atom of the other pair in the same zone (minimum over cz participants)
            dn = min([min(math.dist(pos[c], pos[a]), math.dist(pos[c], pos[b])) for c in others], default=float("inf"))
            out.append(dict(op=o["op_id"], zone=o["zone"], pair=o["targets"], d_um=d, V_MHz=C6 / d ** 6,
                            nearest_other_um=dn, V_other_MHz=(C6 / dn ** 6 if dn < float("inf") else 0.0)))
    return out

def check(prog):
    fails = []
    def ck(c, m):
        print(("PASS " if c else "FAIL ") + m)
        if not c: fails.append(m)
    errs = errors(prog, "native_program.json")
    ck(not errs, f"NativeProgram validates against native_program.json ({len(prog['ops'])} ops) {errs[:1]}")
    ops = prog["ops"]
    ck(abs(prog["total_duration_us"] - max(o["start_us"] + o["duration_us"] for o in ops)) < 1e-9, "inv 3: total_duration_us = max end")
    byg = {}
    for o in ops:
        if "parallel_group" in o: byg.setdefault(o["parallel_group"], []).append(o)
    ck(all(len({o["start_us"] for o in g}) == 1 and len([a for o in g for a in o["targets"]]) == len({a for o in g for a in o["targets"]}) for g in byg.values()),
       "inv 1: parallel groups have equal start and disjoint targets")
    ok = True
    for a in range(prog["n_atoms"]):
        iv = sorted((o["start_us"], o["start_us"] + o["duration_us"]) for o in ops if a in o["targets"])
        ok &= all(iv[k][1] <= iv[k + 1][0] + 1e-9 for k in range(len(iv) - 1))
        ok &= abs(sum(e - s for s, e in iv) - prog["total_duration_us"]) < 1e-6    # busy + idle ops tile [0, T] exactly
    ck(ok, "inv 2: no overlap per atom; busy ops plus idle ops tile [0, T] exactly")
    slots = [o["measure_slot"] for o in ops if o["name"] == "measure"]
    ck(len(slots) == len(set(slots)) == 4, "inv 6: unique measure_slot")
    ck(all(not set(o.get("spectators", [])) & set(o["targets"]) for o in ops), "inv 5: spectators are not targets")
    ck(all(len(c["p"]) in N.P_LENGTHS[c["kind"]] for o in ops for c in o["noise"]), "inv 4: channel p length per kind")
    ck(all(sum(c["p"]) <= 1 for o in ops for c in o["noise"] if c["kind"] in ("pauli1", "pauli2")), "inv 4: Pauli channels sum <= 1")
    g = geometry()
    ck(all(abs(x["d_um"] - 2.0) < 1e-9 for x in g), "geometry: every cz pair sits at the 2 um gate spacing")
    ck(all(x["V_other_MHz"] < 0.01 * 4.6 for x in g), "geometry: coupling to any non-participant in the zone is below 1% of Omega/2pi = 4.6 MHz")
    return fails

if __name__ == "__main__":
    prog, idle = build()
    (D / "examples").mkdir(exist_ok=True)
    (D / "examples" / "native_4atom.json").write_text(json.dumps(prog, indent=1))
    print("total_duration_us", prog["total_duration_us"])
    print("idle by atom (us)", {a: round(v, 4) for a, v in idle.items()})
    for g in geometry():
        print("cz op%d zone %s pair %s: d=%.2f um V/2pi=%.1f MHz; nearest other atom in zone %.1f um, V/2pi=%.2e MHz"
              % (g["op"], g["zone"], g["pair"], g["d_um"], g["V_MHz"], g["nearest_other_um"], g["V_other_MHz"]))
    sys.exit(1 if check(prog) else 0)
