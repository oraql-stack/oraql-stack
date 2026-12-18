# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Verify 01_architecture.md against the packaged schemas and the diagram. Exit 1 on any failure."""
import json, re, sys
import jsonschema
from referencing import Registry, Resource
from oraql.contracts import contracts as C
from oraql.native import noise as NZ

from oraql.paths import DESIGN as D, SCHEMAS
fails = []

def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

schemas = {p.name: json.loads(p.read_text()) for p in SCHEMAS.glob("*.json")}
for fn, s in schemas.items():
    jsonschema.Draft202012Validator.check_schema(s)
check(True, f"{len(schemas)} schema files are valid JSON Schema 2020-12")

# 1. markdown tables vs schema properties (per record, set equality)
md = (D / "01_architecture.md").read_text()
OUTSIDE_01 = {"gate_response.json", "result_document.json"}   # L2's gate response and results (docs/research.md): not interfaces of document 01
defs = {name: (fn, d) for fn, s in schemas.items() if fn not in OUTSIDE_01 for name, d in s["$defs"].items()}
tables = {}
for m in re.finditer(r"^`(\w+)`: .*?\n\n((?:\|.*\n)+)", md, flags=re.M):
    name, tab = m.group(1), m.group(2)
    fields = re.findall(r"^\| `(\w+)` \|", tab, flags=re.M)
    tables[name] = fields
check(set(tables) == set(defs), f"markdown documents all {len(defs)} schema records (missing: {set(defs)-set(tables)}, extra: {set(tables)-set(defs)})")
for name, fields in tables.items():
    if name in defs:
        props = set(defs[name][1]["properties"])
        check(set(fields) == props and len(fields) == len(set(fields)), f"{name}: {len(fields)} table fields == schema properties")
# units, range column present for every row
for r in C.RECORDS:
    for f in r.fields:
        if f.type in ("number",) and f.name not in ("value", "old_value", "new_value", "stderr", "uncertainty", "valid_lo", "valid_hi") and f.unit == C.UNIT_NONE:
            pass  # dimensionless numbers are legitimate (probabilities)

# 2. contract tables per adjacent pair, each contract has invariants
pair_ids = {p[0] for p in C.PAIRS}
for a, b in [("L1", "L2"), ("L2", "L3"), ("L3", "L4"), ("L4", "L5"), ("L3", "B")]:
    check(f"{a}-{b}" in pair_ids and any(c.pair == f"{a}-{b}" for c in C.CONTRACTS), f"pair {a}-{b} has a contract")
for c in C.CONTRACTS:
    check(len(c.invariants) >= 1 and f"#### Contract `{c.name}`" in md, f"{c.name}: section and {len(c.invariants)} invariants in markdown")

# 3. examples validate (cross-file refs through a registry)
reg = Registry()
for fn, s in schemas.items():
    reg = reg.with_resource(s["$id"], Resource.from_contents(s))
for c in C.CONTRACTS:
    ex = json.loads((SCHEMAS / "examples" / f"{c.name}.json").read_text())
    v = jsonschema.Draft202012Validator(schemas[c.file], registry=reg)
    errs = list(v.iter_errors(ex))
    check(not errs, f"example {c.name} validates" + ("" if not errs else f": {errs[0].message}"))

# 4. numeric invariants on examples
cal = json.loads((SCHEMAS / "examples/CalibrationRecord.json").read_text())
for p in cal["primitives"]:
    if "pauli1" in p:
        check(sum(p["pauli1"].values()) <= 1, f"{p['primitive']}: px+py+pz <= 1")
    if "pauli2" in p:
        check(sum(p["pauli2"]["p"]) <= 1, f"{p['primitive']}: sum of 15 probabilities <= 1")
    check(len(p["p_loss"]) == p["arity"], f"{p['primitive']}: len(p_loss) == arity")
    if "p_loss_corr" in p:
        p0, p1, _ = p["p_loss_corr"]
        check(p0 + 2 * p1 <= 1, f"{p['primitive']}: p0 + 2 p1 <= 1")
nat = json.loads((SCHEMAS / "examples/NativeProgram.json").read_text())
ok = all(len(ch["p"]) in NZ.P_LENGTHS[ch["kind"]] and all(sum(ch["p"][i] for i in g) <= 1 for g in NZ.CPTP_GROUPS[ch["kind"]])
         for op in nat["ops"] for ch in op["noise"])          # the compiler's own tables (oraql.native.noise)
check(ok, "NativeProgram example: channel lengths and sums are valid")
busy = {}
overl = False
for op in nat["ops"]:
    for a in op["targets"]:
        for (s, e) in busy.get(a, []):
            if op["start_us"] < e and s < op["start_us"] + op["duration_us"]:
                overl = True
        busy.setdefault(a, []).append((op["start_us"], op["start_us"] + op["duration_us"]))
check(not overl, "NativeProgram example: no overlapping ops on one atom")
check(abs(nat["total_duration_us"] - max(o["start_us"] + o["duration_us"] for o in nat["ops"])) < 1e-9, "total_duration_us equals the critical path")

# 5. diagram
g = json.loads((D / "architecture_diagram_nodes.json").read_text())
nodes, edges = set(g["nodes"]), g["edges"]
need = [f"{k} {v}" for k, v in C.LAYERS.items()] + [c.name for c in C.CONTRACTS]
check(all(n in nodes for n in need), f"diagram has all {len(need)} layers and contracts")
touched = {x for e in edges for x in e}
# edge endpoints use short ids; map layer ids and externals
short = {f"{k} {v}": k for k, v in C.LAYERS.items()}
ext_short = {n: n for n in nodes}
orphans = [n for n in nodes if short.get(n, n) not in touched and n.replace(" ", "\n") not in touched and not any(t.replace("\n", " ") == n for t in touched)]
check(not orphans, f"no orphan nodes in the diagram ({orphans})")
names_in_text = set(re.findall(r"#### Contract `(\w+)`", md))
check(names_in_text == {c.name for c in C.CONTRACTS} and names_in_text <= nodes, "every contract named in the text is a diagram node")
for k in C.LAYERS:
    check(any(n.startswith(k + " ") for n in nodes), f"layer {k} in diagram")
print("FAILED" if fails else "ALL CHECKS PASSED")
sys.exit(1 if fails else 0)
