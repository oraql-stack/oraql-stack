# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate schemas, examples, diagram and design/01_architecture.md. Run from the repo root: python -m scripts.build_architecture"""
import json
from oraql.contracts import contracts as C
from oraql.contracts.contract_examples import examples
from scripts import architecture_diagram

from oraql.paths import TEMPLATES
from oraql.paths import DESIGN as D, SCHEMAS

def main():
    (SCHEMAS / "examples").mkdir(parents=True, exist_ok=True)
    for fn, s in C.build_schemas().items():
        (SCHEMAS / fn).write_text(json.dumps(s, indent=2) + "\n")
    for name, ex in examples().items():
        (SCHEMAS / "examples" / f"{name}.json").write_text(json.dumps(ex, indent=2) + "\n")
    architecture_diagram.draw(str(D / "architecture_diagram.png"), str(D / "architecture_diagram.svg"),
                              str(D / "architecture_diagram_nodes.json"))
    idx = []
    for c in C.CONTRACTS:
        idx.append(f"| `{c.name}` | {c.pair} | {c.producer} | {c.consumer} | {c.status} | {c.reuse} | [{c.file}](../packages/oraql-contracts/src/oraql/contracts/data/schemas/{c.file}) |")
    sections = []
    n = 0
    for pair, a, b, names in C.PAIRS:
        n += 1
        sections.append(f"### 5.{n} Interface {a} / {b}\n")
        for name in names:
            c = next(x for x in C.CONTRACTS if x.name == name)
            sections.append(f"#### Contract `{c.name}`\n")
            sections.append(f"Producer: {c.producer}. Consumer: {c.consumer}. Schema: [{c.file}](../packages/oraql-contracts/src/oraql/contracts/data/schemas/{c.file}). Status: {c.status}.\n")
            sections.append(f"Reuse: {c.reuse}.\n")
            file_recs = [r for r in C.RECORDS if r.file == c.file]
            for r in file_recs:
                sections.append(f"`{r.name}`: {r.desc}\n")
                sections.append(C.record_table(r) + "\n")
            sections.append("Invariants:\n")
            for i, inv in enumerate(c.invariants, 1):
                sections.append(f"{i}. {inv}")
            sections.append("")
        if pair == "L1-L2":
            sections.append("Shared records (`Diagnostic`, `Pauli1Probs`, `Pauli2Probs`, `ApproximationNote`) are in [schemas/common.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/common.json), section 5.6.\n")
    n += 1
    sections.append(f"### 5.{n} Shared records\n")
    for r in [r for r in C.RECORDS if r.file == "common.json"]:
        sections.append(f"`{r.name}`: {r.desc}\n")
        sections.append(C.record_table(r) + "\n")
    t = (TEMPLATES / "architecture.template.md").read_text()
    t = t.replace("{{index}}", "\n".join(idx)).replace("{{pair_sections}}", "\n".join(sections))
    t = t.replace("section 5.6", f"section 5.{n}")
    (D / "01_architecture.md").write_text(t)

if __name__ == "__main__":
    main()
