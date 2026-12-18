# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""ARC -> packages/oraql-atoms/src/oraql/physical/data/atomic_data.json and design/atomic_data.log. Needs ARC.

Run: python -m scripts.atomic_data"""
import json
from oraql.physical.atomic_data import compute, CITED
from oraql.paths import ATOMIC_DATA as OUT_JSON, DESIGN

OUT_LOG = DESIGN / "atomic_data.log"

def main():
    data = compute()
    json.dump(data, open(OUT_JSON, "w"), indent=1)
    lines = [f"ARC {data['arc_version']}", "| state | quantity | ARC | cited | ARC/cited | cited source |", "|---|---|---|---|---|---|"]
    for key, d in data["states"].items():
        for q, e in d.items():
            c = CITED.get(key, {}).get(q)
            lines.append(f"| {key} | {q} | {e['value']:.4g} | " + (f"{c[0]:.4g} | {e['value'] / c[0]:.3f} | {c[1]} |" if c else "- | - | not cited |"))
    lines += ["", "| Pulser device | Rb nS | C6 Pulser | C6 ARC | ARC/Pulser | min distance (um) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['device']} | {r['n']} | {r['c6_pulser_ghz_um6']:.4g} | {r['c6_arc_ghz_um6']:.4g} | {r['c6_arc_ghz_um6'] / r['c6_pulser_ghz_um6']:.3f} | {r['min_atom_distance_um']:g} |" for r in data["pulser"]]
    open(OUT_LOG, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
