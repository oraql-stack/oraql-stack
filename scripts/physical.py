# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Rule checks for every device profile; writes packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/PhysicalParameters_<profile>.json.

Run: python -m scripts.physical"""
import json
from oraql.physical.physical import (blockade_radius_um, check, counts, doc_hash, interaction_mhz, load, rates,
                                    to_document)
from oraql.physical.physical import PROFILES, DEFAULT
from oraql.paths import SCHEMAS

def main():
    ok = True
    for pid in PROFILES:
        pr = load(pid)
        doc = to_document(params=pr)
        rb = blockade_radius_um(params=pr); s = pr.get("gate_spacing_um"); om = pr.get("rabi_two_photon_mhz")
        print(f"== {pid}: {PROFILES[pid].TITLE}")
        print(f"C6/2pi = {pr.get('c6_ghz_um6'):.4g} GHz um^6, R_b = {rb:.4f} um, V(R_b)/2pi = {interaction_mhz(rb, params=pr):.4f} MHz")
        print(f"V({s:g} um)/2pi = {interaction_mhz(s, params=pr):.2f} MHz, V/Omega = {interaction_mhz(s, params=pr) / om:.1f}")
        print({k: round(v, 5) for k, v in rates(pr).items()})
        fails = check(pid)
        for m in fails: print("FAIL", m)
        ok &= not fails
        print("counts", counts(pid), "sha", doc_hash(doc)[:12])
        json.dump(doc, open(f"{SCHEMAS}/examples/PhysicalParameters_{pid}.json", "w"), indent=1)
        if pid == DEFAULT:
            json.dump(doc, open(f"{SCHEMAS}/examples/PhysicalParameters_rb87.json", "w"), indent=1)
    assert abs(interaction_mhz(2.0, params=load("rb87_evered2023")) - 450) < 1e-9
    print("ALL OK" if ok else "FAILURES")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
