# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""L2 product: the CalibrationRecord of the default profile, the input of L3.

Run: python -m scripts.build_calibration
Writes packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json. `generated_at` is pinned to GENERATED_AT so a rerun with
unchanged physics leaves the file unchanged; bump it when the physics changes.
"""
import json

from oraql.contracts.schema import errors
from oraql.physical import physical as ph
from oraql.pulse import calibration as C
from oraql.pulse import twirl as T
from oraql.paths import OUT as WRITE_ROOT, SCHEMA_EXAMPLES

GENERATED_AT = "2026-12-04T12:00:00Z"   # bumped: the echo choice per stretch (2026-12-04); before, v0.2.0, the axial mode in the thermal T2* and PPVM v0.2.0 (2026-12-02)
OUT = SCHEMA_EXAMPLES / "CalibrationRecord_rb87.json"


def main():
    rec, _ = T.build_record(phys_hash=ph.doc_hash(ph.to_document())[:16], generated_at=GENERATED_AT, params=ph.load())
    rec = json.loads(json.dumps(rec, default=float))
    errs = errors(rec, "calibration_record.json")
    assert not errs, errs[:1]
    for s in (0.3, 3.0, 10.0):                   # the noise sweep range must stay physical
        assert not errors(C.scale_record(rec, s), "calibration_record.json")
    OUT.write_text(json.dumps(rec, indent=1))
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    print(f"{ph.DEFAULT}: physical_ref {rec['physical_ref']}, cz protocol {rec['cz_protocol']}, "
          f"cz Pauli sum {sum(cz['pauli2']['p']):.4e}, cz loss {cz['p_loss']}")
    print("wrote", OUT.relative_to(WRITE_ROOT))


if __name__ == "__main__":
    main()
