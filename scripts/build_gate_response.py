# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The GateResponse of the CZ against rabi_rel_sigma for a profile (default rb87_evered2023).

Run: python -m scripts.build_gate_response [profile]   (about two minutes: 29 cz_record calls)
Writes packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/GateResponse_<profile>.json, for
consumers that price Rabi noise without running L2. A rerun with unchanged physics leaves the file unchanged; rerun it
after any change to L1 or L2 that moves the CZ error.
"""
import json
import sys

from oraql.contracts.schema import errors
from oraql.paths import OUT as WRITE_ROOT, SCHEMA_EXAMPLES
from oraql.pulse import response


def main(profile: str = "rb87_evered2023") -> None:
    doc = response.rabi_response(profile)
    errs = errors(doc, "gate_response.json")
    assert not errs, errs[:1]
    curve = doc["curves"][0]
    assert curve["max_interpolation_error"] < 5e-5, curve["max_interpolation_error"]
    out = SCHEMA_EXAMPLES / f"GateResponse_{profile}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{profile}: physical_ref {doc['physical_ref']}, CZ error {curve['values'][0]:.4e} at sigma 0, "
          f"{response.interpolate(curve, 0.01):.4e} at 1 %; interpolation error at probes {curve['max_interpolation_error']:.1e}")
    print("wrote", out.relative_to(WRITE_ROOT))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rb87_evered2023")
