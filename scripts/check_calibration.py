# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Worked calibration update: Ramsey fit and CZ benchmark. Run: python -m scripts.check_calibration"""
import json
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.pulse import calibration as C
from oraql.paths import DESIGN

out = {}
e = ph.load().entry("t2star_rydberg_us")
before = T.cz_record()[1]["F_avg"]
# synthetic Ramsey fit result, in the CalibrationUpdate.FitResult shape (not measured data)
fit = {"name": "t2star_rydberg_us", "value": 2.4, "unit": "us", "stderr": 0.2}
u = C.blend(e, fit["value"], fit["stderr"], prior_sigma=0.5)
print("update:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in u.items()})
updated = C.apply_updates([u])
after = T.cz_record(params=updated)[1]["F_avg"]
print(f"CZ average fidelity before {before:.5f}, after {after:.5f}; entry source {updated.entry(e.name).source}")
out["ramsey_update"] = {"update": u, "F_before": before, "F_after": after}
# inverse use: which T2* reproduces the measured RB fidelity 99.48 %?
fm = ph.get("cz_fidelity_measured")
v = C.infer_from_cz_benchmark("t2star_rydberg_us", fm, 0.3, 10.0)
v2 = C.infer_from_cz_benchmark("rydberg_lifetime_us", fm, 5.0, 500.0)
print(f"T2* alone to reach F={fm}: {v:.3f} us ; Rydberg lifetime alone: {v2:.2f} us (each with the other fixed; not identifiable from one number)")
out["inverse"] = {"t2star_rydberg_us": v, "rydberg_lifetime_us": v2, "F_target": fm}
# update bounds are enforced
try:
    C.blend(e, 100.0, 0.1, prior_sigma=0.1); out["bounds"] = "NOT enforced"
except ValueError as ex:
    out["bounds"] = "enforced: " + str(ex); print("bounds check:", ex)
json.dump(out, open(f"{DESIGN}/calibration_demo.json", "w"), indent=1)
