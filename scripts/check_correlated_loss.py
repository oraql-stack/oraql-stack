# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""PPVM `correlated_loss_channel` including p2 > 0 (overnight A13; needs PPVM). Closes the "p2 untested" item of 07.

Run: python -m scripts.check_correlated_loss [shots]      (default 200000)
Semantics from packages/oraql-ppvm/src/oraql/backend/ppvm_target.md: p0 both atoms lost, p1 a named atom lost (so exactly one lost is 2 p1),
p2 the remaining atom lost given its partner is already lost. Two atoms, lowered through oraql.backend and sampled on
GeneralizedTableau:
  - both alive: the four loss patterns occur with 1 - p0 - 2 p1, p1, p1, p0 (chi-square, 3 dof);
  - atom 0 lost first (loss p = 1): atom 1 is lost with probability p2 (z test); and the mirror case.
Writes design/check_correlated_loss.json.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy import stats

from oraql.backend import ppvm_lowering as L
from oraql.backend.dm_reference import DM
from oraql.backend.ppvm_env import require_ppvm
from oraql.paths import DESIGN

P = [0.08, 0.05, 0.3]


def program(pre_lost: int | None) -> dict:
    ops = []
    if pre_lost is not None:
        ops.append(dict(op_id=0, name="idle", targets=[pre_lost], start_us=0.0, duration_us=1.0, source_op=-1,
                        noise=[dict(kind="loss", targets=[pre_lost], p=[1.0])]))
    ops.append(dict(op_id=len(ops), name="cz", targets=[0, 1], start_us=1.0, duration_us=1.0, source_op=0,
                    noise=[dict(kind="correlated_loss", targets=[0, 1], p=list(P))]))
    for a in (0, 1):
        ops.append(dict(op_id=len(ops), name="measure", targets=[a], start_us=2.0, duration_us=1.0, source_op=1, measure_slot=a, noise=[]))
    return {"schema_version": "0.1.0", "n_atoms": 2, "calibration_ref": "-", "ops": ops, "total_duration_us": 3.0}


def main(shots=200_000):
    require_ppvm()
    p0, p1, p2 = P
    out, fails = {}, []
    low = L.lower(program(None), "GT")
    lost = L.run_gt_api(low, shots, 0) == 2
    obs = np.array([np.sum(~lost[:, 0] & ~lost[:, 1]), np.sum(lost[:, 0] & ~lost[:, 1]), np.sum(~lost[:, 0] & lost[:, 1]), np.sum(lost[:, 0] & lost[:, 1])])
    exp = shots * np.array([1 - p0 - 2 * p1, p1, p1, p0])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    pval = float(stats.chi2.sf(chi2, 3))
    out["both_alive"] = dict(observed=obs.tolist(), expected=exp.tolist(), chi2=chi2, p_value=pval)
    ok = pval > 1e-3
    print(("PASS " if ok else "FAIL ") + f"both alive: patterns (none, only 0, only 1, both) {obs.tolist()} against {np.round(exp).astype(int).tolist()}, chi2 p {pval:.2f}")
    fails += [] if ok else ["both_alive"]
    for first in (0, 1):
        other = 1 - first
        low = L.lower(program(first), "GT")
        res = L.run_gt_api(low, shots, (1 + first) * shots)
        assert (res[:, first] == 2).all()
        f = float((res[:, other] == 2).mean())
        z = (f - p2) / math.sqrt(p2 * (1 - p2) / shots)
        out[f"atom{first}_lost_first"] = dict(fraction_other_lost=f, p2=p2, z=z)
        ok = abs(z) < 4
        print(("PASS " if ok else "FAIL ") + f"atom {first} lost first: atom {other} lost in {f:.4f} of shots against p2 = {p2} (z {z:+.2f})")
        fails += [] if ok else [f"atom{first}_lost_first"]
    dm = DM(2)                                   # the density-matrix reference implements the same semantics
    dm.loss(1.0, 0)
    dm.correlated_loss(P, 0, 1)
    out["dm_reference_p_other_lost"] = dm.lost_probability(1)
    ok = abs(out["dm_reference_p_other_lost"] - p2) < 1e-12
    print(("PASS " if ok else "FAIL ") + f"dm_reference: atom 1 lost with {out['dm_reference_p_other_lost']:.6f} after atom 0 (p2 = {p2})")
    fails += [] if ok else ["dm_reference"]
    (DESIGN / "check_correlated_loss.json").write_text(json.dumps(dict(shots=shots, p=P, failures=fails, **out), indent=1))
    print("ALL OK" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 200_000))
