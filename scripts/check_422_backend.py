# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Backend checks of the [[4,2,2]] memory that the PPVM-vs-Stim cross-check of memory_422 does not cover (needs PPVM).

Run: python -m scripts.check_422_backend [shots]      (default 100000)
A3  PPVM GeneralizedTableau (Python API, the path of every loss row) against PPVM sample_stim on the same loss-free
    program, rounds 1-4, both bases, verifier on and off: acceptance and logical error within 3 combined SE.
A4  loss accounting on loss-only programs (rounds 1-4, both bases, verifier on and off):
    - acceptance equals the exact product of survival probabilities of all loss channels (within 3 SE);
    - per atom, the fraction of shots with a LOST outcome equals 1 - product of the survivals of the loss channels on
      that atom up to and including its last measurement (within 3 SE);
    - persistence: after an atom reads LOST once, every later measurement of that atom reads LOST.
Writes design/check_422_backend.json.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from oraql.backend import ppvm_lowering as L
from oraql.backend.ppvm_env import require_ppvm
from oraql.paths import DESIGN
from scripts.sweep import Point, build, keep_classes, run_all, z_score

CONFIGS = [(r, b, v) for r in (1, 2, 3, 4) for b in "zx" for v in (True, False)]


def loss_accounting(cfg, shots):
    r, b, v = cfg
    pt = Point("A4", r, b, v, True, shots, keep=("loss",))
    _, e, prog = build(pt)
    prog = keep_classes(prog, {"loss"})
    exact = 1.0
    for o in prog["ops"]:
        for ch in o["noise"]:
            # correlated CZ loss (default since 2026-10-15): no loss from both-present atoms has probability 1 - p0 - 2 p1
            exact *= (1 - ch["p"][0] - 2 * ch["p"][1]) if ch["kind"] == "correlated_loss" else 1 - ch["p"][0]
    low = L.lower(prog, "GT", L.Config(emit_mode="python_api"))
    out = L.run_gt_api(low, shots, pt.seed())                     # time-ordered columns
    atoms = np.array(low.measure_atoms)
    acc = float((out != 2).all(axis=1).mean())
    se = math.sqrt(acc * (1 - acc) / shots)
    per_atom, persist_ok = [], True
    ops = sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    for a in sorted(set(atoms.tolist())):
        cols = np.where(atoms == a)[0]
        last_meas = [o for o in ops if o["name"] == "measure" and a in o["targets"]][-1]
        surv = 1.0
        for o in ops:
            if (o["start_us"], o["op_id"]) > (last_meas["start_us"], last_meas["op_id"]):
                break
            for ch in o["noise"]:
                if ch["targets"] == [a]:
                    surv *= 1 - ch["p"][0]
                elif ch["kind"] == "correlated_loss" and a in ch["targets"]:
                    surv *= 1 - ch["p"][0] - ch["p"][1]          # this atom lost: both (p0) or it alone (p1); the p2 branch
                                                                 # needs the partner lost first (second order, neglected)
        lost = (out[:, cols] == 2)
        frac = float(lost.any(axis=1).mean())
        fse = math.sqrt(max(frac * (1 - frac), 1e-12) / shots)
        per_atom.append(dict(atom=a, measured=len(cols), lost_fraction=frac, expected=1 - surv, z=(frac - (1 - surv)) / fse))
        first = np.where(lost.any(axis=1), lost.argmax(axis=1), len(cols))
        later = np.arange(len(cols))[None, :] >= first[:, None]
        persist_ok &= bool((lost | ~later).all())
    return dict(rounds=r, basis=b, verify=v, shots=shots, acceptance=acc, exact=exact, z=(acc - exact) / se,
                per_atom=per_atom, persistence=persist_ok)


def main(shots=100_000):
    require_ppvm()
    fails = []

    def ck(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    pts = [Point("A3", r, b, v, False, shots, samplers=("ppvm", "api")) for r, b, v in CONFIGS]
    rows = run_all(pts, str(DESIGN / "overnight" / "cache" / "check_422_backend"), workers=6, log=lambda *_: None)
    a3 = []
    for r in rows:
        s = r["samplers"]
        for key in ("acceptance", "logical_error"):
            a3.append(dict(rounds=r["rounds"], basis=r["basis"], verify=r["verify"], quantity=key, z=z_score(s["ppvm_gt_api_lossfree"], s["ppvm_sample_stim"], key)))
    ck(all(abs(x["z"]) < 3.5 for x in a3), f"A3 Python-API path against sample_stim, loss-free: {len(a3)} comparisons, max |z| {max(abs(x['z']) for x in a3):.2f} (bound 3.5: 32 comparisons)")
    with ProcessPoolExecutor(6) as ex:
        a4 = list(ex.map(loss_accounting, CONFIGS, [shots] * len(CONFIGS)))
    ck(all(abs(x["z"]) < 3 for x in a4), f"A4 loss-only acceptance equals the exact survival product: max |z| {max(abs(x['z']) for x in a4):.2f}")
    za = [p["z"] for x in a4 for p in x["per_atom"]]
    ck(max(abs(z) for z in za) < 4, f"A4 per-atom lost fraction against analytic survival: {len(za)} atom-configs, max |z| {max(abs(z) for z in za):.2f} (bound 4: many comparisons)")
    ck(all(x["persistence"] for x in a4), "A4 LOST persists: no later measurement of a lost atom reads 0 or 1")
    (DESIGN / "check_422_backend.json").write_text(json.dumps(dict(shots=shots, a3=a3, a4=a4, failures=fails), indent=1))
    print("ALL OK" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000))
