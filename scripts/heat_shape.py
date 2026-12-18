# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""How far the Gaussian heat charge is from the exact thermal shape, on compiled programs (2026-11-26, F2 of
the thermal bug-fix pass).

L3 charges the quanta an atom carries as a Gaussian detuning (`compile._heat_noise`, `idle.heat_variance`): the phase of a stretch has
variance V(N_first) B^2 + sum over moves of (V(N_after) - V(N_before)) R^2, and the coherence is exp(-half that). The quanta of a
thermal atom are Bose-Einstein, not Gaussian: two radial axes at mean n per axis give the coherence

    C(n, phi) = 1 / (1 + 4 n (n + 1) sin^2(phi / 2)),    phi = s x (signed time), s the shift per quantum,

whose tail is longer. Here each piece of the Gaussian's own decomposition is given that shape instead: the quanta carried in, at
n0 + N/2 per axis against the cold n0 over B, and each move's step, at n0 + N_after/2 against n0 + N_before/2 over the R left. For
small phases the two agree to n (n + 1) phi^2; the Gaussian is the larger (conservative) charge.

Run: python -m scripts.heat_shape          Writes design/heat_shape.json (about a minute).
"""
from __future__ import annotations

import json
import math
import warnings

from oraql.contracts import idle as IDLE
from oraql.contracts import transport as TP
from oraql.lab import pipeline as P
from oraql.logical import registry as R
from oraql.native import compile as C
from oraql.native import feasibility as F
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV

CODES = {"surface d3": lambda: R.rotated_surface(3), "unrotated surface d3": lambda: R.unrotated_surface(3),
         "[[4,2,2]]": lambda: R.css_4_2_2(True), "[[5,1,3]]": R.five_qubit, "Bacon-Shor": R.bacon_shor}


def coherence(n: float, phi: float) -> float:
    """Exact coherence of the thermal light shift, two radial axes at mean n quanta each, phase s x signed time."""
    return 1.0 / (1.0 + 4.0 * n * (n + 1.0) * math.sin(phi / 2.0) ** 2)


def stretch_pz(parts: list, quanta: dict, a: int, thermal: dict) -> tuple[float, float, float]:
    """(Gaussian Z, exact-shape Z, the largest |phase|) of one stretch: `parts` as `compile._signed` gives them."""
    s, n0 = thermal["shift_rad_us_per_quantum"], thermal["cold_quanta"]
    left, var, after, coh, after_n, big = 0.0, 0.0, None, 1.0, None, 0.0
    for o, t in reversed(parts):
        n = quanta[o["op_id"], a]
        v = IDLE.heat_variance(n, thermal)
        if after is not None:
            var += (after - v) * left * left
            if after_n > n:
                coh *= coherence(n0 + after_n / 2, s * left) / coherence(n0 + n / 2, s * left)
                big = max(big, abs(s * left))
        after, after_n, left = v, n, left + t
    if after is None:
        return 0.0, 0.0, 0.0
    gauss = IDLE.heat_pz((var + after * left * left) / 2)
    if after_n > 0:
        coh *= coherence(n0 + after_n / 2, s * left) / coherence(n0, s * left)
        big = max(big, abs(s * left))
    return gauss, (1.0 - coh) / 2.0, big


def program_row(prog: dict, record: dict, pv: dict) -> dict:
    ops, thermal = prog["ops"], record["idle"]["thermal"]
    n_atoms = 1 + max(a for o in ops for a in o["targets"])
    motion = lambda o: TP.added_quanta(math.hypot(*o["params"][:2]), o["duration_us"], pv["trap_freq_radial_khz"], pv["atom_mass_amu"])
    quanta = {}
    for o, nbar in F.walk_quanta(ops, pv["move_heating_quanta"], bool(pv["reset_recools_motion"]), motion):
        for a in o["targets"]:
            quanta[o["op_id"], a] = nbar.get(a, 0.0)
    gauss = exact = worst = big = 0.0
    for a, stretch in C._stretches(ops, n_atoms):
        g, e, b = stretch_pz(list(C._signed(stretch)), quanta, a, thermal)
        gauss, exact, big = gauss + g, exact + e, max(big, b)
        if e > 1e-9:
            worst = max(worst, g / e - 1)
    charged = sum(c["p"][2] for o in ops for c in o["noise"] if c.get("origin") == "detuning:heat")
    return dict(gaussian_z=gauss, exact_z=exact, ratio=gauss / exact if exact else None, worst_stretch_excess=worst,
                max_phase_rad=big, charged_z=charged)


def main():
    warnings.filterwarnings("ignore")
    base, rows = RC.load(), {}
    for name in sorted(ph.PROFILES):
        params = ph.load(name)
        record = base if name == ph.DEFAULT else T.build_record(params=params, generated_at="heat_shape")[0]
        doc = ph.to_document(params=params)
        pv = {e["name"]: e["value"] for e in doc["parameters"]}
        rows[name] = {}
        for code, make in CODES.items():
            prog = P.memory_experiment(make(), 2, "x", record, corr_loss=True, aod_split=True, imaging_dephasing=True, physical=doc,
                                       allow={"global_readout"})["native_program"]  # a check harness: Cs mid-circuit readout is outside the envelope (L3-GLOBAL-READOUT)
            r = program_row(prog, record, pv)
            assert abs(r["gaussian_z"] - r["charged_z"]) <= 1e-9 * max(1.0, r["charged_z"]), (name, code, r)   # the compiler's own charge
            rows[name][code] = r
            print(name, code, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out = dict(note="scripts/heat_shape.py: the Gaussian heat charge against the exact thermal (Bose-Einstein) shape, per program, two rounds, X",
               rounds=2, programs=rows, provenance=PV.block(record=base, seeds="none (no sampling)"))
    (DESIGN / "heat_shape.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
