# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""What removing `move_heating_kappa` and charging the trap light shift of the added quanta in its place changed (2026-11-25).

Kappa (assumed, 2e-3 of Z per quantum, the same on every profile) charged each transfer 2e-4 whatever came after it. Since CalibrationRecord
0.8 the quanta an atom carries shift its qubit through the light shift of its trap (`idle.thermal`), and L3 charges that over each
stretch between gates that rotate the Z, with the echo pulses' signs (`compile._heat_noise`). Three records of the same physics:

  kappa       the record with kappa put back (its move `heating_pauli1` and `transport.heating_kappa`, and no `idle.thermal`)
  no heat     neither: the quanta act only on the CZs
  now         the trap light shift, the record as built

Run: python -m scripts.kappa_removal [--shots 1000000]      Writes design/kappa_removal.json (several minutes).

1. `programs`: per profile and code (two rounds, X), the Z probability that kappa and the light shift charge, summed over ops.
2. `logical_error`: loss-free programs sampled with Stim, the same seed in every case, on Rb (Evered) and Cs.
"""
from __future__ import annotations

import argparse
import copy
import json
import warnings

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.lab import pipeline as P
from oraql.lab.programs import CLASSES, by_slot, decoder_ready_text, keep_classes
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV

SEED = 11
CODES = {"surface d3": lambda: R.rotated_surface(3), "unrotated surface d3": lambda: R.unrotated_surface(3),
         "[[4,2,2]]": lambda: R.css_4_2_2(True), "[[5,1,3]]": R.five_qubit, "Bacon-Shor": R.bacon_shor}
SAMPLED = (("surface d3", "x"), ("surface d3", "z"), ("[[4,2,2]]", "x"), ("[[4,2,2]]", "z"), ("[[5,1,3]]", "z"))
CASES = ("kappa", "no heat", "now")
KAPPA = 2e-3                     # the removed L1 value, the same on every profile


def record_of(record: dict, params: ph.Params, case: str) -> dict:
    if case == "now":
        return record
    rec = copy.deepcopy(record)
    del rec["idle"]["thermal"]
    if case == "kappa":
        move = NZ.primitives(rec)["move"]
        dz = KAPPA * params.get("move_heating_quanta")
        move["heating_pauli1"] = {"px": 0.0, "py": 0.0, "pz": dz}
        move["pauli1"] = dict(move["pauli1"], pz=move["pauli1"]["pz"] + dz)
        move["transport"] = dict(move["transport"], heating_kappa=KAPPA)
    return rec


def compiled(make, basis: str, record: dict, params: ph.Params) -> dict:
    return P.memory_experiment(make(), 2, basis, record, corr_loss=True, aod_split=True, imaging_dephasing=True, physical=ph.to_document(params=params),
                               allow={"global_readout"})  # a check harness: Cs mid-circuit readout is outside the envelope (L3-GLOBAL-READOUT)


def program_row(prog: dict, record: dict) -> dict:
    z = lambda pred: sum(c["p"][2] for o in prog["ops"] for c in o["noise"] if c["kind"] == "pauli1" and pred(o, c))
    moves = [o for o in prog["ops"] if o["name"] == "move"]          # kappa: what a move carries beyond the wait over it
    return dict(kappa_z=sum(o["noise"][0]["p"][2] - NZ.idle_pauli1(o["duration_us"], record, o["echoed"])[2] for o in moves),
                heat_z=z(lambda o, c: c.get("origin") == NZ.HEAT), static_z=z(lambda o, c: c.get("origin") == NZ.DETUNING),
                stretches_heated=sum(c.get("origin") == NZ.HEAT for o in prog["ops"] for c in o["noise"]),
                pauli_total=sum(sum(c["p"]) for o in prog["ops"] for c in o["noise"] if c["kind"] in ("pauli1", "pauli2")))


def sampled(spec, circuit, prog: dict, shots: int) -> dict:
    low = L.lower(keep_classes(prog, set(CLASSES) - {"loss"}), "GT")
    raw = by_slot(stim.Circuit(low.stim_text).compile_sampler(seed=SEED).sample(shots).astype(np.int8), low)
    if spec.decoder_name in ("matching", "bposd"):
        r = (DEC.Matching if spec.decoder_name == "matching" else DEC.BpOsd)(circuit, decoder_ready_text(low, circuit), spec.code.n, seed=1,
                                                                              data_rule=spec.erase_data).decode(raw)
        return dict(logical_error=r["logical_error"], se=r["logical_error_se"])
    r = DEC.Postselect(circuit, MM.detector_roles(spec, circuit), spec.code.n).decode(raw)
    return dict(logical_error=r["logical_error"], se=r["logical_error_se"], acceptance=r["acceptance"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=1_000_000)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    programs, rows, base = {}, [], RC.load()
    for name in sorted(ph.PROFILES):
        params = ph.load(name)
        record = base if name == ph.DEFAULT else T.build_record(params=params, generated_at="kappa_removal")[0]
        programs[name] = {code: {case: program_row(compiled(make, "x", record_of(record, params, case), params)["native_program"],
                                                record_of(record, params, case)) for case in CASES}
                          for code, make in CODES.items()}
        for code, r in programs[name].items():
            print(name, code, {c: {k: round(v, 5) for k, v in x.items()} for c, x in r.items()}, flush=True)
        if name in (ph.DEFAULT, "cs133_radnaev2024"):
            for code, basis in SAMPLED:
                for case in CASES:
                    e = compiled(CODES[code], basis, record_of(record, params, case), params)
                    rows.append(dict(profile=name, code=code, basis=basis, case=case, **sampled(CODES[code](), e["circuit"], e["native_program"], a.shots)))
                    print(rows[-1], flush=True)
    out = dict(note="scripts/kappa_removal.py: kappa, no heat dephasing and the trap light shift of the added quanta, on the same programs", rounds=2,
               kappa=KAPPA, programs=programs, logical_error=dict(shots=a.shots, seed=SEED, note="loss removed; same seed in every case", rows=rows),
               provenance=PV.block(record=base, seeds=f"fixed seed {SEED} (Stim sampler)"))
    (DESIGN / "kappa_removal.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
