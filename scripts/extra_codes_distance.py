# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Write design/extra_codes_distance_v020.json: circuit distance to weight 2, durations and motional heating of the three codes
added for Paper 2 v6, at r = 3 in the Z and X bases (round 5: OQ-04, G4-T09, G5-Q01, G5-Q07).

Run: python -m scripts.extra_codes_distance        (deterministic, under a minute; no sampling)

The codes and their schedules are those of paper2_v6/scripts/run_extra_codes_v6.py, copied here unchanged (`edge_color_slots`,
`specs`) so the check does not depend on that untracked folder: [[7,1,3]] Steane and [[27,4,3]] HGP(Hamming(3), rep(3)) with
bare ancillas and greedy edge-coloured CZ layers, and the registered [[9,1,3]] rotated surface code. The script checks
that it rebuilds the same programs: the one-round durations must equal G5-Q01's (and paper2_v6/data/extra_codes_v6.json's,
when that file is present).

For each code and basis, two detector error models of the r = 3 memory, each undecomposed (one term per circuit fault):
  uniform    the Stim circuit under uniform test noise (oraql.testing.checks.circuit_distance, the model of G5-Q07):
             exact for distance <= 2, with a witness, and Stim's search above that
  nominal    the compiled hardware noise without loss (L3's channels as the Stim sampler sees them)
In both, `weight1` counts the faults that flip an observable and fire no detector, and the weight-2 counts are the pairs of
faults that fire the same detectors and differ on the observables (so together fire nothing and flip a logical):
`weight2_pairs` counts every such pair of DEM terms, `weight2_detector_sets` the detector sets where one occurs. Stim merges
faults with identical effect into one term, so a pair is a pair of distinct effects, not of circuit locations.

Also, from the compiled programs: the r = 1 and r = 3 durations, the shortest gap between two CZs on one atom, and the L3
motional-heating diagnostic (L3-HEATING-RANGE, with the peak mean added quanta between resets when it fires). Every
result carries the provenance of scripts.env_receipt: commit, dirty state, PPVM binary and runtime.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.lab import pipeline as P
from oraql.lab import provenance, publish
from oraql.lab.programs import CLASSES, decoder_ready, keep_classes
from oraql.logical import codes as C
from oraql.logical import memory as MEM
from oraql.logical import registry as REG
from oraql.logical.gadgets import scheduled, support
from oraql.native import record as RC
from oraql.paths import DESIGN, ROOT
from oraql.physical import physical as ph
from oraql.testing import checks
from scripts import regenerate as RG

OUT = DESIGN / "extra_codes_distance_v020.json"
V6 = ROOT / "paper2_v6" / "data" / "extra_codes_v6.json"
ROUNDS = 3
# G5-Q01: the one-round totals the paper cites (us)
ONE_ROUND_US = {"steane_7_1_3": 21613.834, "rotated_surface_d3": 21870.220}
COMPILE = dict(corr_loss=True, aod_split=True, imaging_dephasing=True)     # as run_extra_codes_v6.build_prog


# ---- copied unchanged from paper2_v6/scripts/run_extra_codes_v6.py
def edge_color_slots(code, check_indices: list[int]) -> dict[int, list[int | None]]:
    """Greedy bipartite edge-coloring of check-to-data couplings into collision-free CZ layers."""
    layers_by_check: dict[int, dict[int, int]] = {i: {} for i in check_indices}
    used_at_layer: dict[int, set[int]] = {}
    for i in check_indices:
        for q in support(code.checks[i]):
            layer = 0
            while layer in layers_by_check[i] or q in used_at_layer.get(layer, set()):
                layer += 1
            layers_by_check[i][layer] = q
            used_at_layer.setdefault(layer, set()).add(q)
    n_layers = max((max(m.keys()) + 1 for m in layers_by_check.values() if m), default=0)
    return {i: [layers_by_check[i].get(l, None) for l in range(n_layers)] for i in check_indices}


def _css_spec(name, code) -> MEM.MemorySpec:
    nx = sum(1 for st in code.stabilizers if "X" in st and "Z" not in st)
    x_idx, z_idx = list(range(nx)), list(range(nx, len(code.stabilizers)))
    gx, gz = scheduled(edge_color_slots(code, x_idx)), scheduled(edge_color_slots(code, z_idx))
    return MEM.MemorySpec(name, code, ((gx, tuple(x_idx)), (gz, tuple(z_idx))), max(len(x_idx), len(z_idx)),
                          loss_policy="erasure_decode", decoder="bposd", options={})


def specs() -> dict[str, MEM.MemorySpec]:
    hrep3 = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    return {"steane_7_1_3": _css_spec("steane", C.steane()),
            "rotated_surface_d3": REG.rotated_surface(3),
            "hgp_27_4_3": _css_spec("hgp_27_4_3", C.hgp("hgp_27_4_3", C.hamming(3), hrep3))}
# ---- end of the copy


def weight2(dem: stim.DetectorErrorModel) -> dict:
    """Weight-1 and weight-2 undetectable logicals of an undecomposed DEM, counted (module docstring)."""
    groups: dict = {}
    for e in dem.flattened():
        if e.type != "error":
            continue
        t = e.targets_copy()
        det = frozenset(x.val for x in t if x.is_relative_detector_id())
        obs = frozenset(x.val for x in t if x.is_logical_observable_id())
        groups.setdefault(det, []).append(obs)
    ones = sum(1 for o in groups.get(frozenset(), []) if o)
    pairs, sets = 0, 0
    for det, masks in groups.items():
        if not det:
            continue
        n = sum(1 for i in range(len(masks)) for j in range(i + 1, len(masks)) if masks[i] != masks[j])
        pairs += n
        sets += n > 0
    return {"weight1": ones, "weight2_pairs": pairs, "weight2_detector_sets": sets, "dem_faults": dem.num_errors}


def nominal(prog: dict, circuit: stim.Circuit) -> dict:
    """weight2 of the compiled hardware noise without loss (the decoder-ready circuit the BP+OSD and matching decoders are
    built from: the lowered program with the circuit's detectors and observables), with one witness when distance <= 2."""
    noisy = decoder_ready(L.lower(keep_classes(prog, set(CLASSES) - {"loss"}), "GT"), circuit)
    assert noisy.num_detectors == circuit.num_detectors and noisy.num_observables == circuit.num_observables
    dem = noisy.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    out = weight2(dem)
    ones, twos = MEM.short_logicals(dem)
    out["distance_le_2"] = 1 if ones else 2 if twos else None
    if ones or twos:
        filt = stim.DetectorErrorModel("\n".join(map(str, ones[:1] or twos[0])))
        found = noisy.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=True)
        out["witness"] = [checks.witness_term(e) for e in found]
    return out


def min_cz_gap(prog: dict) -> float:
    last, gaps = {}, []
    for op in prog["ops"]:
        if op["name"] == "cz":
            t0 = float(op["start_us"])
            for q in op["targets"]:
                if q in last:
                    gaps.append(t0 - last[q])
                last[q] = t0 + float(op["duration_us"])
    return min(gaps)


def heating(diags: list) -> dict:
    d = next((d for d in diags if d["code"] == "L3-HEATING-RANGE"), None)
    if d is None:
        return {"warning": False, "max_nbar": None, "note": "L3-HEATING-RANGE did not fire: the peak is at most 1 quantum"}
    m = re.search(r"reach ([0-9.]+) > 1", d["message"])
    return {"warning": True, "max_nbar": float(m.group(1)) if m else None, "message": d["message"]}


def fixture(spec, basis: str, rec: dict, phys: dict) -> dict:
    e1 = P.memory_experiment(spec, 1, basis, rec, physical=phys, **COMPILE)
    e3 = P.memory_experiment(spec, ROUNDS, basis, rec, physical=phys, **COMPILE)
    assert str(e3["circuit"]) == str(MEM.memory_circuit(spec, ROUNDS, basis)), "the compiled circuit is not the memory circuit"
    uni = checks.circuit_distance(e3["circuit"])
    counts = weight2(MEM.uniform_noise(e3["circuit"], 1e-3).detector_error_model(decompose_errors=False))
    return {"rounds": ROUNDS, "basis": basis,
            "uniform": dict(counts, distance=uni["distance"], distance_exact=uni["distance_exact"], examples=uni["examples"],
                            caveats=uni["caveats"]),
            "nominal": nominal(e3["native_program"], e3["circuit"]),
            "duration_r1_us": float(e1["native_program"]["total_duration_us"]),
            "duration_r3_us": float(e3["native_program"]["total_duration_us"]),
            "min_cz_gap_r3_us": min_cz_gap(e3["native_program"]),
            "heating_r3": heating(e3["diagnostics"]), "heating_r1": heating(e1["diagnostics"]),
            "calibration_ref": e3["native_program"]["calibration_ref"]}


def provenance_block() -> dict:
    ident = RG.identity()
    return {"git": RG.head(), "identity_ref": RG.ref(ident), "ppvm": ident["ppvm"], "ppvm_binary": ident["ppvm_binary"],
            "runtime": provenance.runtime()}


def main() -> int:
    rec, phys = RC.load(), ph.to_document()
    v6 = json.loads(V6.read_text())["codes"] if V6.exists() else {}
    codes = {}
    for key, spec in specs().items():
        codes[key] = {"n": spec.code.n, "k": spec.code.k, "code_distance": spec.code.distance,
                      "bases": {b: fixture(spec, b, rec, phys) for b in "zx"}}
        z = codes[key]["bases"]["z"]
        for ref_us in filter(None, (ONE_ROUND_US.get(key), v6.get(key, {}).get("duty_cycle", {}).get("total_duration_us"))):
            assert abs(z["duration_r1_us"] - ref_us) < 1e-3, f"{key}: one round {z['duration_r1_us']} us, cited {ref_us} us"
        for b, f in codes[key]["bases"].items():
            u, n = f["uniform"], f["nominal"]
            print(f"{key} {b}: uniform d={u['distance']}{'' if u['distance_exact'] else ' (bound)'} w1={u['weight1']} "
                  f"w2 pairs={u['weight2_pairs']} sets={u['weight2_detector_sets']}; nominal w1={n['weight1']} "
                  f"w2 pairs={n['weight2_pairs']}; r1 {f['duration_r1_us'] / 1e3:.2f} ms, r3 {f['duration_r3_us'] / 1e3:.2f} ms, "
                  f"min CZ gap {f['min_cz_gap_r3_us']:.1f} us, heating {f['heating_r3']['max_nbar']}", flush=True)
    doc = {"description": __doc__.split("\n\n")[0], "source": "scripts/extra_codes_distance.py",
           "circuits_from": "paper2_v6/scripts/run_extra_codes_v6.py (copied unchanged; checked by the one-round durations)",
           "checked_against": {"G5-Q01_one_round_us": ONE_ROUND_US, "extra_codes_v6_json": V6.exists()},
           "compile_options": COMPILE, "profile": phys["profile_id"], "physical_ref": rec["physical_ref"],
           "calibration_ref": sorted({f.pop("calibration_ref") for c in codes.values() for f in c["bases"].values()}),
           "provenance": provenance_block(), "codes": codes}
    publish.write_atomic(OUT, doc)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
