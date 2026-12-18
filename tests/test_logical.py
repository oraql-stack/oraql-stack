# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Unit tests of L5 decoding, the L4 Stim documents and L2 record scaling (no PPVM)."""
import copy
import re

import numpy as np
import pytest

from oraql.circuit import stim_doc
from oraql.contracts.idle import echo_crossover_us, idle_pauli1
from oraql.logical import memory_422 as M
from oraql.native.compile import echo_policy
from oraql.native.noise import move_heating
from oraql.native import record as RC
from oraql.pulse.calibration import scale_record


def reference(circuit, shots=1):
    """Noiseless outcomes of a memory circuit (Stim reference sample, deterministic for these circuits' detectors)."""
    return np.tile(circuit.compile_sampler(seed=3).sample(1).astype(np.int8), (shots, 1))


@pytest.mark.parametrize("basis", "zx")
def test_noiseless_shots_are_accepted_without_error(basis):
    c = M.memory_circuit(2, basis, True)
    out = c.compile_sampler(seed=1).sample(500).astype(np.int8)
    d = M.decode(out, c)
    assert d["acceptance"] == 1.0 and d["logical_error"] == 0.0


def test_any_lost_outcome_rejects_the_shot():
    c = M.memory_circuit(1, "z", True)
    out = reference(c, 4)
    out[1, 0] = 2
    out[3, -1] = 2
    d = M.decode(out, c)
    assert d["accepted"] == 2 and d["rejected_lost"] == 2


def test_verifier_flip_is_rejected_as_verify():
    c = M.memory_circuit(1, "z", True)
    out = reference(c, 1)
    out[0, 0] ^= 1                         # first measurement is the ZZZZ verifier
    d = M.decode(out, c)
    assert d["accepted"] == 0 and d["rejected_verify"] == 1


def test_weight_two_data_flip_is_an_undetected_logical_error():
    c = M.memory_circuit(1, "z", True)
    out = reference(c, 1)
    out[0, -4] ^= 1                        # final readout of d0 and d2: X0 X2 flips Z0Z1 and keeps ZZZZ
    out[0, -2] ^= 1
    d = M.decode(out, c)
    assert d["accepted"] == 1 and d["logical_error"] == 1.0


@pytest.mark.parametrize("col", [-4, -3, -2, -1])
def test_erasure_of_one_final_data_atom_is_corrected(col):
    c = M.memory_circuit(2, "z", True)
    out = reference(c, 2)
    out[:, col] = 2
    assert M.decode(out, c)["accepted"] == 0
    d = M.decode(out, c, erasure=True)
    assert d["accepted"] == 2 and d["logical_error"] == 0.0 and d["erasures_recovered"] == 2


def test_two_erasures_are_not_corrected():
    c = M.memory_circuit(2, "z", True)
    out = reference(c, 1)
    out[0, -1] = out[0, -2] = 2
    assert M.decode(out, c, erasure=True)["accepted"] == 0


def test_pool_matches_a_single_decode():
    c = M.memory_circuit(1, "x", False)
    out = c.compile_sampler(seed=5).sample(1000).astype(np.int8)
    out[::7, 3] = 2
    whole = M.decode(out, c)
    pooled = M.pool([M.decode(out[:400], c), M.decode(out[400:], c)])
    for k in ("shots", "accepted", "logical_errors", "rejected_lost", "rejected_verify", "rejected_syndrome"):
        assert whole[k] == pooled[k]


@pytest.mark.parametrize("cat", [None, {"layers": [[[0, 1]], [[1, 2], [0, 3]]], "verify": [2, 3]}])
def test_program_document_round_trip(cat):
    c = M.memory_circuit(2, "x", True, cat)
    doc = stim_doc.to_document(c)
    assert stim_doc.from_document(doc) == c.flattened()
    bad = dict(doc, statements=doc["statements"][:-1])
    with pytest.raises(ValueError):
        stim_doc.from_document(bad)


def test_scale_record_scales_probabilities_and_idle_rates():
    rec = RC.load()
    s = scale_record(rec, 3.0)
    cz0 = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    cz3 = next(p for p in s["primitives"] if p["primitive"] == "cz")
    assert cz3["pauli2"]["p"] == pytest.approx([3 * v for v in cz0["pauli2"]["p"]])
    assert cz3["p_loss_corr"][2] == cz0["p_loss_corr"][2]                 # conditional probability kept
    assert s["idle"]["t2_us"] == pytest.approx(rec["idle"]["t2_us"] / 3)
    assert rec["idle"]["t2_us"] == RC.load()["idle"]["t2_us"]             # the cached record is not mutated
    with pytest.raises(ValueError):
        scale_record(rec, 0.0)
    with pytest.raises(ValueError):
        scale_record(rec, 1e4)


# Numeric fields of a CalibrationRecord that scale_record keeps, by path pattern (`*` any text), with the reason. Every other
# numeric field must scale: error probabilities and slopes by s, t1 and t2 by 1/s, t2star by 1/sqrt(s).
SCALE_KEPT = {
    "primitives.*.arity": "a count",
    "primitives.*.duration_us": "a time",
    "primitives.*.angle_rad": "the rotation angle, not an error",
    "primitives.*.twirl_residual": "a bound on what the twirl leaves out, reported, never sampled",
    "primitives.cz.target_cphase_rad": "the gate's target, not an error",
    "primitives.cz.single_atom_phase_rad": "a calibrated phase that the Z rotation removes",
    "primitives.cz.p_loss_corr[2]": "conditional on the partner being gone (p2)",
    "primitives.cz.p_out_alone[*]": "conditional on the partner being gone, like p2",
    "primitives.cz.p_depart_shape[*]": "a shape normalised to a maximum of 1",
    "primitives.cz.position_spread.*": "geometry of the pair distance",
    "primitives.cz.heating.step_quanta": "motion (the finite-difference step), not error",
    "primitives.cz.heating.range_quanta": "motion (where the slope is valid), not error",
    "primitives.move.transport.trap_freq_khz": "motion, from L1",
    "primitives.move.transport.atom_mass_amu": "motion, from L1",
    "idle.thermal.cold_quanta": "motion, from L1",
    "idle.echo.crossover_us": "kept by design: every side of the echo trade-off scales by s",
    "readout.duration_us": "a time",
    "readout.p_leak_reads_one": "conditional on the atom being leaked",
    "approximations[*].bound": "a bound reported with the approximation",
}
SCALE_INVERSE = {"idle.t1_us": 1.0, "idle.t2_us": 1.0, "idle.t2star_us": 0.5,
                 "idle.thermal.shift_rad_us_per_quantum": -0.5}      # the dephasing it causes goes as its square       # divided by s to this power


def _kept(path: str, pattern: str) -> bool:
    return re.fullmatch(re.escape(pattern).replace(r"\*", ".*"), path) is not None


def _numeric_leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _numeric_leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            tag = v["primitive"] if isinstance(v, dict) and "primitive" in v else None
            yield from _numeric_leaves(v, f"{path}.{tag}" if tag else f"{path}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, o


def test_scale_record_covers_every_error_field():
    """Every numeric field of the packaged record either scales with the noise or is listed in SCALE_KEPT with a reason, so a
    field added to the record later cannot be left out of noise sweeps silently (the review's D02: the transport and CZ heating
    slopes of 2026-11 were not scaled)."""
    s = 2.0
    rec = RC.load()
    scaled = dict(_numeric_leaves(scale_record(rec, s)))
    unlisted = []
    for path, v in _numeric_leaves(rec):
        kept = any(_kept(path, pat) for pat in SCALE_KEPT)
        want = v if kept else v / s ** SCALE_INVERSE[path] if path in SCALE_INVERSE else v * s
        if scaled[path] != pytest.approx(want, rel=1e-12, abs=0):
            unlisted.append((path, v, scaled[path]))
    assert not unlisted, f"scale_record neither scales these fields nor lists them in SCALE_KEPT: {unlisted}"
    assert not [p for p in SCALE_KEPT if not any(_kept(q, p) for q, _ in _numeric_leaves(rec))
                and p != "primitives.cz.p_depart_shape[*]"], "SCALE_KEPT lists a field the record no longer has"


@pytest.mark.parametrize("s", [0.125, 0.5, 2.0, 5.0])
def test_scale_record_keeps_the_echo_trade_off(s):
    """A noise sweep moves along one machine: the same echo pulses at every scale, and each side of the trade-off scales by s."""
    rec = RC.load()
    sc = scale_record(rec, s)
    assert set(sc["idle"]) == set(rec["idle"]) and sc["idle"]["echo"] == rec["idle"]["echo"]
    assert echo_policy({}, sc) == echo_policy({}, rec) and echo_policy({}, sc)["source"] == "record"
    t = 1.0                                 # a wait short against every coherence time, where the errors are linear in the rates
    assert sum(idle_pauli1(t, sc["idle"], echoed=False)) == pytest.approx(s * sum(idle_pauli1(t, rec["idle"], echoed=False)), rel=1e-3)
    assert sum(move_heating(sc)) == pytest.approx(s * sum(move_heating(rec)))
    rx = next(p for p in sc["primitives"] if p["primitive"] == "rx")
    assert echo_crossover_us(sc["idle"], rx) == pytest.approx(rec["idle"]["echo"]["crossover_us"], rel=0.01)


def test_scale_record_conditional_lone_option():
    """`scale_conditional_lone` (round 2, D02) scales p_loss_corr p2 and p_out_alone with the rest, keeps their sum rule, and
    says so in `approximations`; the default keeps them and its record is unchanged."""
    rec = RC.load()
    cz = lambda r: next(p for p in r["primitives"] if p["primitive"] == "cz")
    kept, scaled = scale_record(rec, 2.0), scale_record(rec, 2.0, scale_conditional_lone=True)
    assert cz(kept)["p_loss_corr"][2] == cz(rec)["p_loss_corr"][2]
    assert cz(kept)["p_out_alone"] == cz(rec)["p_out_alone"]
    assert cz(scaled)["p_loss_corr"][2] == pytest.approx(2 * cz(rec)["p_loss_corr"][2], rel=1e-15)
    assert cz(scaled)["p_out_alone"] == pytest.approx([2 * v for v in cz(rec)["p_out_alone"]], rel=1e-15)
    assert sum(cz(scaled)["p_out_alone"]) == pytest.approx(cz(scaled)["p_loss_corr"][2], rel=1e-12)
    assert "scaled too" in scaled["approximations"][-1]["note"] and "lone" not in kept["approximations"][-1]["note"]
    big = copy.deepcopy(rec)
    cz(big)["p_loss_corr"][2], cz(big)["p_out_alone"] = 0.6, [0.3, 0.3]
    scale_record(big, 1.8)
    with pytest.raises(ValueError, match="lone"):
        scale_record(big, 1.8, scale_conditional_lone=True)


def test_paired_counts_and_mcnemar():
    """Two decoders on the same shots (round 2, I:STAT-02): the 2 x 2 counts keep both marginals, pool() sums them, and the
    paired difference uses only the discordant shots."""
    from oraql.logical import decoders as DEC
    aware = np.array([0, 1, 0, 1, 0, 0, 0, 1], bool)
    unaware = np.array([0, 1, 1, 0, 1, 1, 0, 1], bool)
    c = DEC.paired_counts(aware, unaware)
    assert c == {"both_ok": 2, "aware_only_err": 1, "unaware_only_err": 3, "both_err": 2}
    assert c["aware_only_err"] + c["both_err"] == aware.sum() and c["unaware_only_err"] + c["both_err"] == unaware.sum()
    d = DEC.paired_difference(c)
    assert d["difference"] == pytest.approx(2 / 8) and d["mcnemar_exact_p"] == pytest.approx(0.625)
    assert d["difference_se"] == pytest.approx(np.sqrt(4 - 4 / 8) / 8)
