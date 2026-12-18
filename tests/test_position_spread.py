# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The CZ averaged over the pair distance (CalibrationRecord 0.7, PhysicalParameters 0.7): each atom's thermal position along
the pair spreads the distance, cold (L1 `position_sigma_um`) and wider for the quanta its moves added (`move_pair_share` of
2 x0^2 per quantum). L1 gives the spread, L2 the record's averaged entry and position slope, L3 charges the slope per CZ."""
import copy
import math

import numpy as np
import pytest
import stim

from oraql.circuit import stim_doc as SD
from oraql.contracts import transport as TP
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

HBAR, AMU = 1.054571817e-34, 1.66053906660e-27
QUICK = dict(n_gh=3, n_gh_amp=1)              # a coarse quadrature: these tests compare maps with each other, not with numbers


@pytest.mark.parametrize("profile", list(ph.PROFILES))
def test_spread_grows_with_the_quanta_along_the_pair(profile):
    pr = ph.load(profile)
    g = pr.get
    x0 = math.sqrt(HBAR / (2 * g("atom_mass_amu") * AMU * 2 * math.pi * g("trap_freq_radial_khz") * 1e3)) * 1e6
    assert ph.zero_point_um(pr) == pytest.approx(x0, rel=1e-9)            # h / 2 pi against CODATA hbar
    assert ph.position_sigma_pair_um(pr) == g("position_sigma_um")
    assert ph.position_sigma_pair_um(pr, 3.0) ** 2 == pytest.approx(g("position_sigma_um") ** 2 + 2 * ph.zero_point_um(pr) ** 2 * g("move_pair_share") * 3.0, rel=1e-12)
    assert ph.position_sigma_pair_um(pr.replace(move_pair_share=0.0), 5.0) == g("position_sigma_um")   # motion across the pair
    assert ph.pair_distance_sigma_um(pr) == pytest.approx(math.sqrt(2) * g("position_sigma_um"), rel=1e-12)
    a, b = ph.pair_distance_sigma_um(pr, (2.0, 0.0)), ph.pair_distance_sigma_um(pr, (0.0, 2.0))
    assert a == b
    # L1's cold spread agrees with the thermal one of its temperature and trap frequency (the profile check's rule)
    assert abs(g("position_sigma_um") / ph.thermal_position_sigma_um(pr) - 1) < ph.POSITION_TOL
    assert ph.check(profile) == []


def test_mix_keeps_shared_values_and_averages_numbers():
    a = {"primitive": "cz", "arity": 2, "duration_us": 0.25, "p": [0.1, 0.2], "x": {"y": 1.0}}
    b = {"primitive": "cz", "arity": 2, "duration_us": 0.25, "p": [0.3, 0.2], "x": {"y": 3.0}}
    m = T._mix([a, b], [0.75, 0.25])
    assert m == {"primitive": "cz", "arity": 2, "duration_us": 0.25, "p": [pytest.approx(0.15), 0.2], "x": {"y": pytest.approx(1.5)}}
    with pytest.raises(ValueError):
        T._mix([dict(a, arity=2), dict(a, arity=3)], [0.5, 0.5])


@pytest.mark.parametrize("profile", ["rb87_evered2023", "cs133_radnaev2024"])
def test_record_entry_is_the_three_node_average(profile):
    pr = ph.load(profile)
    rec, ex = T.cz_spread_record(params=pr, **QUICK)
    ps = rec["position_spread"]
    r0, sig = pr.get("gate_spacing_um"), ph.pair_distance_sigma_um(pr)
    assert ps["pair_sigma_um"] == sig and sum(ps["weights"]) == pytest.approx(1.0, abs=1e-15)
    assert ps["spacing_um"] == pytest.approx([r0 - math.sqrt(3) * sig, r0, r0 + math.sqrt(3) * sig], rel=1e-15)
    nodes = [T.cz_record(params=pr, spacing_um=r, **QUICK)[0] for r in ps["spacing_um"]]
    for key in ("p_loss", "p_leak", "p_out_joint", "p_loss_corr"):
        assert rec[key] == pytest.approx(list(np.dot(ps["weights"], [n[key] for n in nodes])), rel=1e-12, abs=1e-18)
    p = np.dot(ps["weights"], [n["pauli2"]["p"] for n in nodes])
    assert rec["pauli2"]["p"] == pytest.approx(list(p), rel=1e-12)
    surv = np.array([1 - sum(n["p_out_joint"]) for n in nodes])               # pauli2 is given survival: the exact mean weights by it
    exact = np.dot(np.array(ps["weights"]) * surv, [n["pauli2"]["p"] for n in nodes]) / np.dot(ps["weights"], surv)
    assert np.abs(p - exact).max() < 1e-4 * max(p)                           # the docstring's claim: second order, negligible
    assert sum(rec["pauli2"]["p"]) > sum(nodes[1]["pauli2"]["p"])            # a spread distance costs: the pulse is tuned at R0
    assert rec["single_atom_phase_rad"] == pytest.approx(nodes[1]["single_atom_phase_rad"], abs=1e-12)   # |01> sees no interaction
    flat, _ = T.cz_spread_record(params=pr.replace(position_sigma_um=0.0), **QUICK)
    assert "position_spread" not in flat                                      # no spread: the pulse at the gate spacing


def test_recalibrated_nodes_keep_the_gate_spacing_calibration():
    pr = ph.load("cs133_radnaev2024")
    rec, ex = T.cz_spread_record(params=pr, recalibrate=True, **QUICK)
    r0 = pr.get("gate_spacing_um")
    hi = T.cz_record(params=pr, spacing_um=rec["position_spread"]["spacing_um"][2], recalibrate=True, calibration_spacing_um=r0, **QUICK)[1]
    own = T.cz_record(params=pr, spacing_um=rec["position_spread"]["spacing_um"][2], recalibrate=True, **QUICK)[1]
    assert hi["calibration"]["offset"] == ex["calibration"]["offset"]         # calibrated once, at R0
    assert own["calibration"]["offset"] != ex["calibration"]["offset"]        # a node recalibrated on its own would hide the spread


def test_position_slope_is_the_curvature_times_the_variance_per_quantum():
    pr = ph.load("cs133_radnaev2024")
    rec = T.build_record(params=pr, generated_at="test")[0]
    cz = NZ.primitives(rec)["cz"]
    r = cz["position_spread"]["spacing_um"]
    p = [np.array(T.cz_record(params=pr, spacing_um=x)[0]["pauli2"]["p"]) for x in r]
    c = (p[0] + p[2] - 2 * p[1]) / (r[2] - r[1]) ** 2
    dvar = 2 * ph.zero_point_um(pr) ** 2 * pr.get("move_pair_share")
    assert cz["heating"]["position_pauli2_per_quantum"] == pytest.approx(list(c * dvar / 2), rel=1e-9, abs=1e-18)
    assert cz["heating"]["pauli2_per_quantum"] == pytest.approx(                # the Doppler slope stays at the gate spacing
        list(np.array(T.cz_record(params=pr, added_quanta=(1.0, 0.0))[0]["pauli2"]["p"]) - p[1]), rel=1e-9, abs=1e-18)
    # the linear form against the three-node average at a hot spread (the operation case checks five nodes)
    sig = ph.pair_distance_sigma_um(pr, (5.0, 5.0))
    hot = sum(w * np.array(T.cz_record(params=pr, spacing_um=r[1] + x * sig)[0]["pauli2"]["p"]) for x, w in T.SPREAD_NODES)
    linear = np.array(cz["pauli2"]["p"]) + np.array(NZ.cz_heating([5.0, 5.0], rec, parts=("position_pauli2_per_quantum",)))
    assert abs((linear - hot).sum()) < 2e-2 * (hot - p[1]).sum()


def test_heating_parts_and_older_records():
    heat = dict(pauli2_per_quantum=[1.0] * 15, position_pauli2_per_quantum=[float(k) for k in range(15)], step_quanta=1.0, range_quanta=5.0)
    assert TP.cz_heating_pauli2(heat, 1.0, 0.0) == [1.0 + k for k in range(15)]
    assert TP.cz_heating_pauli2(heat, 1.0, 0.0, parts=("pauli2_per_quantum",)) == [1.0] * 15
    assert TP.cz_heating_pauli2(heat, 0.0, 2.0, parts=("position_pauli2_per_quantum",)) == [2.0 * TP.MIRROR[k] for k in range(15)]
    old = {k: v for k, v in heat.items() if k != "position_pauli2_per_quantum"}   # a 0.6 record: the Doppler slope alone
    assert TP.cz_heating_pauli2(old, 1.0, 0.0) == [1.0] * 15


def test_compiled_cz_charges_both_slopes():
    pr = ph.load("cs133_radnaev2024")
    rec = T.build_record(params=pr, generated_at="test")[0]
    doc = ph.to_document(params=pr)
    text = "R 0 1 2 3\nTICK\nCZ 0 1 2 3\nTICK\nCZ 1 2 0 3\nTICK\nM 0 1 2 3"
    prog = lambda r: CP.compile_program(SD.to_document(stim.Circuit(text)), r, CP.Layout(4, slm=[], physical=doc), physical=doc)["native_program"]
    no_pos = copy.deepcopy(rec)
    del NZ.primitives(no_pos)["cz"]["heating"]["position_pauli2_per_quantum"]
    cold = NZ.primitives(rec)["cz"]["pauli2"]["p"]
    hot = [o for o in prog(rec)["ops"] if o["name"] == "cz" and any(o["added_quanta"])]
    assert hot
    for o, o_old in zip(hot, [o for o in prog(no_pos)["ops"] if o["name"] == "cz" and any(o["added_quanta"])]):
        ch = next(c for c in o["noise"] if c["kind"] == "pauli2")["p"]
        ch_old = next(c for c in o_old["noise"] if c["kind"] == "pauli2")["p"]
        assert ch == pytest.approx([c + d for c, d in zip(cold, NZ.cz_heating(o["added_quanta"], rec))], rel=1e-12)
        assert sum(ch) > sum(ch_old)                                         # the position slope adds to the Doppler one
