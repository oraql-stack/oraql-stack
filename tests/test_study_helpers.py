# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Study helpers of the round 4 review's Gate 2 (no PPVM): the Point options that rebuild the record (`params`,
`state_dependent`), adaptive shots, the duration-padded arm, the error-budget ablation by origin, the flag study's summary
and the operations' measured reference."""
import dataclasses
import json
import math

import numpy as np
import pytest
import stim

from oraql.contracts.estimands import ACCEPTANCE, P_FAIL_ANY, P_FAIL_PER
from oraql.lab import operations as O
from oraql.native import record as RC
from oraql.physical import physical as ph
from oraql.testing import ablation as AB
from oraql.testing import studies as ST
from oraql.testing.sweep import (CLASSES, Point, build, by_slot, decoders, keep_classes, make_record, padded, point_params,
                                 run_point, spec_of, with_cap)
from oraql.backend import ppvm_lowering as L

FIVE = (("code", "five_qubit"), ("flags", True))


# ------------------------------------------------------------------ Point options
def test_params_option_rebuilds_the_record_and_l3_reads_the_same_l1():
    pt = Point("A", 1, options=(("params", (("rydberg_ejection_us", 15.0),)),))
    assert point_params(pt).get("rydberg_ejection_us") == 15.0
    rec = make_record(pt)
    assert rec["generated_at"] == RC.load()["generated_at"]                     # the packaged stamp, never the clock
    assert rec["physical_ref"] == ph.doc_hash(ph.to_document(params=point_params(pt)))[:16]
    assert rec["physical_ref"] != RC.load()["physical_ref"]
    _, e, prog = build(pt)                                                     # L3 checks the record against its L1 document
    assert prog["calibration_ref"]
    rec["idle"]["t2_us"] = 1.0
    assert make_record(pt)["idle"]["t2_us"] != 1.0                             # each call returns its own copy
    with pytest.raises(ValueError, match="use one"):
        make_record(dataclasses.replace(pt, options=pt.options + (("record", "x.json"),)))


def test_state_dependent_needs_loss_and_ppvm():
    for bad in (Point("A", 1, loss=False, options=(("state_dependent", True),)),
                Point("A", 1, loss=True, samplers=("ppvm", "stim"), options=(("state_dependent", True),))):
        with pytest.raises(ValueError, match="state_dependent"):
            build(bad)
    _, _, prog = build(Point("A", 1, loss=True, options=(("state_dependent", True),)))
    cz = [ch for o in prog["ops"] if o["name"] == "cz" for ch in o["noise"] if ch["kind"] == "correlated_leak_loss"]
    assert cz and all(len(ch["p"]) in (17, 20) for ch in cz)                   # p_depart_shape appended
    _, _, plain = build(Point("A", 1, loss=True))
    assert not [ch for o in plain["ops"] for ch in o["noise"] if ch["kind"] == "correlated_leak_loss" and len(ch["p"]) in (17, 20)]


def test_adaptive_points_stop_at_the_target_or_the_cap_and_repeat():
    pt = Point("A", 1, shots=1000, samplers=("stim",), options=(("adaptive", (0.5, 6000)),))
    row = run_point(pt)
    a, m = row["adaptive"], row["samplers"]["stim"]
    assert a["stopped"] in ("target", "cap") and a["shots"] == m["shots"] <= 6000 and a["batches"] >= 1
    if a["stopped"] == "target":
        assert m["logical_error_se"] / m["logical_error"] <= 0.5
    assert run_point(pt)["samplers"] == row["samplers"]                       # every choice follows from seeded outcomes
    capped = with_cap(pt, 1000)
    assert dict(capped.options)["adaptive"] == (0.5, 1000) and with_cap(Point("A", 1), 5) == Point("A", 1)
    one = run_point(capped)
    assert one["adaptive"]["shots"] == 1000 and one["adaptive"]["batches"] == 1


def test_padded_arm_lasts_as_long_as_the_flagged_one():
    on = Point("F", 4, options=(("code", "five_qubit"), ("flags", True), ("t2_us", 5e6)))
    off = dataclasses.replace(on, options=(("code", "five_qubit"), ("flags", False), ("t2_us", 5e6)))
    target = build(on)[2]["total_duration_us"]
    pad = padded(off, target)
    assert build(pad)[2]["total_duration_us"] == pytest.approx(target, abs=1e-4)
    reset = dict(dict(pad.options)["durations"])["reset"]
    assert reset > next(p["duration_us"] for p in RC.load()["primitives"] if p["primitive"] == "reset")
    with pytest.raises(ValueError, match="shorter"):
        padded(on, build(off)[2]["total_duration_us"])


# ------------------------------------------------------------------ the flag study
def test_flag_study_points_and_summary(monkeypatch):
    monkeypatch.setattr(ST, "SCALES_FLAGS", (0.1,))
    monkeypatch.setattr(ST, "T2_FLAGS_S", (5,))
    pts = ST.points_flags(1000, max_shots=3000)
    assert [dict(p.options)["arm"] for p in pts] == list(ST.ARMS)
    assert all(p.rounds == 4 and p.samplers == ("stim",) and dict(p.options)["adaptive"] == (ST.FLAG_TARGET, 3000) for p in pts)
    rows = []
    for p, k in zip(pts, (90, 120, 100)):                                      # synthetic results: no sampling here
        rows.append(dict(dataclasses.asdict(p), noise_scale=p.scale, total_duration_us=build(p)[2]["total_duration_us"],
                         adaptive=dict(stopped="cap", batches=1, shots=100_000),
                         samplers={"stim": dict(logical_error=k / 1e5, logical_error_se=math.sqrt(k) / 1e5, logical_errors=k, shots=100_000)}))
    rows = [{**r, "options": [list(o) for o in r["options"]]} for r in rows]   # as rows come back from the JSON cache
    st = ST.STUDIES["five_qubit_flags"]
    s = st.summarize(rows, 1000)
    c = s["cells"][0]
    assert c["flagged_over_unflagged"]["ratio"] == pytest.approx(0.75) and c["padded_duration_matches"] and st.ok(s)
    assert c["flagged_over_unflagged"]["ci_low"] < 0.75 < c["flagged_over_unflagged"]["ci_high"]
    assert len(st.report(s)) == 1 and st.kind == "flags" and ST.STUDIES["five_qubit"].kind == "memory"


def test_ratio_ci_covers_the_ratio_and_narrows_with_counts():
    small, big = ST.ratio_ci(10, 1000, 20, 1000), ST.ratio_ci(1000, 100_000, 2000, 100_000)
    for r in (small, big):
        assert r["ci_low"] < 0.5 < r["ci_high"] and r["ratio"] == pytest.approx(0.5)
    assert big["ci_high"] - big["ci_low"] < small["ci_high"] - small["ci_low"]
    assert ST.ratio_ci(0, 100, 5, 100)["ci_low"] == 0.0


# ------------------------------------------------------------------ ablation by origin
def test_every_channel_has_exactly_one_group():
    for pt in (Point("A", 1, loss=True), Point("A", 3, loss=True, options=FIVE)):
        counts = AB.assign(build(pt)[2])
        assert set(counts) == set(AB.GROUPS) and all(counts.values())
    with pytest.raises(ValueError, match="no group"):
        AB.group_of("cosmic:ray")
    with pytest.raises(ValueError, match="groups"):
        AB.group_of("readout", {**AB.GROUPS, "twice": ("read*",)})


def test_without_removes_only_its_group():
    prog = build(Point("A", 1, loss=True))[2]
    for g in AB.GROUPS:
        left = AB.without(prog, g)
        assert AB.assign(left)[g] == 0
        assert {h: n for h, n in AB.assign(left).items() if h != g} == {h: n for h, n in AB.assign(prog).items() if h != g}


def test_decoder_shots_agree_with_decode():
    for pt in (Point("A", 1, loss=False), Point("A", 3, options=FIVE)):
        _, e, prog = build(pt)
        lf = keep_classes(prog, set(CLASSES) - {"loss"})
        low = L.lower(lf, "GT")
        raw = by_slot(stim.Circuit(low.stim_text).compile_sampler(seed=3).sample(3000).astype(np.int8), low)
        dec = decoders(pt, spec_of(pt), e["circuit"], lf)[""]
        acc, wrong = dec.shots(raw)
        d = decoders(pt, spec_of(pt), e["circuit"], lf)[""].decode(raw)
        assert int(wrong.any(axis=1).sum()) == d["logical_errors"]
        assert int(acc.sum()) == d.get("accepted", len(raw))


def test_sampled_ablation_is_paired_and_names_the_estimands():
    pt = Point("A", 1, shots=4000)
    r = AB.ablate(pt)
    assert r["engine"] == "sampled" and r["sampler"] == "stim" and set(r["removed"]) == set(AB.GROUPS)
    f = r["full"]
    for k in (P_FAIL_ANY, P_FAIL_PER, ACCEPTANCE):
        assert k in f and all(k in v for v in r["removed"].values())
    a = f[ACCEPTANCE]
    assert f[ACCEPTANCE + "_se"] == pytest.approx(math.sqrt(a * (1 - a) / 4000), rel=1e-3)
    if f["failures"]:                                                          # P = W / A: the delta method's SE is binomial's on the accepted
        p = f[P_FAIL_ANY]
        assert f[P_FAIL_ANY + "_se"] == pytest.approx(math.sqrt(p * (1 - p) / f["accepted"]), rel=1e-2)
    g = r["removed"]["readout_reset"]
    assert g["delta_acceptance"] == pytest.approx(g[ACCEPTANCE] - a) and g["delta_acceptance"] > 0
    cov = np.array(r["removal_effect_covariance"]["matrix"])
    assert cov.shape == (5, 5) and np.allclose(cov, cov.T)
    assert json.dumps(AB.ablate(pt)["removed"]) == json.dumps(r["removed"])     # one salt for every arm: reruns repeat (NaN too)
    assert AB.ablate(pt, prior="full")["prior"] == "full"


def test_influence_functions_match_a_direct_computation():
    rng = np.random.default_rng(1)
    acc = rng.random(5000) < 0.9
    wrong = (rng.random((5000, 2)) < 0.05) & acc[:, None]
    s = AB._influence(acc, wrong)
    assert s["p"] == pytest.approx(wrong.any(axis=1).sum() / acc.sum())
    assert s["per"] == pytest.approx(wrong.sum(axis=0) / acc.sum())
    assert abs(s["if_p"].mean()) < 1e-12 and abs(s["if_acc"].mean()) < 1e-12


# ------------------------------------------------------------------ measured reference (C15)
def test_cz_cases_carry_the_measured_reference():
    pr = ph.load()
    ref = O.measured_reference(O.BY_ID["cz_per_atom"], pr, {"one_minus_F_avg": 0.004, "one_minus_F_avg_leak": 0.0045})
    assert ref["entry"] == "cz_fidelity_measured" and ref["measured"] == pytest.approx(1 - pr.get("cz_fidelity_measured"))
    assert ref["model_gap"] == pytest.approx(0.004 - ref["measured"]) and ref["model_over_measured"] == pytest.approx(0.004 / ref["measured"])
    assert ref["model_leak_gap"] == pytest.approx(0.0045 - ref["measured"])
    assert ref["citation"] == pr.entry("cz_fidelity_measured").citation
    assert O.measured_reference(O.BY_ID["rx_pi2"], pr, {"one_minus_F_avg": 0.001}) is None
    assert O.measured_reference(O.BY_ID["cz_per_atom"], pr, {}) is None
