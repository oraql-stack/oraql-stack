# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Round-2 review audit (docs/review_2026-11_round2/coding_team_handoff_round2.md, CODE-6): the numbers Paper 2 and the
review quote from committed ledgers, checked against those ledgers and, where it is cheap, recomputed from library code.
Reads design files only; writes nothing."""
import json
import math

import numpy as np
import pytest
import stim

from oraql.contracts import idle as IDLE
from oraql.logical import registry as R
from oraql.native import record as RC
from oraql.paths import DESIGN


def load(name):
    return json.loads((DESIGN / name).read_text())


# ------------------------------------------------------------------ 1. [[5,1,3]] distances and the E2 DEM audit
def test_check_513_distances_and_dem_audit():
    d = load("check_513.json")
    abl = {(a["label"], a["rounds"]): (a["distance_z"], a["distance_x"]) for a in d["ablations"]}
    assert abl[("default", 3)] == (3, 3)                       # flags on, 3 rounds (E2)
    assert abl[("no flags, 3 rounds", 3)] == (3, 3)            # flags off, 3 rounds: E2's negative control keeps distance 3
    assert abl[("no flags", 4)] == (2, 2)                      # 4 rounds: the hook fault shows
    assert sorted((x.get("flags"), x["distance"]) for x in d["distance"]) == [(False, 2), (False, 2), (True, 3), (True, 3)]
    aud = d["e2_dem_audit"]
    assert len(aud) == 10 and all(a["imaging_inert"] for a in aud)
    bad = {(a["scale"], a["flags"]): a["misdecoded_single_terms"] for a in aud}
    assert [(bad[(s, False)], bad[(s, True)]) for s in (0.1, 0.2, 0.3, 0.5, 1.0)] == [(2, 4), (2, 7), (4, 8), (4, 12), (6, 13)]   # echoes chosen per stretch (2026-12-04); before: 2,4 2,7 4,8 4,12 6,14; Rb at 5 uK (2026-11-26); before that: 2,4 2,8 4,9 4,12 6,14, and before 2026-11-25: 2,4 4,9 4,13 6,12 6,15
    for a in aud:
        assert 0 < a["no_fault_prob"] <= 1 and 0 <= a["exactly_one_fault_mass"] <= a["misdecoded_prior_sum"]


def test_five_qubit_note_states_the_distances_of_the_ledger():
    """design/10 (round 3, I:QEC-02): E2's unflagged circuit, 3 rounds, has distance 3, and 2 only at 4 rounds. The note once called
    E2 a distance-2 negative control; its text must come from check_513.json and say neither."""
    note = (DESIGN / "10_five_qubit.md").read_text()
    d = load("check_513.json")
    abl = {(a["label"], a["rounds"]): f"{a['distance_z']} / {a['distance_x']}" for a in d["ablations"]}
    on4 = {x["basis"]: x["distance"] for x in d["distance"] if x["flags"] and x["rounds"] == 4}
    assert f"{abl[('no flags, 3 rounds', 3)]} without flags and {abl[('default', 3)]} with them" in note
    assert f"{abl[('no flags', 4)]} without flags and {on4['z']} / {on4['x']} with them" in note
    assert abl[("no flags, 3 rounds", 3)] == "3 / 3" and abl[("no flags", 4)] == "2 / 2"
    for stale in ("Without flags the distance is 2", "negative control of the noise sweep", "unflagged circuit has distance 2 under uniform",
                  "distance-2 term would appear"):
        assert stale not in note, stale
    sweep = note[note.index("### 3.2 Noise sweep, 3 rounds"):note.index("### 3.3")]
    assert "distance is the same with and without flags (3 / 3 and 3 / 3" in sweep
    page = (DESIGN / "inspector" / "five_qubit.html").read_text()
    assert "defeats the decoder (distance 2)" not in page


# ------------------------------------------------------------------ 2. Appendix E stabilizer identity
def test_appendix_e_identity():
    """Z3 X4 Z5 = -g2 g3 Xbar (qubits counted from 1) with the registry's generators and logicals."""
    code = R.get("five_qubit").code
    assert list(code.stabilizers) == ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    assert list(code.logical_x) == ["XXXXX"] and list(code.logical_z) == ["ZZZZZ"]
    g = [stim.PauliString(s) for s in code.stabilizers]
    assert stim.PauliString("IIZXZ") == -(g[1] * g[2] * stim.PauliString("XXXXX"))
    # the hook of g1 = XZZXI between its second and third couplings, Z3 X4, aliases the single fault Z5 (design/10, section 1)
    hook, z5 = stim.PauliString("IIZXI"), stim.PauliString("IIIIZ")
    assert str(code.stabilizers[0])[2:] == "ZXI" and [hook.commutes(x) for x in g] == [z5.commutes(x) for x in g]
    assert not (hook * z5).commutes(stim.PauliString("ZZZZZ"))


# ------------------------------------------------------------------ E2's CZ heating (round 3, I:MOVE-02)
@pytest.mark.parametrize("flags, n_cz", [(True, 107), (False, 73)])
def test_e2_programs_keep_their_cz_heating(flags, n_cz):
    """The 3-round programs of E2 raise the schedule's 1-quantum warning, stay inside the CZ slope's own checked range, and keep
    every heated CZ channel, in the native program and through the PPVM lowering, whose diagnostic drops no channel."""
    import warnings

    from oraql.backend import ppvm_lowering as L
    from oraql.contracts import transport as TP
    from oraql.native import noise as NZ
    from oraql.testing import studies, sweep
    pt = next(p for p in studies.points_5(1) if p.experiment == "E2" and p.scale == 1.0 and dict(p.options)["flags"] is flags)
    assert pt.rounds == 3
    record, e, prog = sweep.build(pt)
    entry = NZ.primitives(record)["cz"]
    cold, heat = entry["pauli2"]["p"], entry["heating"]
    assert sum(heat["pauli2_per_quantum"]) > 0 and sum(heat["position_pauli2_per_quantum"]) > 0
    czs = [o for o in prog["ops"] if o["name"] == "cz"]
    heated = [o for o in czs if max(o["added_quanta"]) > 0]
    assert len(czs) == len(heated) == n_cz
    for o in heated:                                        # cold channel plus the calibrated slope at the CZ's own quanta
        ch = [c for c in o["noise"] if c["kind"] == "pauli2" and c["targets"] == o["targets"]]
        assert len(ch) == 1 and ch[0]["origin"].endswith("+heating")
        add = TP.cz_heating_pauli2(heat, *o["added_quanta"])
        assert sum(add) > 0 and ch[0]["p"] == pytest.approx([c + x for c, x in zip(cold, add)], rel=1e-12)
    # three different numbers: the schedule's threshold (1), what enters a CZ (3.30), the range of the CZ's slope (5)
    entering = max(max(o["added_quanta"]) for o in czs)
    assert entering == pytest.approx(3.301199, abs=1e-6) and 1.0 < entering < heat["range_quanta"] == 5.0
    codes = {d["code"]: d["message"] for d in e["diagnostics"]}
    assert "L3-CZ-HEATING-RANGE" not in codes
    assert "mean added quanta reach 3.50 > 1" in codes["L3-HEATING-RANGE"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", L.LoweringWarning)
        low = L.lower(prog, "GT")
    lowered = [s[2]["p"] for s in low.steps if s[0] == "two_qubit_pauli_error"]
    assert len(lowered) == n_cz
    assert sorted(map(tuple, lowered)) == sorted(tuple(c["p"]) for o in heated for c in o["noise"] if c["kind"] == "pauli2")
    d = next(d for d in low.diagnostics if d["construct"] == "motional_heating")
    assert d["code"] == "PPVM-UNSUPPORTED-HEATING" and "nothing in the program is dropped" in d["reduction"]
    assert "pauli1 (move) and pauli2 (cz)" in d["reduction"]


# ------------------------------------------------------------------ 3. leakage_spike Q3 reproduces
def test_leakage_spike_q3_reproduces():
    from scripts import leakage_spike as LS
    stored, now = load("leakage_spike.json")["q3"], LS.run_q3()
    for code, d in stored.items():
        for k in ("p_r_left", "tau_manifold_us", "p_blockade_per_cz_atom_manifold", "survival_mean"):
            assert now[code][k] == pytest.approx(d[k], rel=1e-9), (code, k)
        assert now[code]["gap_us"]["min"] == pytest.approx(d["gap_us"]["min"], rel=1e-9) and now[code]["with_next"] == d["with_next"]
    q = stored["five_qubit"]
    assert q["with_next"] == 255 and q["p_blockade_per_cz_atom_manifold"] == pytest.approx(1.03069e-5, rel=1e-5)   # 1.07456e-5 at 10 uK
    shortest = {c: v["p_r_left"] * math.exp(-v["gap_us"]["min"] / v["tau_manifold_us"]) for c, v in stored.items()}
    assert max(shortest.values()) == pytest.approx(5.63981e-5, rel=1e-5)   # 5.87987e-5 at 10 uK and max(shortest, key=shortest.get) == "five_qubit"
    assert [round(stored[c]["gap_us"]["min"], 3) for c in ("five_qubit", "css_4_2_2", "bacon_shor")] == [556.051, 582.254, 1591.213]


# ------------------------------------------------------------------ 4. calibration demo
def test_calibration_demo_matches_the_library():
    from oraql.physical import physical as ph
    from oraql.pulse import calibration as C
    from oraql.pulse import twirl as T
    d = load("calibration_demo.json")
    u = C.blend(ph.load().entry("t2star_rydberg_us"), 2.4, 0.2, prior_sigma=0.5)
    assert u["new_value"] == pytest.approx(d["ramsey_update"]["update"]["new_value"], rel=1e-12)
    assert u["new_value"] == pytest.approx(2.482759, abs=1e-6)
    assert T.cz_record()[1]["F_avg"] == pytest.approx(d["ramsey_update"]["F_before"], rel=1e-12)
    assert T.cz_record(params=C.apply_updates([u]))[1]["F_avg"] == pytest.approx(d["ramsey_update"]["F_after"], rel=1e-12)
    assert (d["ramsey_update"]["F_before"], d["ramsey_update"]["F_after"]) == pytest.approx((0.9966889902, 0.9963258691), abs=1e-10)   # Rb at 5 uK; at 10 uK 0.9965115446, 0.9961484512
    inv = d["inverse"]
    assert (inv["t2star_rydberg_us"], inv["rydberg_lifetime_us"], inv["F_target"]) == pytest.approx((1.6270599, 30.8887312, 0.9948), abs=1e-7)   # at 10 uK 1.6839748, 32.8907032


# ------------------------------------------------------------------ 5. echo crossover and the honest idle
def test_echo_crossover_and_honest_idle_sum():
    rec = RC.load()
    rx = next(p for p in rec["primitives"] if p["primitive"] == "rx")
    assert IDLE.echo_crossover_us(rec["idle"], rx) == pytest.approx(rec["idle"]["echo"]["crossover_us"], rel=1e-9)
    assert rec["idle"]["echo"]["crossover_us"] == pytest.approx(479.8919, abs=1e-4)
    edge = rec["idle"]["t1_us"] * math.log(3)
    for t in np.geomspace(1.0, 0.999 * edge, 40):
        for echoed in (True, False):
            assert sum(IDLE.idle_pauli1(t, rec["idle"], honest=True, echoed=echoed)) <= 1.0


# ------------------------------------------------------------------ 6. full_dm [[4,2,2]] branches and the PPVM comparison
def test_full_dm_memory_422_branches_and_ppvm():
    d = load("full_dm/memory_422.json")
    rows = [r for r in d["rows"] if "peak_branches_pre_rejection" in r["result"]]
    assert {r["rounds"] for r in rows} == {1, 2, 3, 4} and {r["mode"] for r in rows} >= {"twirled", "lindblad"}
    assert all(r["result"]["branches"] == 4 for r in rows)
    assert {r["result"]["peak_branches_pre_rejection"] for r in rows} == {8, 16}
    assert all(r["result"]["peak_branches_post_merge"] <= r["result"]["peak_branches_pre_rejection"] for r in rows)
    c = d["ppvm_comparison"]
    assert c["comparisons"] == 64 and c["above_3"] == 0 and c["max_abs_z"] == pytest.approx(2.208559, abs=5e-6)       # echoes chosen per stretch (2026-12-04); 2.994059 before; against the current PPVM rows (2026-11-28; 1.954686 had been against older rows); Rb at 5 uK (2026-11-26); 2.491914 at 10 uK; 2.34039 before the per-stretch detuning and the trap light shift (2026-11-25)


# ------------------------------------------------------------------ 7. sampler comparison maxima
def test_sampler_comparison_maxima():
    q4 = load("leakage_spike.json")["q4"]
    z = [abs(r[k]["z"]) for r in q4 for k in ("run_gt_api", "run_gt_presampled")]
    assert len(z) == 32 and max(z) == pytest.approx(2.636346, abs=5e-7)
    for name, top in (("memory_422.json", 1.939102), ("memory_513.json", 2.13885), ("memory_bs.json", 1.986236)):   # echoes chosen per stretch, 2026-12-04; 2026-11-26 (Rb at 5 uK): 2.695055, 3.076677, 2.223083; 2026-11-25: 2.452357, 2.328951, 2.860623; before: 2.15241, 2.53627, 1.88138
        checks = load(name)["checks"]
        assert max(abs(x["z"]) for x in checks) == pytest.approx(top, abs=5e-6), name


# ------------------------------------------------------------------ paired decoder counts (CODE-5)
def test_paired_counts_match_the_committed_rows():
    paired = {(r["study"], r["key"]): r for r in load("paired_loss_unaware.json")["rows"]}
    n = 0
    for study in ("memory_bs.json", "memory_513.json"):
        for row in load(study)["rows"]:
            m = row["samplers"].get("ppvm_gt_api", {})
            if not (row.get("loss") and "logical_error_loss_unaware" in m):
                continue
            c = paired[(study, row["key"])]["paired_loss_unaware_counts"]
            assert sum(c.values()) == m["shots"] and c["aware_only_err"] + c["both_err"] == m["logical_errors"]
            assert c["unaware_only_err"] + c["both_err"] == round(m["logical_error_loss_unaware"] * m["shots"])
            n += 1
    assert n == len(paired) == 18
