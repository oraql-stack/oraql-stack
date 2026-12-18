# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Unit tests of the L3 compiler, scheduler and rewrite rules (no PPVM), including negative controls (overnight A7)."""
import math

import numpy as np
import pytest
import stim

from oraql.circuit import stim_doc
from oraql.native import compile as CP
from oraql.native import feasibility as F
from oraql.native import native_schedule as S
from oraql.native import record as RC
from oraql.native import transpile as TR
from oraql.lab import pipeline as P


def compile_text(text, n, slm, drop_unknown=False, allow_blockade_violation=False, **kw):
    doc = stim_doc.to_document(stim.Circuit(text))
    return CP.compile_program(doc, RC.load(), CP.Layout(n, slm=slm, **kw), drop_unknown=drop_unknown,
                              allow_blockade_violation=allow_blockade_violation)


def codes(out):
    return sorted({d["code"] for d in out["diagnostics"]})


def test_valid_program_has_no_diagnostics_and_meets_invariants():
    out = compile_text("R 0 1 2 3\nTICK\nH 2\nTICK\nCX 2 3\nTICK\nCZ 2 0 3 1\nTICK\nMX 2 3\nTICK\nM 0 1", 4, [0, 1])
    assert out["diagnostics"] == []
    assert CP.check_native_program(out["native_program"]) == []


def test_slm_spectator_in_firing_zone_is_reported():
    # CZ between data atom 0 and mobile atom 2 fires E2, where data atom 1 sits unpaired
    out = compile_text("CZ 0 2", 3, [0, 1])
    assert codes(out) == ["L3-ZONE-SPECTATOR"]


def test_slm_spectator_gets_the_lone_atom_channel():
    from oraql.native import noise as N
    from oraql.pulse import twirl as T
    for record, kinds in ((T.build_record(lone_atom=False, generated_at="test")[0], ["loss"]), (RC.load(), ["pauli1", "loss"])):   # lone_atom is the default
        doc = stim_doc.to_document(stim.Circuit("CZ 0 2"))
        out = CP.compile_program(doc, record, CP.Layout(3, slm=[0, 1]))
        cz = next(o for o in out["native_program"]["ops"] if o["name"] == "cz")
        assert cz["spectators"] == [1] and cz["noise"][-len(kinds):] == N.spectator_channels(1, record)
        assert [c["kind"] for c in cz["noise"] if c["targets"] == [1]] == kinds
        d = next(d for d in out["diagnostics"] if d["code"] == "L3-ZONE-SPECTATOR")
        assert d["severity"] == "error" and ("p_lone_pauli" in d["message"]) == (kinds == ["loss"])
        assert CP.check_native_program(out["native_program"]) == []
    cz = next(p for p in record["primitives"] if p["primitive"] == "cz")
    assert N.spectator_channels(1, record, "track")[1:] == [dict(kind="loss", targets=[1], p=[cz["p_out_alone"][1]], origin="spectator:cz"),
                                                            dict(kind="leak", targets=[1], p=[cz["p_out_alone"][0], record["readout"]["p_leak_reads_one"]],
                                                                 origin="spectator:cz")]


def test_layout_places_atoms_from_the_l1_geometry():
    # bug-fix plan item 8: zones, pitches and the beam half-width are L1 entries, not L3 literals
    from oraql.native import params as PV
    v, layout = PV.values(), CP.Layout(4, slm=[0, 1])
    assert layout.pitch == v["site_pitch_um"]
    assert layout.pos == {0: (0.0, v["zone_e2_y_um"]), 1: (v["site_pitch_um"], v["zone_e2_y_um"]),
                          2: (v["storage_offset_um"], v["zone_storage_y_um"]),
                          3: (v["storage_offset_um"] + v["storage_pitch_um"], v["zone_storage_y_um"])}
    assert layout.readout(3) == (layout.pos[3][0], v["zone_readout_y_um"])
    assert layout.zone_at((0.0, v["zone_e1_y_um"] + 0.99 * v["zone_half_width_um"])) == "E1"
    assert layout.zone_at((0.0, v["zone_e1_y_um"] + v["zone_half_width_um"])) is None
    doc = PV.document()
    moved = dict(doc, parameters=[dict(e, value=e["value"] + 7.0) if e["name"] == "zone_e2_y_um" else e for e in doc["parameters"]])
    assert CP.Layout(2, slm=[0], physical=moved).pos[0] == (0.0, v["zone_e2_y_um"] + 7.0)


def test_l1_pitch_below_the_blockade_minimum_is_refused_and_an_old_document_is_named():
    from oraql.native import params as PV
    doc = PV.document()
    least = CP.min_pitch_um(doc)
    assert least == pytest.approx(CP.r_min_um(doc) + PV.values(doc)["gate_spacing_um"]) and least < PV.values(doc)["site_pitch_um"]
    tight = dict(doc, parameters=[dict(e, value=least - 0.1) if e["name"] == "site_pitch_um" else e for e in doc["parameters"]])
    with pytest.raises(ValueError, match="below r_min"):
        CP.Layout(4, slm=[0, 1], physical=tight)
    assert CP.Layout(4, slm=[0, 1], pitch=least - 0.1, physical=tight).pitch == least - 0.1     # a study: compiles with diagnostics
    old = dict(doc, parameters=[e for e in doc["parameters"] if e["name"] not in CP.GEOMETRY_ENTRIES])
    with pytest.raises(KeyError, match="lacks the array geometry"):
        CP.Layout(2, slm=[0], physical=old)


def test_cs_default_layout_runs_two_pairs_in_one_zone():
    # with the old literal 15 um pitch the Cs pairs (r_min 15.88 um, spacing 6 um) blockaded each other
    from oraql.physical import physical as ph
    from oraql.pulse import twirl as T
    cs = ph.load("cs133_radnaev2024")
    doc, (rec, _) = ph.to_document(params=cs), T.build_record(params=cs, generated_at="test")
    prog = stim_doc.to_document(stim.Circuit("CZ 0 2 1 3"))
    layout = CP.Layout(4, slm=[0, 1], physical=doc)
    assert layout.pitch == cs.get("site_pitch_um") >= CP.min_pitch_um(doc)
    out = CP.compile_program(prog, rec, layout, physical=doc)
    assert out["diagnostics"] == []
    assert len({o["parallel_group"] for o in out["native_program"]["ops"] if o["name"] == "cz"}) == 1
    with pytest.raises(ValueError, match="L3-BLOCKADE-VIOLATION"):
        CP.compile_program(prog, rec, CP.Layout(4, slm=[0, 1], pitch=15.0, physical=doc), physical=doc)
    narrow = CP.compile_program(prog, rec, CP.Layout(4, slm=[0, 1], pitch=15.0, physical=doc), physical=doc,
                                allow_blockade_violation=True)
    assert codes(narrow) == ["L3-BLOCKADE-VIOLATION"]


@pytest.mark.parametrize("profile", ["rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024"])
def test_atoms_that_trade_sites_never_share_one(profile):
    # CZ 1 2 0 3 after CZ 0 1 2 3 sends 1 to 3's site and 3 to 1's: a split pass used to put 1 on top of 3
    from oraql.physical import physical as ph
    from oraql.pulse import twirl as T
    pr = ph.load(profile)
    prog = stim_doc.to_document(stim.Circuit("CZ 0 1 2 3\nTICK\nCZ 1 2 0 3\nTICK\nM 0 1 2 3"))
    doc, (rec, _) = ph.to_document(params=pr), T.build_record(params=pr, generated_at="test")
    out = CP.compile_program(prog, rec, CP.Layout(4, slm=[], physical=doc), physical=doc)
    for snap in out["positions"]:
        assert len({tuple(p) for p in snap["pos"].values()}) == 4, snap
    # the lane-routing motion compiler (default) lifts atom 3 into a lane instead of dragging it along the zone through atom 2
    assert out["native_program"]["motion"] == "lane" and out["diagnostics"] == []
    assert not [v for r in F.aod_report(out["positions"], pr.get("r_move_min_um"), pr.get("move_partner_dip_frac")) for v in r["violations"]]
    # the straight motion compiler moves it through atom 2 (at 2 um Rb partners used to hide it from rule (c)); rule (c) reports it
    straight = CP.compile_program(prog, rec, CP.Layout(4, slm=[], physical=doc), physical=doc, motion="straight")
    assert "L3-MOVE-MIN-DISTANCE" in [d["code"] for d in straight["diagnostics"]]


def test_non_partner_within_r_min_is_reported():
    # data pitch 5 um < r_min: each pair has the other pair's atoms closer than r_min
    with pytest.raises(ValueError, match="L3-BLOCKADE-VIOLATION"):
        compile_text("CZ 0 2 1 3", 4, [0, 1], pitch=5.0)
    out = compile_text("CZ 0 2 1 3", 4, [0, 1], pitch=5.0, allow_blockade_violation=True)
    assert codes(out) == ["L3-BLOCKADE-VIOLATION"]
    assert all("r_min" in d["message"] for d in out["diagnostics"])


def test_unpaired_mobile_atom_is_moved_out_of_the_zone():
    out = compile_text("CZ 2 3\nTICK\nCZ 2 4", 5, [0, 1])
    assert out["diagnostics"] == []
    second = out["positions"][-1]["pos"]
    g = CP.zone_geometry()
    assert abs(second[3][1] - g["zone_y"]["E1"]) >= g["half_width"]        # atom 3 left E1 before the second pulse
    assert math.dist(second[2], second[4]) == pytest.approx(CP.Layout(5, slm=[0, 1]).spacing)


def test_cz_between_two_slm_atoms_is_rejected():
    with pytest.raises(ValueError):
        compile_text("CZ 0 1", 2, [0, 1])


def test_unknown_statement_raises_unless_dropped_on_request():
    # ccz feedback 2026-10-30: a gate with no rule compiled to nothing, so the program ran as a different circuit
    with pytest.raises(ValueError, match="no rewrite rule for `sqrt_xx`"):
        compile_text("SQRT_XX 2 3", 4, [0, 1])
    out = compile_text("SQRT_XX 2 3", 4, [0, 1], drop_unknown=True)
    assert codes(out) == ["L4-UNKNOWN-STATEMENT"]
    assert [lo["rule"] for lo in out["circuit_lowering"]["lowered"]] == ["dropped"]     # every statement lowered once


def test_noise_statement_is_dropped_with_a_warning():
    out = compile_text("H 2\nDEPOLARIZE1(0.01) 2", 3, [0])
    assert [(d["code"], d["severity"]) for d in out["diagnostics"]] == [("L4-UNKNOWN-STATEMENT", "warning")]


@pytest.mark.parametrize("name, angle", [("t", math.pi / 4), ("t_dag", -math.pi / 4)])
def test_t_is_a_flagged_frame_change(name, angle):
    doc = {"dialect": "stim", "n_qubits": 1, "statements": [{"kind": "gate", "name": name, "targets": [0]}]}
    out = CP.compile_program(doc, RC.load(), CP.Layout(1, slm=[]))
    assert [(o["name"], o.get("params")) for o in out["native_program"]["ops"] if o["name"] != "idle"] == [("rz", [angle])]
    assert codes(out) == ["L4-NON-CLIFFORD"]
    target = np.diag([1, np.exp(1j * angle)])
    U = TR.unitary("rz", [angle])
    assert np.allclose(U, U[0, 0] * target)


def _two_atom_program(name):
    return {"dialect": "stim", "n_qubits": 2, "statements": [{"kind": "gate", "name": name, "targets": [0, 1]}]}


def test_gate_name_case_does_not_change_the_compiled_program():
    # ccz feedback 2026-10-30: `_pairs` compared names as given, so "CZ" compiled with no move pass and no zone checks
    lower, upper = (CP.compile_program(_two_atom_program(n), RC.load(), CP.Layout(2, slm=[0]))["native_program"] for n in ("cz", "CZ"))
    assert [o["name"] for o in upper["ops"]] == [o["name"] for o in lower["ops"]] and "move" in [o["name"] for o in lower["ops"]]
    assert upper["total_duration_us"] == pytest.approx(lower["total_duration_us"])


@pytest.mark.parametrize("flags, length", [(dict(lone_atom=False), 11), (dict(lone_atom=True), 14),
                                           (dict(lone_atom=False, state_dependent=True), 17),
                                           (dict(lone_atom=True, state_dependent=True), 20)])
def test_check_native_program_accepts_every_correlated_leak_loss_length(flags, length):
    # ccz feedback 2026-10-30: the check had its own table, with 11 entries for correlated_leak_loss
    from oraql.pulse import twirl as T
    rec, _ = T.build_record(generated_at="test", **flags)
    prog = CP.compile_program(_two_atom_program("cz"), rec, CP.Layout(2, slm=[0]), leakage="track")["native_program"]
    assert {len(c["p"]) for o in prog["ops"] for c in o["noise"] if c["kind"] == "correlated_leak_loss"} == {length}
    assert CP.check_native_program(prog) == []


def test_check_native_program_rejects_a_wrong_length_and_an_unknown_kind():
    prog = compile_text("CZ 0 2", 3, [0, 1])["native_program"]
    prog["ops"][0]["noise"].append(dict(kind="pauli1", targets=[0], p=[0.1, 0.1]))
    prog["ops"][0]["noise"].append(dict(kind="made_up", targets=[0], p=[0.1]))
    assert sum(f.startswith("inv 4") for f in CP.check_native_program(prog)) == 2


def test_record_and_physical_document_must_come_from_one_profile():
    # a Cs record compiled against the default (Rb) L1 document: L3 would mix two profiles (bug-fix plan item 3)
    from oraql.physical import physical as ph
    from oraql.pulse import twirl as T
    cs = ph.load("cs133_radnaev2024")
    rec, _ = T.build_record(params=cs, generated_at="test")
    with pytest.raises(ValueError, match="mix two L1 profiles"):
        CP.compile_program(_two_atom_program("cz"), rec, CP.Layout(2, slm=[0]))
    doc = ph.to_document(params=cs)
    CP.compile_program(_two_atom_program("cz"), rec, CP.Layout(2, slm=[0], physical=doc), physical=doc)
    with pytest.raises(ValueError, match="another PhysicalParameters document"):
        CP.compile_program(_two_atom_program("cz"), rec, CP.Layout(2, slm=[0]), physical=doc)
    assert RC.load()["physical_ref"] == CP.sha(ph.to_document())      # the packaged record is of the packaged document


def test_every_statement_lowered_once():
    out = compile_text("R 2 3\nTICK\nH 2\nTICK\nCX 2 3\nTICK\nM 2 3\nDETECTOR rec[-1] rec[-2]", 4, [0, 1])
    lowered = [lo["circuit_op"] for lo in out["circuit_lowering"]["lowered"]]
    assert sorted(lowered) == list(range(len(stim.Circuit("R 2 3\nTICK\nH 2\nTICK\nCX 2 3\nTICK\nM 2 3\nDETECTOR rec[-1] rec[-2]"))))


def test_group_start_respects_members_predecessors():
    # op 2 must follow op 0; ops 1 and 2 share a group, so op 1 also waits for op 0
    rec = S.schedule({"a": 5.0, "b": 1.0}, [("a", [0]), ("b", [1]), ("b", [2])], groups={1: 0, 2: 0}, after={2: [0]})
    assert rec[1]["start_us"] == rec[2]["start_us"] == 5.0


@pytest.mark.parametrize("name", ["H", "X", "Y", "Z", "S", "CX", "CZ"])
def test_rewrite_rules_are_exact(name):
    target = stim.Tableau.from_named_gate(name).to_unitary_matrix(endian="big")
    n = TR.ARITY.get(name, 1)
    U = np.eye(2 ** n, dtype=complex)
    for nname, atoms, prm in TR.RULES[name][1](list(range(n))):
        g = TR.unitary(nname, prm)
        if nname != "cz" and n == 2:
            g = np.kron(g, np.eye(2)) if atoms[0] == 0 else np.kron(np.eye(2), g)
        U = g @ U
    k = np.argmax(abs(target))
    phase = U.flat[k] / target.flat[k]
    assert abs(abs(phase) - 1) < 1e-6 and np.allclose(U, phase * target, atol=1e-6)     # Stim returns complex64


def test_program_without_native_ops_compiles_to_an_empty_program():
    out = compile_text("SQRT_XX 2 3", 4, [0, 1], drop_unknown=True)
    assert out["native_program"]["ops"] == [] and out["native_program"]["total_duration_us"] == 0.0
    assert CP.check_native_program(out["native_program"]) == []


def test_mx_leaves_the_x_eigenstate_and_drops_the_restore_before_a_reset():
    # regression (overnight A2): MX was lowered as ry(-pi/2), measure, without rotating back
    used = compile_text("MX 2\nTICK\nH 2", 3, [0])
    rules = {lo["rule"] for lo in used["circuit_lowering"]["lowered"]}
    assert "mx_to_ry_measure_ry" in rules
    reset = compile_text("MX 2\nTICK\nR 2", 3, [0])
    last = compile_text("MX 2", 3, [0])
    for out in (reset, last):
        assert "mx_to_ry_measure" in {lo["rule"] for lo in out["circuit_lowering"]["lowered"]}
        ry = [o for o in out["native_program"]["ops"] if o["name"] == "ry"]
        assert len(ry) == 1 and ry[0]["params"] == [-math.pi / 2]


def test_compile_does_not_modify_its_layout():
    layout = CP.Layout(5, slm=[0, 1])
    before = dict(layout.pos)
    doc = stim_doc.to_document(stim.Circuit("CZ 2 3\nTICK\nCZ 0 4"))
    first = CP.compile_program(doc, RC.load(), layout)
    assert layout.pos == before
    assert CP.compile_program(doc, RC.load(), layout)["native_program"] == first["native_program"]


def test_feedforward_wait_makes_the_coupling_wait_for_the_verifier():
    from oraql.logical import memory_422 as M
    # fixed-time straight moves: with distance-timed or lane-routed ones the coupling starts after the verifier's readout anyway
    for ff in (False, True):
        prog = P.memory_422(1, "z", True, RC.load(), feedforward_wait=ff, move_timing="fixed", motion="straight")["native_program"]
        v = next(o for o in prog["ops"] if o["name"] == "measure" and o["targets"] == [M.VERIFIER])
        couple = min(o["start_us"] for o in prog["ops"] if o["name"] == "cz" and set(o["targets"]) & set(M.DATA))
        assert (couple >= v["start_us"] + v["duration_us"]) == ff
        assert CP.check_native_program(prog) == []


def _memory_program(**kw):
    from oraql.logical import registry as R
    from oraql.logical import memory as MM
    from oraql.native import params as PV
    spec = R.get("css_4_2_2")
    c = MM.memory_circuit(spec, 2, "z")
    out = CP.compile_program(stim_doc.to_document(c), RC.load(), P.layout_for(spec, c), **kw)
    return out["native_program"], PV.values()


def test_move_timing_distance_is_the_default_and_follows_the_longest_move():
    """move_timing="distance" (the default since 2026-11-07) times each pass by its longest move, T = sqrt(2 pi d / a_max)
    (at least the minimum), and its moves dephase over that time; "fixed" gives every pass the record's duration."""
    from oraql.native import noise as N
    prog, pv = _memory_program()
    assert _memory_program(move_timing="distance")[0] == prog
    fixed, _ = _memory_program(move_timing="fixed")
    assert {o["duration_us"] for o in fixed["ops"] if o["name"] == "move"} == {N.primitives(RC.load())["move"]["duration_us"]}
    assert CP.check_native_program(prog) == []
    passes: dict = {}
    for o in prog["ops"]:
        if o["name"] == "move":
            passes.setdefault(o["parallel_group"], []).append(o)
    rec = RC.load()
    for ops in passes.values():
        d = max(math.hypot(*o["params"]) for o in ops)
        t = max(pv["move_min_duration_us"], math.sqrt(2 * math.pi * d / pv["move_max_accel_um_us2"]))
        assert all(o["duration_us"] == pytest.approx(t) for o in ops)
        last = lambda o: not o.get("segment") or o["segment"][0] == o["segment"][1]     # a routed transfer heats on its last leg
        motion = lambda o: [0.0, 0.0, N.move_motion(math.hypot(*o["params"][:2]), t, rec)]      # every leg: its own motion
        assert all(o["noise"][0]["p"] == pytest.approx([a + b for a, b in zip(N.move_pauli1(t, rec, o["echoed"]) if last(o)
                                                                              else N.idle_pauli1(t, rec, o["echoed"]), motion(o))], rel=1e-12, abs=0)
                   for o in ops)
        assert all(len(o["noise"]) == 1 for o in ops if not last(o))
    mv = N.primitives(rec)["move"]
    assert N.move_pauli1(mv["duration_us"], rec) == pytest.approx(N.pauli1(mv["pauli1"]))   # the record's entry at its duration
    with pytest.raises(ValueError, match="move_timing"):
        _memory_program(move_timing="smooth")


# ------------------------------------------------------------------ the physical envelope (ENVELOPE, `allow`)
def _profile(profile, **replace):
    from oraql.physical import physical as ph
    from oraql.pulse import twirl as T
    pr = ph.load(profile).replace(**replace) if replace else ph.load(profile)
    return pr, ph.to_document(params=pr), T.build_record(params=pr, generated_at="test")[0]


def test_global_readout_mid_circuit_is_refused_unless_allowed():
    from oraql.logical import registry as R
    _, doc, rec = _profile("cs133_radnaev2024")
    with pytest.raises(ValueError, match="L3-GLOBAL-READOUT.*allow=\\['global_readout'\\]"):
        P.memory_experiment(R.css_4_2_2(), 1, "z", rec, physical=doc)
    e = P.memory_experiment(R.css_4_2_2(), 1, "z", rec, physical=doc, allow={"global_readout"})
    assert "L3-GLOBAL-READOUT" in codes(e) and all(d["severity"] == "error" for d in e["diagnostics"] if d["code"] in CP.ENVELOPE)
    # a readout of every atom at once images no spectator: inside the envelope, no allow needed
    out = CP.compile_program(stim_doc.to_document(stim.Circuit("R 0 1\nTICK\nH 0\nTICK\nM 0 1")), rec,
                             CP.Layout(2, slm=[0, 1], physical=doc), physical=doc)
    assert "L3-GLOBAL-READOUT" not in codes(out)


def test_allow_names_envelope_diagnostics_and_the_blockade_shim_still_works():
    assert {CP.envelope_name(c) for c in CP.ENVELOPE} == {"blockade_violation", "global_readout", "move_resonant"}
    doc = stim_doc.to_document(stim.Circuit("CZ 0 2 1 3"))
    run = lambda **kw: CP.compile_program(doc, RC.load(), CP.Layout(4, slm=[0, 1], pitch=5.0), **kw)
    with pytest.raises(ValueError, match="L3-BLOCKADE-VIOLATION"):
        run(allow={"global_readout"})                     # allowing another diagnostic does not allow this one
    shim, named = run(allow_blockade_violation=True), run(allow=("blockade_violation",))
    assert codes(shim) == codes(named) == ["L3-BLOCKADE-VIOLATION"]
    assert shim["native_program"] == named["native_program"]
    with pytest.raises(ValueError, match="not envelope diagnostics"):
        run(allow={"blockade"})


def test_a_move_near_the_trap_period_trips_move_resonant():
    # Cs, fixed-timed moves of 20 us: 1.2 periods of the 60.9 kHz trap, near the resonance w T = 2 pi
    pr, doc, rec = _profile("cs133_radnaev2024", move_duration_us=20.0)
    prog = stim_doc.to_document(stim.Circuit("R 0 1\nTICK\nCZ 0 1\nTICK\nM 0 1"))
    run = lambda **kw: CP.compile_program(prog, rec, CP.Layout(2, slm=[0], physical=doc), physical=doc, move_timing="fixed", **kw)
    with pytest.raises(ValueError, match="L3-MOVE-RESONANT.*trap periods"):
        run()
    out = run(allow={"move_resonant"})
    res = [d for d in out["diagnostics"] if d["code"] == "L3-MOVE-RESONANT"]
    assert res and all(d["severity"] == "error" and d["location"].startswith("atom 1 ") for d in res)
    assert "L3-HEATING-RANGE" in codes(out)            # thousands of quanta: the heating model's own warning follows
    # the profile's own 200 us moves are 12 periods: outside the window, whatever they add
    _, doc, rec = _profile("cs133_radnaev2024")
    assert codes(CP.compile_program(prog, rec, CP.Layout(2, slm=[0], physical=doc), physical=doc, move_timing="fixed")) == []


@pytest.mark.parametrize("profile", ["rb87_evered2023", "rb87_bluvstein2024"])
def test_no_rb_move_can_trip_move_resonant(profile):
    """What `_resonant_moves` says of Rb: a distance-timed move inside the window (L1's shortest move to 3 trap periods) adds
    at most about 0.01 quanta, under a tenth of move_heating_quanta, and a fixed-timed move is outside the window."""
    from oraql.contracts.transport import added_quanta
    pr, _, _ = _profile(profile)
    f, m, a = pr.get("trap_freq_radial_khz") * 1e-3, pr.get("atom_mass_amu"), pr.get("move_max_accel_um_us2")
    window = np.linspace(pr.get("move_min_duration_us"), CP.MOVE_RESONANT_PERIODS / f, 4001)
    worst = max(added_quanta(a * t * t / (2 * math.pi), t, f * 1e3, m) for t in window)
    assert worst < pr.get("move_heating_quanta") / 5
    assert f * pr.get("move_duration_us") > CP.MOVE_RESONANT_PERIODS
