# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Leakage that spreads across gates (docs/mcp.md step 4): the L2 split of loss into leaked and lost atoms, the L3
`leakage` option, the backend's leaked-atom semantics (checked against dm_reference) and the lab's model notes."""
import copy
import math

import numpy as np
import pytest

from oraql.backend import dm_reference as R
from oraql.backend import ppvm_lowering as L
from oraql.contracts.schema import errors
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import calibration as CAL
from oraql.pulse import twirl as T


@pytest.fixture(scope="module")
def record():
    rec, _ = T.build_record(generated_at="test")
    return rec


def prim(rec, name):
    return next(p for p in rec["primitives"] if p["primitive"] == name)


def test_record_splits_loss_into_leaked_and_lost(record):
    assert not errors(record, "calibration_record.json")
    cz = prim(record, "cz")
    p0, p1, p2 = cz["p_loss_corr"]
    j = cz["p_out_joint"]                                  # qk ql kq kk kl lq lk ll
    assert sum(j[i] for i in (3, 4, 6, 7)) == pytest.approx(p0, rel=1e-9)
    assert sum(j[i] for i in (0, 1, 2, 5)) == pytest.approx(2 * p1, rel=1e-9)
    assert sum(cz["p_out_alone"]) == pytest.approx(p2, rel=1e-9)
    assert all(0 < k <= l for k, l in zip(cz["p_leak"], cz["p_loss"]))
    assert cz["p_leak"][0] == pytest.approx(j[2] + j[3] + j[4], rel=1e-9)
    assert j[4] > 1e-5                     # one atom leaks, the other is left in |r>: the correlated case
    rx = prim(record, "rx")
    assert rx["p_leak"][0] == pytest.approx(rx["p_loss"][0], rel=1e-9)     # Raman scattering stays trapped
    assert 0 < record["readout"]["p_leak_reads_one"] < 1


def test_trapped_fraction_zero_turns_leakage_into_loss(record):
    rec, _ = T.build_record(generated_at="test", params=ph.load().replace(leak_trapped_fraction=0.0))
    cz = prim(rec, "cz")
    assert cz["p_leak"] == [0.0, 0.0] and prim(rec, "rx")["p_leak"] == [0.0]
    # equal up to rounding: p_loss is 1 - P(qubit) of the split, whose last digits depend on the platform's arithmetic
    assert cz["p_loss"] == pytest.approx(prim(record, "cz")["p_loss"], rel=1e-12)
    assert cz["p_loss_corr"] == pytest.approx(prim(record, "cz")["p_loss_corr"], rel=1e-12)


def test_as_loss_is_the_old_emission_and_track_splits_it(record):
    for name, tg in (("cz", [0, 1]), ("rx", [0]), ("measure", [0]), ("move", [0])):
        old = NZ.noise_for(name, tg, record)
        assert old == NZ.noise_for(name, tg, record, leakage="as_loss")
        assert not any(c["kind"] in ("leak", "correlated_leak_loss") for c in old)
    cz, rx = prim(record, "cz"), prim(record, "rx")
    ch = NZ.noise_for("cz", [0, 1], record, leakage="track")
    assert [c["kind"] for c in ch] == ["pauli2", "correlated_leak_loss"]
    assert ch[1]["p"] == cz["p_out_joint"] + cz["p_out_alone"] + [record["readout"]["p_leak_reads_one"]] + cz["p_lone_pauli"]   # lone_atom: the default
    ind = NZ.noise_for("cz", [0, 1], record, corr_loss=False, leakage="track")
    assert [c["kind"] for c in ind] == ["pauli2", "loss", "leak", "loss", "leak"]
    ch = NZ.noise_for("rx", [0], record, leakage="track")
    loss, leak = ch[1]["p"][0], ch[2]["p"][0]
    assert ch[2]["kind"] == "leak" and loss + leak == pytest.approx(rx["p_loss"][0])


def test_compile_option_and_native_program_check(record):
    from oraql.circuit import stim_doc
    import stim
    c = stim.Circuit("H 0\nCZ 0 1\nH 0\nM 0 1")
    doc = stim_doc.to_document(c)
    with pytest.raises(ValueError, match="leakage"):
        CP.compile_program(doc, record, CP.Layout(2, slm=[]), leakage="sometimes")
    prog = CP.compile_program(doc, record, CP.Layout(2, slm=[]), leakage="track")["native_program"]
    kinds = {ch["kind"] for o in prog["ops"] for ch in o["noise"]}
    assert {"leak", "correlated_leak_loss"} <= kinds
    assert CP.check_native_program(prog) == []
    assert not errors(prog, "native_program.json")


def test_scaling_keeps_conditional_entries(record):
    s = CAL.scale_record(record, 2.0)
    cz0, cz = prim(record, "cz"), prim(s, "cz")
    assert cz["p_leak"] == [2 * v for v in cz0["p_leak"]] and cz["p_out_joint"] == [2 * v for v in cz0["p_out_joint"]]
    assert cz["p_out_alone"] == cz0["p_out_alone"]
    from oraql.lab.programs import scale_classes
    prog = {"ops": [{"name": "cz", "targets": [0, 1], "noise": NZ.noise_for("cz", [0, 1], record, leakage="track")},
                    {"name": "rx", "targets": [0], "noise": NZ.noise_for("rx", [0], record, leakage="track")}]}
    out = scale_classes(prog, {"loss": 3.0})
    a, b = prog["ops"][0]["noise"][1]["p"], out["ops"][0]["noise"][1]["p"]
    assert b[:8] == pytest.approx([3 * v for v in a[:8]]) and b[8:] == a[8:]
    a, b = prog["ops"][1]["noise"][2]["p"], out["ops"][1]["noise"][2]["p"]
    assert b == pytest.approx([3 * a[0], a[1]])


def test_dark_partner_departures_are_p_out_alone(record):
    """A dark atom does not see the laser, so its partner's departures are the single-atom pulse's (what the backend
    applies). Without noise the partner's map is the expected CZ with control |0>: no Pauli error, no departure."""
    c = T.cz_partner_channel(3)
    assert c["departures"] == pytest.approx(prim(record, "cz")["p_out_alone"], rel=1e-8)    # pair quadrature (N_GH_D nodes) vs lone
    assert c["a_pops"][3] == pytest.approx(1.0)
    c0 = T.cz_partner_channel(3, noise=False)
    assert max(c0["pauli"] + c0["departures"]) < 1e-8          # the pulse returns from |r> to about 1e-9


def test_old_physical_documents_still_load():
    doc = ph.to_document(params=ph.load("cs133_radnaev2024"))
    doc = copy.deepcopy(doc)
    doc["parameters"] = [e for e in doc["parameters"] if e["name"] not in ph.ADDED]
    pr = ph.from_document(doc)
    assert pr.get("leak_reads_one") == ph.load("cs133_radnaev2024").get("leak_reads_one")
    assert pr.entry("leak_trapped_fraction").source == "assumed"


def _op(i, name, tg, t0, params=None, noise=(), **kw):
    d = dict(op_id=i, name=name, targets=tg, start_us=t0, duration_us=1.0, source_op=i, noise=list(noise), **kw)
    if params:
        d["params"] = params
    return d


def test_dm_reference_leaked_atom_is_dark_and_reads_p_one():
    # atom 0 in |1> leaks for sure; atom 1 in |+>, CZ, H: without the leak the CZ would flip atom 1 to |1>
    ops = [_op(0, "rx", [0], 0, [math.pi], [dict(kind="leak", targets=[0], p=[1.0, 0.25])]),
           _op(1, "ry", [1], 0, [math.pi / 2]), _op(2, "cz", [0, 1], 1), _op(3, "ry", [1], 2, [-math.pi / 2]),
           _op(4, "measure", [0, 1], 3)]
    dm = R.run_program(dict(n_atoms=2, ops=ops))
    assert dm.expectation([]) == pytest.approx(1.0)            # a leaked atom is not lost
    assert dm.expectation([0]) == pytest.approx(0.5)           # reads 1 with 0.25
    assert dm.expectation([1]) == pytest.approx(1.0)           # the CZ did nothing to atom 1
    ops[0]["noise"].append(dict(kind="loss", targets=[0], p=[1.0]))
    assert R.run_program(dict(n_atoms=2, ops=ops)).expectation([]) == pytest.approx(0.0)


def test_full_dm_refuses_tracked_leakage(record):
    from oraql.lab import full_dm
    import stim
    from oraql.circuit import stim_doc
    c = stim.Circuit("R 0 1\nH 0\nCZ 0 1\nH 0\nM 0 1\nDETECTOR rec[-2]")
    prog = CP.compile_program(stim_doc.to_document(c), record, CP.Layout(2, slm=[]), leakage="track")["native_program"]
    with pytest.raises(ValueError, match="as_loss"):
        full_dm.simulate(prog, c)


def test_lab_defaults_to_tracked_leakage_and_says_so():
    from oraql.lab import experiment as X
    from oraql.lab import sinter_ppvm as SP
    assert SP.task(rounds=1).json_metadata["compile"] == {"leakage": "track"}
    with pytest.raises(ValueError, match="leakage"):
        SP.task(compile={"leakage": "never"})
    notes = X.model_notes({"base": {"loss": True}})
    assert X.LEAKAGE_MODEL in notes and X.LEAKAGE_WARNING not in notes and X.LEAKAGE_NOT_SAMPLED not in notes
    notes = X.model_notes({"base": {"loss": True, "compile": {"leakage": "as_loss"}}})
    assert X.LEAKAGE_WARNING in notes and X.LEAKAGE_MODEL not in notes
    notes = X.model_notes({"base": {"loss": True}, "level": "fast"})
    assert X.LEAKAGE_NOT_SAMPLED in notes and X.LEAKAGE_MODEL not in notes
    assert X.LEAKAGE_NOT_SAMPLED in X.model_notes({"base": {}})


def test_dm_reference_reset_repumps_a_leaked_atom_but_not_a_lost_one():
    leak = dict(kind="leak", targets=[0], p=[1.0, 1.0])
    ops = [_op(0, "rx", [0], 0, [math.pi], [leak]), _op(1, "reset", [0], 1), _op(2, "measure", [0], 2)]
    dm = R.run_program(dict(n_atoms=1, ops=ops))
    assert dm.expectation([0]) == pytest.approx(1.0)            # back in |0>: reads 0
    dm = R.run_program(dict(n_atoms=1, ops=ops), repump=False)
    assert dm.expectation([0]) == pytest.approx(-1.0)           # still leaked, reads 1 (Stim-text R)
    ops[0]["noise"].append(dict(kind="loss", targets=[0], p=[1.0]))
    assert R.run_program(dict(n_atoms=1, ops=ops)).expectation([]) == pytest.approx(0.0)     # lost stays lost


# ------------------------------------------------------------------ PPVM runner (slow: CI has no PPVM)
JOINT = [0.05, 0.03, 0.04, 0.02, 0.06, 0.01, 0.03, 0.02]


def _leaky_program():
    pair = lambda a, b: dict(kind="correlated_leak_loss", targets=[a, b], p=JOINT + [0.2, 0.1, 0.7])
    ops = [_op(0, "ry", [0], 0, [math.pi / 2], [dict(kind="leak", targets=[0], p=[0.1, 0.7])]),
           _op(1, "ry", [1], 0, [math.pi / 2]),
           _op(2, "cz", [0, 1], 1, None, [pair(0, 1)]), _op(3, "cz", [1, 2], 2, None, [pair(1, 2)]),
           _op(4, "ry", [1], 3, [-math.pi / 2], [dict(kind="loss", targets=[1], p=[0.05])]),
           _op(5, "measure", [0], 4, measure_slot=0), _op(6, "measure", [1], 4, measure_slot=1),
           _op(7, "measure", [2], 4, measure_slot=2)]
    return dict(n_atoms=3, ops=ops)


@pytest.mark.ppvm
@pytest.mark.slow
@pytest.mark.parametrize("runner", ["run_gt_presampled", "run_gt_api"])
def test_runner_matches_dm_reference_with_leakage(runner, ppvm_ready):
    prog = _leaky_program()
    dm = R.run_program(prog)
    out = getattr(L, runner)(L.lower(prog, "GT", L.Config(emit_mode="python_api")), 100_000, seed=5)
    ok = (out != 2).all(1)
    for S in ([], [0], [1], [2], [0, 1], [1, 2], [0, 1, 2]):
        est = ok * (-1.0) ** out[:, S].sum(1) if S else ok.astype(float)
        se = est.std() / math.sqrt(len(est))
        assert abs(est.mean() - dm.expectation(S)) < 4.5 * se, (S, est.mean(), dm.expectation(S))


@pytest.mark.ppvm
@pytest.mark.slow
def test_reset_returns_a_leaked_atom_and_loss_ends_it(ppvm_ready):
    leak = dict(kind="leak", targets=[0], p=[1.0, 0.3])
    ops = [_op(0, "rx", [0], 0, [math.pi], [leak]), _op(1, "measure", [0], 1, measure_slot=0),
           _op(2, "reset", [0], 2), _op(3, "measure", [0], 3, measure_slot=1),
           _op(4, "rx", [0], 4, [math.pi], [leak, dict(kind="loss", targets=[0], p=[1.0])]),
           _op(5, "reset", [0], 5), _op(6, "measure", [0], 6, measure_slot=2)]
    for runner in (L.run_gt_presampled, L.run_gt_api):
        out = runner(L.lower(dict(n_atoms=1, ops=ops), "GT", L.Config(emit_mode="python_api")), 4000, seed=2)
        assert set(np.unique(out[:, 0])) <= {0, 1} and abs(out[:, 0].mean() - 0.3) < 0.03   # leaked: a bit, not LOST
        assert (out[:, 1] == 0).all()                                                       # repumped by the reset
        assert (out[:, 2] == 2).all()                                                       # lost for good


@pytest.mark.ppvm
@pytest.mark.slow
def test_lab_full_level_tracks_leakage(ppvm_ready):
    """With leakage tracked, postselection sees fewer LOST atoms, so it keeps more shots than with leakage as loss."""
    from oraql.lab import sinter_ppvm as SP
    kept = {}
    for mode in ("track", "as_loss"):
        t = SP.task(rounds=2, loss=True, scale=5.0, compile={"leakage": mode})
        s = SP._Compiled(t.json_metadata)
        s.rng = np.random.default_rng(1)
        r = s.sample(20_000)
        kept[mode] = r.shots - r.discards
    assert kept["track"] > kept["as_loss"]


@pytest.mark.ppvm
@pytest.mark.slow
@pytest.mark.parametrize("runner", ["run_gt_presampled", "run_gt_api"])
def test_compiled_ghz_with_tracked_leakage_matches_dm_reference(runner, ppvm_ready):
    """The 4-atom GHZ chain compiled with leakage="track", leak and loss scaled up (spike Q4): every Z-product agrees with
    the 4-level density-matrix reference, and the same program with leakage as loss is far off, so the check has power."""
    from scripts.leakage_spike import Q4_SCALE, ghz_program, q4_observables
    prog = ghz_program(4, "z", "track", Q4_SCALE)
    dm, dm_loss = R.run_program(prog), R.run_program(ghz_program(4, "z", "as_loss", Q4_SCALE))
    low = L.lower(prog, "GT", L.Config(emit_mode="python_api"))
    out = getattr(L, runner)(low, 100_000, seed=7)
    slot_atom = dict(zip(low.measure_slots, low.measure_atoms))
    gaps = []
    for S in q4_observables(4, "z"):
        m, se = L.parity_estimate(out, [low.measure_slots.index(s) for s in sorted(slot_atom) if slot_atom[s] in S])
        assert abs(m - dm.expectation(S)) < 4.5 * se, (S, m, dm.expectation(S))
        gaps.append(abs(dm.expectation(S) - dm_loss.expectation(S)) / se)
    assert max(gaps) > 10


@pytest.mark.ppvm
@pytest.mark.slow
@pytest.mark.parametrize("runner", ["run_gt_presampled", "run_gt_api"])
def test_leak_visible_and_leak_log(runner, ppvm_ready):
    """Spike Q5: with Config(leak_visible=True) a leaked atom reads LOST until a reset repumps it; the leak log records
    how each leak ends (reset, loss or the end of the shot) and the measurements it spans."""
    leak = dict(kind="leak", targets=[0], p=[1.0, 0.3])
    ops = [_op(0, "rx", [0], 0, [math.pi], [leak]), _op(1, "measure", [0], 1, measure_slot=0),
           _op(2, "reset", [0], 2), _op(3, "measure", [0], 3, measure_slot=1),
           _op(4, "rx", [0], 4, [math.pi], [leak]), _op(5, "measure", [0], 5, measure_slot=2),
           _op(6, "rx", [0], 6, [math.pi], [dict(kind="loss", targets=[0], p=[1.0])]), _op(7, "measure", [0], 7, measure_slot=3)]
    prog = dict(n_atoms=1, ops=ops)
    log = []
    out = getattr(L, runner)(L.lower(prog, "GT", L.Config(emit_mode="python_api", leak_visible=True)), 200, seed=3, leak_log=log)
    assert (out[:, 0] == 2).all() and (out[:, 1] == 0).all() and (out[:, 2] == 2).all() and (out[:, 3] == 2).all()
    assert sorted(set(log)) == [(0, 0, 1, "reset"), (0, 2, 3, "loss")] and len(log) == 400
    log = []
    two = [dict(o, noise=[ch for ch in o["noise"] if ch["kind"] != "loss"]) for o in ops]
    out = getattr(L, runner)(L.lower(dict(n_atoms=1, ops=two), "GT", L.Config(emit_mode="python_api")), 200, seed=3, leak_log=log)
    assert set(np.unique(out[:, 2])) <= {0, 1} and (0, 2, 4, "end") in log


# ------------------------------------------------------------------ atoms left in the Rydberg manifold (level R', rydberg_fate)
def test_rydberg_fate_formula():
    """Instant ejection (the default) loses every atom left in the Rydberg manifold; without ejection it decays
    radiatively, into the qubit with the to_0 and to_1 share and otherwise into another ground sublevel."""
    pr = ph.load()
    assert T.rydberg_fate(pr) == [0.0, 0.0, 1.0]
    g = pr.get
    q, k, l = T.rydberg_fate(pr.replace(rydberg_ejection_us=1e12))
    b_q, b_g = g("rydberg_branch_to_0") + g("rydberg_branch_to_1"), g("rydberg_branch_loss") * (1 - g("rydberg_branch_bbr_fraction"))
    assert q == pytest.approx(b_q / (b_q + b_g)) and k == pytest.approx(b_g / (b_q + b_g) * g("leak_trapped_fraction"))
    assert q + k + l == pytest.approx(1) and l == pytest.approx(0, abs=1e-6)


def test_rydberg_fate_matches_free_evolution():
    """Independent check of `rydberg_fate`: a 6-level Lindblad free evolution (no laser) of an atom starting in |r>, with
    black-body transfer to R', radiative decay of |r> and R' with the same branching, and ejection to a lost level, run
    to the end; its final populations are the formula's (leak_trapped_fraction = 1, so level 3 is leaked)."""
    from scipy.linalg import expm
    t_ej = 30.0
    pr = ph.load().replace(rydberg_ejection_us=t_ej)
    g = pr.get
    gam = 1 / g("rydberg_lifetime_us")
    b_out, f_bbr = g("rydberg_branch_loss"), g("rydberg_branch_bbr_fraction")
    g_bbr, g_rad = gam * b_out * f_bbr, gam * (1 - b_out * f_bbr)
    br = np.array([g("rydberg_branch_to_0"), g("rydberg_branch_to_1"), b_out * (1 - f_bbr)]) / (1 - b_out * f_bbr)
    o = lambda i, j: T.op(i, j, 6)
    c = [math.sqrt(g_bbr) * o(4, 2)] + [math.sqrt(1 / t_ej) * o(5, s) for s in (2, 4)]
    c += [math.sqrt(g_rad * b) * o(t, s) for s in (2, 4) for b, t in zip(br, (0, 1, 3))]
    rho = np.zeros((6, 6), complex)
    rho[2, 2] = 1
    out = T.unvec(expm(T.liouvillian(np.zeros((6, 6), complex), c) * 40 * g("rydberg_lifetime_us")) @ T.vec(rho), 6)
    p = np.real(np.diag(out))
    assert [p[0] + p[1], p[3], p[5]] == pytest.approx(T.rydberg_fate(pr), abs=1e-9)


def test_black_body_transfer_is_not_leakage():
    """With black-body transfer split off, the atom stays Rydberg (lost by default, and blockading its partner during
    the gate): p_leak falls, and with no split (fraction 0) the old model returns, where all of it was leakage."""
    pr = ph.load()
    rec, _ = T.cz_record(params=pr)
    old, _ = T.cz_record(params=pr.replace(rydberg_branch_bbr_fraction=0.0))
    assert rec["p_leak"][0] < 0.7 * old["p_leak"][0]
    assert rec["pauli2"]["p"] == pytest.approx(old["pauli2"]["p"], rel=1e-6)            # the Pauli part does not depend on it
    assert rec["p_out_joint"][4] < old["p_out_joint"][4]                                # fewer partners left in |r> after a dark leak


def test_rydberg_atoms_that_return_are_depolarized():
    """Without ejection an atom left in the Rydberg manifold mostly decays back to the ground manifold: less loss, more
    leakage, and the share that lands in the qubit adds a depolarizing error (X, Y and Z on that atom alike)."""
    pr = ph.load()
    rec, _ = T.cz_record(params=pr)
    slow, _ = T.cz_record(params=pr.replace(rydberg_ejection_us=1e12))
    assert slow["p_loss"][0] < rec["p_loss"][0] and slow["p_leak"][0] > rec["p_leak"][0]
    names = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()
    d = {n: b - a for n, a, b in zip(names, rec["pauli2"]["p"], slow["pauli2"]["p"])}
    assert d["XI"] > 0 and d["XI"] == pytest.approx(d["YI"], rel=1e-6) and d["IX"] == pytest.approx(d["IY"], rel=1e-6)


@pytest.mark.ppvm
@pytest.mark.slow
def test_fast_path_repump_by_fresh_qubit_matches_dm_reference(ppvm_ready):
    """`emit_mode="stim_extended"` on the pinned PPVM: leak, loss and the repump of a reset (a fresh tableau qubit, with
    the loss copied) run on the Rust sampler and agree with the four-level density matrix. GHZ-3 with the middle atom
    reset twice, leak and loss scaled 30x, independent channels (the model the fast path can express exactly); Stim-text
    `R` instead of the fresh qubit would not repump (`repump=False`), and the check has the power to tell."""
    from scripts.repump_importance import program
    record, _ = T.build_record(generated_at="test")
    prog = program(2, record, 30, corr=False)
    dm, no_repump = R.run_program(prog), R.run_program(prog, repump=False)
    low = L.lower(prog, "GT", L.Config(emit_mode="stim_extended"))
    assert low.n == 5 and "R " not in low.stim_text
    out = L.run_gt_stim(low, 2_000_000, seed=11)
    ok = (out != 2).all(1)
    worst, gap = 0.0, 0.0
    for S in ([], [0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]):
        est = ok * (-1.0) ** out[:, S].sum(1) if S else ok.astype(float)
        se = est.std() / math.sqrt(len(est))
        worst = max(worst, abs(est.mean() - dm.expectation(S)) / se)
        gap = max(gap, abs(no_repump.expectation(S) - dm.expectation(S)) / se)
    assert worst < 4.5 and gap > 10, (worst, gap)


def test_dm_reference_pauli2_rules_differ_only_when_an_atom_is_gone():
    """`pauli2_gone="marginal"` lets the live atom take its part of a pair's Pauli error; `"skip"` (PPVM's own rule) drops
    the whole channel when either atom is lost or leaked. With both atoms in the qubit the two agree."""
    xi = [0.0] * 15
    xi[3] = 1.0                                                  # X on the first atom (order IX IY IZ XI ...)
    for gone, (marginal, skip) in {"none": (-1.0, -1.0), "lost": (-1.0, 1.0)}.items():
        noise = [dict(kind="loss", targets=[1], p=[1.0 if gone == "lost" else 0.0]), dict(kind="pauli2", targets=[0, 1], p=xi)]
        ops = [_op(0, "ry", [1], 0, [0.0], noise[:1]), _op(1, "cz", [0, 1], 1, None, noise[1:]), _op(2, "measure", [0, 1], 2)]
        for rule, want in (("marginal", marginal), ("skip", skip)):
            dm = R.run_program(dict(n_atoms=2, ops=ops), pauli2_gone=rule)
            got = dm.expectation([0]) if gone == "none" else _z0_given_partner_lost(dm)
            assert got == pytest.approx(want), (gone, rule, got)


def _z0_given_partner_lost(dm):
    """<Z_0> on the sector where atom 1 is lost (the partial expectation, unnormalised, divided by that sector's weight)."""
    D = dm.d ** dm.n
    diag = np.real(np.diagonal(dm.rho.reshape(D, D))).reshape((dm.d,) * dm.n)
    sector = np.take(diag, R.L, axis=1)                          # atom 1 lost
    return float((sector[0] - sector[1]) / sector.sum())


def _sd_cells():
    cells = [0.01, 0.02, 0.01, 1e-4, 0.005, 0.02, 0.005, 1e-4]
    return cells + [0.03, 0.05] + [2 / 3]


def test_state_dependent_channel_preserves_trace_and_reduces_to_the_averaged_one():
    """The 17-entry correlated_leak_loss (p_depart_shape appended) is a channel; with a flat shape it is the state-independent one."""
    import numpy as np
    base = _sd_cells()
    for pinned in (False, True):
        for shape in ([1, 1, 1, 1, 1, 1], [0, 0, 1, 0.7, 0, 1]):
            dm = R.DM(2, leakage=True, pinned=pinned)
            for a in range(2):
                dm.u1(np.array([[math.cos(.7), -math.sin(.7)], [math.sin(.7), math.cos(.7)]]), a)
            dm.correlated_leak_loss(base + shape, 0, 1)
            D = dm.d ** 2
            assert np.real(np.trace(dm.rho.reshape(D, D))) == pytest.approx(1.0, abs=1e-12)
    flat = R.DM(2, leakage=True)
    avg = R.DM(2, leakage=True)
    for dm in (flat, avg):
        dm.u1(np.array([[math.cos(.7), -math.sin(.7)], [math.sin(.7), math.cos(.7)]]), 0)
        dm.cz(0, 1)
    flat.correlated_leak_loss(base + [1, 1, 1, 1, 1, 1], 0, 1)
    avg.correlated_leak_loss(base, 0, 1)
    assert np.allclose(flat.rho, avg.rho, atol=1e-12)


def test_state_dependent_departures_leave_only_from_the_states_the_shape_allows():
    # shape: atoms leave only from |1> (and a lone atom only from |1>). A pair in |00> must never lose an atom.
    shape = [0, 0, 1, 0.7, 0, 1]
    ops = [_op(0, "cz", [0, 1], 0, None, [dict(kind="correlated_leak_loss", targets=[0, 1], p=_sd_cells() + shape)]),
           _op(1, "measure", [0, 1], 1)]
    assert R.run_program(dict(n_atoms=2, ops=ops)).expectation([]) == pytest.approx(1.0, abs=1e-12)
    ops.insert(0, _op(2, "rx", [0], -1, [math.pi]))
    assert R.run_program(dict(n_atoms=2, ops=ops)).expectation([]) < 1.0 - 1e-3


def test_record_with_state_dependence_is_opt_in(record):
    rec_sd, _ = T.build_record(generated_at="test", state_dependent=True)
    cz = prim(rec_sd, "cz")
    assert len(cz["p_depart_shape"]) == 6 and max(cz["p_depart_shape"]) == pytest.approx(1.0)
    assert cz["p_depart_shape"][0] == 0.0 and cz["p_depart_shape"][4] == 0.0       # an atom in |0> does not leave
    assert "p_depart_shape" not in prim(record, "cz")
    assert {k: v for k, v in cz.items() if k != "p_depart_shape"} == prim(record, "cz")
    assert len(NZ.noise_for("cz", [0, 1], rec_sd, leakage="track")[1]["p"]) == 20      # with p_lone_pauli, the default
    assert len(NZ.noise_for("cz", [0, 1], record, leakage="track")[1]["p"]) == 14


def test_lone_atom_pauli_applies_only_when_exactly_one_atom_is_gone():
    """p_lone_pauli (the last 3 entries of a 14- or 20-entry correlated_leak_loss) is the Pauli error of the live atom whose partner is
    gone: nothing when both are in the qubit, nothing when both are gone, and the channel preserves the trace."""
    lone = [0.1, 0.05, 0.2]
    zeros_cells = [0.0] * 8 + [0.0, 0.0, 2 / 3]
    for tail in ([], [0, 0, 1, 0.7, 0, 1]):                       # without and with the state-dependent shape
        p = zeros_cells + tail + lone
        for partner_gone in (False, True):
            ops = [_op(0, "ry", [1], 0, [math.pi / 2])]
            if partner_gone:                                                # atom 0 is leaked (not lost, so the density matrix can read atom 1)
                ops.append(_op(1, "rx", [0], 0, [0.0], [dict(kind="leak", targets=[0], p=[1.0, 2 / 3])]))
            ops += [_op(2, "cz", [0, 1], 1, None, [dict(kind="correlated_leak_loss", targets=[0, 1], p=p)]),
                    _op(3, "ry", [1], 2, [math.pi / 2]), _op(4, "measure", [0, 1], 3)]
            dm = R.run_program(dict(n_atoms=2, ops=ops))
            x_expect = dm.expectation([1])                                 # ry ry flips |0> to |1>: -1, unless a Z or Y error flipped the X basis
            assert dm.expectation([]) == pytest.approx(1.0, abs=1e-12)
            if partner_gone:
                assert x_expect == pytest.approx(-(1 - 2 * (0.2 + 0.05)), abs=1e-9)
            else:
                assert x_expect == pytest.approx(-1.0, abs=1e-9)         # the plain CZ (not applied here) leaves ry ry = a flip


def test_lone_phase_residual_is_a_z_error_composed_with_the_record():
    rec, _ = T.build_record(generated_at="test", lone_atom=True)
    cz = prim(rec, "cz")
    theta = cz["single_atom_phase_rad"]
    assert cz["p_lone_pauli"][2] > 10 * cz["p_lone_pauli"][0]                     # Z dominated
    zero = CAL.with_lone_phase_residual(rec, 0.0)
    assert prim(zero, "cz")["p_lone_pauli"] == pytest.approx(cz["p_lone_pauli"])
    full = CAL.with_lone_phase_residual(rec, theta)
    assert prim(full, "cz")["p_lone_pauli"][2] == pytest.approx(math.sin(theta / 2) ** 2, abs=2e-3)
    assert sum(prim(full, "cz")["p_lone_pauli"]) <= 1.0 + 1e-12
    assert "p_lone_pauli" in prim(T.build_record(generated_at="test")[0], "cz")              # the default since 2026-11-07
    assert "p_lone_pauli" not in prim(T.build_record(generated_at="test", lone_atom=False)[0], "cz")
    assert len(NZ.noise_for("cz", [0, 1], rec, leakage="track")[1]["p"]) == 14


@pytest.mark.ppvm
@pytest.mark.slow
def test_runner_applies_the_lone_atom_pauli_like_the_density_matrix(ppvm_ready):
    lone = [0.1, 0.05, 0.2]
    p = [0.0] * 8 + [0.0, 0.0, 2 / 3] + lone
    ops = [_op(0, "ry", [1], 0, [math.pi / 2]), _op(1, "rx", [0], 0, [math.pi], [dict(kind="leak", targets=[0], p=[1.0, 2 / 3])]),
           _op(2, "cz", [0, 1], 1, None, [dict(kind="correlated_leak_loss", targets=[0, 1], p=p)]),
           _op(3, "ry", [1], 2, [math.pi / 2]), _op(4, "measure", [0], 3, measure_slot=0), _op(5, "measure", [1], 3, measure_slot=1)]
    prog = dict(n_atoms=2, ops=ops)
    dm = R.run_program(prog)
    out = L.run_gt_presampled(L.lower(prog, "GT", L.Config(emit_mode="python_api")), 200_000, seed=2)
    assert (out[:, 0] != 2).all()                                                 # atom 0 is leaked, never lost
    est = (-1.0) ** out[:, 1]
    se = est.std() / math.sqrt(len(est))
    assert abs(est.mean() - dm.expectation([1])) < 4.5 * se


@pytest.mark.ppvm
@pytest.mark.slow
@pytest.mark.parametrize("runner", ["run_gt_presampled", "run_gt_api"])
def test_one_seed_gives_one_answer_with_state_dependent_departures(ppvm_ready, runner, monkeypatch):
    """The copy of the tableau a departure makes measures atoms in superposition here, so an unseeded fork would change the outcomes."""
    from scripts.leakage_validation import rep_code
    forks = []
    fork = L._Leaks._fork
    monkeypatch.setattr(L._Leaks, "_fork", lambda self: forks.append(1) or fork(self))
    rec, _ = T.build_record(generated_at="test", state_dependent=True)
    low = L.lower(rep_code(3, 5, True, record=rec, ones=True), "GT", L.Config(emit_mode="python_api"))
    run = getattr(L, runner)
    first = run(low, 3000, seed=11)
    assert forks                                                                  # the path under test ran
    assert np.array_equal(first, run(low, 3000, seed=11))
    assert not np.array_equal(first, run(low, 3000, seed=12))


def test_cptp_check_covers_the_lengths_the_lone_tail_and_the_state_dependent_departures():
    from oraql.lab import programs as PR
    from oraql.lab import sinter_ppvm as SP

    def prog(kind, p):
        return dict(ops=[dict(name="cz", op_id=0, noise=[dict(kind=kind, targets=[0, 1], p=p)])])

    cells = [0.01, 0.02, 0.01, 1e-4, 0.005, 0.02, 0.005, 1e-4] + [0.03, 0.05, 2 / 3]
    shape, lone = [0, 0, 1, 0.7, 0, 1], [1e-4, 1e-4, 1e-3]
    for good in (cells, cells + lone, cells + shape, cells + shape + lone):
        assert PR.cptp_violations(prog("correlated_leak_loss", good)) == []
    for n in (12, 13, 15, 16, 18, 19):                                                  # a wrong number of entries is a violation, not an IndexError
        assert "entries" in PR.cptp_violations(prog("correlated_leak_loss", (cells + shape + lone)[:n]))[0]
    assert "entries" in PR.cptp_violations(prog("pauli1", [0.1, 0.1]))[0] and "unknown" in PR.cptp_violations(prog("nope", [0.1]))[0]
    assert "lone-atom Pauli" in PR.cptp_violations(prog("correlated_leak_loss", cells + [0.5, 0.4, 0.3]))[0]
    big = [c * 40 for c in cells[:8]] + cells[8:]                                       # sum of the cells 0.4; the scale of a leaving atom is up to 2.3
    assert any("state-dependent pair departures" in v for v in PR.cptp_violations(prog("correlated_leak_loss", big + shape)))
    # a task built with the record options goes through build() and its check
    meta = SP.task(code="css_4_2_2", rounds=1, loss=True, compile={"state_dependent": True, "lone_atom": True}).json_metadata
    assert PR.cptp_violations(SP.build(meta)["experiment"]["native_program"]) == []


def test_q1_verdict_does_not_turn_on_the_seed():
    """Two seeds of the same programs fall either side of 2 sigma between the excess slope and P_L's. The verdict tests first order."""
    from scripts.leakage_spike import answer_q1

    def q1(excess, se):
        slope = dict(slope=excess, slope_se=se, points=3)
        fit = dict(slope=2.36, slope_se=0.03, points=3)
        code = dict(ratio=[1.4, 1.3, 1.25], z=[7.0, 6.0, 5.0], scales=[0.25, 0.5, 1.0], slope_excess=slope, slope_as_loss=fit)
        return dict(analysis=dict(bacon_shor=code))

    for excess, se in ((2.10, 0.17), (2.04, 0.14), (2.05, 0.11)):
        assert answer_q1(q1(excess, se))[0].startswith("**Answer: no,")
    assert answer_q1(q1(1.2, 0.1))[0].startswith("**Answer: possibly;")


def _lone_pauli(channels: list):
    """The lone-atom Pauli (`p_lone_pauli`) a CZ's channels carry, or None: the last three entries of a `correlated_leak_loss`
    of 14 or 20 entries (noise_for)."""
    for c in channels:
        if c["kind"] == "correlated_leak_loss" and len(c["p"]) in (14, 20):
            return list(c["p"][-3:])
    return None


def test_track_and_as_loss_carry_the_same_lone_atom_pauli_when_matched():
    """A track-against-as_loss comparison is fair only if both arms carry the same lone-atom Pauli (the review's D05). With
    `lone_atom=False` neither does, and on a state-dependent record both carry the record's. On the averaged record with
    `lone_atom=True` (the default) only `track` does, so the studies that compare the two build both arms with
    `lone_atom=False`."""
    from oraql.native import record as RC
    from scripts import leakage_spike, leakage_study
    lone = RC.load()
    assert "p_lone_pauli" in prim(lone, "cz") and "p_depart_shape" not in prim(lone, "cz")
    no_lone = copy.deepcopy(lone)
    del prim(no_lone, "cz")["p_lone_pauli"]
    sd_lone = copy.deepcopy(lone)
    prim(sd_lone, "cz")["p_depart_shape"] = [1.0, 0.8, 0.8, 0.6, 1.0, 0.7]

    def arms(rec):
        return [_lone_pauli(NZ.noise_for("cz", [0, 1], rec, leakage=m)) for m in ("track", "as_loss")]

    assert arms(no_lone) == [None, None]
    assert arms(sd_lone) == [prim(lone, "cz")["p_lone_pauli"]] * 2
    assert arms(lone) == [prim(lone, "cz")["p_lone_pauli"], None]          # why the studies match their arms
    tasks = leakage_study.tasks() + leakage_spike.tasks_q1() + leakage_spike.tasks_q5() + leakage_spike.tasks_rydberg()
    assert tasks and all(t.json_metadata["compile"].get("lone_atom") is False for t in tasks)


def test_stim_text_without_joint_tags_gives_each_atom_its_own_marginals():
    """Without `native_tags` the joint table is written as per-atom loss and leakage (`joint_leak_loss_in_stim`): each atom gets
    its own marginal leak and loss, not its partner's (the writing agent's BUG-01 of 2026-11-17). Cells qk ql kq kk kl lq lk
    ll: first letter the first target's fate, k leaks, l is lost."""
    qk, ql, kq, kk, kl, lq, lk, ll = JOINT
    want = {0: (kq + kk + kl, lq + lk + ll), 1: (qk + kk + lk, ql + kl + ll)}      # atom: (leak, lose)
    p_one = 0.7
    prog = dict(n_atoms=2, ops=[_op(0, "cz", [0, 1], 0, None, [dict(kind="correlated_leak_loss", targets=[0, 1],
                                                                     p=JOINT + [0.2, 0.1, p_one])]),
                                _op(1, "measure", [0], 1, measure_slot=0), _op(2, "measure", [1], 1, measure_slot=1)])
    low = L.lower(prog, "GT", L.Config(emit_mode="stim_extended", native_tags=False, policy="ignore"))
    got = {}
    for line in low.stim_text.splitlines():
        if line.startswith("I_ERROR[loss]("):
            got.setdefault(int(line.split()[-1]), {})["lose"] = float(line[len("I_ERROR[loss]("):line.index(")")])
        elif line.startswith("I_ERROR[leakage]("):
            a, b = (float(x) for x in line[len("I_ERROR[leakage]("):line.index(")")].split(","))
            got.setdefault(int(line.split()[-1]), {})["leak"] = a + b
    assert set(got) == {0, 1}
    for atom, (leak, lose) in want.items():
        assert got[atom]["leak"] == pytest.approx(leak, rel=1e-6) and got[atom]["lose"] == pytest.approx(lose, rel=1e-6)
