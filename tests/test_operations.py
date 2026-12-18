# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Operation and circuit checks (oraql.lab.operations, oraql.lab.circuits, docs/operations.md): the case list, the stored results and
their verdicts, and the pieces that need no record build. The checks themselves run in tests/test_pipeline.py."""
import copy
import json
import math

import pytest

from oraql.lab import circuits as C
from oraql.lab import operations as O
from oraql.paths import DESIGN
from oraql.physical import physical as ph

WORDS = {"right", "approximate", "missing", "wrong", "not run", "measured", "assumed", "refused"}


def stored(kind: str, profile: str) -> dict:
    path = DESIGN / kind / f"{profile}.json"
    if not path.exists():
        pytest.skip(f"{path} not built")
    return json.loads(path.read_text())


def test_cases_are_unique_and_read_real_entries():
    ids = [c["id"] for c in O.CASES]
    assert len(ids) == len(set(ids))
    assert {c["goal"] for c in O.CASES} == {1, 2}
    for p in O.PROFILES:
        names = {e.name for e in ph.load(p).entries}
        for c in O.CASES:
            missing = set(O.inputs_of(c)) - names
            assert not missing, (p, c["id"], missing)


def test_rounding_keeps_four_significant_digits():
    assert O.rounded(1.23456789e-5) == 1.235e-5
    assert O.rounded({"a": [0.123456, 7], "b": True, "c": "x"}) == {"a": [0.1235, 7], "b": True, "c": "x"}
    assert O.rounded(0.0) == 0.0 and math.isinf(O.rounded(math.inf))


def test_merge_keeps_parts_not_rerun():
    old = {"simulation": {"error": 1.0, "independent": {"max_rel_diff": 1e-13}}, "sampling": {"ok": True}}
    new = {"simulation": {"error": 2.0}}
    m = O.merge(old, new)
    assert m["simulation"] == {"error": 2.0, "independent": {"max_rel_diff": 1e-13}} and m["sampling"] == {"ok": True}


def test_merge_replaces_a_rerun_entry_whole():
    old = {"ledger": {"budget": {"record:cz": 0.08, "move:echoed:leg": 1e-3}, "channels": 660}}
    new = {"ledger": {"budget": {"record:cz": 0.08}, "channels": 618}}
    assert O.merge(old, new) == new          # the routed-move class the new program lacks does not survive


def test_sweep_result_flags_unread_and_unlisted_entries():
    cid = "reset"
    listed = O.inputs_of(O.BY_ID[cid])
    base = {k: [1.0] for k in O.SWEPT}
    moved = {k: [1.0] for k in O.SWEPT}
    moved[cid] = [2.0]
    perturbed = {listed[0]: moved, "c6_ghz_um6": moved, listed[1]: base}
    r = O.sweep_result(base, perturbed, [(n, 1.0, "") for n in perturbed])[cid]
    assert r["read_not_listed"] == ["c6_ghz_um6"] and r["listed_not_read"] == sorted(listed[1:]) and not r["ok"]


def test_amplified_scales_probabilities_not_p_one():
    noise = [dict(kind="leak", targets=[0], p=[0.01, 0.7]), dict(kind="pauli1", targets=[0], p=[0.1, 0.0, 0.2])]
    out = O.amplified(noise, 2.0)
    assert out[0]["p"] == [0.02, 0.7] and out[1]["p"] == [0.2, 0.0, 0.4]
    assert O.total_error(noise) == pytest.approx(0.31)


def test_independent_pulse_matches_l2():
    from oraql.lab import independent as I
    from oraql.pulse import twirl as T
    for p in O.PROFILES:
        pr = ph.load(p)
        st, _ = T.single_record("rx", theta=math.pi / 2, params=pr)
        q = I.pulse("rx", math.pi / 2, pr)
        err = sum(st["pauli1"].values())
        assert max(abs(st["pauli1"][k] - q["pauli"][k]) for k in O.Q) < O.REL_PULSE * err


@pytest.mark.parametrize("profile", O.PROFILES)
def test_stored_operations_pass_and_their_verdicts_follow_from_the_numbers(profile):
    d = stored("operations", profile)
    assert set(d["cases"]) == set(O.BY_ID)
    for cid, doc in d["cases"].items():
        assert doc["passed"], (cid, [e for e in doc["expectations"] if not e["passed"]])
        assert all(v["word"] in WORDS for v in doc["verdict"].values())
        again = O.judge(doc)
        assert again["verdict"] == doc["verdict"] and again["expectations"] == doc["expectations"], cid


@pytest.mark.parametrize("profile", O.PROFILES)
def test_stored_operations_cover_every_level(profile):
    """The committed results hold all four levels and the sweep: a part left out of a rebuild would show here."""
    d = stored("operations", profile)
    for cid, doc in d["cases"].items():
        assert {"inputs", "simulation", "channel", "sampling"} <= set(doc), cid
        if cid in O.SWEPT:
            assert "sensitivity" in doc, cid
        if O.BY_ID[cid]["kind"] == "cz":
            assert "independent" in doc["simulation"] and "overclaim" in doc["channel"], cid


@pytest.mark.parametrize("profile", O.PROFILES)
def test_stored_circuits_pass(profile):
    d = stored("circuits", profile)
    assert set(d["circuits"]) == set(C.CIRCUITS)
    for cid, doc in d["circuits"].items():
        assert doc["passed"], (cid, [e for e in doc["expectations"] if not e["passed"]])
        assert {"ledger", "exact", "sampling"} <= set(doc), cid
        assert C.judge(doc)["verdict"] == doc["verdict"], cid


def test_ledger_counts_coverage_and_sources():
    ops = [dict(op_id=0, name="rx", targets=[0], start_us=0.0, duration_us=1.0, noise=[dict(kind="pauli1", targets=[0], p=[0.1, 0, 0], origin="record:rx@pi")]),
           dict(op_id=1, name="idle", targets=[0], start_us=1.0, duration_us=1.0, noise=[dict(kind="loss", targets=[0], p=[0.2])])]
    lg = C.ledger(dict(n_atoms=1, ops=ops))
    assert lg["covered"] and lg["unsourced"] == 1 and lg["budget"]["record:rx"] == pytest.approx(0.1)
    lg2 = C.ledger(dict(n_atoms=1, ops=ops[:1] + [dict(ops[1], start_us=1.5)]))
    assert not lg2["covered"] and lg2["uncovered_us"] == pytest.approx(0.5)


@pytest.mark.parametrize("profile", O.PROFILES)
def test_stored_agreements_are_bounds_not_floating_point_noise(profile):
    """Agreements at floating-point level differ between macOS and Linux (CI rebuilds these files), so they are stored as the bound
    AGREE, and cancellation noise below ZERO as 0."""
    d = stored("operations", profile)
    for cid, doc in d["cases"].items():
        ind = doc.get("simulation", {}).get("independent")
        if ind and O.BY_ID[cid]["kind"] in ("rotation", "cz"):
            assert ind["max_rel_diff"] >= O.AGREE, cid

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, float):
            assert x == 0 or abs(x) >= O.ZERO, x
    walk(d)


def test_circuit_sampling_needs_the_negative_control_rejected():
    """A PPVM run that also passes the x1.2 control has no power to see a wrong model: judge marks it wrong (round 2, I:STAT-03)."""
    doc = next(iter(stored("circuits", O.PROFILES[0])["circuits"].values()))
    smp = doc["sampling"]
    assert C.judge(doc)["verdict"]["sampling"]["word"] == "right"
    weak = dict(doc, sampling=dict(smp, control_max_abs_z=1.0, control_z=[1.0], control_ok=False))
    j = C.judge(weak)
    assert j["verdict"]["sampling"]["word"] == "wrong" and not j["passed"]
    legacy = dict(doc, sampling={k: v for k, v in smp.items() if k != "control_ok"})
    assert C.judge(legacy)["passed"] == (smp["control_max_abs_z"] >= C.Z_FAIL)


@pytest.mark.parametrize("profile", O.PROFILES)
def test_circuit_sampling_is_judged_from_its_scores(profile):
    """The stored `ok` and `control_ok` never decide (round 3, I:STAT-03): on all five circuits of every profile, the archived report
    passes, a legacy one without `control_ok` is judged by its score, and a flag that contradicts the scores fails."""
    for cid, doc in stored("circuits", profile)["circuits"].items():
        smp = doc["sampling"]
        judged = lambda drop=(), **kw: C.judge(dict(doc, sampling={k: v for k, v in {**smp, **kw}.items() if k not in drop}))
        wrong = lambda j: j["verdict"]["sampling"]["word"] == "wrong" and not j["passed"]
        assert C.judge(doc)["expectations"] == doc["expectations"] and C.judge(doc)["passed"], cid
        assert judged(drop=("control_ok",))["passed"], cid
        assert wrong(judged(drop=("control_ok",), control_max_abs_z=0.0)), cid          # legacy, the control not rejected
        assert wrong(judged(drop=("control_ok", "control_z"), control_max_abs_z=0.0)), cid
        stale = judged(control_ok=True, control_max_abs_z=0.0)                          # the review's adversarial fixture
        assert wrong(stale) and any("stored flags" in e["name"] and not e["passed"] for e in stale["expectations"]), cid
        assert wrong(judged(control_z=[0.0] * len(smp["control_z"]))), cid              # the maximum hides the list
        assert wrong(judged(ok=True, max_abs_z=99.0)) and wrong(judged(z=[99.0] + smp["z"][1:])), cid
        assert wrong(judged(z=[float("nan")] + smp["z"][1:])) and wrong(judged(control_max_abs_z=float("nan"))), cid
        assert wrong(judged(control_ok=False)) and wrong(judged(ok=False)), cid         # contradicts passing scores: not trusted either way


def test_operation_sampling_is_judged_from_its_scores():
    """The same rule for the operations' judge: its verdict follows every sampler's scores, not the stored `ok`."""
    seen = set()
    for p in O.PROFILES:
        for cid, doc in stored("operations", p)["cases"].items():
            smp = doc["sampling"]
            if smp.get("ok") is None:
                continue
            assert O.sampling_ok(smp) is smp["ok"] is True, (p, cid)

            def leaves(x):
                return [x] if "control_z" in x else [c for v in x.values() if isinstance(v, dict) for c in leaves(v)]
            n = len(leaves(smp))
            seen.add("control_caught_in" in smp)
            for key, bad, which in [("z", 99.0, range(n)), ("control_z", 0.0, [None])]:
                for i in which:                                  # one bad agreement, or every control missed
                    broken = copy.deepcopy(smp)
                    for j, leaf in enumerate(leaves(broken)):
                        if i is None or i == j:
                            leaf[key] = bad
                    j = O.judge(dict(doc, sampling=broken))
                    assert j["verdict"]["sampling"]["word"] == "wrong" and not j["passed"], (p, cid, key, i)
                    assert any(e["name"] == "the stored ok agrees with the scores" and not e["passed"] for e in j["expectations"])
    assert seen == {True, False}


# ------------------------------------------------------------------ structural negative controls (round 4, C13)
PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()


def small_record() -> list:
    """The noise of a small two-atom record: a CZ whose Pauli is not symmetric in its atoms, joint and correlated departures,
    and a one-qubit pulse."""
    p2 = [0.0] * 15
    p2[PAULI2.index("ZI")], p2[PAULI2.index("IZ")], p2[PAULI2.index("XZ")], p2[PAULI2.index("ZZ")] = 4e-3, 1e-3, 2e-4, 5e-4
    joint = [1e-3, 2e-3, 1e-3, 0.0, 5e-4, 2e-3, 5e-4, 1e-4]                      # qk ql kq kk kl lq lk ll
    return [dict(kind="pauli2", targets=[0, 1], p=p2), dict(kind="correlated_loss", targets=[0, 1], p=[3e-4, 1e-3, 2e-3]),
            dict(kind="correlated_leak_loss", targets=[0, 1], p=joint + [4e-3, 6e-3, 0.5, 1e-4, 2e-4, 3e-4]),
            dict(kind="pauli1", targets=[0], p=[1e-4, 2e-4, 3e-3]), dict(kind="readout_flip", targets=[0], p=[1e-2, 2e-2])]


def test_perturb_zi_iz_swap_exchanges_the_atoms():
    noise = small_record()
    out = O.perturb(noise, "zi_iz_swap")
    p = dict(zip(PAULI2, out[0]["p"]))
    assert p["IZ"] == 4e-3 and p["ZI"] == 1e-3 and p["ZX"] == 2e-4 and p["XZ"] == 0.0 and p["ZZ"] == 5e-4
    assert sum(out[0]["p"]) == pytest.approx(sum(noise[0]["p"])) and out[1:] == noise[1:]
    assert O.perturb(out, "zi_iz_swap") == noise                      # a mirror: twice is the identity
    sym = [dict(kind="pauli2", targets=[0, 1], p=[1e-4] * 15)]
    assert O.channel_change(sym, "zi_iz_swap") == 0.0 and O.channel_change(noise, "zi_iz_swap") == pytest.approx(3e-3)


def test_perturb_kl_independent_keeps_the_marginals():
    noise = small_record()
    out = O.perturb(noise, "kl_independent")
    m = 3e-4 + 1e-3
    assert out[1]["p"] == pytest.approx([m * m, m * (1 - m), 2e-3])           # per-atom loss m kept, the pair made independent
    cells = dict(zip(["qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll"], out[2]["p"][:8]))
    old = dict(zip(cells, noise[2]["p"][:8]))
    marg = lambda c, atom, x: sum(v for k, v in c.items() if k[atom] == x)
    for atom in (0, 1):
        for x in "kl":
            assert marg(cells, atom, x) == pytest.approx(marg(old, atom, x))
    assert cells["kl"] == pytest.approx(marg(old, 0, "k") * marg(old, 1, "l"))
    assert out[2]["p"][8:] == noise[2]["p"][8:] and out[0] == noise[0] and out[3] == noise[3]
    assert O.perturb(out, "kl_independent")[2]["p"] == pytest.approx(out[2]["p"])   # a product stays a product


def test_perturb_xz_swap_exchanges_the_axes():
    noise = small_record()
    out = O.perturb(noise, "xz_swap")
    assert out[3]["p"] == [3e-3, 2e-4, 1e-4]
    assert out[2]["p"][-3:] == [3e-4, 2e-4, 1e-4] and out[2]["p"][:-3] == noise[2]["p"][:-3]      # the lone-atom Pauli
    assert out[0] == noise[0] and out[4] == noise[4]
    assert O.channel_change([dict(kind="pauli1", targets=[0], p=[1e-3, 5e-4, 1e-3])], "xz_swap") == 0.0
    with pytest.raises(ValueError, match="unknown structural control"):
        O.perturb(noise, "x1.2")


def test_structural_summary_tells_absent_from_symmetric():
    s = O.structural_summary([dict(kind="pauli1", targets=[0], p=[1e-3, 0.0, 1e-3]), dict(kind="loss", targets=[0], p=[1e-3])])
    assert s == dict(zi_iz_swap=None, kl_independent=None, xz_swap=0.0)


def test_structural_expectation_rule():
    caught = lambda z: z > O.Z_FAIL
    e = lambda change, shift, exp, obs: O.structural_expectation("xz_swap", change, shift, exp, obs, caught)
    assert e(None, None, {}, {}) is None                                                  # no channel it acts on
    assert e(0.0, None, {}, {})["passed"] and "symmetry" in e(0.0, None, {}, {})["name"]
    assert e(1e-3, 0.0, {}, {})["passed"] and "observable" in e(1e-3, 0.0, {}, {})["name"]
    low = e(1e-3, 1e-5, dict(api=1.0, stim=3.0), dict(api=0.5, stim=2.0))
    assert low["passed"] and "not asserted" in low["name"]
    assert e(1e-3, 1e-2, dict(api=20.0, stim=40.0), dict(api=19.0, stim=41.0))["passed"]
    assert not e(1e-3, 1e-2, dict(api=20.0, stim=40.0), dict(api=3.0, stim=41.0))["passed"]   # resolvable and missed: a failure
    assert e(1e-3, 1e-2, dict(api=5.0, stim=40.0), dict(api=3.0, stim=41.0))["passed"]        # the api sampler cannot resolve it


def test_structural_controls_are_judged_from_their_scores():
    chk = lambda z: dict(api=dict(z=1.0, control_z=9.0, structural_z=dict(xz_swap=z), structural_expected_z=dict(xz_swap=30.0)),
                         stim=dict(z=1.0, control_z=9.0, structural_z=dict(xz_swap=50.0), structural_expected_z=dict(xz_swap=60.0)),
                         structural_shift=dict(xz_swap=0.02), ok=True)
    doc = dict(case="rx_pi2", goal=1, title="t", profile="p",
               sampling=dict(structural=dict(zi_iz_swap=None, kl_independent=None, xz_swap=0.02), X=chk(28.0), Z=chk(1.0),
                             control_caught_in=dict(api=["X"], stim=["X"]), ok=True))
    j = O.judge(doc)
    names = [x["name"] for x in j["expectations"]]
    assert j["passed"] and sum("xz_swap" in n for n in names) == 1 and "caught" in j["verdict"]["sampling"]["note"]
    doc["sampling"]["X"] = chk(2.0)                                              # caught in no basis by the api sampler
    j = O.judge(doc)
    assert not j["passed"] and j["verdict"]["sampling"]["word"] == "wrong"
    legacy = copy.deepcopy(doc)
    del legacy["sampling"]["structural"]                                         # a part stored before the controls: no expectation
    assert not any("xz_swap" in x["name"] for x in O.judge(legacy)["expectations"])


def test_circuit_structural_controls_are_judged_from_their_scores():
    smp = dict(shots=1000, max_abs_z=1.0, z=[1.0], control_max_abs_z=20.0, control_z=[20.0],
               structural=dict(zi_iz_swap=dict(channel_change=0.0), kl_independent=dict(channel_change=1e-4, shift=1e-5, z=[1.0],
                                                                                       max_abs_z=1.0, expected_max_abs_z=1.5),
                               xz_swap=dict(channel_change=1e-2, shift=1e-2, z=[30.0], max_abs_z=30.0, expected_max_abs_z=31.0)))
    j = C.judge(dict(circuit="ghz3", sampling=smp))
    assert j["passed"] and len(j["expectations"]) == 5
    smp["structural"]["xz_swap"].update(max_abs_z=2.0, z=[2.0])
    assert not C.judge(dict(circuit="ghz3", sampling=smp))["passed"]


# ------------------------------------------------------------------ the input sweep varies zeros and flags (round 4, C12)
@pytest.mark.parametrize("profile", O.PROFILES)
def test_sweep_varies_zero_entries_and_flags(profile):
    params = ph.load(profile)
    values = {n: (v, note) for n, v, note in O.sweep_values(params)}
    assert set(values) == {e.name for e in params.entries}
    for e in params.entries:
        v, note = values[e.name]
        if e.name in ph.FLAGS:
            assert v == 1.0 - e.value and "flag" in note
        elif e.value == 0:
            assert v == pytest.approx(O.SWEEP_ZERO * e.valid_hi) and e.valid_lo <= v <= e.valid_hi and "zero" in note
        else:
            assert v == pytest.approx(e.value * (1 + O.SWEEP)) and note == ""
    zeros = [e for e in params.entries if e.value == 0 and e.name not in ph.FLAGS]
    assert zeros and all(values[e.name][0] for e in zeros)          # every zero entry and every flag is varied now
    assert sum(v is not None for v, _ in values.values()) == len(params.entries)


def test_sweep_counts_zero_and_flag_entries():
    """sweep_result holds a case to a listed zero entry that is now varied, and lists none as not varied."""
    cid = "reset"
    base = {k: [1.0] for k in O.SWEPT}
    moved = dict(base, reset=[2.0])
    params = ph.load("rb87_evered2023")
    values = O.sweep_values(params)
    assert dict((n, v) for n, v, _ in values)["reset_loss_prob"] == pytest.approx(O.SWEEP_ZERO * 0.05)
    perturbed = {n: (moved if n in ("reset_error", "reset_duration_us") else base) for n, v, _ in values}
    r = O.sweep_result(base, perturbed, values)[cid]
    assert r["listed_not_read"] == ["reset_loss_prob"] and r["listed_not_varied"] == [] and not r["ok"]
    perturbed["reset_loss_prob"] = moved
    perturbed["readout_scope_local"] = moved                          # a flag that moves a case it is not listed for
    r = O.sweep_result(base, perturbed, values)[cid]
    assert r["read_not_listed"] == ["readout_scope_local"] and not r["ok"]


def test_declared_flags_follow_the_program():
    op = lambda i, name, tg, t: dict(op_id=i, name=name, targets=tg, start_us=t, duration_us=1.0, noise=[])
    prog = dict(n_atoms=2, ops=[op(0, "move", [1], 0.0), op(1, "reset", [1], 1.0), op(2, "cz", [0, 1], 2.0),
                                op(3, "measure", [1], 3.0), op(4, "measure", [0], 4.0)])
    assert C.declared_flags(prog) == dict(readout_scope_local=True, transport_available=True, reset_recools_motion=True)
    prog["ops"] = [op(0, "cz", [0, 1], 0.0), op(1, "measure", [0], 1.0), op(2, "measure", [1], 1.0)]
    assert C.declared_flags(prog) == dict(readout_scope_local=False, transport_available=False, reset_recools_motion=False)


def test_circuit_flag_sweep_is_judged():
    flags = dict(readout_scope_local=dict(value=0.0, declared=True, changed=True),
                 transport_available=dict(value=0.0, declared=True, changed=True, refused="ValueError: L3-NO-TRANSPORT"),
                 reset_recools_motion=dict(value=0.0, declared=False, changed=False))
    assert C.judge(dict(circuit="ghz3", flags=flags))["passed"]
    flags["reset_recools_motion"]["changed"] = True                    # a flag read where the circuit does not declare it
    assert not C.judge(dict(circuit="ghz3", flags=flags))["passed"]
