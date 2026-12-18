# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The echo crossover follows the layers (contracts round 1, decided 2026-11-02): L1 gives T1, T2 (echoed) and T2* (free decay),
L2 derives the wait from which a CPMG-2 echo pays and publishes it in the record (`IdleModel.echo`), and the circuit layer may
overrule it (`ProgramDocument.echo`, `echo_min_us`). No layer holds a literal."""
import copy
import math

import numpy as np
import pytest
import stim

from oraql.circuit import stim_doc as SD
from oraql.contracts import idle as IDLE
from oraql.contracts import rotation as ROT
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

# the crossovers derived on 2026-11-02 (before the Cs local rx carried its local RZ, which moves Cs to about 1.27 ms)
CROSSOVER_US = {"rb87_evered2023": 479.9, "rb87_bluvstein2024": 787.5, "cs133_radnaev2024": 1266.5}


@pytest.fixture(scope="module")
def records():
    return {p: T.build_record(params=ph.load(p), generated_at="test")[0] for p in ph.PROFILES}


def test_unechoed_waits_dephase_with_t2star():
    idle = {"t1_us": 1e7, "t2_us": 1e6, "t2star_us": 1e4}
    t = 3000.0
    assert IDLE.idle_pauli1(t, idle) == pytest.approx([(1 - math.exp(-t / 1e7)) / 4] * 2 + [(1 - math.exp(-t / 1e6)) / 2 - (1 - math.exp(-t / 1e7)) / 4])
    pz = IDLE.idle_pauli1(t, idle, echoed=False)[2]
    assert pz == pytest.approx((1 - math.exp(-(t / 1e4) ** 2)) / 2 - (1 - math.exp(-t / 1e7)) / 4)
    assert pz > 10 * IDLE.idle_pauli1(t, idle)[2]
    old = {"t1_us": 1e7, "t2_us": 1e6}                                   # a record before schema 0.4: every wait gets T2
    assert IDLE.idle_pauli1(t, old, echoed=False) == IDLE.idle_pauli1(t, old)


@pytest.mark.parametrize("profile", sorted(CROSSOVER_US))
def test_l2_derives_the_crossover_from_l1_and_its_own_pulse(records, profile):
    rec = records[profile]
    idle, g = rec["idle"], ph.load(profile).get
    assert (idle["t1_us"], idle["t2_us"], idle["t2star_us"]) == (g("t1_ground_us"), g("t2_ground_us"), g("t2star_ground_us"))
    echo = idle["echo"]
    assert (echo["sequence"], echo["pulse"]) == ("cpmg2", "rx")
    assert echo["crossover_us"] == pytest.approx(CROSSOVER_US[profile], abs=0.1)
    rx = ROT.at_angle(next(p for p in rec["primitives"] if p["primitive"] == "rx"), math.pi)
    pulses = 2 * (sum(rx["pauli1"].values()) + rx["p_loss"][0])
    err = lambda t, echoed: sum(IDLE.idle_pauli1(t, idle, echoed=echoed))
    t = echo["crossover_us"]
    assert err(t * 0.99, False) < err(t * 0.99, True) + pulses            # just below: the echo costs more than it saves
    assert err(t * 1.01, False) > err(t * 1.01, True) + pulses            # just above: it pays


def test_crossover_moves_with_the_layers_below():
    pr = ph.load()

    def crossover(params):
        g = params.get
        idle = {"t1_us": g("t1_ground_us"), "t2_us": g("t2_ground_us"), "t2star_us": g("t2star_ground_us")}
        return IDLE.echo_crossover_us(idle, T.single_record("rx", params=params)[0])
    base = crossover(pr)
    assert base == pytest.approx(CROSSOVER_US[ph.DEFAULT], abs=0.1)
    assert crossover(pr.replace(t2star_ground_us=pr.get("t2star_ground_us") / 2)) < base
    assert crossover(pr.replace(raman_scattering_error=4 * pr.get("raman_scattering_error"))) > base


def test_record_takes_reset_and_rz_from_l1(records):
    for profile, rec in records.items():
        g, prim = ph.load(profile).get, {p["primitive"]: p for p in rec["primitives"]}
        assert prim["reset"]["duration_us"] == g("reset_duration_us") and prim["reset"]["p_loss"] == [g("reset_loss_prob")]
        assert "heating_pauli1" not in prim["move"]
        assert prim["rz"]["virtual"] == (g("local_rz_error") == 0)
        assert prim["rz"]["duration_us"] == g("local_rz_duration_us")
        assert sum(prim["rz"]["pauli1"].values()) == pytest.approx(g("local_rz_error"))
    cs = {p["primitive"]: p for p in records["cs133_radnaev2024"]["primitives"]}
    no_rz = {p["primitive"]: p for p in T.build_record(params=ph.load("cs133_radnaev2024").replace(local_rz_error=0.0, local_rz_duration_us=0.0), generated_at="test")[0]["primitives"]}
    extra = sum(cs["rx"]["pauli1"].values()) - sum(no_rz["rx"]["pauli1"].values())
    assert extra == pytest.approx(9.8e-4, rel=1e-6)                      # the local rx includes one local RZ


# ------------------------------------------------------------------ L3 applies the policy; the circuit layer may overrule it
WAIT = "R 0 1\nTICK\nH 0\nTICK\nCZ 0 1\nTICK\nH 0\nTICK\nM 0 1"


def _compile(record, **doc_fields):
    doc = dict(SD.to_document(stim.Circuit(WAIT)), **doc_fields)
    return CP.compile_program(doc, record, CP.Layout(2, slm=[0]))["native_program"]


def _old(record):
    """The record as schema 0.3 wrote it: no T2*, no echo model, no move heating split."""
    old = copy.deepcopy(record)
    for k in ("t2star_us", "echo"):
        old["idle"].pop(k)
    for p in old["primitives"]:
        p.pop("heating_pauli1", None)
        p.pop("transport", None)                      # schema 0.5
        p.pop("heating", None)                        # schema 0.6
    return old


def test_precedence_record_then_program_crossover_then_program_off():
    rec = RC.load()
    assert _compile(rec)["echo"] == {"enabled": True, "min_us": rec["idle"]["echo"]["crossover_us"], "source": "record", "rule": "stretch"}
    assert _compile(rec, echo_min_us=50.0)["echo"] == {"enabled": True, "min_us": 50.0, "source": "program", "rule": "threshold"}
    assert _compile(rec, echo=False, echo_min_us=50.0)["echo"] == {"enabled": False, "source": "program"}
    assert _compile(_old(rec))["echo"] == {"enabled": False, "source": "none"}
    with pytest.raises(ValueError, match="no echo model"):
        _compile(_old(rec), echo=True)


def test_short_waits_pay_t2star_and_long_ones_t2_plus_two_pulses():
    rec = RC.load()
    prog = _compile(rec, echo_min_us=100.0)            # the moves make two waits of about 195 us on atom 0
    echoes = [o for o in prog["ops"] if o["name"] == "rx" and o["source_op"] == -1]
    assert len(echoes) == 4 and all(o["noise"][0]["origin"] == "echo:record:rx@pi" for o in echoes)    # a pair per wait
    for o in prog["ops"]:
        if o["name"] == "idle":
            assert o["noise"][0]["p"] == pytest.approx(NZ.idle_pauli1(o["duration_us"], rec, o["echoed"]))
            assert o["noise"][0]["origin"] == ("idle:echoed" if o["echoed"] else "idle:unechoed")
        if o["name"] == "move":                         # the idle over it
            assert o["noise"][0]["p"] == NZ.idle_pauli1(o["duration_us"], rec, o["echoed"])
    assert any(o["echoed"] for o in prog["ops"] if o["name"] == "idle")
    off = _compile(rec, echo=False)
    assert not any(o.get("echoed") for o in off["ops"]) and not any(o["source_op"] == -1 and o["name"] == "rx" for o in off["ops"])
    assert CP.check_native_program(prog) == [] and CP.check_native_program(off) == []


def test_a_record_before_schema_04_compiles_as_before():
    old = _old(RC.load())
    prog = CP.compile_program(SD.to_document(stim.Circuit(WAIT)), old, CP.Layout(2, slm=[0]), move_timing="fixed")["native_program"]
    for o in prog["ops"]:
        assert "echoed" not in o
        if o["name"] == "idle":
            assert o["noise"][0]["p"] == pytest.approx(NZ.idle_pauli1(o["duration_us"], old))
        if o["name"] == "move":
            assert o["noise"][0]["p"] == pytest.approx(NZ.pauli1(NZ.primitives(old)["move"]["pauli1"]))


def test_every_channel_says_where_it_comes_from():
    from oraql.lab import pipeline as P
    e = P.memory_422(2, "z", True, RC.load())
    ops = e["native_program"]["ops"]
    assert all("origin" in c for o in ops for c in o["noise"])
    assert {o["round_index"] for o in ops if "round_index" in o} == {0, 1}
    cz = [o for o in ops if o["name"] == "cz"]
    assert all(o["site_id"].startswith(o["zone"] + ":") for o in cz)
    SD.from_document(e["program_document"])                              # round annotations keep the round trip


def test_no_transport_refuses_moves_and_rule_c_is_reported():
    static = ph.load("cs133_radnaev2024").replace(transport_available=0.0)      # a static array, as Radnaev et al.'s is
    cs, rec = ph.to_document(params=static), T.build_record(params=static, generated_at="test")[0]
    doc = SD.to_document(stim.Circuit(WAIT))
    with pytest.raises(ValueError, match="L3-NO-TRANSPORT"):
        CP.compile_program(doc, rec, CP.Layout(2, slm=[0], physical=cs), physical=cs)
    one = SD.to_document(stim.Circuit("R 0\nTICK\nS 0\nTICK\nH 0\nTICK\nM 0"))   # no move: compiles, with Cs's physical rz
    prog = CP.compile_program(one, rec, CP.Layout(1, slm=[0], physical=cs), physical=cs)["native_program"]
    rz = [o for o in prog["ops"] if o["name"] == "rz"]
    assert rz and all(o["duration_us"] == 0.25 and sum(o["noise"][0]["p"]) == pytest.approx(9.8e-4) for o in rz)
    from oraql.native import feasibility as F
    assert F.move_distance_violations({0: (0.0, 0.0), 1: (10.0, 1.0)}, {0: (20.0, 0.0), 1: (10.0, 1.0)}, 2.0)
    assert not F.move_distance_violations({0: (0.0, 0.0), 1: (10.0, 0.0)}, {0: (8.0, 0.0), 1: (10.0, 0.0)}, 2.0)   # a partner's approach


def test_full_dm_charges_unechoed_waits_with_t2star():
    from oraql.lab import full_dm as FD
    idle = RC.load()["idle"]
    for t in (100.0, 2000.0):
        S = FD.lindblad_unechoed(t, idle["t1_us"], idle["t2star_us"])       # superoperator on (|0><0|, |0><1|, |1><0|, |1><1|)
        assert abs(S[1, 1]) == pytest.approx(math.exp(-(t / idle["t2star_us"]) ** 2), rel=1e-9)
        assert S[0, 3].real == pytest.approx(1 - math.exp(-t / idle["t1_us"]), rel=1e-9)


# ------------------------------------------------------------------ the echo is balanced, and what it cannot balance is charged
def _phase_weight(wait, separation):
    """The static detuning's effective time, from the toggling frame integrated on a grid of the wait (not `unrefocused_us`)."""
    t1 = 0.37 * (wait - separation)                  # the pair's position must not matter
    n = 200_000
    ts = (np.arange(n) + 0.5) * wait / n
    return abs(np.where((ts > t1) & (ts < t1 + separation), -1.0, 1.0).sum() * wait / n)


def test_the_unrefocused_time_depends_on_the_separation_alone():
    for wait, sep in ((1000.0, 500.0), (1418.0, 34.0), (700.0, 500.0)):
        assert IDLE.unrefocused_us(wait, sep) == pytest.approx(_phase_weight(wait, sep), abs=0.05)
    idle = {"t1_us": 6e7, "t2_us": 1e6, "t2star_us": 1e4}
    assert IDLE.detuning_pz(0.0, idle) == 0.0
    assert IDLE.detuning_pz(1350.0 ** 2, idle) == pytest.approx((1 - math.exp(-0.135 ** 2)) / 2, rel=1e-12)
    assert IDLE.detuning_pz(1350.0 ** 2, {"t1_us": 6e7, "t2_us": 1e6}) == 0.0       # no T2*: no static part to charge


def test_pulses_go_to_the_quarters_of_a_wait_without_moves():
    assert CP._echo_spots([(100.0, 1100.0)], (100.0, 1100.0), 10.0) == pytest.approx((345.0, 845.0))


def test_pulse_placement_is_the_best_of_a_brute_force_search():
    rng = np.random.default_rng(3)
    dur, feasible = 10.0, 0
    for _ in range(60):
        wait = float(rng.integers(300, 1500))
        cuts = sorted(float(x) for x in rng.choice(np.arange(1, int(wait)), 2 * int(rng.integers(0, 4)), replace=False))
        edges = [0.0, *cuts, wait]                   # free, move, free, move, ..., free
        free = [(edges[k], edges[k + 1]) for k in range(0, len(edges), 2)]
        grid = [(x, f) for f in free for x in np.arange(f[0], f[1] - dur + 1e-9, 1.0)]     # integer edges: the grid holds an optimum to 1 us
        pairs = [(abs(wait - 2 * (y - x))) for x, _ in grid for y, _ in grid if y - x >= dur]
        got = CP._echo_spots(free, (0.0, wait), dur)
        if not pairs:
            assert got is None
            continue
        feasible += 1
        t1, t2 = got
        assert t2 - t1 >= dur - 1e-9
        assert all(any(f0 - 1e-9 <= t and t + dur <= f1 + 1e-9 for f0, f1 in free) for t in got)
        b = IDLE.unrefocused_us(wait, t2 - t1)
        assert b <= min(pairs) + 1e-9 and min(pairs) - b <= 1.0 + 1e-9
    assert feasible > 40


def test_an_echo_that_would_not_pay_is_not_placed():
    assert IDLE.refocuses(480.0, 0.0, 480.0) and not IDLE.refocuses(479.9, 0.0, 480.0)     # balanced: the crossover itself
    assert not IDLE.refocuses(891.0, 845.0, 480.0)                        # a wait filled by a routed transfer's legs
    assert IDLE.refocuses(1227.0, 511.0, 480.0)
    idle = RC.load()["idle"]                                              # the rule is the crossover's own trade-off, to first order
    rx = next(p for p in RC.load()["primitives"] if p["primitive"] == "rx")
    pi = ROT.at_angle(rx, math.pi)
    cost = 2 * (sum(pi["pauli1"].values()) + pi["p_loss"][0])
    m = idle["echo"]["crossover_us"]
    for wait in (500.0, 800.0, 1200.0):
        b = math.sqrt(wait ** 2 - m ** 2)                              # where `refocuses` switches
        gain = IDLE.detuning_pz(wait ** 2, idle) - IDLE.detuning_pz(b ** 2, idle) - IDLE.idle_pauli1(m, idle)[2]
        assert gain == pytest.approx(cost, rel=0.05)


def _echoed_waits(prog):
    """(atom, wait, pulses) of every echoed wait, found again from the program's ops."""
    out = []
    for a in range(prog["n_atoms"]):
        mine = sorted((o for o in prog["ops"] if a in o["targets"]), key=lambda o: (o["start_us"], o["op_id"]))
        echo = lambda o: o["name"] == "rx" and o["source_op"] == -1
        anchors = [o for o in mine if o["name"] not in ("idle", "move") and not echo(o)]
        for p, q in zip(anchors, anchors[1:]):
            s, e = p["start_us"] + p["duration_us"], q["start_us"]
            pulses = [o for o in mine if echo(o) and s - 1e-9 <= o["start_us"] < e]
            if pulses:
                out.append((a, (s, e), pulses))
    return out


@pytest.fixture(scope="module")
def surface():
    from oraql.lab import pipeline as P
    from oraql.logical import registry as R
    return P.memory_experiment(R.rotated_surface(3), 2, "x", RC.load())["native_program"]


def test_every_echoed_wait_refocuses_enough_to_pay(surface):
    """Every echoed wait has two pulses inside its free time, and the program is valid."""
    for a, (s, e), pulses in _echoed_waits(surface):
        assert len(pulses) == 2 and all(s - 1e-9 <= o["start_us"] and o["start_us"] + o["duration_us"] <= e + 1e-9 for o in pulses)
    assert CP.check_native_program(surface) == []


def _b(w):
    return w["span"][1] - w["span"][0] - 2 * (w["starts"][1] - w["starts"][0])


def test_the_echoes_of_a_stretch_cancel_its_other_waits():
    """A 900 us wait between gates cannot refocus the 300 us before it and the 200 us after it with pulses half of it apart; moved, it can."""
    wait = lambda t0, t1, starts=None: dict(span=(t0, t1), free=[(t0, t1)], starts=starts)
    mid = CP._echo_spots([(300.0, 1200.0)], (300.0, 1200.0), 10.0)
    ws = [wait(0.0, 300.0), wait(300.0, 1200.0, mid), wait(1200.0, 1400.0)]
    assert _b(ws[1]) == pytest.approx(0, abs=1e-9)
    assert CP._balance_stretch(ws, 10.0)                      # its other waits are refocused as well
    assert _b(ws[1]) == pytest.approx(-500.0, abs=1e-6)       # the sum 300 - 500 + 200 is 0
    t1, t2 = ws[1]["starts"]
    assert 300.0 <= t1 < t2 - 10.0 and t2 + 10.0 <= 1200.0
    short = [wait(0.0, 300.0), wait(300.0, 800.0, CP._echo_spots([(300.0, 800.0)], (300.0, 800.0), 10.0))]
    assert CP._balance_stretch(short, 10.0) and _b(short[1]) == pytest.approx(-300.0, abs=1e-6)
    none = [wait(0.0, 300.0), wait(300.0, 800.0)]
    assert CP._balance_stretch(none, 10.0) is False


def test_balancing_a_stretch_never_makes_it_worse():
    rng = np.random.default_rng(5)
    dur, moved = 10.0, 0
    for _ in range(200):
        waits, t = [], 0.0
        for _ in range(int(rng.integers(1, 6))):
            cuts = sorted(t + float(x) for x in rng.choice(np.arange(1, 900), 2 * int(rng.integers(0, 3)), replace=False))
            edges = [t, *cuts, t + float(rng.integers(900, 1500))]
            free = [(edges[k], edges[k + 1]) for k in range(0, len(edges), 2)]
            span = (t, edges[-1])
            waits.append(dict(span=span, free=free, starts=CP._echo_spots(free, span, dur) if rng.random() < 0.6 else None))
            t = edges[-1]
        total = lambda: sum(_b(w) if w["starts"] else w["span"][1] - w["span"][0] for w in waits)
        before = [w["starts"] for w in waits]
        was = total()
        CP._balance_stretch(waits, dur)
        assert abs(total()) <= abs(was) + 1e-6
        moved += [w["starts"] for w in waits] != before
        for w in waits:
            if w["starts"]:
                assert w["starts"][1] - w["starts"][0] >= dur - 1e-9
                assert all(any(f0 - 1e-9 <= x and x + dur <= f1 + 1e-9 for f0, f1 in w["free"]) for x in w["starts"])
    assert moved > 50


def _stretches(prog):
    """Per atom, the runs of ops between ops that rotate the Z or end the qubit: all but idle, move, cz, rz and echo pulses."""
    for a in range(prog["n_atoms"]):
        run, started, last = [], False, None
        for o in sorted((o for o in prog["ops"] if a in o["targets"]), key=lambda o: (o["start_us"], o["op_id"])):
            if o["name"] in ("idle", "move", "cz", "rz") or (o["name"] == "rx" and o["source_op"] == -1):
                run.append(o)
            else:
                if run and started:
                    yield a, run
                run, started, last = [], True, o["name"]
        if run and started and last not in ("measure", "reset"):   # the program's end closes the last one of a live qubit
            yield a, run


def _charged(run, idle):
    """The static exponent (us^2) the stretch's channels carry: the unechoed ops' own t^2 and the `detuning:static` channel."""
    own = sum(o["duration_us"] ** 2 for o in run if o["name"] in ("idle", "move") and not o["echoed"])
    extra = [c for o in run for c in o["noise"] if c.get("origin") == NZ.DETUNING]
    assert len(extra) <= 1
    return own, (-math.log1p(-2 * extra[0]["p"][2]) * idle["t2star_us"] ** 2 if extra else 0.0)


def test_every_stretch_is_charged_its_whole_detuning(surface):
    """B recomputed from the pulses' times, not the ops' signs: the integral of +-1 over the stretch, flipped at each echo pulse's
    centre, less the two-qubit and frame-change gates."""
    idle, seen, waits = RC.load()["idle"], 0, 0
    for a, run in _stretches(surface):
        t0, t1 = run[0]["start_us"], run[-1]["start_us"] + run[-1]["duration_us"]
        flips = [o["start_us"] + o["duration_us"] / 2 for o in run if o["name"] == "rx"]
        edges, b, sign = [t0, *flips, t1], 0.0, 1
        for x, y in zip(edges, edges[1:]):
            b += sign * (y - x - sum(o["duration_us"] for o in run if o["name"] in ("cz", "rz") and x <= o["start_us"] < y))
            sign = -sign
        own, extra = _charged(run, idle)
        waits += 1
        if b * b - own > 0.1:
            seen += 1
            assert own + extra == pytest.approx(b * b, rel=1e-6, abs=1e-3)
        else:
            assert extra == 0.0
    assert waits > 50 and seen >= 1


def test_a_charge_reaches_through_a_cz_and_an_rz_but_not_through_a_rotation():
    rec = RC.load()
    op = lambda k, name, t, d, **kw: dict(dict(op_id=k, name=name, targets=[0], start_us=t, duration_us=d, source_op=0, noise=[]), **kw)
    idle = lambda k, t, d: op(k, "idle", t, d, echoed=False)
    def ops(*mid):
        return [op(0, "reset", 0.0, 0.0), idle(1, 0.0, 100.0), *mid, idle(9, 110.0, 200.0), op(10, "measure", 310.0, 0.0)]
    def charge(o):
        CP._detuning_noise(o, 1, rec)
        return [c["p"][2] for x in o for c in x["noise"]]
    together = IDLE.detuning_pz(300.0 ** 2 - 100.0 ** 2 - 200.0 ** 2, rec["idle"])
    for name in ("cz", "rz"):
        assert charge(ops(op(2, name, 100.0, 0.0))) == [pytest.approx(together)]
    for name in ("ry", "reset", "measure"):
        assert charge(ops(op(2, name, 100.0, 0.0))) == []
    echoed = ops(op(2, "rx", 100.0, 10.0, source_op=-1))               # a pulse flips the sign: |100 - 200|, less than is charged already
    assert charge(echoed) == []
    old = {"idle": {k: v for k, v in rec["idle"].items() if k != "t2star_us"}}
    o = ops(op(2, "cz", 100.0, 0.0))
    CP._detuning_noise(o, 1, old)
    assert not any(x["noise"] for x in o)


def test_a_program_that_ends_without_measuring_still_charges_its_last_stretch():
    """F4 of the thermal bug-fix pass (2026-11-26): the program's end closes an atom's last stretch, as a measurement would."""
    rec = RC.load()
    op = lambda k, name, t, d, **kw: dict(dict(op_id=k, name=name, targets=[0], start_us=t, duration_us=d, source_op=0, noise=[]), **kw)
    idle = lambda k, t, d: op(k, "idle", t, d, echoed=False)
    def charge(o):
        CP._detuning_noise(o, 1, rec)
        return [c["p"][2] for x in o for c in x["noise"]]
    body = lambda: [op(0, "ry", 0.0, 0.0), idle(1, 0.0, 100.0), op(2, "cz", 100.0, 0.0), idle(3, 100.0, 200.0)]
    measured = charge(body() + [op(4, "measure", 300.0, 0.0)])
    assert measured == [pytest.approx(IDLE.detuning_pz(300.0 ** 2 - 100.0 ** 2 - 200.0 ** 2, rec["idle"]))]
    assert charge(body()) == measured
    assert charge([idle(1, 0.0, 100.0), op(2, "cz", 100.0, 0.0), idle(3, 100.0, 200.0)]) == []     # no qubit before its first rotation
    for end in ("measure", "reset"):                                    # nor after its last measurement or reset: a Z eigenstate
        assert charge(body() + [op(4, end, 300.0, 0.0), idle(5, 300.0, 100.0), op(6, "cz", 400.0, 0.0), idle(7, 400.0, 200.0)]) == measured


def test_the_charge_is_full_dm_s_shot_correlated_detuning(surface):
    """Stretches of the compiled program as Ramsey sequences through full_dm's own runner, the detuning averaged by Gauss-Hermite
    quadrature: the flip probability is the one the stretch's channels charge, for one fully refocused, one with extra charge, the most
    charged that holds CZs (taken out of it: they commute with the Z and their partner is absent) and the most charged without an echo."""
    from oraql.lab import full_dm as FD
    idle = RC.load()["idle"]
    regs, _, ref = FD.registers(stim.Circuit("RX 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"))
    runs = [(run, *_charged(run, idle)) for _, run in _stretches(surface)]
    extra = sorted((r for r in runs if r[2] > 0), key=lambda r: r[2])
    zero = next(r for r in runs if r[1] == r[2] == 0 and any(o["name"] == "rx" for o in r[0]) and not any(o["name"] == "cz" for o in r[0]))
    cz = max((r for r in runs if any(o["name"] == "cz" for o in r[0])), key=lambda r: r[1] + r[2])
    unechoed = max((r for r in runs if not any(o["name"] == "rx" for o in r[0])), key=lambda r: r[1] + r[2])
    x, w = np.polynomial.hermite_e.hermegauss(21)
    for run, own, ex in (zero, extra[-1], cz, unechoed):
        gate = lambda name, **kw: dict(name=name, targets=[0], duration_us=0.0, noise=[], source_op=0, **kw)
        inner = [dict(o, targets=[0], noise=[]) for o in run if o["name"] in ("idle", "move", "rx")]
        ops = [gate("reset"), gate("ry", params=[math.pi / 2]), *inner, gate("ry", params=[-math.pi / 2]), gate("measure", measure_slot=0)]
        prog = dict(n_atoms=1, total_duration_us=0.0, diagnostics=[], ops=[dict(o, op_id=k, start_us=float(k)) for k, o in enumerate(ops)])
        flip = lambda d: FD._summary({k: FD.trace(r, 1) for k, r in FD._run(prog, regs, 0, ref, "twirled", None, None, np.array([d]), {}).b.items()},
                                     1, 0)["logical_error"]
        mean = sum(wi * flip(xi * math.sqrt(2) / idle["t2star_us"]) for xi, wi in zip(x, w)) / w.sum()
        assert mean == pytest.approx(IDLE.detuning_pz(own + ex, idle), rel=1e-6, abs=1e-10)


def test_full_dm_does_not_charge_the_detuning_twice():
    """With a drawn detuning full_dm applies it at the pulses' times, so it leaves out the `detuning:static` channel, and only that one."""
    from oraql.lab import full_dm as FD
    regs, _, ref = FD.registers(stim.Circuit("RX 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"))

    def flip(origin, delta):
        ops = [dict(name="reset", targets=[0], start_us=0.0, duration_us=0.0, noise=[]),
               dict(name="ry", targets=[0], start_us=0.0, duration_us=0.0, params=[math.pi / 2], noise=[]),
               dict(name="rx", targets=[0], start_us=0.0, duration_us=0.0, params=[math.pi],
                    noise=[dict(kind="pauli1", targets=[0], p=[0.0, 0.0, 0.1], origin=origin)] if origin else []),
               dict(name="ry", targets=[0], start_us=0.0, duration_us=0.0, params=[-math.pi / 2], noise=[]),
               dict(name="measure", targets=[0], start_us=0.0, duration_us=0.0, measure_slot=0, noise=[])]
        prog = dict(n_atoms=1, ops=[dict(o, op_id=k) for k, o in enumerate(ops)], total_duration_us=0.0, diagnostics=[])
        st = FD._run(prog, regs, 0, ref, "twirled", None, None, delta, {})
        return FD._summary({k: FD.trace(r, 1) for k, r in st.b.items()}, 1, 0)["logical_error"]
    zero = np.array([0.0])
    assert flip(NZ.DETUNING, zero) == pytest.approx(flip(None, zero), abs=1e-12)
    assert flip(NZ.DETUNING, None) == pytest.approx(0.1, abs=1e-12)
    assert flip("imaging", zero) == pytest.approx(0.1, abs=1e-12)


# ------------------------------------------------------------------ the quanta an atom carries dephase it (record 0.8)
def _heat_by_hand(prog, rec, pv):
    """{(atom, first op of a stretch): half the phase variance} of every stretch, summed forwards: the detuning variance is a step
    function that each move raises at its end, and an increment acts over the sign function from then on."""
    th, out = rec["idle"]["thermal"], {}
    from oraql.native import feasibility as F
    before = {(o["op_id"], a): n.get(a, 0.0) for o, n in F.walk_quanta(prog["ops"], pv["move_heating_quanta"], bool(pv["reset_recools_motion"]), pv["motion"])
              for a in o["targets"]}
    for a, run in _stretches(prog):
        parts, sign = [], 1
        for o in run:
            if o["name"] == "rx":
                sign = -sign
            elif o["name"] in ("idle", "move"):
                parts.append((before[o["op_id"], a], sign * o["duration_us"]))
        if not parts:
            continue
        v = [IDLE.heat_variance(n, th) for n, _ in parts]
        steps = [v[0]] + [v[k] - v[k - 1] for k in range(1, len(v))]
        tails = [sum(t for _, t in parts[k:]) for k in range(len(parts))]
        out[a, run[0]["op_id"]] = sum(dv * r * r for dv, r in zip(steps, tails)) / 2
    return out


def test_heat_dephasing_of_every_stretch(surface):
    from oraql.contracts import transport as TP
    pr, rec = ph.load(), RC.load()
    pv = dict(move_heating_quanta=pr.get("move_heating_quanta"), reset_recools_motion=1.0,
              motion=lambda o: TP.added_quanta(math.hypot(*o["params"][:2]), o["duration_us"], pr.get("trap_freq_radial_khz"), pr.get("atom_mass_amu")))
    hand, charged = _heat_by_hand(surface, rec, pv), 0
    for a, run in _stretches(surface):
        ch = [c for o in run for c in o["noise"] if c["origin"] == NZ.HEAT]
        x = hand.get((a, run[0]["op_id"]), 0.0)
        if x < 2.1e-12:
            assert not ch
            continue
        charged += 1
        assert len(ch) == 1 and ch[0]["p"] == pytest.approx([0, 0, (1 - math.exp(-x)) / 2], rel=1e-6)
    assert charged > 20
    assert all(not str(c["origin"]).endswith("+heating") for o in surface["ops"] if o["name"] == "move" for c in o["noise"])


def test_heat_arriving_inside_an_echo_is_not_refocused_and_heat_carried_in_is():
    rec = RC.load()
    th = rec["idle"]["thermal"]
    pv = dict(move_heating_quanta=1.0, reset_recools_motion=1.0)

    def pz(*names):
        """reset, then 100 us ops by name (m: a move of one quantum, i: a wait, x: an echo pulse), then a measurement."""
        ops, t = [dict(op_id=0, name="reset", targets=[0], start_us=0.0, duration_us=0.0, source_op=0, noise=[])], 0.0
        for c in names:
            d = 0.0 if c in "xh" else 100.0
            ops.append(dict(op_id=len(ops), name={"m": "move", "i": "idle", "x": "rx", "h": "ry"}[c], targets=[0], start_us=t, duration_us=d,
                            source_op=-1 if c == "x" else 0, params=[0.0, 0.0], noise=[], echoed=False))
            t += d
        ops.append(dict(op_id=len(ops), name="measure", targets=[0], start_us=t, duration_us=0.0, source_op=0, noise=[]))
        CP._heat_noise(ops, 1, rec, pv, None)
        return [c["p"][2] for o in ops for c in o["noise"]]
    z = lambda n, t: (1 - math.exp(-IDLE.heat_variance(n, th) * t * t / 2)) / 2
    assert pz("m", "i", "i") == [pytest.approx(z(1.0, 200.0), rel=1e-9)]            # one quantum, for the 200 us after the move
    assert pz("m", "h", "i", "x", "i") == []                                        # carried in, then echoed: refocused
    assert pz("m", "h", "i") == [pytest.approx(z(1.0, 100.0), rel=1e-9)]            # carried in, no echo
    inside = pz("i", "m", "x", "i", "i")                                            # arrives half way: the static part cancels, the heat does not
    assert inside == [pytest.approx(z(1.0, 200.0), rel=1e-9)]
    assert pz("i", "i") == []                                                       # no heat


def test_full_dm_agrees_on_the_heat_of_a_stretch(surface):
    """The most heated stretch as a Ramsey sequence in full_dm's runner, the detuning stepped up at each move's end: each increment an
    independent Gaussian, averaged by quadrature one at a time (independent phases multiply)."""
    from oraql.lab import full_dm as FD
    from oraql.contracts import transport as TP
    from oraql.native import feasibility as F
    pr, rec = ph.load(), RC.load()
    th = rec["idle"]["thermal"]
    motion = lambda o: TP.added_quanta(math.hypot(*o["params"][:2]), o["duration_us"], pr.get("trap_freq_radial_khz"), pr.get("atom_mass_amu"))
    before = {(o["op_id"], a): n.get(a, 0.0) for o, n in F.walk_quanta(surface["ops"], pr.get("move_heating_quanta"), True, motion) for a in o["targets"]}
    heat = lambda run: sum(c["p"][2] for o in run for c in o["noise"] if c["origin"] == NZ.HEAT)
    a, run = max(_stretches(surface), key=lambda x: heat(x[1]))
    inner = [o for o in run if o["name"] in ("idle", "move", "rx")]
    waits = [o for o in inner if o["name"] != "rx"]
    v = [IDLE.heat_variance(before[o["op_id"], a], th) for o in waits]
    regs, _, ref = FD.registers(stim.Circuit("RX 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"))
    gate = lambda name, **kw: dict(name=name, targets=[0], duration_us=0.0, noise=[], source_op=0, **kw)
    x, w = np.polynomial.hermite_e.hermegauss(21)

    def coherence(step, dv):
        """Of an increment of variance dv that acts from wait `step` on: waits before it take no time."""
        late = {id(o) for o in waits[step:]}
        ops = [gate("reset"), gate("ry", params=[math.pi / 2]),
               *[dict(o, targets=[0], noise=[], duration_us=o["duration_us"] if id(o) in late else 0.0) for o in inner],
               gate("ry", params=[-math.pi / 2]), gate("measure", measure_slot=0)]
        prog = dict(n_atoms=1, total_duration_us=0.0, diagnostics=[], ops=[dict(o, op_id=k, start_us=float(k)) for k, o in enumerate(ops)])
        flip = lambda d: FD._summary({k: FD.trace(r, 1) for k, r in FD._run(prog, regs, 0, ref, "twirled", None, None, np.array([d]), {}).b.items()},
                                     1, 0)["logical_error"]
        return 1 - 2 * sum(wi * flip(xi * math.sqrt(dv)) for xi, wi in zip(x, w)) / w.sum()
    coh = coherence(0, v[0])
    for k in range(1, len(v)):
        if v[k] > v[k - 1]:
            coh *= coherence(k, v[k] - v[k - 1])
    assert heat(run) > 1e-6
    assert heat(run) == pytest.approx((1 - coh) / 2, rel=1e-6)


# ------------------------------------------------------------------ the choice per stretch (decided 2026-12-04)
def _ctx(rec, heat=None, charged=True):
    dur = NZ.pulse_entry("rx", [math.pi], rec)["duration_us"]
    pulse = sum(CP._error(c) for c in NZ.noise_for("rx", [0], rec, corr_loss=True, leakage="as_loss", params=[math.pi]))
    return dict(record=rec, dur=dur, p_pulse=pulse, heat=heat, atom=0, charged=charged, tail=None)


def _waits(lengths, dur, gap=0.5):
    """Back-to-back waits of one stretch with no moves (a CZ of `gap` us between them), the threshold rule's choice not yet made."""
    out, t = [], 0.0
    for L in lengths:
        span = (t, t + L)
        out.append(dict(span=span, free=[span], moves=[], spots=CP._echo_spots([span], span, dur), starts=None))
        t += L + gap
    return out


def test_one_pair_refocuses_a_stretch_of_short_waits():
    """Three waits under the crossover add their static detuning coherently: the threshold rule echoes none of them, the choice per
    stretch one, whose pulses then balance the whole stretch."""
    rec = RC.load()
    cross = rec["idle"]["echo"]["crossover_us"]
    ctx = _ctx(rec)
    waits = _waits([0.8 * cross] * 3, ctx["dur"])
    none = CP._stretch_cost(waits, (), ctx)[0]
    CP._choose_echoes(waits, ctx)
    chosen = tuple(i for i, w in enumerate(waits) if w["starts"])
    assert len(chosen) == 1
    cost, ws, refocused = CP._stretch_cost(waits, chosen, ctx)
    assert refocused and cost < none / 2


def test_a_stretch_gets_no_redundant_pairs():
    """Two waits past the crossover: the threshold rule echoes both, but one balanced pair already refocuses the stretch, so the
    second pair would add only its pulses' error."""
    rec = RC.load()
    cross = rec["idle"]["echo"]["crossover_us"]
    ctx = _ctx(rec)
    waits = _waits([2 * cross, 2 * cross], ctx["dur"])
    both = CP._stretch_cost(waits, (0, 1), ctx)[0]
    CP._choose_echoes(waits, ctx)
    chosen = tuple(i for i, w in enumerate(waits) if w["starts"])
    assert len(chosen) == 1 and CP._stretch_cost(waits, chosen, ctx)[0] < both


def test_carried_quanta_make_a_short_echo_pay():
    """A wait under the crossover is not worth an echo for a cold atom; with two added quanta carried in, the heat dephasing it would
    leave makes the echo pay (the crossover cannot see the quanta, L3 can)."""
    rec = RC.load()
    wait = lambda: _waits([0.8 * rec["idle"]["echo"]["crossover_us"]], NZ.pulse_entry("rx", [math.pi], rec)["duration_us"])
    cold, hot = wait(), wait()
    CP._choose_echoes(cold, _ctx(rec, heat=CP._Quanta([(-1.0, 0.0)])))
    CP._choose_echoes(hot, _ctx(rec, heat=CP._Quanta([(-1.0, 2.0)])))
    assert cold[0]["starts"] is None and hot[0]["starts"] is not None


def _five(t2star=None):
    from oraql.lab import pipeline as P
    from oraql.logical import registry as R
    rec = RC.load() if t2star is None else T.build_record(params=ph.load(ph.DEFAULT).replace(t2star_ground_us=t2star),
                                                          generated_at="test")[0]
    return lambda **kw: P.memory_experiment(R.REGISTRY["five_qubit"](flags=False), 3, "z", rec, physical=ph.to_document(
        params=ph.load(ph.DEFAULT).replace(**({} if t2star is None else {"t2star_ground_us": t2star}))), **kw)["native_program"]


def _stretch_error(prog):
    """{(atom, start of the stretch's first op): what the stretch's idles, moves and echo pulses carry on that atom}."""
    out = {}
    for a, st in CP._stretches(prog["ops"], prog["n_atoms"]):
        err = sum(sum(c["p"]) for o in st if o["name"] in ("idle", "move") or CP._is_echo(o) for c in o["noise"] if c["targets"] == [a])
        out[a, min(o["start_us"] for o in st), max(o["start_us"] + o["duration_us"] for o in st)] = err
    return out


@pytest.mark.parametrize("t2star", [None, 20000.0])
def test_the_choice_is_charged_what_it_minimised(monkeypatch, t2star):
    """On [[5,1,3]] (3 rounds), the cost `_choose_echoes` minimised is what the compiler then charges: per stretch, the change from
    the threshold rule's choice (the program's `echo_min_us` at the record's crossover) to the chosen one is the change in the
    channels the stretch carries, and the choice never costs more. At T2* = 20 ms the threshold rule leaves stretches of short waits
    unechoed (design/paper2/assumed_sensitivity.json); the choice echoes them."""
    build = _five(t2star)
    seen, choose = [], CP._choose_echoes

    def spy(waits, ctx):
        start = tuple(i for i, w in enumerate(waits) if w["starts"])
        choose(waits, ctx)
        end = tuple(i for i, w in enumerate(waits) if w["starts"])
        seen.append((ctx["atom"], waits[0]["span"][0], CP._stretch_cost(waits, start, ctx)[0], CP._stretch_cost(waits, end, ctx)[0],
                     len(start), len(end), ctx["charged"]))
    monkeypatch.setattr(CP, "_choose_echoes", spy)
    chosen = build()
    monkeypatch.setattr(CP, "_choose_echoes", choose)
    assert chosen["echo"]["rule"] == "stretch"
    threshold = build(echo_min_us=chosen["echo"]["min_us"])
    e0, e1 = _stretch_error(threshold), _stretch_error(chosen)
    assert e0.keys() == e1.keys()
    changed = 0
    for a, t, c0, c1, n0, n1, charged in seen:
        assert c1 <= c0 + 1e-15
        if not charged:                                    # before the atom's first gate: no stretch of `_stretches`
            continue
        key = next(k for k in e0 if k[0] == a and k[1] - 1e-6 <= t <= k[2] + 1e-6)
        assert e1[key] - e0[key] == pytest.approx(c1 - c0, rel=1e-6, abs=1e-12)
        changed += n0 != n1
    assert changed > 0
    pulses = lambda prog: sum(1 for o in prog["ops"] if CP._is_echo(o))
    if t2star:
        assert pulses(chosen) > pulses(threshold)          # the short waits of long stretches now get an echo
    else:
        assert pulses(chosen) < pulses(threshold)          # redundant pairs dropped
    assert CP.check_native_program(chosen) == []


def test_a_pulse_costs_its_error_in_either_leakage_mode():
    """With leakage tracked the pulse's departure is a `leak` channel, whose second entry (how a leaked atom reads) is no error: the
    pulse costs the same as with leakage counted as loss, so a long wait is still echoed."""
    rec = RC.load()
    cost = {lk: sum(CP._error(c) for c in NZ.noise_for("rx", [0], rec, corr_loss=True, leakage=lk, params=[math.pi]))
            for lk in ("as_loss", "track")}
    assert cost["track"] == pytest.approx(cost["as_loss"], rel=1e-9) and cost["as_loss"] < 1e-3
    build = _five()
    echoes = {lk: sum(1 for o in build(leakage=lk)["ops"] if CP._is_echo(o)) for lk in ("as_loss", "track")}
    assert echoes["track"] == echoes["as_loss"] > 100
