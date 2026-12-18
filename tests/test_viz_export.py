# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The viewer export (scripts.export_viz_data). The exported files against their sources: L3's channels and B's PPVM calls
against the record and the programs, L2's bars against the record, L4's diagram against the program it lowers. The L3 to
L4 checks were first run by the physics audit of 2026-11-02."""
import json
import math
import re
from collections import defaultdict

import pytest
import stim

from oraql.contracts import transport as TP
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import EXAMPLES
from oraql.physical import physical as ph
from scripts import export_viz_data as E

PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()


def data(name: str) -> dict:
    return json.loads((E.OUT / f"{name}.json").read_text())


def close(a: list, b: list, rel: float, abs_: float = 1e-13) -> bool:
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=rel, abs_tol=abs_) for x, y in zip(a, b))


@pytest.fixture(scope="module")
def rec() -> dict:
    return RC.load()


def test_check_tolerates_platform_noise_but_not_real_changes():
    a = {"x": [1.0, 2.5e-9, {"y": "s"}], "n": 3}
    assert E.differs(a, {"x": [1.0000000001, 2.5e-9 + 5e-10, {"y": "s"}], "n": 3}) is None     # last-digit noise
    assert "/x[0]" in E.differs(a, {"x": [1.001, 2.5e-9, {"y": "s"}], "n": 3})                # a real change
    assert "keys differ" in E.differs(a, {"x": a["x"]})
    assert E.differs({"a": True}, {"a": 1}) is not None                                       # bool is not a number here


def test_export_refuses_a_profile_it_does_not_use(monkeypatch, rec):
    # every number is the default profile's: the packaged record is built from it
    assert rec["physical_ref"] == ph.doc_hash(ph.to_document())[:16]
    assert E.PROFILE == ph.DEFAULT
    other = next(p for p in ph.PROFILES if p != ph.DEFAULT)
    monkeypatch.setattr(E, "PROFILE", other)
    with pytest.raises(SystemExit, match="per-profile export is not written yet"):
        E.build()


def expected_l3(op: dict, params: list | None, rec: dict, quanta: list | None = None) -> tuple[float, dict]:
    """(duration, {(kind, targets): p}) of one op from the record, by hand (not oraql.native.noise)."""
    prim = {p["primitive"]: p for p in rec["primitives"]}
    n, tg = op["name"], op["targets"]

    def idle_p(t, echoed):                   # T1 and T2 (echoed) or the Gaussian free decay T2* (not), twirled
        idle = rec["idle"]
        g = 1 - math.exp(-t / idle["t1_us"])
        coh = math.exp(-t / idle["t2_us"]) if echoed else math.exp(-(t / idle["t2star_us"]) ** 2)
        return [g / 4, g / 4, (1 - coh) / 2 - g / 4 if echoed else max((1 - coh) / 2 - g / 4, 0.0)]
    if n == "move":                          # the idle over the move, echoed or not
        e, t = prim["move"], op["duration_us"]
        motion = [0.0, 0.0, TP.heating_pz(math.hypot(*params[:2]), t, e.get("transport"))]   # every leg's own motion (0.5)
        idle = [a + m for a, m in zip(idle_p(t, op["echoed"]), motion)]
        seg = op.get("segment")
        if seg and seg[0] < seg[1]:          # a routed leg before the last: the idle and motion only (NativeProgram 1.1)
            return t, {("pauli1", (tg[0],)): idle}
        return t, {("pauli1", (tg[0],)): idle, ("loss", (tg[0],)): [e["p_loss"][0]]}
    if n in ("rx", "ry", "r", "global_r", "rz", "reset"):
        e = prim[n]
        f = abs(params[0]) / e["angle_rad"] if params and "angle_rad" in e else 1.0      # rotations scale with their angle
        return e["duration_us"] * f, {k: v for a in tg for k, v in (
            (("pauli1", (a,)), [e["pauli1"][x] * f for x in ("px", "py", "pz")]), (("loss", (a,)), [e["p_loss"][0] * f]))}
    if n == "cz":
        e = prim["cz"]
        p = e["pauli2"]["p"]
        if quanta and e.get("heating"):          # the heat the atoms carry in: the slope on the first, its mirror on the second (0.6)
            for part in ("pauli2_per_quantum", "position_pauli2_per_quantum"):   # Doppler, and the position spread (0.7)
                s = e["heating"].get(part)
                if s:
                    p = [x + quanta[0] * s[k] + quanta[1] * s[TP.MIRROR[k]] for k, x in enumerate(p)]
        return e["duration_us"], {("pauli2", tuple(tg)): p, ("correlated_loss", tuple(tg)): e["p_loss_corr"]}
    if n == "measure":
        ro = rec["readout"]
        return ro["duration_us"], {k: v for a in tg for k, v in (
            (("loss", (a,)), [ro["p_loss_readout"]]), (("readout_flip", (a,)), [ro["p_flip_0to1"], ro["p_flip_1to0"]]))}
    if n == "idle":
        idle, t = rec["idle"], op["duration_us"]
        return t, {("pauli1", (tg[0],)): idle_p(t, op["echoed"]), ("loss", (tg[0],)): [1 - math.exp(-idle["loss_rate_per_us"] * t)]}
    raise KeyError(n)


def test_l3_channels_are_the_record_op_by_op(rec):
    l3 = data("l3")
    program = {o["op_id"]: o for o in E.example("native_program")["ops"]}
    p_imaging = ph.get("local_imaging_dephasing")
    assert len(l3["ops"]) == len(program)
    for op in l3["ops"]:
        dur, want = expected_l3(op, program[op["op_id"]].get("params"), rec, program[op["op_id"]].get("added_quanta"))
        assert op["duration_us"] == pytest.approx(dur, rel=1e-7), op["op_id"]
        got = defaultdict(list)
        for c in op["noise"]:
            got[(c["kind"], tuple(c["targets"]))].append(c["p"])
        for key, p in want.items():
            assert got[key] and close(got[key].pop(0), p, rel=1e-7), (op["op_id"], key, p)
        # the only channels beyond the op's own: imaging dephasing, Z on an idle atom while others are read out (04 section 3), and the
        # detuning of a stretch, static and from heat (tests/test_echo.py checks its size), Z on the stretch's last idle, echo pulse or move
        static = [c for c in op["noise"] if c["origin"] in ("detuning:static", "detuning:heat")]
        for c in static:
            assert op["name"] in ("idle", "rx", "move") and c["targets"] == op["targets"] and c["p"][0] == c["p"][1] == 0 < c["p"][2] < 0.5
            got[("pauli1", tuple(c["targets"]))].remove(c["p"])
        for (kind, targets), ps in got.items():
            for p in ps:
                assert op["name"] == "idle" and kind == "pauli1" and list(targets) == op["targets"], (op["op_id"], kind, targets)
                assert p[0] == p[1] == 0 and 0 < p[2] <= p_imaging * (1 + 1e-9), (op["op_id"], p)


def test_l3_every_atom_is_busy_from_start_to_end():
    l3 = data("l3")
    tol = 1e-3       # the export keeps 8 significant digits, so slivers below 1e-3 us at ~1e4 us are rounding
    for a in range(l3["n_atoms"]):
        t = 0.0
        for start, end in sorted((o["start_us"], o["start_us"] + o["duration_us"]) for o in l3["ops"] if a in o["targets"] and o["duration_us"] > 0):
            assert abs(start - t) <= tol, f"atom {a}: {'gap' if start > t else 'overlap'} at {min(start, t)} us"
            t = end
        assert l3["total_duration_us"] - t <= tol, f"atom {a} idle without an op from {t} us"


NUM = r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?"


def shown_channels(steps: list[str]) -> list[tuple[str, list, list]]:
    """(kind, targets, p) of the noise calls among one op's printed PPVM calls (export_viz_data._step_text)."""
    out = []
    for st in steps:
        fn, body = re.match(r"(\w+)\((.*)\)$", st).groups()
        nums = [float(x) for x in re.findall(NUM, body)]
        kind, arity = {"pauli_error": ("pauli1", 1), "two_qubit_pauli_error": ("pauli2", 2), "loss_channel": ("loss", 1),
                       "correlated_loss_channel": ("correlated_loss", 2), "x_error": ("readout_flip", 1)}.get(fn, (None, 0))
        if kind:
            out.append((kind, [int(x) for x in nums[:arity]], nums[arity:]))
    return out


def test_backend_calls_carry_their_ops_channels():
    b = data("b")
    program = json.loads((EXAMPLES / "ghz_native_program.json").read_text())
    ops = sorted(program["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    assert b["meta"]["calibration_ref"] == program["calibration_ref"] and "program_ref" not in b["meta"]
    assert [o["op_id"] for o in b["ops"]] == [o["op_id"] for o in ops]
    for L in b["lowerings"]:
        if "refused" in L:
            continue
        dropped, matched = set(), 0
        for op, steps in zip(ops, L["per_op"], strict=True):
            shown = shown_channels(steps)
            for c in op["noise"]:
                m = [p for kind, tg, p in shown if kind == c["kind"] and tg == c["targets"]]
                if m and c["kind"] == "readout_flip" and len(set(c["p"])) == 1:
                    m = [m[0] * 2]                          # equal directions are lowered as one x_error
                if m:
                    shown.remove(next(x for x in shown if x[0] == c["kind"] and x[1] == c["targets"]))     # an op can carry two of one kind
                    assert close(m[0], c["p"], rel=1e-3, abs_=1e-12), (L["backend"], L["emit_mode"], op["op_id"], c)   # printed to 4 digits
                    matched += 1
                elif any(c["p"]):
                    dropped.add(c["kind"])
        assert matched
        # a backend drops a channel only where its diagnostics say so: stim text has no loss (PPVM-STIM-NO-LOSS)
        codes = {d["code"] for d in L["diagnostics"]}
        assert dropped <= ({"loss", "correlated_loss"} if "PPVM-STIM-NO-LOSS" in codes else set()), (L["backend"], L["emit_mode"], dropped)


def test_l2_bars_are_the_record(rec):
    l2 = data("l2")
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    assert l2["pauli2_order"] == PAULI2
    assert close(l2["cz_pauli2"], cz["pauli2"]["p"], rel=1e-7)
    for k in ("primitives", "readout", "idle"):
        assert E.differs(E.rounded(rec[k]), l2[k]) is None, k
    assert l2["meta"]["physical_ref"] == rec["physical_ref"]


def test_l4_diagram_is_the_program_it_lowers():
    l4 = data("l4")
    doc = E.example("program_document")
    assert l4["stim_text"] == doc["text"] and l4["meta"]["circuit_ref"] == CP.sha(doc)
    circuit = stim.Circuit(l4["stim_text"])
    assert len(l4["lowered"]) == len(doc["statements"]) == l4["meta"]["n_statements"]
    assert len(circuit.flattened()) == sum(st["kind"] != "annotation" for st in doc["statements"])   # round annotations are not Stim
    assert l4["timeline_svg"] == str(circuit.diagram("timeline-svg"))
    assert l4["detslice_svg"] == str(circuit.diagram("detslice-svg"))
    assert l4["meta"]["rounds"] == E.example("logical_lowering")["blocks"][0]["rounds"]
