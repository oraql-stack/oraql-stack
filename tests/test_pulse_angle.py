# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""A one-qubit rotation lasts and errs in proportion to its angle (bug-fix plan 2026-11, item 10): the record's pulse entries are the
pi/2 pulse (`angle_rad`), `oraql.contracts.rotation` scales them, L3 schedules and charges each op at its own angle, and the scaled
entry agrees with the exact pulse that L2 simulates at L1's Rabi frequency."""
import math

import pytest
import stim

from oraql.circuit import stim_doc
from oraql.contracts import rotation as ROT
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

KEYS = ("px", "py", "pz")


@pytest.mark.parametrize("prim", ["rx", "ry", "global_r"])
def test_the_scaled_entry_is_the_exact_pulse_at_its_angle(prim):
    pr = ph.load()
    ref = T.single_record(prim, params=pr)[0]
    assert ref["angle_rad"] == pytest.approx(math.pi / 2) and ref["duration_us"] == T.pulse_duration_us(prim, pr)
    for theta in (-math.pi / 2, math.pi):
        exact = T.single_record(prim, theta=theta, params=pr)[0]
        scaled = ROT.at_angle(ref, theta)
        assert scaled["duration_us"] == pytest.approx(exact["duration_us"], rel=1e-12)      # L1's Rabi frequency
        assert scaled["p_loss"][0] == pytest.approx(exact["p_loss"][0], rel=1e-3)          # Raman scattering is a rate
        assert sum(scaled["pauli1"].values()) == pytest.approx(sum(exact["pauli1"].values()), rel=1e-2)
        for k in KEYS:
            assert scaled["pauli1"][k] == pytest.approx(exact["pauli1"][k], rel=2e-2, abs=1e-8)


def test_the_rule_defaults_to_pi_over_2_and_refuses_a_non_probability():
    entry = {"primitive": "rx", "duration_us": 5.0, "pauli1": {"px": 0.1, "py": 0.1, "pz": 0.1}, "p_loss": [0.01]}
    assert ROT.angle_factor(entry, math.pi) == pytest.approx(2.0)                         # a record before schema 0.3
    assert ROT.at_angle(entry, -math.pi / 2)["pauli1"] == entry["pauli1"]
    with pytest.raises(ValueError, match="rx"):
        ROT.at_angle(entry, 4 * math.pi)


def test_l3_schedules_and_charges_each_rotation_at_its_angle():
    rec = RC.load()
    doc = stim_doc.to_document(stim.Circuit("R 0\nTICK\nX 0\nTICK\nH 0\nTICK\nM 0"))
    ops = CP.compile_program(doc, rec, CP.Layout(1, slm=[0]))["native_program"]["ops"]
    ref = NZ.primitives(rec)["rx"], NZ.primitives(rec)["ry"]
    x = next(o for o in ops if o["name"] == "rx")
    h = next(o for o in ops if o["name"] == "ry")
    assert x["params"] == [math.pi] and x["duration_us"] == pytest.approx(2 * ref[0]["duration_us"])
    assert x["noise"][0]["p"] == pytest.approx([2 * ref[0]["pauli1"][k] for k in KEYS])
    assert x["noise"][1]["p"][0] == pytest.approx(2 * ref[0]["p_loss"][0])                # leakage="as_loss": all of p_loss
    assert h["duration_us"] == pytest.approx(ref[1]["duration_us"]) and h["noise"][0]["p"] == pytest.approx([ref[1]["pauli1"][k] for k in KEYS])
    assert CP.check_native_program(CP.compile_program(doc, rec, CP.Layout(1, slm=[0]))["native_program"]) == []


def test_echo_pulses_are_pi_rotations():
    rec = RC.load()
    doc = stim_doc.to_document(stim.Circuit("R 0 1\nTICK\nH 0\nTICK\nCZ 0 1\nTICK\nH 0\nTICK\nM 0 1"))
    doc["echo_min_us"] = 100.0                       # the circuit layer's crossover: its waits of about 195 us are echoed
    prog = CP.compile_program(doc, rec, CP.Layout(2, slm=[0]))["native_program"]
    echoes = [o for o in prog["ops"] if o["source_op"] == -1 and o["name"] == "rx"]
    pi = NZ.pulse_entry("rx", [math.pi], rec)
    assert echoes and all(o["duration_us"] == pytest.approx(pi["duration_us"]) for o in echoes)
    assert all(o["noise"][0]["p"] == pytest.approx([pi["pauli1"][k] for k in KEYS]) for o in echoes)
    assert CP.check_native_program(prog) == []
