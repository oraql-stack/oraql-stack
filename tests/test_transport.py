# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The motional quanta of a move (oraql.contracts.transport) and how L3, the lab's checks and full_dm charge them."""
import math

import numpy as np
import pytest

from oraql.contracts import transport as TP
from oraql.lab import operations as O
from oraql.native import feasibility as F
from oraql.native import noise as NZ
from oraql.physical import physical as ph

RB, CS = 86.909180527, 132.905451961


def numeric_quanta(d_um, t_us, f_khz, mass_amu, n=200_001):
    """The forced oscillator by direct quadrature of A = int a(t) e^{i w t} dt, for the sine-acceleration profile."""
    t = np.linspace(0.0, t_us * 1e-6, n)
    a = 2 * math.pi * d_um * 1e-6 / (t_us * 1e-6) ** 2 * np.sin(2 * math.pi * t / (t_us * 1e-6))
    w = 2 * math.pi * f_khz * 1e3
    A = np.trapezoid(a * np.exp(1j * w * t), t)
    return mass_amu * TP.AMU * abs(A) ** 2 / (2 * TP.HBAR * w)


@pytest.mark.parametrize("d, t, f, m", [(60.0, 414.2, 104.2, RB), (80.0, 200.0, 60.9, CS), (2.0, 75.6, 20.0, RB), (10.0, 169.0, 50.0, CS)])
def test_closed_form_is_the_forced_oscillator(d, t, f, m):
    assert TP.added_quanta(d, t, f, m) == pytest.approx(numeric_quanta(d, t, f, m), rel=1e-5)


def test_resonance_and_limits():
    t = 1e3 / 60.9                                    # one trap period: the profile drives the trap at resonance
    near = TP.added_quanta(10.0, t * (1 + 1e-6), 60.9, CS)
    assert TP.added_quanta(10.0, t, 60.9, CS) == pytest.approx(near, rel=1e-4)
    assert TP.added_quanta(0.0, 100.0, 60.9, CS) == 0.0 and TP.added_quanta(10.0, 0.0, 60.9, CS) == 0.0
    slow, fast = TP.added_quanta(20.0, 400.0, 104.2, RB), TP.added_quanta(20.0, 20.0, 104.2, RB)
    assert slow < 1e-3 < fast                         # a move slow against the trap period adds little


def test_heating_pz_is_for_records_before_08():
    tr = dict(trap_freq_khz=60.9, atom_mass_amu=CS, heating_kappa=2e-3)
    assert TP.heating_pz(80.0, 200.0, tr) == pytest.approx(2e-3 * TP.added_quanta(80.0, 200.0, 60.9, CS))
    assert TP.heating_pz(80.0, 200.0, None) == 0.0 == TP.heating_pz(80.0, 200.0, dict(trap_freq_khz=60.9, atom_mass_amu=CS))


@pytest.mark.parametrize("profile", O.PROFILES)
def test_record_carries_the_trap_and_compiled_moves_charge_their_wait(profile):
    pr = ph.load(profile)
    ctx = O.context(pr)
    rec = ctx["record"]
    assert NZ.primitives(rec)["move"]["transport"] == dict(trap_freq_khz=pr.get("trap_freq_radial_khz"), atom_mass_amu=pr.get("atom_mass_amu"))
    assert rec["idle"]["thermal"] == dict(shift_rad_us_per_quantum=ph.trap_shift_rad_us(pr), cold_quanta=ph.cold_quanta(pr))
    prog = O.compile_text(O.CZ_TEXT, 2, [0], rec, ctx["doc"], move_timing="fixed")["native_program"]
    for o in prog["ops"]:
        if o["name"] == "move":                           # the wait alone: its quanta act on the stretch (tests/test_echo.py)
            assert o["noise"][0]["p"] == NZ.idle_pauli1(o["duration_us"], rec, o["echoed"])
            assert O.expected_noise(o, rec, "as_loss")[0]["p"] == o["noise"][0]["p"]


def test_heating_tally_adds_each_moves_motion():
    ops = [dict(op_id=0, name="move", targets=[0], start_us=0.0, duration_us=100.0, params=[10.0, 0.0], segment=[1, 2]),
           dict(op_id=1, name="move", targets=[0], start_us=100.0, duration_us=100.0, params=[0.0, 5.0], segment=[2, 2])]
    plain = F.heating({"ops": ops}, 0.1)
    moved = F.heating({"ops": ops}, 0.1, motion=lambda o: 0.01)
    assert plain["final_nbar"][0] == pytest.approx(0.1) and plain["moves_per_atom"][0] == 1
    assert moved["final_nbar"][0] == pytest.approx(0.12) and moved["moves_per_atom"][0] == 1
