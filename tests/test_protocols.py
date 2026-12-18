# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The CZ protocol's target phase and its choice from L1 (bug-fix plan 2026-11, items 5 and 7): no profile id and no
literal pi in the twirl decide which gate a record names."""
import copy
import math

import numpy as np
import pytest

from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.physical import physical as ph
from oraql.pulse import honest as H
from oraql.pulse import twirl as T


class _HalfPhase(T.PiecewiseProtocol):
    target_cphase = math.pi / 2


HALF = _HalfPhase("two_pulse_labelled_c_half_pi", T.TIME_OPTIMAL_TWO_PULSE._s)


@pytest.mark.parametrize("pid", list(ph.PROFILES))
def test_reduced_noiseless_model_matches_the_full_simulation(pid):
    pr = ph.load(pid)
    proto = T.PROTOCOLS[T.default_protocol(pr)]
    _, ex0 = T.cz_record(proto, noise=False, params=pr)
    omega, V = T.rates_omega_v(pr)
    inf, cphase = T._noiseless(tuple(map(tuple, proto.segments(omega))), V, T.CZ_PHASE)
    assert inf == pytest.approx(1 - ex0["F_avg"], rel=0.02, abs=1e-12)
    assert cphase % (2 * math.pi) == pytest.approx(ex0["conditional_phase"] % (2 * math.pi), abs=1e-9)


def test_default_protocol_follows_v_over_omega_not_the_profile_id():
    cs = ph.from_document(dict(ph.to_document(params="cs133_radnaev2024"), profile_id="lab_cs"))      # a lab's copy of the Cs profile
    assert T.default_protocol(cs) == T.SINUSOID_CS133.name
    assert T.default_protocol(ph.load()) == T.TIME_OPTIMAL_TWO_PULSE.name
    weak = ph.load().replace(c6_ghz_um6=ph.get("c6_ghz_um6") * 1e-9)         # V/Omega near 1e-7: no listed pulse is a CZ
    with pytest.raises(ValueError, match="no default CZ protocol"):
        T.default_protocol(weak)


def test_a_pulse_that_misses_its_gate_without_noise_is_noted_in_the_record():
    cs = ph.load("cs133_radnaev2024")
    rec, ex = T.build_record(T.TIME_OPTIMAL_TWO_PULSE.name, params=cs, generated_at="test")          # V >> Omega pulse at V/Omega = 3.4
    note = next(a for a in rec["approximations"] if "even without noise" in a["note"])
    assert note["kind"] == "coherent_error" and note["bound"] == pytest.approx(T.noiseless_infidelity(T.TIME_OPTIMAL_TWO_PULSE, cs))
    assert 1 - ex["F_avg"] > note["bound"]                                        # the miss is counted as error
    assert not any("even without noise" in a["note"] for a in RC.load()["approximations"])
    assert T.noiseless_infidelity(HALF) > 0.3 > T.noiseless_infidelity(T.TIME_OPTIMAL_TWO_PULSE)    # a CZ pulse against C(pi/2)
    mis = T.Miscalibrated(T.TIME_OPTIMAL_TWO_PULSE, phase_rad=0.15)
    assert mis.noiseless_tol == math.inf and mis.target_cphase == T.CZ_PHASE    # off on purpose: no note


def test_ideal_gates_are_built_from_the_target():
    th, phi = 0.3, math.pi / 2
    assert np.allclose(T.cz_ideal(th, phi), np.diag(np.exp(1j * np.array([0, th, th, 2 * th + phi]))))
    assert np.allclose(T.cz_ideal(th), np.diag([1, np.exp(1j * th), np.exp(1j * th), -np.exp(2j * th)]))
    assert np.allclose(H.cz_unitary(phi), np.diag([1, 1, 1, 1j]))
    assert not np.allclose(H.cz_status(phi), H.cz_status())


def test_the_record_carries_the_target_and_l3_lowers_only_a_cz():
    rec = RC.load()
    assert next(p for p in rec["primitives"] if p["primitive"] == "cz")["target_cphase_rad"] == T.CZ_PHASE
    other = copy.deepcopy(rec)
    next(p for p in other["primitives"] if p["primitive"] == "cz")["target_cphase_rad"] = math.pi / 2
    doc = {"dialect": "stim", "n_qubits": 2, "statements": [{"kind": "gate", "name": "cz", "targets": [0, 1]}]}
    CP.compile_program(doc, rec, CP.Layout(2, slm=[0]))
    with pytest.raises(ValueError, match="not pi"):
        CP.compile_program(doc, other, CP.Layout(2, slm=[0]))
