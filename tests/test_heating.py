# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Heating fed forward to the CZ (CalibrationRecord 0.6, NativeProgram 1.2): an atom's moves add motional quanta until a reset
recools it, and a hotter atom's wider Doppler shift raises the CZ's error. L1 gives the width, L2 the record's slope, L3 the
count per CZ and the charge; full_dm's exact mode simulates the pulse at the quanta."""
import copy
import math

import numpy as np
import pytest
import stim

from oraql.circuit import stim_doc as SD
from oraql.contracts import transport as TP
from oraql.lab import operations as O
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

KB, H = 1.380649e-23, 6.62607015e-34
QUICK = dict(n_gh=3, n_gh_amp=1)              # a coarse quadrature: these tests compare maps with each other, not with numbers


def test_doppler_width_grows_with_the_quanta_along_k():
    pr = ph.load("cs133_radnaev2024")
    g = pr.get
    s0, s2 = ph.doppler_sigma_rad_us(pr), ph.doppler_sigma_rad_us(pr, 2.0)
    kT = KB * g("atom_temperature_uk") * 1e-6
    assert (s2 / s0) ** 2 == pytest.approx(1 + g("move_k_share") * 2.0 * H * g("trap_freq_radial_khz") * 1e3 / kT, rel=1e-12)
    assert ph.doppler_sigma_rad_us(pr.replace(move_k_share=0.0), 5.0) == s0     # motion across k_eff is no Doppler shift


def test_mirror_order_exchanges_the_qubits():
    names = ["IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ"]
    assert [names[k] for k in TP.MIRROR] == [n[::-1] for n in names]
    heat = dict(pauli2_per_quantum=[float(k) for k in range(15)], step_quanta=1.0, range_quanta=5.0)
    assert TP.cz_heating_pauli2(heat, 2.0, 0.0) == [2.0 * k for k in range(15)]
    assert TP.cz_heating_pauli2(heat, 0.0, 1.0) == [float(TP.MIRROR[k]) for k in range(15)]
    assert TP.cz_heating_pauli2(None, 3.0, 3.0) == [0.0] * 15


@pytest.mark.parametrize("profile", ["rb87_evered2023", "cs133_radnaev2024"])
def test_heated_pulse_mirrors_and_equals_a_hotter_pair(profile):
    pr = ph.load(profile)
    g = pr.get
    p = lambda **kw: np.array(T.cz_record(params=pr, **QUICK, **kw)[0]["pauli2"]["p"])
    cold, a, b, both = p(), p(added_quanta=(1.0, 0.0)), p(added_quanta=(0.0, 1.0)), p(added_quanta=(2.0, 2.0))
    assert np.abs((a - cold)[TP.MIRROR] - (b - cold)).max() < 1e-12 * cold.sum()       # heating the other atom: the mirror
    assert (a - cold)[11] > 0.5 * (a - cold).sum()                                       # mostly Z on the heated atom (ZI)
    # both atoms equally hot is the cold pair at a higher temperature, with the laser part of T2* kept (Cs: no laser part)
    if ph.detuning_noise(pr)["common"] == 0:
        hot = pr.replace(atom_temperature_uk=g("atom_temperature_uk") + g("move_k_share") * 2.0 * H * g("trap_freq_radial_khz") * 1e3 / KB * 1e6)
        assert both == pytest.approx(np.array(T.cz_record(params=hot, **QUICK)[0]["pauli2"]["p"]), rel=1e-6)
    assert (both - cold).sum() == pytest.approx(2 * ((a - cold) + (b - cold)).sum(), rel=1e-3)   # linear in the quanta


def test_record_slope_is_the_finite_difference():
    pr = ph.load("cs133_radnaev2024")
    rec = T.build_record(params=pr, generated_at="test")[0]
    heat = NZ.primitives(rec)["cz"]["heating"]
    cold = np.array(T.cz_record(params=pr)[0]["pauli2"]["p"])              # the Doppler slope is at the gate spacing (the record's entry is averaged over it)
    hot = np.array(T.cz_record(params=pr, added_quanta=(heat["step_quanta"], 0.0))[0]["pauli2"]["p"])
    assert heat["pauli2_per_quantum"] == pytest.approx(list((hot - cold) / heat["step_quanta"]), rel=1e-12, abs=1e-18)
    assert heat["range_quanta"] == T.HEAT_RANGE_QUANTA
    common = T.build_record(params=pr, generated_at="test", doppler="common")[0]
    assert "heating" not in NZ.primitives(common)["cz"]                                 # one detuning for both: no per-atom width


# ------------------------------------------------------------------ L3: the count and the charge
LAYERS = "R 0 1 2 3\nTICK\n" + "CZ 0 1 2 3\nTICK\nCZ 1 2 0 3\nTICK\n" * 3 + "M 0 1 2 3"
WITH_RESET = "R 0 1 2 3\nTICK\nCZ 0 1 2 3\nTICK\nCZ 1 2 0 3\nTICK\nR 0 1 2 3\nTICK\nCZ 0 1 2 3\nTICK\nM 0 1 2 3"


@pytest.fixture(scope="module")
def cs():
    pr = ph.load("cs133_radnaev2024")
    return pr, T.build_record(params=pr, generated_at="test")[0], ph.to_document(params=pr)


def _prog(text, rec, doc, **kw):
    return CP.compile_program(SD.to_document(stim.Circuit(text)), rec, CP.Layout(4, slm=[], physical=doc), physical=doc, **kw)["native_program"]


def test_quanta_accumulate_until_a_reset_recools(cs):
    pr, rec, doc = cs
    prog = _prog(LAYERS, rec, doc)
    cz = sorted((o for o in prog["ops"] if o["name"] == "cz"), key=lambda o: o["start_us"])
    worst = [max(o["added_quanta"]) for o in cz]
    assert worst[-1] > worst[1] > 0.0 and worst[-1] > 0.5                  # six CZ layers, no reset: the atoms keep heating
    recount = O.recount_quanta(prog, pr)
    assert sorted(recount) == sorted(o["op_id"] for o in cz)
    assert all(recount[o["op_id"]] == pytest.approx(o["added_quanta"], rel=1e-12) for o in cz)
    for o in cz:                                                            # the charge: the cold CZ plus the slope per atom
        ch = next(c for c in o["noise"] if c["kind"] == "pauli2")
        cold = NZ.primitives(rec)["cz"]["pauli2"]["p"]
        assert ch["p"] == pytest.approx([c + d for c, d in zip(cold, NZ.cz_heating(o["added_quanta"], rec))], rel=1e-12)
        assert ch["origin"].endswith("+heating")
    reset = _prog(WITH_RESET, rec, doc)
    after = [o for o in reset["ops"] if o["name"] == "cz"][-2:]             # the layer after the reset starts again from the moves into it
    assert max(max(o["added_quanta"]) for o in after) < 0.25
    hot_doc = ph.to_document(params=pr.replace(reset_recools_motion=0.0))   # an L3 flag: the record's channels do not read it
    keep = _prog(WITH_RESET, dict(rec, physical_ref=CP.sha(hot_doc)), hot_doc)
    assert max(max(o["added_quanta"]) for o in keep["ops"] if o["name"] == "cz") > 0.35


def test_range_warning_and_older_record(cs):
    pr, rec, doc = cs
    narrow = copy.deepcopy(rec)
    NZ.primitives(narrow)["cz"]["heating"]["range_quanta"] = 0.2
    assert "L3-CZ-HEATING-RANGE" in [d["code"] for d in _prog(LAYERS, narrow, doc)["diagnostics"]]
    assert "L3-CZ-HEATING-RANGE" not in [d["code"] for d in _prog(LAYERS, rec, doc)["diagnostics"]]
    old = copy.deepcopy(rec)
    del NZ.primitives(old)["cz"]["heating"]                                 # a record before schema 0.6: the CZ as before
    for o in _prog(LAYERS, old, doc)["ops"]:
        if o["name"] == "cz":
            assert "added_quanta" not in o
            assert next(c for c in o["noise"] if c["kind"] == "pauli2")["p"] == NZ.primitives(old)["cz"]["pauli2"]["p"]


@pytest.mark.slow
def test_full_dm_simulates_the_cz_at_its_quanta():
    from oraql.lab import full_dm as FD
    pr = ph.load("cs133_radnaev2024")
    cold = FD.lindblad_cz(params=pr)
    hot = FD.lindblad_cz(params=pr, added_quanta=(5.0, 0.0))
    sup = lambda K: sum(np.kron(k.conj(), k) for k in K)
    assert np.abs(sup(hot) - sup(cold)).max() > 1e-6
    assert math.isclose(np.trace(sup(hot)).real, np.trace(sup(cold)).real, rel_tol=1e-3)
