# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Honest records (Setiawan et al., arXiv 2311.09305, Eqs. 13 and 14; `oraql.pulse.honest`, docs/honest_twirl.md): the record semantics the
fit uses are those of the density-matrix reference, the fit is honest for every pure input and closer than the paper's gain family,
recalibration is its own switch, and an honest record keeps the channel kinds PPVM lowers. The check over profiles is `scripts.check_honest`."""
import itertools

import numpy as np
import pytest

from oraql.backend import dm_reference as R
from oraql.contracts.schema import errors
from oraql.lab import sinter_ppvm as SP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import honest as H
from oraql.pulse import twirl as T

RNG = np.random.default_rng(3)


def _dm_map(n, channels):
    """Qubit columns of the density-matrix reference's map for a list of noise channels on n atoms (leakage levels on)."""
    M = np.zeros(((4 ** n) ** 2, 4 ** n), complex)
    for k, (a, b) in enumerate(itertools.product(range(2 ** n), repeat=2)):
        dm = R.DM(n, leakage=True)
        dm.rho[:] = 0
        ia, ib = np.unravel_index(a, (2,) * n), np.unravel_index(b, (2,) * n)
        dm.rho[tuple(ia) + tuple(ib)] = 1
        for ch in channels:
            R._noise(dm, ch)
        M[:, k] = dm.rho.reshape(-1)
    return M


def test_record_semantics_are_the_reference_s():
    p = RNG.dirichlet(np.ones(16)) * 0.05
    p[0] += 0.95
    cells = RNG.uniform(0, 3e-3, 8)
    alone = RNG.uniform(0, 2e-3, 2)
    shape = [0.0, 0.3, 1.0, 0.7, 0.1, 1.0]
    for sh in (None, shape):
        ch = [dict(kind="pauli2", targets=[0, 1], p=list(p[1:])),
              dict(kind="correlated_leak_loss", targets=[0, 1], p=list(cells) + list(alone) + [0.5] + ([] if sh is None else sh))]
        mine = H.qmap(lambda r: H.dep_pair(H.pauli_channel(r, p, 2), cells, sh), 2)
        assert np.allclose(mine, _dm_map(2, ch), atol=1e-12)
    q = [0.99, 0.004, 0.003, 0.003]
    mine = H.qmap(lambda r: H.dep_single(H.pauli_channel(r, q, 1), 3e-3, 1e-3), 1)
    ref = _dm_map(1, [dict(kind="pauli1", targets=[0], p=q[1:]), dict(kind="loss", targets=[0], p=[2e-3]), dict(kind="leak", targets=[0], p=[1e-3, 0.5])])
    assert np.allclose(mine, ref, atol=1e-12)


def test_lone_atom_semantics_are_the_reference_s():
    """A live atom whose partner is leaked: `p_lone_pauli`, then the alone departures (with and without the shape)."""
    alone, lone = [1.5e-3, 2e-3], [1e-3, 2e-4, 3e-3]
    for sh in (None, [0.0, 0.3, 1.0, 0.7, 0.1, 1.0]):
        ch = [dict(kind="correlated_leak_loss", targets=[0, 1], p=[0.0] * 8 + alone + [0.5] + ([] if sh is None else sh) + lone)]
        M = np.zeros((16, 4), complex)
        for k, (a, b) in enumerate(itertools.product(range(2), repeat=2)):
            dm = R.DM(2, leakage=True)
            dm.rho[:] = 0
            dm.rho[a, 3, b, 3] = 1                                   # atom 1 leaked
            for c in ch:
                R._noise(dm, c)
            M[:, k] = np.einsum("ikjk->ij", dm.rho).reshape(-1)
        mine = H.qmap(lambda r: H.dep_alone(r, *alone, sh, lone), 1)
        assert np.allclose(mine, M, atol=1e-12)


@pytest.mark.parametrize("t1,t2,t", [(100.0, 50.0, 10.0), (100.0, 150.0, 30.0), (6e7, 1e6, 1e5)])
def test_honest_idle_is_honest_where_the_twirl_is_not(t1, t2, t):
    ch = H.idle_channel(t, t1, t2)
    assert H.violation(ch, ch.p0, 1.0)[0] > 1e-6                       # the twirl claims |1> decays half as much as it does
    h = H.honest_idle(t, t1, t2)
    p = np.array([1 - h["px"] - h["py"] - h["pz"], h["px"], h["py"], h["pz"]])
    assert H.violation(ch, p, 1.0)[0] <= H.TOL
    assert NZ.idle_pauli1(t, {"honest": True, "idle": {"t1_us": t1, "t2_us": t2}}) == pytest.approx([h["px"], h["py"], h["pz"]])   # L3 reads it


def test_fit_is_honest_and_closer_than_the_gain_family():
    rec, ex = T.single_record("rx")
    ch = H.single_channel("rx", ex["S"], ex["U"], ex["eps"], rec, ph.load())
    tw = H.assess(ch, ch.p0, 1.0, n_test=300)
    f = H.fit(ch)
    hon = H.assess(ch, f["p"], f["lam"], n_test=300)
    g = H.gain_baseline(ch)
    gain = H.assess(ch, g["p"], 1.0, n_test=300)
    assert tw["dishonest"] > 0 and hon["dishonest"] == 0 and hon["max_violation"] <= H.TOL
    assert hon["mean_infidelity_to_actual"] < gain["mean_infidelity_to_actual"]


def test_recalibration_is_its_own_switch():
    proto = T.PROTOCOLS[T.default_protocol()]
    _, ex = T.cz_record(proto, recalibrate=True)
    assert ex["protocol_name"] != proto.name and "calibration" in ex
    pr = ph.load()
    om = 2 * np.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * np.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    S = T.seg_superop(T.Miscalibrated(proto, **{ex["calibration"]["knob"]: ex["calibration"]["offset"]}).segments(om), 2, V, params=pr)
    assert abs(H.conditional_phase_error(S)) < 1e-6
    assert abs(H.conditional_phase_error(T.seg_superop(proto.segments(om), 2, V, params=pr))) > 1e-3


def test_lab_options():
    assert {"honest", "recalibrate"} <= set(SP.PHYSICS_OPTIONS) <= set(SP.COMPILE_OPTIONS)
    with pytest.raises(ValueError, match="honest"):
        SP.task(compile={"honest": True}, scale=2.0, level="fast")
    with pytest.raises(ValueError, match="recalibrate"):
        SP.task(compile={"recalibrate": "yes"}, level="fast")


def structure(rec):
    return [(c["kind"], len(c["p"])) for c in NZ.noise_for("cz", [0, 1], rec, leakage="track")]


@pytest.mark.slow
def test_honest_record_is_valid_opt_in_and_lowers_the_same():
    plain = T.build_record(generated_at="test")[0]
    honest = T.build_record(generated_at="test", honest=True)[0]
    assert "honest" not in plain and honest["honest"] is True
    assert not errors(honest, "calibration_record.json")
    assert structure(honest) == structure(plain)
    assert honest["cz_protocol"] == plain["cz_protocol"]                 # honesty does not recalibrate
    ro = honest["readout"]
    m = NZ.noise_for("measure", [0], honest)[1]["p"][0]
    assert m == max(ro["p_flip_0to1"], ro["p_flip_1to0"])


def _gain_infidelities(ch, gs):
    """D'(psi) of the paper's gain family (`gain_baseline`: the twirl's error probabilities times g, departures unchanged)
    on the stabilizer and Bell states plus Haar states, one row per g."""
    states = list(H.stabilizer_states(ch.n)) + list(H.haar(ch.n, 500, 3))
    a = np.array([ch.a_record(s, 1.0) for s in states])
    rows = []
    for g in gs:
        p = ch.p0.copy()
        p[1:] *= g
        p[0] = 1 - p[1:].sum()
        rows.append(1 - a @ p)
    return np.array(rows)


def _assert_monotone(ch):
    D = _gain_infidelities(ch, np.geomspace(1, 10, 25))
    assert (np.diff(D, axis=0) > 0).all()


def test_gain_family_infidelity_is_monotone_in_g():
    """The only gain in oraql.pulse.honest scales Pauli probabilities, which have no coherent part, so every input's
    infidelity rises with g. (A gain on an error generator, exp(g L), over-rotates its coherent part and is not monotone;
    it belongs to a future cluster module, where it must scale the dissipative part only.)"""
    rec, ex = T.single_record("rx")
    _assert_monotone(H.single_channel("rx", ex["S"], ex["U"], ex["eps"], rec, ph.load()))


@pytest.mark.slow
def test_gain_family_infidelity_is_monotone_in_g_for_the_cz_pair():
    """As above for the CZ pair, plain and with state-dependent departures (a non-uniform no-event amplitude)."""
    import math
    pr = ph.load()
    proto = T.PROTOCOLS[T.default_protocol(pr)]
    om, V = 2 * math.pi * pr.get("rabi_two_photon_mhz"), 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = proto.segments(om)
    M0 = H.status_superop(T.seg_superop(segs, 2, V, params=pr), T.seg_superop(segs, 1, 0.0, params=pr), pr)
    for sd in (False, True):
        rec, ex = T.cz_record(proto, params=pr, state_dependent=sd, lone_atom=True)
        _assert_monotone(H.cz_pair_channel(H.frame(ex["theta"]) @ M0, rec["p_out_joint"], rec.get("p_depart_shape"), rec["pauli2"]["p"]))


@pytest.mark.parametrize("n", [1, 2])
def test_sym2_form_is_the_honesty_gap_and_certifies(n):
    """`sym2_forms` is minus `gaps` on every pure state (round 2, I:GUAR-01); a record that equals the actual channel certifies,
    one that claims less error than it does not."""
    rng = np.random.default_rng(5)
    q = rng.dirichlet(np.ones(4 ** n)) * 0.02
    q[0] = 1 - q[1:].sum()
    U = np.diag([1, 1, 1, -1]).astype(complex) if n == 2 else np.eye(2, dtype=complex)
    lift = np.eye(4 ** n, dtype=complex)                                   # the gate on the qubit levels of the status space
    qi = [sum(b * 4 ** (n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product(range(2), repeat=n)]
    lift[np.ix_(qi, qi)] = U
    actual = H.qmap(lambda r: H.pauli_channel(lift @ r @ lift.conj().T, q, n), n)
    ch = H.Channel("test", n, [actual], U, lambda lam: np.eye(len(actual)), lambda lam: np.ones(2 ** n), True, q)
    Ps = H._sym2_basis(2 ** n)
    states = H.haar(n, 40, 9)
    for p in (q, np.r_[1.0, np.zeros(4 ** n - 1)]):
        W = H.sym2_forms(ch, p, 1.0)[0]
        form = [np.real((np.kron(s, s) @ Ps).conj() @ W @ (np.kron(s, s) @ Ps)) for s in states]
        assert np.allclose(form, -H.gaps(ch, p, 1.0, states), atol=1e-14)
    cert = H.sym2_certificate(ch, q, 1.0)
    assert cert["certified"] and cert["sym2_dim"] == 2 ** n * (2 ** n + 1) // 2
    assert not H.sym2_certificate(ch, np.r_[1.0, np.zeros(4 ** n - 1)], 1.0)["certified"]
