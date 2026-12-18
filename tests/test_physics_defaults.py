# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The physics defaults of 2026-11-07: the readout flip in both directions (Cs split in the ratio of the raw dark and
bright errors), the lone-atom Pauli part and distance-timed moves by default, state-dependent CZ departures that survive
leakage="as_loss", the Raman split and the |R'> blockade from L1, and a clear refusal of feed-forward."""
import inspect
import math
import warnings

import numpy as np
import pytest
import stim

from oraql.backend import dm_reference as R
from oraql.backend import ppvm_lowering as L
from oraql.circuit import stim_doc as SD
from oraql.lab import full_dm as F
from oraql.lab import sinter_ppvm as SP
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

P01, P10 = 0.1, 0.3


def _op(i, name, tg, t0, params=None, noise=()):
    d = dict(op_id=i, name=name, targets=tg, start_us=t0, duration_us=1.0, source_op=i, noise=list(noise))
    if params:
        d["params"] = params
    return d


def _readout_program(p01=P01, p10=P10):
    """Atom 0 stays in |0>, atom 1 is flipped to |1>; both are read with the same readout flip."""
    flip = lambda a: dict(kind="readout_flip", targets=[a], p=[p01, p10])
    return dict(n_atoms=2, ops=[_op(0, "rx", [1], 0, [math.pi]),
                                _op(1, "measure", [0], 1, noise=[flip(0)]), _op(2, "measure", [1], 1, noise=[flip(1)])])


def test_defaults_agree_across_layers():
    """The lab's option table, the record builder and the compiler give the same defaults."""
    assert SP.PHYSICS_OPTIONS["lone_atom"]["default"] is True and SP.RECORD_OPTIONS["lone_atom"] is True
    assert inspect.signature(T.build_record).parameters["lone_atom"].default is True
    assert inspect.signature(T.cz_record).parameters["lone_atom"].default is True
    assert SP.PHYSICS_OPTIONS["move_timing"]["default"] == "distance"
    assert inspect.signature(CP.compile_program).parameters["move_timing"].default == "distance"
    rec, _ = T.build_record(generated_at="test")
    assert "p_lone_pauli" in NZ.primitives(rec)["cz"]


def test_measure_carries_both_flip_directions():
    rec, _ = T.build_record(generated_at="test", params=ph.load("cs133_radnaev2024"))
    ch = next(c for c in NZ.noise_for("measure", [0], rec) if c["kind"] == "readout_flip")
    assert ch["p"] == [rec["readout"]["p_flip_0to1"], rec["readout"]["p_flip_1to0"]]
    g = ph.load("cs133_radnaev2024").get
    assert g("readout_flip_0to1") + g("readout_flip_1to0") == pytest.approx(1 - g("readout_fidelity"), abs=1e-9)
    assert g("readout_flip_1to0") / g("readout_flip_0to1") == pytest.approx(3.1 / 1.6, rel=1e-3)    # raw bright : dark (p.7)
    for prof in ("rb87_evered2023", "rb87_bluvstein2024"):                                        # split not reported: equal
        assert ph.load(prof).get("readout_flip_0to1") == ph.load(prof).get("readout_flip_1to0")


def test_dm_reference_reads_each_state_with_its_flip():
    dm = R.run_program(_readout_program())
    assert dm.expectation([0]) == pytest.approx(1 - 2 * P01)          # |0> reads 1 with P01
    assert dm.expectation([1]) == pytest.approx(-(1 - 2 * P10))       # |1> reads 0 with P10
    sym = R.run_program(_readout_program(0.2, 0.2))
    assert sym.expectation([0]) == pytest.approx(0.6) and sym.expectation([1]) == pytest.approx(-0.6)


def _classical(steps, bit):
    """Probability that a classical bit `bit` reads 1 after the Pauli-sum steps of a readout flip (X, x_error, damping)."""
    p1 = float(bit)
    for m, q, kw in steps:
        if m == "x":
            p1 = 1 - p1
        elif m == "x_error":
            p1 = p1 * (1 - kw["p"]) + (1 - p1) * kw["p"]
        elif m == "amplitude_damping":
            p1 = p1 * (1 - q[1])
    return p1


@pytest.mark.parametrize("p01, p10", [(P01, P10), (P10, P01), (0.05, 0.05)])
def test_pauli_sum_decomposition_is_exact(p01, p10):
    steps = L._readout_steps(0, p01, p10, "LPS")
    assert _classical(steps, 0) == pytest.approx(p01) and 1 - _classical(steps, 1) == pytest.approx(p10)
    assert L._readout_steps(0, p01, p10, "GT") == ([("x_error", (0,), {"p": p01})] if p01 == p10 else
                                                    [("readout_flip", (0,), {"p01": p01, "p10": p10})])


def test_stim_text_takes_the_mean_and_says_so():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", L.LoweringWarning)
        low = L.lower(_readout_program(), "GT", L.Config(emit_mode="stim_text"))
    assert f"X_ERROR({0.5 * (P01 + P10)!r}) 0" in low.stim_text
    assert any(d["code"] == "PPVM-STIM-SYMMETRIC-READOUT" for d in low.diagnostics)
    sym = L.lower(_readout_program(0.2, 0.2), "GT", L.Config(emit_mode="stim_text"))
    assert not any(d["code"] == "PPVM-STIM-SYMMETRIC-READOUT" for d in sym.diagnostics)


def test_full_dm_reads_each_state_with_its_flip():
    k = F.confusion(P01, P10)
    rho0, rho1 = np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)
    assert (k @ rho0.reshape(-1))[3] == pytest.approx(P01) and (k @ rho1.reshape(-1))[0] == pytest.approx(P10)


@pytest.mark.ppvm
@pytest.mark.slow
@pytest.mark.parametrize("runner", ["run_gt_presampled", "run_gt_api"])
def test_tableau_runners_read_each_state_with_its_flip(runner, ppvm_ready):
    prog = _readout_program()
    out = getattr(L, runner)(L.lower(prog, "GT", L.Config(emit_mode="python_api")), 100_000, seed=11)
    for col, want in ((0, P01), (1, 1 - P10)):
        p = out[:, col].mean()
        assert abs(p - want) < 4.5 * math.sqrt(want * (1 - want) / len(out)), (runner, col, p, want)


@pytest.mark.ppvm
@pytest.mark.slow
def test_lossy_pauli_sum_reads_each_state_with_its_flip(ppvm_ready):
    for a, want in ((0, 1 - 2 * P01), (1, -(1 - 2 * P10))):
        prog = _readout_program()
        prog["ops"] = [o for o in prog["ops"] if o["name"] != "measure" or o["targets"] == [a]]
        value, _ = L.run_ps(L.lower(prog, "LPS"), [a])
        assert value == pytest.approx(want, abs=1e-9)


def test_state_dependent_departures_survive_as_loss():
    """leakage="as_loss" with a state-dependent record keeps the state dependence, with every leaked atom counted as
    lost; full_dm's survival operator agrees with dm_reference on each input."""
    rec, _ = T.build_record(generated_at="test", state_dependent=True)
    chans = NZ.noise_for("cz", [0, 1], rec, leakage="as_loss")
    ch = next(c for c in chans if c["kind"] == "correlated_leak_loss")
    assert len(ch["p"]) in (17, 20) and F._no_leak(ch["p"])
    cz = NZ.primitives(rec)["cz"]
    assert sum(ch["p"][:8]) == pytest.approx(sum(cz["p_out_joint"])) and sum(ch["p"][8:10]) == pytest.approx(sum(cz["p_out_alone"]))
    amp = F._survival_amplitudes(ch["p"])
    for i, (x0, x1) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        ops = [_op(0, "rx", [a], 0, [math.pi]) for a, x in ((0, x0), (1, x1)) if x]
        ops.append(_op(5, "cz", [0, 1], 1, noise=[ch]))
        dm = R.run_program(dict(n_atoms=2, ops=ops))
        assert dm.expectation([]) == pytest.approx(amp[i] ** 2, abs=1e-12)
    assert len(set(np.round(amp, 12))) > 1                       # the departures do depend on the state
    flat, _ = T.build_record(generated_at="test")
    assert {c["kind"] for c in NZ.noise_for("cz", [0, 1], flat, leakage="as_loss")} == {"pauli2", "correlated_loss"}


def test_raman_split_and_rprime_blockade_come_from_l1():
    base = ph.load()
    more_loss = base.replace(raman_loss_fraction=1.0)
    p0 = NZ.primitives(T.build_record(generated_at="test", params=base)[0])["rx"]["p_loss"][0]
    p1 = NZ.primitives(T.build_record(generated_at="test", params=more_loss)[0])["rx"]["p_loss"][0]
    assert p1 > 1.5 * p0
    weak = base.replace(rprime_blockade_factor=0.0)
    ll = lambda pr: T.cz_record(params=pr)[0]["p_out_joint"][7]          # both lost: a blockade by |R'> keeps the partner out of |r>
    assert ll(weak) > 10 * ll(base)


def test_feed_forward_is_refused_with_a_clear_error():
    doc = SD.to_document(stim.Circuit("R 0 1\nH 0\nM 0\nCX rec[-1] 1\nM 1"))
    pd = ph.to_document()
    rec, _ = T.build_record(phys_hash=ph.doc_hash(pd)[:16], generated_at="test")
    lay = CP.Layout(2, slm=[0])
    lay.physical = pd
    with pytest.raises(ValueError, match="classically controlled"):
        CP.compile_program(doc, rec, lay, physical=pd)
