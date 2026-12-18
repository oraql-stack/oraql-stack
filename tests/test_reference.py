# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The generic L5 modules (codes, gadgets, memory, registry, decoders) against outputs frozen from the per-code modules
before the oraql.testing refactor (scripts/freeze_reference.py, plan step 1-4). Exact equality throughout."""
import json

import numpy as np
import pytest
import stim

from oraql.circuit import stim_doc
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import REFERENCE
from oraql.lab import pipeline as P

CIRCUITS = json.loads((REFERENCE / "circuits.json").read_text())
CATS = json.loads((REFERENCE / "cats.json").read_text())
LOWERING = json.loads((REFERENCE / "logical_lowering.json").read_text())
DECODE = json.loads((REFERENCE / "decode.json").read_text())
NATIVE = json.loads((REFERENCE / "native.json").read_text())
FROZEN_CALIBRATION_REF = "98ede68245fbb814"      # calibration_ref of the record the NATIVE hashes were frozen with


def spec_of(name: str):
    """Reference names: 422_r{rounds}_{basis}_v{verify}, 422cat{k}_r2_z, bs_r{rounds}_{basis}."""
    if name.startswith("bs"):
        return R.bacon_shor(), int(name[4]), name[6]
    if "cat" in name:
        return R.css_4_2_2(True, CATS[int(name[6:name.index("_")])]), 2, "z"
    return R.css_4_2_2(name.endswith("1")), int(name[5]), name[7]


def rounded(x, digits: int = 9):
    """Floats to `digits` significant digits, recursively, so the hashes pin the programs but not the last bits of exp, which
    differ between macOS and CI's Linux runners (since round 1 the unechoed waits' exp(-(t/T2*)^2) moved one of them)."""
    if isinstance(x, float):
        return float(f"{x:.{digits - 1}e}")
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    return x


def same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_circuit(name):
    spec, r, b = spec_of(name)
    assert MM.memory_circuit(spec, r, b) == stim.Circuit(CIRCUITS[name])


@pytest.mark.parametrize("name", sorted(LOWERING))
def test_logical_lowering(name):
    spec, r, _ = spec_of(name)
    c = stim.Circuit(CIRCUITS[name])
    assert MM.logical_lowering(spec, c, r, stim_doc.to_document(c)) == LOWERING[name]


def test_native_programs():
    rec = RC.load()
    got = {"422_r2_z_v1": P.memory_experiment(R.css_4_2_2(True), 2, "z", rec)["native_program"],
           "422_r1_x_v0": P.memory_experiment(R.css_4_2_2(False), 1, "x", rec)["native_program"],
           "bs_r1_z": P.memory_experiment(R.bacon_shor(), 1, "z", rec)["native_program"],
           "bs_r2_x": P.memory_experiment(R.bacon_shor(), 2, "x", rec)["native_program"],
           "bare_z": P.bare_memory(1234.5, "z", rec)[1], "bare_x": P.bare_memory(1234.5, "x", rec)[1]}
    # the frozen hashes pin the programs; the packaged record's own hash (calibration_ref) changes with fields the
    # programs do not read, such as the leakage split of 2026-10-17, so it is set to the value frozen with them. The
    # memory hashes were re-frozen on 2026-10-18, when black-body transfer to other Rydberg states (level R') changed
    # the CZ's loss channels; the bare-memory programs have no CZ and did not change. Re-frozen on 2026-11-01, when the
    # record was rebuilt for its stale physical_ref: its numbers moved by at most 3e-9 relative (float noise of the
    # rebuild), the programs by at most 1.4e-12, and the old record still gave the old hashes. Re-frozen on 2026-11-02, when
    # L3's plain idle gained T1 (bug-fix plan item 9, `oraql.contracts.idle`): only idle pauli1 channels moved, by at most
    # 1.2e-5, and the old pure-dephasing idle still gave the old hashes
    # The memory hashes were re-frozen on 2026-11-02 again, when per-atom Doppler became the default: only the CZ's pauli2 and
    # correlated_loss channels moved; the bare memories have no CZ and kept theirs
    # All six were re-frozen on 2026-11-03 for contracts round 1 (NativeProgram 0.2): echo is on by default (waits at least
    # the record's crossover get CPMG-2 pulses, the rest pay T2*), and ops and channels carry echoed, site_id, round_index
    # and origin. The LogicalLowering references moved only in circuit_ref (ProgramDocument format 0.2.0). Since then the
    # programs are hashed with floats at 9 significant digits (`rounded`): bs_r2_x hashed differently on CI's Linux runners
    # All six were re-frozen on 2026-11-07 for the physics defaults (NativeProgram 1.0): lone_atom and distance-timed moves by
    # default, and readout_flip with both directions; freeze_reference now hashes with `rounded` too
    # Re-frozen again the same day when the idle formulas moved to expm1 (last-digit changes, a few across a 9-digit boundary)
    # All six were re-frozen on 2026-11-13 for the lane-routing motion compiler (NativeProgram 1.1): programs name their
    # `motion`, and routed transfers are several move legs with `segment` [k, n]. With motion="straight" the programs are the
    # old ones apart from `motion`, the schema version and the strict rule (c) warnings
    # The two [[4,2,2]] hashes were re-frozen again the same day for L1's move_partner_dip_frac (CZ partners may dip 5% below
    # their spacing on the way): the lane router keeps more passes straight, so those rounds have fewer legs
    # The four memory hashes were re-frozen on 2026-11-15 for transport heating (CalibrationRecord 0.5): every move leg adds
    # kappa times the quanta of a carried harmonic trap (`oraql.contracts.transport`) to its Z channel. Without the record's
    # `transport` block the programs give the old hashes; the bare memories have no move and kept theirs
    # All six were re-frozen on 2026-11-15 for heating fed forward to the CZ (CalibrationRecord 0.6, NativeProgram 1.2): each CZ
    # carries its atoms' `added_quanta` since their last reset and the record's linear `heating` on its pauli2 channel. Without the
    # record's cz `heating` and with schema_version 1.1.0 the programs give the old hashes
    # The four memory hashes were re-frozen on 2026-11-16 for the CZ averaged over the pair distance (CalibrationRecord 0.7): the
    # record's cz entry is the mean over the thermal spread of the distance (`position_spread`) and its `heating` gains the position
    # slope. With the gate spacing's entry, the Doppler slope alone and schema_version 0.6.0 the programs give the old hashes; the
    # bare memories have no CZ and kept theirs
    # The four memory hashes were re-frozen on 2026-11-25 for the ground detuning charged per stretch (`compile._detuning_noise`) and
    # the echo pulses placed to balance it: with both patched out (scripts.echo_balance, case "before") the programs give the old
    # hashes. The bare memories kept theirs
    # The four memory hashes were re-frozen again on 2026-11-25 when the trap light shift of the added quanta replaced kappa
    # (CalibrationRecord 0.8, `compile._heat_noise`): with kappa put back in the record (scripts.kappa_removal, case "kappa") the
    # programs give the hashes frozen for the echoes. The bare memories have no move and kept theirs
    # The four memory hashes were re-frozen on 2026-11-26 for Rb at 5 uK (the CZ's Doppler width, the cold quanta and the position
    # spread follow the temperature): a record built from the profile at 10 uK and position_sigma_um 0.05 gives the hashes frozen
    # for kappa's removal, with the last stretch of a live qubit now charged at the program's end (`compile._stretches`), which
    # none of these programs has. The bare memories have no CZ and no move and kept theirs
    # All six were re-frozen on 2026-12-04 for the echoed waits chosen per stretch (`compile._choose_echoes`, NativeProgram 1.3 and
    # its `echo.rule`): with `_choose_echoes` a no-op, the policy without `rule` and schema_version 1.2.0 the programs give the
    # hashes frozen for Rb at 5 uK. The bare memories changed only by the schema version and the policy's `rule`
    assert {k: CP.sha(rounded({**v, "calibration_ref": FROZEN_CALIBRATION_REF})) for k, v in got.items()} == NATIVE


@pytest.fixture(scope="module")
def outcomes():
    return np.load(REFERENCE / "outcomes.npz")


@pytest.mark.parametrize("name", [n for n in DECODE if n.startswith("422")])
def test_postselect(name, outcomes):
    spec, _, _ = spec_of(name)
    c = stim.Circuit(CIRCUITS[name])
    out = outcomes[name]
    roles = MM.detector_roles(spec, c)
    ref = DECODE[name]
    assert same(DEC.Postselect(c, roles, spec.code.n).decode(out), ref["plain"])
    assert same(DEC.Postselect(c, roles, spec.code.n, erasure=True).decode(out), ref["erasure"])
    d = DEC.Postselect(c, roles, spec.code.n)
    assert same(DEC.Postselect.pool([d.decode(out[:1500]), d.decode(out[1500:])]), ref["pool"])


@pytest.mark.parametrize("name", [n for n in DECODE if n.startswith("bs")])
def test_matching(name, outcomes):
    spec, _, _ = spec_of(name)
    c = stim.Circuit(CIRCUITS[name])
    text = str(MM.uniform_noise(c, 1e-3))
    out = outcomes[name]
    ref = DECODE[name]
    for erasure, key in ((True, "erasure"), (False, "plain")):
        got = DEC.Matching(c, text, spec.code.n, erasure=erasure, seed=5).decode(out)
        paired = got.pop("paired_loss_unaware_counts")         # added after the freeze (round 2): its marginals are frozen ones
        assert paired["aware_only_err"] + paired["both_err"] == got["logical_errors"]
        assert paired["unaware_only_err"] + paired["both_err"] == round(got["logical_error_loss_unaware"] * got["shots"])
        assert same(got, ref[key])
    clean = out.copy()
    clean[clean == 2] = 0
    parts = [DEC.Matching(c, text, spec.code.n, seed=1).decode(clean[:1000]), DEC.Matching(c, text, spec.code.n, seed=2).decode(clean[1000:])]
    pooled = DEC.Matching.pool(parts)
    assert sum(pooled.pop("paired_loss_unaware_counts").values()) == pooled["shots"]
    assert same(pooled, ref["pool"])
    gauges = spec.code.checks
    old = [(k, a, None if g is None else frozenset(i for i, p in enumerate(gauges[g]) if p != "I")) for k, a, g in ref["roles"]]
    assert DEC.measurement_roles(c, spec.code.n) == old


def test_layout_policy():
    assert MM.data_fixed(stim.Circuit(CIRCUITS["422_r2_z_v1"]), 4)
    assert not MM.data_fixed(stim.Circuit(CIRCUITS["bs_r2_z"]), 16)
