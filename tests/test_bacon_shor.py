# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Bacon-Shor L5: code, detectors and decoding on synthetic outcomes (no PPVM)."""
import numpy as np
import pytest

from oraql.logical import bacon_shor as B
from oraql.logical.memory_422 import uniform_noise


def setup(rounds=2, basis="z"):
    c = B.memory_circuit(rounds, basis)
    noisy = uniform_noise(c, 1e-3)                    # matching model; measurements are in Stim order already
    return c, str(noisy), list(range(c.num_measurements))


def clean(c, shots):
    return np.tile(c.compile_sampler(seed=4).sample(1).astype(np.int8), (shots, 1))


def test_code_algebra():
    assert B.check_code() == []
    assert len(B.X_GAUGES) == len(B.Z_GAUGES) == 12 and len(B.CODE.stabilizers) == 6


@pytest.mark.parametrize("basis", "zx")
def test_noiseless_shots_decode_without_error(basis):
    c, text, slots = setup(2, basis)
    out = c.compile_sampler(seed=1).sample(300).astype(np.int8)
    d = B.decode(out, c, text, slots)
    assert d["logical_error"] == 0 and d["postselect_acceptance"] == 1.0


def test_single_final_data_flip_is_corrected_and_flagged():
    c, text, slots = setup()
    out = clean(c, 1)
    roles = B.measurement_roles(c)
    m = next(i for i, (k, a, _) in enumerate(roles) if k == "data" and a == B.q(0, 0))   # on the logical's support
    out[0, m] ^= 1
    d = B.decode(out, c, text, slots)
    assert d["logical_error"] == 0 and d["postselect_accepted"] == 0


def test_erased_data_atom_is_corrected_by_erasure_matching():
    c, text, slots = setup()
    roles = B.measurement_roles(c)
    m = next(i for i, (k, a, _) in enumerate(roles) if k == "data" and a == B.q(1, 0))
    out = clean(c, 200)
    out[:, m] = 2                                    # lost at the final readout: its bit is unknown
    d = B.decode(out, c, text, slots)
    assert d["shots_with_loss"] == 200 and d["logical_error"] == 0
    erased = B.erased_slots(out[0] == 2, roles)
    assert m in erased and any(roles[s][0] == "anc" for s in erased)        # gauges touching the atom are erased too


def test_lost_ancilla_erases_its_later_readouts():
    c, _, _ = setup(3)
    roles = B.measurement_roles(c)
    anc = [i for i, (k, a, _) in enumerate(roles) if k == "anc" and a == B.ANC[0]]
    lost = np.zeros(len(roles), dtype=bool)
    lost[anc[2]:] = [roles[i][0] == "anc" and roles[i][1] == B.ANC[0] for i in range(anc[2], len(roles))]
    assert B.erased_slots(lost, roles) == frozenset(anc[2:])


def test_measurement_edges_are_graphlike():
    c, _, _ = setup(3)
    assert all(len(d) <= 2 for d, _ in B.measurement_edges(c))
