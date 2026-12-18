# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Surface-code memories: code structure and the hook check (circuit-level distance d with the registered orders)."""
import pytest
import stim

from oraql.logical import codes as C
from oraql.logical import memory as MM
from oraql.logical import registry as R


def uniform_noise(c: stim.Circuit, p: float = 1e-3) -> stim.Circuit:
    """Depolarizing after every two-qubit gate, flips after resets and before measurements: every fault location."""
    out = stim.Circuit()
    for ins in c.flattened():
        flip = {"MX": "Z_ERROR", "RX": "Z_ERROR", "M": "X_ERROR", "R": "X_ERROR"}.get(ins.name)
        if ins.name in ("M", "MX"):
            out.append(flip, ins.targets_copy(), p)
        out.append(ins)
        if ins.name in ("CX", "CY", "CZ"):
            out.append("DEPOLARIZE2", ins.targets_copy(), p)
        elif ins.name in ("R", "RX"):
            out.append(flip, ins.targets_copy(), p)
    return out


def circuit_distance(spec, rounds: int, basis: str) -> int:
    c = uniform_noise(MM.memory_circuit(spec, rounds, basis))
    return len(c.detector_error_model(decompose_errors=True).shortest_graphlike_error())


@pytest.mark.parametrize("name", ["rotated_surface", "unrotated_surface"])
@pytest.mark.parametrize("d", [2, 3, 4, 5, 6])
def test_surface_code_structure(name, d):
    code = getattr(C, name)(d)
    assert not code.check() and code.k == 1 and code.distance == d
    assert code.n == (d * d if name == "rotated_surface" else d * d + (d - 1) ** 2)
    assert {code.logical_z[0].count("Z"), code.logical_x[0].count("X")} == {d}


@pytest.mark.parametrize("name", ["rotated_surface", "unrotated_surface"])
@pytest.mark.parametrize("d", [3, 4, 5])
def test_registered_orders_keep_the_distance(name, d):
    spec = R.get(name, d=d)
    assert circuit_distance(spec, d, "z") == d and circuit_distance(spec, d, "x") == d


def test_a_bad_order_loses_distance():
    """The check can fail: the same order for X and Z plaquettes lets a hook error run along a logical."""
    spec = R._surface_memory("rotated_surface", C.rotated_surface(3), C.rotated_surface_checks(3),
                             {"X": (0, 1, 2, 3), "Z": (0, 1, 2, 3)}, 3)
    assert min(circuit_distance(spec, 3, b) for b in "zx") == 2
