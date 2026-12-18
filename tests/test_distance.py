# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Circuit distance (review round 4, C2): the exact d <= 2 test `memory.short_logicals`, `checks.circuit_distance` on the
[[5,1,3]] memories that Paper 2's flag result rests on, and the witness stored in design/check_513.json. No PPVM."""
import json

import pytest
import stim

from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.paths import DESIGN
from oraql.testing.checks import circuit_distance, round_structure


def syndrome(terms) -> tuple[set, set]:
    """Detectors and observables flipped by a set of DEM terms, or of stored witness entries."""
    det, obs = set(), set()
    for t in terms:
        if isinstance(t, dict):
            d, o = t["detectors"], t["observables"]
        else:
            d = [x.val for x in t.targets_copy() if x.is_relative_detector_id()]
            o = [x.val for x in t.targets_copy() if x.is_logical_observable_id()]
        det ^= set(d)
        obs ^= set(o)
    return det, obs


# ------------------------------------------------------------------ the pure function, on hand-made DEMs
def test_short_logicals_weight_one():
    ones, twos = MM.short_logicals(stim.DetectorErrorModel("error(0.1) D0\nerror(0.1) L0\nerror(0.1) D0 D1"))
    assert [str(e) for e in ones] == ["error(0.1) L0"] and twos == []


def test_short_logicals_weight_two():
    dem = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.2) D0 D1 L0\nerror(0.1) D2\nerror(0.1) D1 D0 L0")
    ones, twos = MM.short_logicals(dem)
    assert ones == [] and len(twos) == 1
    assert syndrome(twos[0]) == (set(), {0})                 # the pair fires nothing and flips the observable


def test_short_logicals_two_observables():
    """Masks {0} and {1} on one detector set: their sum flips both observables."""
    ones, twos = MM.short_logicals(stim.DetectorErrorModel("error(0.1) D3 L0\nerror(0.1) D3 L1"))
    assert ones == [] and syndrome(twos[0]) == (set(), {0, 1})


def test_short_logicals_none():
    """Equal masks on a detector set, or different sets, are no logical of weight <= 2."""
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D0 L0\nerror(0.1) D1\nerror(0.1) D1 D2 L0\ndetector D3")
    assert MM.short_logicals(dem) == ([], [])


def test_short_logicals_refuses_decomposed():
    with pytest.raises(ValueError, match="undecomposed"):
        MM.short_logicals(stim.DetectorErrorModel("error(0.1) D0 ^ D1 L0"))


# ------------------------------------------------------------------ [[5,1,3]] memories
def five(flags, rounds, basis):
    return MM.memory_circuit(R.get("five_qubit", flags=flags), rounds, basis)


def dem(c):
    return MM.uniform_noise(c, 1e-3).detector_error_model(decompose_errors=False)


@pytest.mark.parametrize("basis", "zx")
def test_unflagged_four_rounds_has_distance_two(basis):
    ones, twos = MM.short_logicals(dem(five(False, 4, basis)))
    assert ones == [] and twos and all(syndrome(p)[0] == set() and syndrome(p)[1] for p in twos)


@pytest.mark.parametrize("flags,rounds", [(True, 4), (True, 3), (False, 3)])
@pytest.mark.parametrize("basis", "zx")
def test_distance_at_least_three(flags, rounds, basis):
    assert MM.short_logicals(dem(five(flags, rounds, basis))) == ([], [])


def test_circuit_distance_witnesses():
    d2 = circuit_distance(five(False, 4, "z"))
    assert (d2["distance"], d2["distance_exact"], d2["d_le_2_exhaustive"], d2["search_bound"]) == (2, True, True, None)
    assert len(d2["examples"]) == 2 and syndrome(d2["examples"]) == (set(), {0})
    d3 = circuit_distance(five(True, 4, "z"))
    assert (d3["distance"], d3["distance_exact"], d3["weight2_syndromes"]) == (3, True, 0)
    assert len(d3["examples"]) == 3 and syndrome(d3["examples"]) == (set(), {0})
    assert all(len(d["caveats"]) == 2 for d in (d2, d3))


def test_round_structure():
    assert round_structure(R.get("five_qubit"), 4) == dict(rounds=4, readout="logical_check", preparation_checks=[0, 1],
                                                           readout_checks=[1, 2, 3])
    assert round_structure(R.get("five_qubit"), 1)["preparation_checks"] == [0]
    assert round_structure(R.get("css_4_2_2"), 2) == dict(rounds=2, readout="transversal")


# ------------------------------------------------------------------ the committed ledger
def test_check_513_stores_the_witnesses():
    rows = json.loads((DESIGN / "check_513.json").read_text())["distance"]
    assert len(rows) == 4
    for r in rows:
        assert r["d_le_2_exhaustive"] and r["distance_exact"] and r["caveats"]
        assert r["round_structure"] == dict(rounds=4, readout="logical_check", preparation_checks=[0, 1], readout_checks=[1, 2, 3])
        assert len(r["examples"]) == r["distance"] and syndrome(r["examples"]) == (set(), {0})
        assert r["distance"] == (3 if r["flags"] else 2)
