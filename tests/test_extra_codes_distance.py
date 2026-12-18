# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Round 5 (OQ-04, G5-Q07): the weight <= 2 count of scripts/extra_codes_distance.py on the uniform test DEM. Bare-ancilla
Steane has circuit distance 2 at r = 3 in both bases, with 12 two-fault logicals (Reviewer A's count, and the hook argument
of evidence/g3_steane_algebra.log); the rotated surface code and the HGP code have none."""
import pytest

from oraql.logical import memory as MEM
from scripts import extra_codes_distance as X


def counts(spec, basis):
    dem = MEM.uniform_noise(MEM.memory_circuit(spec, 3, basis), 1e-3).detector_error_model(decompose_errors=False)
    return X.weight2(dem), MEM.short_logicals(dem)


@pytest.mark.parametrize("basis", "zx")
def test_bare_steane_has_twelve_two_fault_logicals(basis):
    c, (ones, twos) = counts(X.specs()["steane_7_1_3"], basis)
    assert c["weight1"] == 0 == len(ones)
    assert c["weight2_pairs"] == 12 == c["weight2_detector_sets"] == len(twos)


@pytest.mark.parametrize("key", ["rotated_surface_d3", "hgp_27_4_3"])
@pytest.mark.parametrize("basis", "zx")
def test_surface_and_hgp_have_no_logical_below_three_faults(key, basis):
    c, (ones, twos) = counts(X.specs()[key], basis)
    assert c["weight1"] == c["weight2_pairs"] == 0 and not ones and not twos


def test_the_count_sees_every_pair_in_a_detector_set():
    import stim
    dem = stim.DetectorErrorModel("error(0.1) D0\nerror(0.1) D0 L0\nerror(0.1) D0 L1\nerror(0.1) L0\nerror(0.1) D1")
    assert X.weight2(dem) == {"weight1": 1, "weight2_pairs": 3, "weight2_detector_sets": 1, "dem_faults": 5}
