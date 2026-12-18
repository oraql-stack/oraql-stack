# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""AOD feasibility rules of 04 section 4 (overnight A9)."""
import pytest

from oraql.physical import physical as ph

from oraql.logical import memory_422 as M
from oraql.native import feasibility as F
from oraql.native import record as RC
from oraql.lab import pipeline as P


def test_order_swap_and_row_shift_are_violations():
    # rules apply between atoms moved in the same pass; a static atom sits in an SLM trap and is not in the AOD
    before = {0: (0.0, 0.0), 1: (10.0, 0.0)}
    assert any("swap column order" in v for v in F.aod_pass_violations(before, {0: (20.0, 0.0), 1: (12.0, 0.0)}))
    assert any("different y shifts" in v for v in F.aod_pass_violations(before, {0: (1.0, 5.0), 1: (11.0, 0.0)}))
    assert F.aod_pass_violations(before, {0: (5.0, 3.0), 1: (15.0, 3.0)}) == []
    assert F.aod_pass_violations(before, {0: (20.0, 0.0), 1: (10.0, 0.0)}) == []     # passing a static atom is rule (c)


def test_atom_at_an_active_intersection_would_be_picked_up():
    before = {0: (0.0, 0.0), 1: (10.0, 10.0), 2: (0.0, 10.0)}      # moving 0 and 1 activates column 0 and row 10
    after = {0: (2.0, 0.0), 1: (12.0, 10.0), 2: (0.0, 10.0)}
    assert any("intersection" in v for v in F.aod_pass_violations(before, after))


def test_split_passes_are_feasible_and_reach_the_targets():
    pos = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (20.0, 0.0)}
    targets = {0: (30.0, 0.0), 2: (2.0, 0.0)}                      # 0 and 2 cross
    subs = F.split_pass(pos, targets)
    cur = dict(pos)
    for sub in subs:
        after = dict(cur); after.update(sub)
        assert F.aod_pass_violations(cur, after) == []
        cur = after
    assert cur[0] == targets[0] and cur[2] == targets[2] and len(subs) == 2


def test_a_swap_parks_one_atom_instead_of_stacking_two_on_one_site():
    # 1 and 3 trade sites: each target is held by the other mover, so one of them waits at its park site first
    pos = {0: (0.0, 0.0), 1: (2.0, 0.0), 2: (15.0, 0.0), 3: (17.0, 0.0)}
    targets = {1: (17.0, 0.0), 3: (2.0, 0.0)}
    subs = F.split_pass(pos, targets, park=lambda a: (15.0 * a, -20.0))
    cur = dict(pos)
    for sub in subs:
        cur.update(sub)
        assert len(set(cur.values())) == len(cur), (sub, cur)
    assert subs[0] == {1: (15.0, -20.0)} and cur[1] == targets[1] and cur[3] == targets[3]
    with pytest.raises(ValueError, match="cycle"):
        F.split_pass(pos, targets)                                     # no park site: refused, not stacked


def test_a_target_held_by_an_atom_that_stays_is_refused():
    with pytest.raises(ValueError, match="does not move"):
        F.split_pass({0: (0.0, 0.0), 1: (2.0, 0.0)}, {0: (2.0, 0.0)}, park=lambda a: (0.0, -20.0))


def test_memory_schedule_with_split_has_no_violations():
    e = P.memory_422(1, "z", True, RC.load())                          # aod_split is the default (2026-10-15)
    assert all(not r["violations"] for r in F.aod_report(e["positions"], ph.get("r_move_min_um"), ph.get("move_partner_dip_frac")))   # rule (c) too: lane routing
    unsplit = P.memory_422(1, "z", True, RC.load(), aod_split=False, motion="straight")
    assert any(r["violations"] for r in F.aod_report(unsplit["positions"]))


def test_imaging_spectators_and_their_dephasing():
    from oraql.native import compile as CP
    zone = lambda p: CP.zone_at(p, CP.zone_geometry())
    # unsplit passes with fixed-time moves: the cat ancillas arrive in R while the verifier is imaged
    e = P.memory_422(1, "z", True, RC.load(), imaging_dephasing=False, aod_split=False, move_timing="fixed", motion="straight")
    ev = F.imaging_spectators(e["native_program"], e["positions"][0]["pos"], zone)
    assert ev and all(x["zone"] == "R" for x in ev)
    assert any(set(x["spectators"]) == {4, 5, 6, 7} and all(0 < t < 500 for t in x["time_in_field_us"].values()) for x in ev)
    plain = P.memory_422(1, "z", False, RC.load(), imaging_dephasing=False, aod_split=False)
    assert F.imaging_spectators(plain["native_program"], plain["positions"][0]["pos"], zone) == []
    # defaults (split passes, dephasing on): ancillas only pass through; the verifier sits in R during the ancilla readout
    off = P.memory_422(1, "z", True, RC.load(), imaging_dephasing=False)
    on = P.memory_422(1, "z", True, RC.load())
    ev = F.imaging_spectators(off["native_program"], off["positions"][0]["pos"], zone)
    assert any(x["time_in_field_us"].get(M.VERIFIER, 0) > 0 for x in ev)
    extra = sum(len(o["noise"]) for o in on["native_program"]["ops"]) - sum(len(o["noise"]) for o in off["native_program"]["ops"])
    assert extra >= 1 and CP.check_native_program(on["native_program"]) == []


def test_partners_may_dip_their_tolerance_and_nobody_else():
    """Rule (c) with L1's move_partner_dip_frac: a partner converging on its 2 um spacing at an angle dips to 1.97 um (1.35%) on
    the way; that is a breach without the tolerance and allowed with 5%. An atom passing another at 1.95 um, neither meeting nor
    parting, is a breach either way."""
    before, after = {0: (10.0, 0.0), 1: (11.5, 3.0)}, {0: (10.0, 0.0), 1: (12.0, 0.0)}
    d, s = F.closest_approach(before, after, 0, 1)
    assert 0 < s < 1 and d == pytest.approx(1.973, abs=1e-3)
    assert F.move_distance_violations(before, after, 2.0)
    assert not F.move_distance_violations(before, after, 2.0, 0.05)
    passing = ({0: (0.0, 0.0), 1: (10.0, 1.95)}, {0: (20.0, 0.0), 1: (10.0, 1.95)})
    assert F.move_distance_violations(*passing, 2.0, 0.05)
    assert all(ph.load(p).get("move_partner_dip_frac") == 0.05 for p in ph.PROFILES)
