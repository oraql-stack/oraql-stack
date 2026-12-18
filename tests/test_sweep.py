# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The sweep runner's parameter handling (no PPVM): seeds, record overrides, channel filters."""
import math

import pytest

from oraql.native import record as RC
from oraql.backend.ppvm_lowering import shot_seeds
from oraql.testing.sweep import Point, build, keep_classes, make_record, scale_classes, spec_of


def test_seeds_differ_per_point_and_per_shot_streams_do_not_overlap():
    pts = [Point("A", r, b, v, l) for r in (1, 2, 3, 4) for b in "zx" for v in (True, False) for l in (False, True)]
    seeds = [p.seed("api") for p in pts]
    assert len(set(seeds)) == len(seeds) and max(seeds) < 2 ** 63
    a, b = shot_seeds(5, 1000), shot_seeds(6, 1000)                           # nearby seeds, as the old seed + i scheme failed
    assert len(set(a.tolist()) & set(b.tolist())) == 0 and len(set(a.tolist())) == 1000
    assert Point("A", 1).seed() == Point("A", 1).seed() and Point("A", 1).key() != Point("A", 1, shots=7).key()


def test_record_overrides():
    pt = Point("B3", 2, options=(("durations", (("measure", 250.0), ("move", 100.0))), ("t2_us", 1e5)))
    rec = make_record(pt)
    move = next(p for p in rec["primitives"] if p["primitive"] == "move")
    assert move["duration_us"] == 100.0 and rec["readout"]["duration_us"] == 250.0 and rec["idle"]["t2_us"] == 1e5
    assert move["pauli1"]["pz"] + move["pauli1"]["px"] == pytest.approx((1 - math.exp(-100.0 / 1e5)) / 2)
    assert RC.load()["readout"]["duration_us"] == 500.0                         # the cached record is untouched


def test_channel_filters():
    _, _, prog = build(Point("C", 1))
    only_cz = keep_classes(prog, {"cz"})
    assert all(ch["kind"] == "pauli2" for o in only_cz["ops"] for ch in o["noise"])
    doubled = scale_classes(prog, {"cz": 2.0})
    cz0 = next(o for o in prog["ops"] if o["name"] == "cz")
    cz2 = next(o for o in doubled["ops"] if o["op_id"] == cz0["op_id"])
    assert cz2["noise"][0]["p"] == pytest.approx([2 * v for v in cz0["noise"][0]["p"]])
    assert cz2["noise"][1]["p"] == cz0["noise"][1]["p"]                         # CZ loss is class "loss", not "cz"
    assert scale_classes(prog, {"loss": 1.0}) == prog


def test_points_pick_their_spec():
    """Old points keep their keys: [[4,2,2]] has no `code` option; factory arguments come from the point."""
    assert Point("A", 1).key() == Point("A", 1, options=()).key()
    s = spec_of(Point("A", 1, verify=False))
    assert s.name == "css_4_2_2" and s.n_ancilla == 4
    assert spec_of(Point("E1", 1, options=(("code", "bacon_shor"),))).name == "bacon_shor"
    assert spec_of(Point("E1", 1, options=(("L", 3), ("code", "bacon_shor")))).code.n == 9


def test_family_wise_bound_grows_with_the_number_of_comparisons():
    """The PPVM-against-Stim bound is set so that all of a study's comparisons pass by chance with probability 0.99."""
    from statistics import NormalDist
    from oraql.testing.analysis import family_wise_bound
    assert family_wise_bound(1, 0.01) == pytest.approx(NormalDist().inv_cdf(0.995))
    b64 = family_wise_bound(64, 0.01)
    assert b64 == pytest.approx(3.78, abs=0.01) and family_wise_bound(30, 0.01) < b64
    p_one = 2 * (1 - NormalDist().cdf(b64))
    assert 1 - (1 - p_one) ** 64 == pytest.approx(0.01, rel=1e-6)


def test_the_cache_is_keyed_by_the_compiled_program(tmp_path, monkeypatch):
    """A cached row is found by its point and by the program the point compiles to now, so a change of the physics misses the
    cache (the review's D14: the key alone stayed the same, and rows from older physics were read). The seed stays the point's,
    so committed results do not move. A row whose stored program differs from the one its name keys is refused."""
    import copy
    import json

    from oraql.testing import sweep as SW
    from scripts import sweep as S
    pt = Point("A", 1)
    seed, now = pt.seed(), S.cache_path(str(tmp_path), pt)
    rec = copy.deepcopy(RC.load())
    next(p for p in rec["primitives"] if p["primitive"] == "cz")["pauli2"]["p"][2] *= 2
    monkeypatch.setattr(SW.RC, "load", lambda *a: rec)
    assert S.cache_path(str(tmp_path), pt) != now and pt.seed() == seed
    monkeypatch.undo()
    row = {"program_ref": SW.program_ref(build(pt)[2]), "samplers": {}}
    with open(now, "w") as fh:
        json.dump(row, fh)
    assert S.run_all([pt], str(tmp_path), log=lambda *_: None) == [row]          # found: nothing runs
    with open(now, "w") as fh:
        json.dump(dict(row, program_ref="0" * 16), fh)
    with pytest.raises(ValueError, match="computed from program"):
        S.run_all([pt], str(tmp_path), log=lambda *_: None)
