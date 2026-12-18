# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Feasibility analysis of a compiled schedule against the AOD and heating rules of 04 section 4 (overnight A9).

Pure functions over the compiler's position trace and NativeProgram. The compiler uses them: it splits a pass that breaks rules
(a) or (b) into feasible sub-passes (`aod_split`, the default), and the lane-routing motion compiler keeps rule (c).
  aod_pass_violations   rule (a): atoms in one AOD row share their y shift, atoms in one column their x shift, and the
                        order of rows and of columns is preserved; rule (b): no atom outside the pass sits at an
                        intersection of an active row and an active column (it would be picked up too).
  move_distance_violations
                        rule (c): no two atoms come closer than L1's `r_move_min_um` during a pass, the AOD carrying its
                        movers together on straight lines; a pair that starts or ends closer (CZ partners meeting or
                        parting) never comes closer than that, less L1's `move_partner_dip_frac` of it. The lane-routing motion compiler (`oraql.native.motion`) plans passes that keep it;
                        the straight one reports a breach as L3-MOVE-MIN-DISTANCE.
  heating               mean added motional quanta per atom (`walk_quanta`): `move_heating_quanta` per transfer plus each
                        move's own motion (`oraql.contracts.transport`), until a reset recools the atom when
                        `reset_recools_motion` is 1; L3-HEATING-RANGE applies above 1 quantum. The compiler charges each CZ
                        its atoms' quanta (the record's cz `heating`).
"""
from __future__ import annotations

import math


def _sign(v: float) -> int:
    return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)


def aod_pass_violations(before: dict, after: dict) -> list[str]:
    """Violations of rules (a) and (b) for one move pass from position map `before` to `after` (atom -> (x, y))."""
    movers = [a for a in before if before[a] != after[a]]
    out = []
    for i, a in enumerate(movers):
        for b in movers[i + 1:]:
            (xa, ya), (xb, yb) = before[a], before[b]
            (xa2, ya2), (xb2, yb2) = after[a], after[b]
            if _sign(ya - yb) == 0 and _sign((ya2 - ya) - (yb2 - yb)) != 0:
                out.append(f"atoms {a},{b} share a row but get different y shifts")
            if _sign(xa - xb) == 0 and _sign((xa2 - xa) - (xb2 - xb)) != 0:
                out.append(f"atoms {a},{b} share a column but get different x shifts")
            if _sign(xa - xb) * _sign(xa2 - xb2) < 0:
                out.append(f"atoms {a},{b} swap column order")
            if _sign(ya - yb) * _sign(ya2 - yb2) < 0:
                out.append(f"atoms {a},{b} swap row order")
    cols = {before[a][0] for a in movers}
    rows = {before[a][1] for a in movers}
    for c in before:
        if c not in movers and any(abs(before[c][0] - x) < 1e-9 for x in cols) and any(abs(before[c][1] - y) < 1e-9 for y in rows):
            out.append(f"atom {c} sits at an active row and column intersection and would be moved too")
    return out


def closest_approach(before: dict, after: dict, a, b) -> tuple[float, float]:
    """(distance, s) of atoms `a` and `b` at their closest during one pass, every mover going in a straight line over the same
    time, so their separation is d0 + s (d1 - d0) for s in [0, 1]; the minimum is closed form."""
    d0 = (before[a][0] - before[b][0], before[a][1] - before[b][1])
    dd = (after[a][0] - after[b][0] - d0[0], after[a][1] - after[b][1] - d0[1])
    n = dd[0] ** 2 + dd[1] ** 2
    s_ = 0.0 if n == 0 else min(1.0, max(0.0, -(d0[0] * dd[0] + d0[1] * dd[1]) / n))
    return math.hypot(d0[0] + s_ * dd[0], d0[1] + s_ * dd[1]), s_


def move_distance_violations(before: dict, after: dict, r_move_min_um: float, partner_dip_frac: float = 0.0) -> list[str]:
    """Violations of rule (c) for one pass: a pair of atoms, at least one moving, that comes closer on the way than
    min(`r_move_min_um`, its distance before, its distance after). A pair that starts or ends within `r_move_min_um` (CZ
    partners meeting or parting; L1 sets `r_move_min_um` to `gate_spacing_um` on Rb) may come closer than that floor by
    `partner_dip_frac` of it on the way (L1's `move_partner_dip_frac`): two straight paths converging on their spacing at an
    angle dip slightly below it before they arrive. Every other pair keeps the full floor."""
    out, atoms = [], sorted(before)
    for i, a in enumerate(atoms):
        for b in atoms[i + 1:]:
            if before[a] == after[a] and before[b] == after[b]:
                continue
            d0, d1 = math.dist(before[a], before[b]), math.dist(after[a], after[b])
            floor = min(r_move_min_um, d0, d1)
            limit = floor * (1 - partner_dip_frac) if min(d0, d1) <= r_move_min_um + 1e-9 else floor
            d, _ = closest_approach(before, after, a, b)
            if d < limit - 1e-9:
                out.append(f"atoms {a},{b} come within {d:.2f} um < {limit:.2f} um during the pass (r_move_min_um {r_move_min_um:g} um"
                           + (f", partners may dip {partner_dip_frac:.0%} below their spacing)" if limit < floor else ")"))
    return out


def aod_report(positions: list, r_move_min_um: float | None = None, partner_dip_frac: float = 0.0) -> list[dict]:
    """One entry per move pass of a compiler position trace (`compile_program(...)["positions"]`); with `r_move_min_um`, rule (c)
    too, partners allowed to dip `partner_dip_frac` below their spacing."""
    rep = []
    for k in range(1, len(positions)):
        before = {int(a): tuple(v) for a, v in positions[k - 1]["pos"].items()}
        after = {int(a): tuple(v) for a, v in positions[k]["pos"].items()}
        v = aod_pass_violations(before, after) + (move_distance_violations(before, after, r_move_min_um, partner_dip_frac) if r_move_min_um else [])
        rep.append({"pass": k, "label": positions[k]["label"], "movers": sum(before[a] != after[a] for a in before), "violations": v})
    return rep


def walk_quanta(ops: list, quanta_per_move: float, recool_on_reset: bool = False, motion=None):
    """Yield (op, {atom: added quanta}) for every op in time order, the counts as they stand when the op starts: each move
    adds `quanta_per_move` per transfer (L1's pick-up and drop-off, on its last leg) and `motion(op)`, what its own distance and
    duration give (`oraql.contracts.transport`); `recool_on_reset` sets an atom's count to zero at each `reset` (the assumption
    that reset includes cooling). The dict is live: it already holds the op's own change when the next op is yielded."""
    nbar: dict = {}
    for o in sorted(ops, key=lambda o: (o["start_us"], o["op_id"])):
        yield o, nbar
        if o["name"] == "reset" and recool_on_reset:
            for a in o["targets"]:
                nbar[a] = 0.0
        elif o["name"] == "move":
            last = not (o.get("segment") and o["segment"][0] < o["segment"][1])     # a routed transfer is picked up and dropped once
            for a in o["targets"]:
                nbar[a] = nbar.get(a, 0.0) + (quanta_per_move if last else 0.0) + (motion(o) if motion else 0.0)


def heating(prog: dict, quanta_per_move: float, recool_on_reset: bool = False, motion=None) -> dict:
    """Mean added motional quanta per atom at the end of the program, and the first time each atom exceeds 1 (`walk_quanta`
    counts them). `max_nbar` is the largest count reached (between resets when `recool_on_reset`)."""
    first_over, peak, moves, nbar = {}, 0.0, {}, {}
    for o, nbar in walk_quanta(prog["ops"], quanta_per_move, recool_on_reset, motion):
        if o["name"] != "move":
            continue
        last = not (o.get("segment") and o["segment"][0] < o["segment"][1])
        for a in o["targets"]:
            moves[a] = moves.get(a, 0) + last
            n = nbar.get(a, 0.0) + (quanta_per_move if last else 0.0) + (motion(o) if motion else 0.0)
            peak = max(peak, n)
            if n > 1 + 1e-12 and a not in first_over:
                first_over[a] = o["start_us"] + o["duration_us"]
    return {"final_nbar": dict(nbar), "first_over_1_us": first_over, "max_nbar": peak,
            "moves_per_atom": moves,
            "in_range": peak <= 1 + 1e-12}


def occupant(cur: dict, site, a=None):
    """The atom other than `a` at `site` in the position map `cur`, or None."""
    return next((c for c in sorted(cur) if c != a and math.dist(site, cur[c]) < 1e-9), None)


def split_pass(pos: dict, targets: dict, park=None) -> list[dict]:
    """Split one planned move pass into sequential sub-passes that each satisfy rules (a) and (b), with no two atoms on
    one site after any sub-pass.

    Greedy: a sub-pass takes movers in atom order while the pass stays feasible and the mover's target is not still
    occupied by an atom that has yet to leave. A single mover with a free target is always feasible. When every
    remaining mover's target is held by another mover (a cycle, such as two atoms swapping sites), one of them first
    moves alone to `park(atom)`, a free site, and goes on to its target in a later sub-pass. Raises ValueError when a
    target is held by an atom that does not move, or when the cycle cannot be broken (no `park`, or no free site)."""
    remaining = {a: t for a, t in targets.items() if pos[a] != t}
    cur = dict(pos)
    passes = []
    while remaining:
        chosen = {}
        for a in sorted(remaining):
            trial = dict(chosen)
            trial[a] = remaining[a]
            if any(math.dist(remaining[a], cur[c]) < 1e-9 for c in cur if c != a and c not in trial):
                continue                                    # target still occupied; move the occupant first
            after = dict(cur)
            after.update(trial)
            if not aod_pass_violations(cur, after):
                chosen = trial
        if chosen:
            passes.append(chosen)
            cur.update(chosen)
            for a in chosen:
                del remaining[a]
            continue
        a = min(remaining)                                  # every mover is blocked
        held = occupant(cur, remaining[a], a)
        if held not in remaining:
            raise ValueError(f"atom {a}'s target {remaining[a]} is held by atom {held}, which does not move in this pass")
        site = park(a) if park is not None else None
        if site is None or occupant(cur, site, a) is not None or any(math.dist(site, t) < 1e-9 for t in remaining.values()):
            raise ValueError(f"atoms {sorted(remaining)} block each other's targets (a cycle) and atom {a} has no free "
                             f"site to wait at (park: {site})")
        passes.append({a: tuple(site)})                     # step aside; the cycle's other movers can now go
        cur[a] = tuple(site)
    return passes


def imaging_spectators(prog: dict, start_positions: dict, zone_of) -> list[dict]:
    """Atoms that sit in a zone while it is imaged without being measured (04 section 3: imaging a zone images every
    atom in its field). Positions over time come from the move ops: an atom is at its old position until its move ends
    (a moving atom counts as in both the old and the new place). `zone_of((x, y))` names the zone of a position."""
    moves = sorted((o for o in prog["ops"] if o["name"] == "move"), key=lambda o: o["start_us"])
    track = {a: [(0.0, 0.0, tuple(p))] for a, p in start_positions.items()}      # atom -> [(t_from, t_to_arrive, pos)]
    for o in moves:
        a = o["targets"][0]
        x, y = track[a][-1][2]
        track[a].append((o["start_us"], o["start_us"] + o["duration_us"], (x + o["params"][0], y + o["params"][1])))

    def time_in(a, zone, t0, t1):
        """Time within [t0, t1) that atom a sits (after arriving, before leaving) in `zone`."""
        segs = track[a]
        tot = 0.0
        for k, (s, arrive, pos) in enumerate(segs):
            leave = segs[k + 1][0] if k + 1 < len(segs) else float("inf")
            if zone_of(pos) == zone:
                tot += max(0.0, min(t1, leave) - max(t0, arrive))
        return tot

    def zones_during(a, t0, t1):
        zs = set()
        segs = track[a]
        for k, (s, arrive, pos) in enumerate(segs):
            leave = segs[k + 1][0] if k + 1 < len(segs) else float("inf")
            if arrive < t1 and leave > t0 or (k == 0 and leave > t0):
                zs.add(zone_of(pos))
            if s < t1 and arrive > t0:                       # in transit into this position during the window
                zs.add(zone_of(pos))
        return zs

    groups = {}
    for o in prog["ops"]:
        if o["name"] == "measure":
            groups.setdefault((o["start_us"], o.get("zone")), []).append(o)
    out = []
    for (t0, zone), ops in sorted(groups.items(), key=lambda kv: kv[0][0]):
        t1 = t0 + ops[0]["duration_us"]
        measured = {a for o in ops for a in o["targets"]}
        others = [a for a in track if a not in measured and zone in zones_during(a, t0, t1)]
        if others:
            out.append({"start_us": t0, "zone": zone, "measured": sorted(measured), "spectators": sorted(others),
                        "time_in_field_us": {a: time_in(a, zone, t0, t1) for a in sorted(others)}})
    return out
