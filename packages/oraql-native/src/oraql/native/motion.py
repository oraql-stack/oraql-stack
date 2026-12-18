# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Motion compilers: how L3 turns one planned move pass (atom -> target position) into AOD passes the hardware can run.

Each AOD pass moves its atoms together on straight lines over the same time. A motion compiler returns the passes in order,
each with the segment numbers of its moves: `segment` [k, n] marks move k of the n moves of one atom's transfer (a routed
pick-up, journey and drop-off), so L3 charges L1's per-move loss and heating once per transfer, on its last segment.

  lane      (default, the lane-routing motion compiler) Keeps the AOD rules (a) and (b) and rule (c) of 04 section 4: no two
            atoms come closer than L1's `r_move_min_um` on the way, nor closer than they start or end (CZ partners, which may
            dip L1's `move_partner_dip_frac` below their spacing as they meet or part). A pass
            that already keeps them is run straight. Otherwise its atoms travel in lanes: horizontal lines midway between
            neighbouring zone rows, which no atom ever sits in. A route lifts the atom from its row into the lane next to it
            (toward the target), runs along the lane to a crossing column, crosses to the lane next to the target's row, runs
            along that lane and sets the atom down. All movers of the pass take their routes together if every segment keeps
            the rules, or one at a time (each straight when that keeps them), whichever takes less time by `duration`, the
            time of one pass from its longest move. A pass that has no route is refused (L3-NO-ROUTE).
  straight  every pass in a straight line, as planned (the compiler before 2026-11-12). Atoms can pass through each other;
            the compiler reports it as L3-MOVE-MIN-DISTANCE warnings. Kept for comparison.

Lanes come from L1: the zone rows `zone_*_y_um` (`oraql.native.compile.zone_geometry`) and `r_move_min_um`; half the smallest row
gap must be at least `r_move_min_um`. Other motion compilers can be added to `MOTION`.
"""
from __future__ import annotations

import math

from oraql.native import feasibility as F

MOTION = ("lane", "straight")
DEFAULT = "lane"


def lanes(rows, r_move_min_um: float) -> list[float]:
    """The y of every lane: midway between neighbouring rows, and half the smallest row gap beyond the outer rows."""
    ys = sorted(set(rows))
    if len(ys) < 2:
        raise ValueError(f"lane routing needs at least two zone rows, got {ys}")
    half = min(b - a for a, b in zip(ys, ys[1:])) / 2
    if half < r_move_min_um:
        raise ValueError(f"L3-NO-ROUTE: half the smallest zone-row gap, {half:g} um, is below r_move_min_um {r_move_min_um:g} um, "
                         "so an atom in a lane would pass a row's atoms too close")
    return [ys[0] - half] + [(a + b) / 2 for a, b in zip(ys, ys[1:])] + [ys[-1] + half]


def _lane_next_to(y: float, toward: float, ls: list) -> float:
    if toward > y + 1e-9:
        return min(l for l in ls if l > y)
    if toward < y - 1e-9:
        return max(l for l in ls if l < y)
    return min(ls, key=lambda l: (abs(l - y), l))          # the same row: the nearer lane, the lower one on a tie


def _crossing_x(x0: float, x1: float, la: float, lb: float, others: dict, r: float) -> float:
    """A column on which an atom can cross from lane `la` to lane `lb`, at least `r` from every atom in the rows between."""
    lo, hi = min(la, lb), max(la, lb)
    xs = sorted({p[0] for p in others.values() if lo < p[1] < hi})
    clear = lambda x: all(abs(x - xa) >= r - 1e-9 for xa in xs)
    gaps = [(a + b) / 2 for a, b in zip(xs, xs[1:]) if b - a >= 2 * r] + ([xs[0] - r, xs[-1] + r] if xs else [])
    return next(x for x in [x1, x0] + sorted(gaps, key=lambda x: (abs(x - x1), x)) if clear(x))


def route(start, end, ls: list, others: dict, r: float) -> list[tuple]:
    """Waypoints after `start` of the lane route to `end` (five; repeated where a leg is not needed), avoiding `others`."""
    (x0, y0), (x1, y1) = start, end
    la, lb = _lane_next_to(y0, y1, ls), _lane_next_to(y1, y0, ls)
    xc = x1 if abs(la - lb) < 1e-9 else _crossing_x(x0, x1, la, lb, others, r)
    return [(x0, la), (xc, la), (xc, lb), (x1, lb), (x1, y1)]


def _merged(start, wps: list) -> list:
    """Waypoints without zero-length legs and with collinear legs joined."""
    pts = [tuple(start)]
    for w in wps:
        if math.dist(w, pts[-1]) < 1e-9:
            continue
        if len(pts) >= 2:
            (ax, ay), (bx, by) = pts[-2], pts[-1]
            if abs((bx - ax) * (w[1] - by) - (by - ay) * (w[0] - bx)) < 1e-9 and (bx - ax) * (w[0] - bx) + (by - ay) * (w[1] - by) > 0:
                pts[-1] = tuple(w)
                continue
        pts.append(tuple(w))
    return pts[1:]


def _ok(cur: dict, sub: dict, r: float, tol: float = 0.0) -> bool:
    after = dict(cur)
    after.update(sub)
    return not F.aod_pass_violations(cur, after) and not F.move_distance_violations(cur, after, r, tol)


def _segments(passes: list) -> list[tuple[dict, dict]]:
    """[(pass, {atom: [k, n]})] numbering each atom's moves over `passes`, for atoms that move more than once."""
    n = {}
    for p in passes:
        for a in p:
            n[a] = n.get(a, 0) + 1
    k, out = {}, []
    for p in passes:
        seg = {}
        for a in p:
            k[a] = k.get(a, 0) + 1
            if n[a] > 1:
                seg[a] = [k[a], n[a]]
        out.append((p, seg))
    return out


def _together(cur: dict, sub: dict, ls: list, r: float, tol: float = 0.0) -> list | None:
    """The movers of `sub` on their lane routes together, five passes at most; None when a leg breaks a rule."""
    others = {a: p for a, p in cur.items() if a not in sub}
    wps = {a: route(cur[a], t, ls, others, r) for a, t in sorted(sub.items())}
    pos, passes = dict(cur), []
    for j in range(5):
        leg = {a: w[j] for a, w in wps.items() if math.dist(w[j], pos[a]) > 1e-9}
        if not leg:
            continue
        if not _ok(pos, leg, r, tol):
            return None
        passes.append(leg)
        pos.update(leg)
    return passes


def _time(passes: list, start: dict, duration) -> float:
    pos, t = dict(start), 0.0
    for p in passes:
        t += duration(max(math.dist(pos[a], w) for a, w in p.items()))
        pos.update(p)
    return t


def _one_by_one(cur: dict, sub: dict, ls: list, r: float, label: str, tol: float = 0.0) -> list:
    """The movers of `sub` one at a time, each straight if that keeps the rules, else on its lane route."""
    pos, passes, left = dict(cur), [], dict(sub)
    while left:
        a = next((a for a in sorted(left) if F.occupant(pos, left[a], a) is None), None)
        if a is None:
            raise ValueError(f"L3-NO-ROUTE: {label}: atoms {sorted(left)} hold each other's targets")
        if _ok(pos, {a: left[a]}, r, tol):
            legs = [left[a]]
        else:
            others = {b: p for b, p in pos.items() if b != a}
            legs = _merged(pos[a], route(pos[a], left[a], ls, others, r))
            here = dict(pos)
            for w in legs:
                if not _ok(here, {a: w}, r, tol):
                    raise ValueError(f"L3-NO-ROUTE: {label}: no lane route keeps atom {a} at least {r:g} um from the others "
                                     f"on its way from {pos[a]} to {left[a]}")
                here[a] = w
        for w in legs:
            passes.append({a: w})
        pos[a] = left.pop(a)
    return passes


def plan(motion: str, pos: dict, targets: dict, *, rows=(), r_move_min_um: float | None = None, partner_dip_frac: float = 0.0,
         aod_split: bool = True, park=None, label: str = "", duration=None) -> list[tuple[dict, dict]]:
    """The AOD passes that take the atoms at `pos` to `targets`: [(pass {atom: position}, segments {atom: [k, n]})]. `rows`: the
    y of the zone rows; `partner_dip_frac`: how far below their spacing partners meeting or parting may come (rule (c));
    `park(atom)`: where a mover may wait while a cycle unwinds (`feasibility.split_pass`); `duration(d_um)`: the time of a pass
    whose longest move is d_um (default: d_um, the path length), to choose between routings."""
    duration = duration or (lambda d: d)
    if motion not in MOTION:
        raise ValueError(f"motion must be one of {MOTION}, not {motion!r}")
    movers = {a: tuple(t) for a, t in targets.items() if tuple(pos[a]) != tuple(t)}
    if not movers:
        return []
    subs = F.split_pass(pos, movers, park=park) if aod_split else [movers]
    if motion == "straight":
        return [(s, {}) for s in subs]
    if r_move_min_um is None:
        raise ValueError("the lane-routing motion compiler needs L1's r_move_min_um")
    ls = lanes(rows, r_move_min_um)
    cur, out = {a: tuple(p) for a, p in pos.items()}, []
    for s in subs:
        if _ok(cur, s, r_move_min_um, partner_dip_frac):
            passes = [s]
        else:
            options = [o for o in (_together(cur, s, ls, r_move_min_um, partner_dip_frac),
                                   _one_by_one(cur, s, ls, r_move_min_um, label, partner_dip_frac)) if o]
            passes = min(options, key=lambda o: _time(o, cur, duration))
        out += _segments(passes)
        cur.update(s)
    return out
