# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""L3 compiler: a `ProgramDocument` of Stim gates -> `NativeProgram` + `CircuitLowering` (04 spec).

Steps: rewrite each statement with the rules of `oraql.native.transpile`; place atoms in a fixed zoned layout and
insert AOD move passes before every CZ layer and every mid-circuit measurement; schedule ASAP with
`native_schedule.schedule`; attach noise from a `CalibrationRecord` (`oraql.native.noise`); fill idle gaps.

Layout: the y of each zone (readout R, storage S, cat-prep entangling zone E1, data entangling zone E2), the zone
half-width and the site pitches are L1 entries of the `PhysicalParameters` document (`zone_*_y_um`, `site_pitch_um`,
...; `zone_geometry`). SLM atoms (the data) never move and sit in E2 at `pitch` spacing. Mobile (AOD) atoms are moved so that
during a CZ layer the illuminated zone holds exactly the pair members (rule 1 of 04 section 2), partners sit at
`gate_spacing_um` and every other atom is at least r_min away (rules 2 and 3). Moves of one pass share a parallel
group. Global order: a move pass starts after the previous CZ layer, and a CZ layer after the pass before it.
How atoms travel is the motion compiler's (`oraql.native.motion`): the default, the lane-routing motion compiler, keeps the
AOD rules and L1's `r_move_min_um` on the way, routing atoms through the lanes between zone rows when a straight pass would not.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field

from oraql.contracts import idle as IDLE
from oraql.contracts import rotation as ROT
from oraql.contracts import transport as TP
from oraql.contracts.versions import version
from oraql.native import feasibility as F
from oraql.native import motion as M
from oraql.native import native_schedule as S
from oraql.native import noise as N
from oraql.native import params as PV
from oraql.native import record as RC
from oraql.native import transpile as TR

ZONE_ENTRIES = {"R": "zone_readout_y_um", "S": "zone_storage_y_um", "E1": "zone_e1_y_um", "E2": "zone_e2_y_um"}
GEOMETRY_ENTRIES = (*ZONE_ENTRIES.values(), "zone_half_width_um", "site_pitch_um", "storage_pitch_um", "storage_offset_um")
RYDBERG_THRESHOLD = 0.01        # V/Omega below which a non-partner counts as decoupled (04 section 2, rule 3)

# Outside the physical envelope: one rule for every diagnostic that says the program asks for something the profile cannot do,
# or that no channel carries. `compile_program` refuses such a program (ValueError) unless the caller names the diagnostic in
# `allow` by its short name (`envelope_name`: "blockade_violation", "global_readout", "move_resonant"), for a study that sizes
# the effect or a check harness that exercises the circuit anyway. The value is what the error tells the caller to do instead.
ENVELOPE = {
    "L3-BLOCKADE-VIOLATION": "no channel carries the blockade of an atom inside r_min (rules 2 and 3 of 04 section 2); place "
                             "the atoms further apart",
    "L3-GLOBAL-READOUT": "the profile's readout images the whole array (readout_scope_local = 0), and no channel carries what "
                         "imaging does to the atoms not measured; measure every atom at once, or use a profile with local readout",
    "L3-MOVE-RESONANT": "the move lasts about a trap period, where its own motion adds more quanta than L1's heating per transfer "
                        "(move_heating_quanta) that the heating model takes as the bound; make the move longer (L1 "
                        "move_min_duration_us)",
}
MOVE_RESONANT_PERIODS = 3.0     # L3-MOVE-RESONANT window: a move of at most this many trap periods (`_resonant_moves`)


def envelope_name(code: str) -> str:
    """The short name `allow` takes for an ENVELOPE code: "L3-GLOBAL-READOUT" -> "global_readout"."""
    return code.removeprefix("L3-").lower().replace("-", "_")


def _allowed(allow, allow_blockade_violation: bool) -> set:
    names = {allow} if isinstance(allow, str) else set(allow or ())
    known = {envelope_name(c) for c in ENVELOPE}
    if names - known:
        raise ValueError(f"allow names {sorted(names - known)}, which are not envelope diagnostics; known: {sorted(known)}")
    return names | ({"blockade_violation"} if allow_blockade_violation else set())


def _check_envelope(diags: list, allowed: set):
    """Raise for the ENVELOPE diagnostics not in `allowed`, every one of them, grouped by code."""
    by: dict = {}
    for d in diags:
        if d["code"] in ENVELOPE and envelope_name(d["code"]) not in allowed:
            by.setdefault(d["code"], []).append(d["message"] + (f" ({d['location']})" if "location" in d else ""))
    if by:
        raise ValueError(" ".join(f"{code}: {'; '.join(msgs)}. Outside the physical envelope: {ENVELOPE[code]}." for code, msgs in by.items())
                         + f" To compile it anyway, for a study or a check harness, pass allow={sorted(envelope_name(c) for c in by)}")


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def check_physical_ref(record: dict, physical: dict | None = None):
    """Raise if `record` was built from another L1 document than `physical` (None: the packaged default): its
    `physical_ref` must be the 16-hex sha256 of that document. A record with an all-zero ref (not derived from a
    document) is not checked."""
    ref, doc = record.get("physical_ref", "0" * 16), PV.document(physical)
    have = sha(doc)
    if ref.strip("0") and ref != have:
        raise ValueError(f"the CalibrationRecord was built from PhysicalParameters {ref}, but the compiler is given {have} "
                         f"(profile {doc.get('profile_id')}): L3 would mix two L1 profiles. Build the record from the same "
                         "parameters (twirl.build_record(params=...)) or pass physical=to_document(params=...) of them")


def check_cz_target(record: dict):
    """Raise unless the record's `cz` is a CZ: the native op `cz` and the rewrite rules of `oraql.native.transpile` mean
    the gate with conditional phase pi, so a record calibrated to another phase (`target_cphase_rad`, L2) cannot be
    lowered as `cz`. A record without the field is a CZ (records before schema 0.2)."""
    t = N.primitives(record)["cz"].get("target_cphase_rad", math.pi)
    if abs((t - math.pi + math.pi) % (2 * math.pi) - math.pi) > 1e-9:
        raise ValueError(f"the record's cz primitive is calibrated to conditional phase {t:.6g} rad, not pi: the native cz is a "
                         f"CZ, and this compiler has no native controlled-phase op for another angle")


def r_min_um(physical: dict | None = None) -> float:
    """Distance at which V/2pi falls to RYDBERG_THRESHOLD * Omega/2pi (9.25 um for the Rb-87 profile). `physical`: a
    PhysicalParameters document (None: the packaged default)."""
    v = PV.values(physical)
    return (v["c6_ghz_um6"] * 1e3 / (RYDBERG_THRESHOLD * v["rabi_two_photon_mhz"])) ** (1 / 6)


def zone_geometry(physical: dict | None = None) -> dict:
    """The array geometry of `physical` (None: the packaged default), from its L1 entries: `zone_y` {zone: y in um},
    `half_width` (an atom with |y - y_zone| below it is in the zone's beam), `pitch` (x spacing of the entangling sites),
    `storage_pitch` and `storage_offset` (x of storage and readout site k: offset + k * storage_pitch)."""
    v = PV.values(physical)
    missing = [n for n in GEOMETRY_ENTRIES if n not in v]
    if missing:
        raise KeyError(f"the PhysicalParameters document {PV.document(physical).get('profile_id')!r} lacks the array "
                       f"geometry {missing}: L3 places atoms from L1. Rebuild it with oraql.physical.physical.to_document "
                       "(from_document fills absent names from the species' profile)")
    return {"zone_y": {z: v[n] for z, n in ZONE_ENTRIES.items()}, "half_width": v["zone_half_width_um"],
            "pitch": v["site_pitch_um"], "storage_pitch": v["storage_pitch_um"], "storage_offset": v["storage_offset_um"]}


def zone_at(pos, geometry: dict) -> str | None:
    """The zone whose beam covers position `pos` (x, y), or None; `geometry` from `zone_geometry`."""
    return next((z for z, zy in geometry["zone_y"].items() if abs(pos[1] - zy) < geometry["half_width"]), None)


def min_pitch_um(physical: dict | None = None, spacing: float | None = None) -> float:
    """Smallest entangling-site pitch at which a pair's partners are r_min from every atom of the next pair (rule 3 of
    04 section 2): r_min + `spacing` (default gate_spacing_um of `physical`)."""
    return r_min_um(physical) + (PV.values(physical)["gate_spacing_um"] if spacing is None else spacing)


@dataclass
class Layout:
    n_atoms: int
    slm: list                        # atoms that never move (data), placed in E2
    pitch: float | None = None       # um between sites in E1 and E2, default site_pitch_um of `physical`
    spacing: float | None = None     # um between CZ partners, default gate_spacing_um of `physical`
    pos: dict = field(default_factory=dict)
    physical: dict | None = field(default=None, repr=False)   # PhysicalParameters document (None: packaged default)

    def __post_init__(self):
        self.geometry = zone_geometry(self.physical)
        self.spacing = PV.values(self.physical)["gate_spacing_um"] if self.spacing is None else self.spacing
        if self.pitch is None:
            self.pitch, least = self.geometry["pitch"], min_pitch_um(self.physical, self.spacing)
            if self.pitch < least:
                raise ValueError(f"site_pitch_um {self.pitch:g} um of the PhysicalParameters document is below r_min + "
                                 f"spacing = {least:.2f} um: two CZ pairs in one zone would blockade each other (04 "
                                 "section 2, rule 3). Fix the L1 entry; an explicit Layout(pitch=...) below it compiles "
                                 "with L3-BLOCKADE-VIOLATION")
        mobile = [a for a in range(self.n_atoms) if a not in self.slm]
        for k, a in enumerate(self.slm):
            self.pos[a] = (k * self.pitch, self.geometry["zone_y"]["E2"])
        for k, a in enumerate(mobile):
            self.pos[a] = self.storage_site(k)
        self._mobile_index = {a: k for k, a in enumerate(mobile)}

    def _column(self, k) -> float:
        return self.geometry["storage_offset"] + k * self.geometry["storage_pitch"]

    def storage_site(self, k):
        return (self._column(k), self.geometry["zone_y"]["S"])

    def zone_at(self, pos) -> str | None:
        return zone_at(pos, self.geometry)

    def zone_of(self, a) -> str | None:
        return self.zone_at(self.pos[a])

    def storage(self, a):
        return self.storage_site(self._mobile_index[a])

    def readout(self, a):
        return (self._column(self._mobile_index[a]), self.geometry["zone_y"]["R"])

    def site_of(self, pos) -> str | None:
        """`<zone>:<k>` of the trap site at `pos`: entangling site k (both CZ partners share it) or storage or readout column k;
        None outside every zone."""
        z = self.zone_at(pos)
        if z is None:
            return None
        k = pos[0] / self.pitch if z in ("E1", "E2") else (pos[0] - self.geometry["storage_offset"]) / self.geometry["storage_pitch"]
        return f"{z}:{round(k)}"

    def site_id(self, atoms) -> str | None:
        """The common site of `atoms` at their current positions, or None if they are at different ones."""
        sites = {self.site_of(self.pos[a]) for a in atoms}
        return sites.pop() if len(sites) == 1 else None


def _diag(code, construct, message, location=None, severity="error"):
    d = {"code": code, "severity": severity, "construct": construct, "layer": "L3", "message": message}
    if location is not None:
        d["location"] = location
    return d


def _pair_targets(layout: Layout, pairs: list, zone: str) -> dict:
    """Target position of every mobile pair member for one CZ layer."""
    tgt = {}
    if zone == "E2":
        for a, b in pairs:
            s, m = (a, b) if a in layout.slm else (b, a)
            if m in layout.slm:
                raise ValueError(f"cz {a} {b}: two SLM atoms cannot be brought together")
            x, y = layout.pos[s]
            tgt[m] = (x + layout.spacing, y)
        return tgt
    sites = [(k * layout.pitch, layout.geometry["zone_y"]["E1"]) for k in range(len(pairs) + 2)]
    claimed = set()
    for a, b in pairs:
        site = None
        for first, second in ((a, b), (b, a)):
            here = layout.pos[first]
            if here in sites and sites.index(here) not in claimed:
                site = sites.index(here); a, b = first, second
                break
        if site is None:
            site = next(k for k in range(len(sites)) if k not in claimed)
        claimed.add(site)
        tgt[a] = sites[site]
        tgt[b] = (sites[site][0] + layout.spacing, sites[site][1])
    return tgt


# ------------------------------------------------------------------ pure helpers over the statement list
def _layers(statements: list) -> list[list[int]]:
    """Statement indices between TICKs; the statements of one layer are lowered together (one Rydberg pulse)."""
    layers, cur = [], []
    for i, st in enumerate(statements):
        if st["kind"] == "tick":
            layers.append(cur); cur = []
        else:
            cur.append(i)
    return layers + [cur]


def _next_use(statements: list) -> dict:
    """(statement index, qubit) -> upper-case name of the next statement that touches the qubit, or None."""
    nxt, following = {}, {}
    for i in range(len(statements) - 1, -1, -1):
        st = statements[i]
        if st["kind"] in ("detector", "observable", "tick"):
            continue
        for q in st["targets"]:
            following[(i, q)] = nxt.get(q)
            nxt[q] = st["name"].upper()
    return following


def _pairs(sts: list) -> list[tuple]:
    """CZ partners of a layer: every CZ, CX and CY target pair."""
    return [tuple(st["targets"][k:k + 2]) for _, st in sts if st["name"] in ("cz", "cx", "cy") for k in range(0, len(st["targets"]), 2)]


def _cz_layer_plan(layout: Layout, pairs: list, li: int, lone_pauli: bool = True) -> tuple[str, dict, list, list]:
    """Zone, move targets, rule-1 diagnostics and spectators for one CZ layer (04 section 2): pair members come together
    in the zone, every other mobile atom in it goes to storage, an SLM atom left in it is a spectator (reported; it gets
    `noise.spectator_channels`, with its Pauli part when `lone_pauli`, i.e. the record has `p_lone_pauli`)."""
    zone = "E2" if any(a in layout.slm for p in pairs for a in p) else "E1"
    tgt = _pair_targets(layout, pairs, zone)
    members = {a for p in pairs for a in p}
    diags, spect = [], []
    for a in range(layout.n_atoms):
        if a not in members and layout.zone_of(a) == zone:
            if a in layout.slm:
                spect.append(a)
                how = "" if lone_pauli else "; the record has no p_lone_pauli (build it with lone_atom=True), so only its departures"
                diags.append(_diag("L3-ZONE-SPECTATOR", "zone_spectator", f"SLM atom {a} sits in {zone} during a CZ: the pulse drives "
                                   f"it alone, it gets the lone-atom channel of the CZ{how}", f"layer {li}"))
            else:
                tgt[a] = layout.storage(a)
    return zone, tgt, diags, spect


def _geometry_diags(layout: Layout, pairs: list, li: int, rmin: float) -> list:
    """Rules 2 and 3 of 04 section 2 on the positions the pulse sees."""
    diags = []
    for a, b in pairs:
        d = math.dist(layout.pos[a], layout.pos[b])
        if abs(d - layout.spacing) > 1e-9:
            diags.append(_diag("L3-BLOCKADE-VIOLATION", "pair_spacing", f"pair {a},{b} at {d:.2f} um", f"layer {li}"))
        for c in range(layout.n_atoms):
            if c in (a, b):
                continue
            dn = min(math.dist(layout.pos[c], layout.pos[a]), math.dist(layout.pos[c], layout.pos[b]))
            if dn < rmin - 1e-9:                             # at the smallest legal pitch dn is r_min to rounding
                diags.append(_diag("L3-BLOCKADE-VIOLATION", "blockade", f"atom {c} at {dn:.2f} um < r_min {rmin:.2f} um "
                                   f"from pair {a},{b}", f"layer {li}"))
    return diags


def _rewrite(i: int, st: dict, following: dict) -> tuple[str, list]:
    """Rule id and native ops of one statement, ordered in three phases: the ops before the grouped op (CZ or measure)
    of every target, the grouped ops, then the rest, so a group's common start sees the pre-rotations of all members.
    A frame restore (MX) is dropped for targets that are reset next or never used again."""
    name = st["name"].upper()
    rule, fn = TR.RULES[name]
    ar = TR.ARITY.get(name, 1)
    seqs = [fn(st["targets"][k:k + ar]) for k in range(0, len(st["targets"]), ar)]
    if name in TR.RESTORE_ELIDED:
        elide = [following.get((i, q)) in TR.RESETS | {None} for q in st["targets"]]
        if all(elide):
            seqs, rule = [q[:-1] for q in seqs], TR.RESTORE_ELIDED[name]
        elif any(elide):
            seqs = [q[:-1] if e else q for q, e in zip(seqs, elide)]
            rule = f"{rule} (restore dropped where reset next)"
    split = [next((m for m, x in enumerate(q) if x[0] in ("cz", "measure")), len(q)) for q in seqs]
    ops = [x for q, m in zip(seqs, split) for x in q[:m]] + [q[m] for q, m in zip(seqs, split) if m < len(q)] + \
          [x for q, m in zip(seqs, split) for x in q[m + 1:]]
    return rule, ops


@dataclass
class _Op:
    name: str
    targets: list
    params: list | None = None
    stmt: int = -1                 # source statement, -1 when inserted by the scheduler (moves)
    group: int | None = None
    zone: str | None = None
    slot: int | None = None
    spectators: list | None = None       # CZ only: unpaired atoms in its zone, which the pulse drives alone
    site: str | None = None              # trap site of its targets (a move: where it goes)
    segment: list | None = None          # move only: [k, n], leg k of the n legs of one atom's routed transfer
    round: int | None = None             # syndrome round, from the program's `round` annotations


class _Builder:
    """Accumulates native ops with their parallel groups and precedence. Global order: a move pass follows the previous
    CZ layer and the previous pass; a CZ layer follows its pass."""

    def __init__(self, layout: Layout, aod_split: bool = False, feedforward_wait: bool = False, feedforward_latency_us: float = 0.0,
                 transport: bool = True, round_of: dict | None = None, motion: str = M.DEFAULT, r_move_min_um: float | None = None,
                 partner_dip_frac: float = 0.0):
        self.layout = layout
        self.motion = motion              # the motion compiler (oraql.native.motion)
        self.r_move_min_um = r_move_min_um
        self.partner_dip_frac = partner_dip_frac
        self.pass_duration = None         # d_um -> us of a pass, for the motion compiler's choice (set by compile_program)
        self.transport = transport        # L1 transport_available: False refuses every move (L3-NO-TRANSPORT)
        self.round_of = round_of or {}    # statement index -> syndrome round
        self.round = None                 # round of the layer being built (for the moves it inserts)
        self.feedforward_latency_us = feedforward_latency_us
        self.aod_split = aod_split
        self.feedforward_wait = feedforward_wait
        self.measures: list = []          # ids of measure ops so far (feedforward_wait)
        self.ops: list[_Op] = []
        self.after: dict[int, list] = {}
        self.next_group = 0
        self.last_cz_layer: list = []
        self.last_pass: list = []
        self.slot = 0
        self.positions = [{"label": "start", "pos": dict(layout.pos)}]

    def new_group(self) -> int:
        self.next_group += 1
        return self.next_group - 1

    def add(self, op: _Op, after=None) -> int:
        op.round = self.round if op.stmt < 0 else self.round_of.get(op.stmt)
        if op.site is None:
            op.site = self.layout.site_id(op.targets)
        self.ops.append(op)
        if after is not None:
            self.after[len(self.ops) - 1] = list(after)
        return len(self.ops) - 1

    def move_pass(self, targets: dict, label: str):
        movers = {a: t for a, t in targets.items() if self.layout.pos[a] != t}
        if not movers:
            return
        if not self.transport:
            raise ValueError(f"L3-NO-TRANSPORT: {label} needs atoms {sorted(movers)} moved, but the PhysicalParameters document says "
                             "transport_available = 0 (a static array). This compiler never invents transport; a layout for a static "
                             "array (CZs only between neighbours) is not implemented yet")
        # 04 section 4: an infeasible pass becomes sequential feasible sub-passes (aod_split), each routed by the motion compiler
        passes = M.plan(self.motion, self.layout.pos, movers, rows=self.layout.geometry["zone_y"].values(),
                        r_move_min_um=self.r_move_min_um, partner_dip_frac=self.partner_dip_frac, aod_split=self.aod_split, park=self._park, label=label,
                        duration=self.pass_duration)
        for k, (sub, seg) in enumerate(passes):
            self._one_pass(sub, label if len(passes) == 1 else f"{label} ({k + 1}/{len(passes)})", seg)

    def _park(self, a):
        """Where a mobile atom waits while a cycle of moves (atoms swapping sites) unwinds: its own storage site, which
        no other atom uses. None for an SLM atom."""
        return self.layout.storage(a) if a in self.layout._mobile_index else None

    def _one_pass(self, movers: dict, label: str, segment: dict | None = None):
        g = self.new_group()
        prev = list(self.last_cz_layer) + list(self.last_pass) + \
            ([(m, self.feedforward_latency_us) for m in self.measures] if self.feedforward_wait else [])
        ids = []
        for a, t in sorted(movers.items()):
            x0, y0 = self.layout.pos[a]
            ids.append(self.add(_Op("move", [a], [t[0] - x0, t[1] - y0], group=g, site=self.layout.site_of(t),
                                    segment=(segment or {}).get(a)), after=prev))
        self.layout.pos.update(movers)
        for a in sorted(movers):                     # two atoms in one tweezer collide; the move planning must never do it
            other = F.occupant(self.layout.pos, self.layout.pos[a], a)
            if other is not None:
                raise RuntimeError(f"{label}: atoms {a} and {other} would share the site {self.layout.pos[a]}")
        self.last_pass = ids
        self.positions.append({"label": label, "pos": dict(self.layout.pos)})


def compile_program(doc: dict, record: dict, layout: Layout, native_target: str = "zoned_e1_e2_r", corr_loss: bool = True,
                    aod_split: bool = True, imaging_dephasing: bool = True, feedforward_wait: bool = False,
                    physical: dict | None = None, leakage: str = "as_loss", move_timing: str = "distance",
                    drop_unknown: bool = False, motion: str = M.DEFAULT, allow: tuple | set | frozenset = (),
                    allow_blockade_violation: bool = False) -> dict:
    """Returns {"native_program", "circuit_lowering", "positions", "diagnostics"} (contract documents plus layout trace).
    `layout` is not modified. Defaults (decided 2026-10-15): `aod_split` splits move passes that break the AOD rules of
    04 section 4 into feasible sequential sub-passes (`oraql.native.feasibility`); `imaging_dephasing` applies 04
    section 3, an atom in a zone while it is imaged without being measured gets Z error `local_imaging_dephasing`
    (per readout duration, scaled by its time in the field); `corr_loss` uses the CZ's correlated loss; `leakage`
    "as_loss" counts the record's leakage as loss, "track" emits it as `leak` channels (`oraql.native.noise`). Optional:
    `feedforward_wait` makes every move pass wait for all earlier measurements plus `feedforward_latency_us`, so a
    later step can depend on their results (repeat-until-success). The heating range between resets is checked
    (`L3-HEATING-RANGE`, warning) under the profile flag `reset_recools_motion`. L1 values (r_min, partner spacing,
    feed-forward latency, imaging dephasing, move heating) come from `physical`, a PhysicalParameters document (None:
    the packaged default); `layout.physical` must be the same document. `move_timing` "distance" (default) times each move pass by its longest move (`noise.move_duration`, L1
    move_max_accel_um_us2 and move_min_duration_us), and its moves' dephasing by that duration (`noise.move_pauli1`).
    Echo (`echo_policy`): the program's `echo` and `echo_min_us` (the circuit layer's choice), else the record's
    `idle.echo.crossover_us` (L2's). The program's threshold echoes every wait of an atom at least that long, unless its moves leave
    too little of it to refocus; the record's crossover is where the choice per stretch starts (`_choose_echoes`), which keeps the
    echoed waits the stretch is charged least for. An echoed wait gets a CPMG-2 echo (`_echo_pulses`), and every
    idle and move is charged as echoed (T2) or not (T2*), with `echoed` on the op; the static detuning that the
    ops' own T2* leaves out (a stretch of several ops, an echo that moves keep from balancing) is one channel per stretch
    (`_detuning_noise`), and so is the dephasing of the quanta its moves added (`_heat_noise`). A program that needs a move on a profile with
    `transport_available` 0 is refused (`L3-NO-TRANSPORT`). `motion` names the motion compiler (`oraql.native.motion`): "lane"
    (default, the lane-routing motion compiler) keeps rule (c), L1's `r_move_min_um` during a move pass, by routing atoms through
    the lanes between zone rows, and refuses a pass it cannot route (`L3-NO-ROUTE`); "straight" moves in straight lines and
    reports breaches of rule (c) as `L3-MOVE-MIN-DISTANCE` warnings. A routed transfer's moves carry `segment` [k, n]; L1's loss
    and heating per move are charged on its last, the idle over their own duration on every one.
    A program outside the physical envelope (`ENVELOPE`) is refused with a ValueError that names every breach: a CZ layer with a
    non-partner closer than r_min to a pair, or partners not at `gate_spacing_um` (`L3-BLOCKADE-VIOLATION`, rules 2 and 3); a
    readout of some atoms on a profile whose readout images the whole array (`readout_scope_local` 0, `L3-GLOBAL-READOUT`); a
    move near the trap period that adds more quanta than L1's heating per transfer (`L3-MOVE-RESONANT`, `_resonant_moves`).
    `allow` names the ones to compile anyway (short names, `envelope_name`, e.g. {"global_readout"}), each kept as an error
    diagnostic, for a study that sizes the effect or a check harness; `allow_blockade_violation=True` is the older spelling of
    allow={"blockade_violation"}. Ops carry their trap site (`site_id`) and syndrome round (`round_index`, from `round` annotations), and
    every channel its `origin`. Gate names are read in any case. A statement with no rewrite rule raises; `drop_unknown=True` drops it with an `L4-UNKNOWN-STATEMENT` diagnostic
    instead. Noise statements are always dropped with that diagnostic as a warning: the record supplies the noise. The
    record must come from the same L1 document as `physical` (`check_physical_ref`), and its `cz` must be a CZ
    (`check_cz_target`)."""
    if doc["dialect"] != "stim":
        raise ValueError("the compiler reads dialect `stim` documents")
    if leakage not in N.LEAKAGE:
        raise ValueError(f"leakage must be one of {N.LEAKAGE}, not {leakage!r}")
    if move_timing not in N.MOVE_TIMING:
        raise ValueError(f"move_timing must be one of {N.MOVE_TIMING}, not {move_timing!r}")
    if motion not in M.MOTION:
        raise ValueError(f"motion must be one of {M.MOTION}, not {motion!r}")
    allowed = _allowed(allow, allow_blockade_violation)
    check_physical_ref(record, physical)
    if layout.physical is not physical and sha(PV.document(layout.physical)) != sha(PV.document(physical)):
        raise ValueError("the Layout was placed from another PhysicalParameters document than the one compile_program is "
                         "given: pass the same document as Layout(physical=...) and physical=...")
    check_cz_target(record)
    layout = copy.copy(layout)
    layout.pos = dict(layout.pos)
    statements = [dict(st, name=st["name"].lower()) if "name" in st else st for st in doc["statements"]]   # one spelling: 05 section 1
    for i, st in enumerate(statements):
        if st.get("kind") in ("gate", "measure", "reset") and any(t < 0 for t in st.get("targets", [])):
            raise ValueError(f"statement {i}: `{st['name']}` on {st['targets']} is classically controlled by a measurement record "
                             "target (rec[-k], feed-forward), which the compiler does not support yet: every lowered op has "
                             "feed_forward 'none'")
    following = _next_use(statements)
    pv = PV.values(physical)
    rmin = r_min_um(physical)
    policy = echo_policy(doc, record)
    b = _Builder(layout, aod_split, feedforward_wait, pv["feedforward_latency_us"], bool(pv.get("transport_available", 1)),
                 _rounds(statements), motion, pv.get("r_move_min_um"), pv.get("move_partner_dip_frac", 0.0))
    b.pass_duration = ((lambda d: N.move_duration(d, pv["move_max_accel_um_us2"], pv["move_min_duration_us"])) if move_timing == "distance"
                       else (lambda d: pv["move_duration_us"]))
    diags, lowered = [], []

    for li, layer in enumerate(_layers(statements)):
        sts = [(i, statements[i]) for i in layer]
        b.round = b.round_of.get(layer[-1]) if layer else b.round
        pairs = _pairs(sts)
        zone, spect = None, []
        if pairs:
            zone, tgt, d, spect = _cz_layer_plan(layout, pairs, li, "p_lone_pauli" in N.primitives(record)["cz"])
            diags += d
            b.move_pass(tgt, f"layer {li}: CZ in {zone}")
            diags += _geometry_diags(layout, pairs, li, rmin)
        to_readout = {a: layout.readout(a) for _, st in sts if st["kind"] == "measure" for a in st["targets"] if a not in layout.slm}
        if to_readout:
            b.move_pass(to_readout, f"layer {li}: to readout")
        cz_group = b.new_group() if pairs else None
        this_cz, meas_group = [], None
        for i, st in sts:
            if st["kind"] in ("detector", "observable", "annotation"):
                lowered.append({"circuit_op": i, "native_ops": [], "rule": "annotation", "exact": True, "feed_forward": "none"})
                continue
            if st["name"].upper() not in TR.RULES:
                if st["kind"] == "noise":
                    diags.append(_diag("L4-UNKNOWN-STATEMENT", st["name"], f"noise statement `{st['name']}` dropped: the native "
                                       "program takes its noise from the CalibrationRecord", f"statement {i}", severity="warning"))
                elif drop_unknown:
                    diags.append(_diag("L4-UNKNOWN-STATEMENT", st["name"], f"no rewrite rule for `{st['name']}`, dropped "
                                       "(drop_unknown=True)", f"statement {i}"))
                else:
                    raise ValueError(f"statement {i}: no rewrite rule for `{st['name']}` (rules: "
                                     f"{', '.join(sorted(n.lower() for n in TR.RULES))}); the compiled program would be a "
                                     "different circuit. Pass drop_unknown=True to drop it with a diagnostic")
                lowered.append({"circuit_op": i, "native_ops": [], "rule": "dropped", "exact": False, "feed_forward": "none"})
                continue
            if st["name"].upper() in TR.NON_CLIFFORD:
                diags.append(_diag("L4-NON-CLIFFORD", st["name"], f"`{st['name']}` lowers to a non-Clifford rz; a Clifford "
                                   "backend (Stim text, the sinter path) cannot run it", f"statement {i}", severity="warning"))
            if st["kind"] == "measure" and meas_group is None:
                meas_group = b.new_group()
            rule, nops = _rewrite(i, st, following)
            native = []
            for nname, atoms, prm in nops:
                if nname == "cz":
                    j = b.add(_Op("cz", atoms, None, i, cz_group, zone, spectators=None if this_cz else spect or None),
                              after=b.last_pass)        # the layer's spectators go on its first CZ: one pulse each
                    this_cz.append(j)
                elif nname == "measure":
                    j = b.add(_Op("measure", atoms, None, i, meas_group, layout.zone_of(atoms[0]), b.slot))
                    b.slot += 1
                    b.measures.append(j)
                else:
                    j = b.add(_Op(nname, atoms, prm, i))
                native.append(j)
            lowered.append({"circuit_op": i, "native_ops": native, "rule": rule, "exact": True, "feed_forward": "none"})
        if this_cz:
            b.last_cz_layer = this_cz
    lowered += [{"circuit_op": i, "native_ops": [], "rule": "tick", "exact": True, "feed_forward": "none"}
                for i, st in enumerate(statements) if st["kind"] == "tick"]
    if not pv.get("readout_scope_local", 1):
        for li, layer in enumerate(_layers(statements)):
            meas = {a for i in layer if statements[i]["kind"] == "measure" for a in statements[i]["targets"]}
            if meas and len(meas) < layout.n_atoms:
                diags.append(_diag("L3-GLOBAL-READOUT", "global_readout", f"a readout of {len(meas)} of {layout.n_atoms} atoms "
                                   "images the whole array (readout_scope_local = 0): the atoms not measured are imaged too",
                                   f"layer {li}"))
    if pv.get("r_move_min_um"):
        for k in range(1, len(b.positions)):
            for v in F.move_distance_violations(b.positions[k - 1]["pos"], b.positions[k]["pos"], pv["r_move_min_um"],
                                            pv.get("move_partner_dip_frac", 0.0)):
                diags.append(_diag("L3-MOVE-MIN-DISTANCE", "move_min_distance", v, b.positions[k]["label"], severity="warning"))
    _check_envelope(diags, allowed)                 # the breaches known before scheduling; the moves' after (`_resonant_moves`)
    out = _assemble(doc, record, layout, b, lowered, diags, native_target, corr_loss, imaging_dephasing, pv, leakage,
                    move_timing, policy, motion)
    _check_envelope(diags, allowed)
    return out


def _rounds(statements: list) -> dict:
    """Statement index -> syndrome round: the `r` of the last `round` annotation before it (ProgramDocument 0.2), absent before
    the first."""
    out, r = {}, None
    for i, st in enumerate(statements):
        if st["kind"] == "annotation" and st.get("name") == "round":
            r = int(st["args"][0])
        if r is not None:
            out[i] = r
    return out


def echo_policy(doc: dict, record: dict) -> dict:
    """The NativeProgram's `echo`: which waits are echoed and who decided (the layering of 2026-11-02). The circuit layer's
    `ProgramDocument.echo` false turns it off and its `echo_min_us` sets the crossover; otherwise the CalibrationRecord's
    `idle.echo.crossover_us`, which L2 derives from L1. A record without an echo model and a program that says nothing give no
    echo and the record's T2 for every wait, as before schema 0.4 (`source` "none"); such a record cannot echo without the
    program's `echo_min_us`. `rule` says how the waits were chosen (NativeProgram 1.3): "threshold", the program's
    `echo_min_us` wait by wait, exactly as the circuit layer set it; "stretch", the record's crossover as the start of a search
    over each stretch (`_choose_echoes`), since the crossover is that of an isolated wait of a cold atom and L2 cannot see a
    stretch's other waits or the quanta its moves add (decided 2026-12-04)."""
    model = record["idle"].get("echo")
    if doc.get("echo") is False:
        return {"enabled": False, "source": "program"}
    if "echo_min_us" in doc:
        return {"enabled": True, "min_us": float(doc["echo_min_us"]), "source": "program", "rule": "threshold"}
    if model is not None:
        return {"enabled": True, "min_us": model["crossover_us"], "source": "record", "rule": "stretch"}
    if doc.get("echo") is True:
        raise ValueError("the program asks for echo, but the CalibrationRecord has no echo model (idle.echo, schema 0.4) to take the "
                         "crossover from: rebuild the record, or give the program's echo_min_us")
    return {"enabled": False, "source": "none"}


def _add_imaging_dephasing(native_ops: list, start_pos: dict, readout_us: float, p_full: float, zone_of):
    """Attach Z error `p_full` (per readout duration) to each imaging spectator, on its op that overlaps the imaging
    window most."""
    prog = {"ops": native_ops}
    for ev in F.imaging_spectators(prog, start_pos, zone_of):
        t0, t1 = ev["start_us"], ev["start_us"] + readout_us
        for a in ev["spectators"]:
            mine = [o for o in native_ops if a in o["targets"] and o["start_us"] < t1 and o["start_us"] + o["duration_us"] > t0]
            if not mine:
                continue
            frac = ev["time_in_field_us"][a] / readout_us
            if frac <= 0:
                continue                                   # only in transit through the field
            ov = lambda o: min(t1, o["start_us"] + o["duration_us"]) - max(t0, o["start_us"])
            host = max(mine, key=ov)
            host["noise"].append(dict(kind="pauli1", targets=[a], p=[0.0, 0.0, min(1.0, p_full * frac)], origin="imaging"))


def _echo_spots(free: list, wait: tuple, dur: float, sep: float | None = None) -> tuple | None:
    """Start times of the two pulses (each `dur` long) of a CPMG-2 echo in the `wait` (start, end), inside the atom's `free` intervals:
    first the separation nearest `sep` (default half the wait, the condition for refocusing a static detuning,
    `idle.unrefocused_us`), then the pair nearest the wait's middle, which also cancels a linear drift. None if both do not fit.
    Ranks are compared to 1e-6 us, so rounding picks nothing."""
    s, e = wait
    sep = (e - s) / 2 if sep is None else sep
    spots = [(f0, f1 - dur) for f0, f1 in free if f1 - f0 >= dur]      # where a pulse may start
    best = None
    for i, (a0, a1) in enumerate(spots):
        for b0, b1 in spots[i:]:
            lo, hi = max(b0 - a1, dur), b1 - a0                        # separations this pair of intervals allows
            if hi < lo:
                continue
            d = min(max(sep, lo), hi)
            mid = s + (e - s - d - dur) / 2
            t1 = min(max(mid, a0, b0 - d), a1, b1 - d)
            t2 = min(max(t1 + d, b0), b1)
            key = (round(abs(t2 - t1 - sep), 6), round(abs(t1 - mid), 6), t1)
            if best is None or key < best[0]:
                best = (key, (t1, t2))
    return best and best[1]


def _balance_stretch(waits: list, dur: float):
    """Move the pulses of the echoed waits of one stretch (`_detuning_noise`) so that the whole stretch's signed time B is as near 0 as
    the moves allow: the sign of each echoed wait's b = wait - 2 separation is free, so it can cancel the stretch's unechoed waits and
    the rest. The b needed is shared in proportion to the waits' lengths, then what a wait cannot give is asked of the next.
    Each wait is a dict `span`, `free`, `starts` (None: no pulses); `starts` is replaced. Returns whether the stretch's echoes refocus
    its other waits too, to less than their own T2* would charge (B^2 below the sum of t^2 over their idles and moves): those waits
    then count as echoed."""
    echoed = [w for w in waits if w["starts"]]
    if not echoed:
        return False
    length = lambda w: w["span"][1] - w["span"][0]
    b = lambda w: length(w) - 2 * (w["starts"][1] - w["starts"][0])
    total = sum(length(w) for w in waits if not w["starts"]) + sum(b(w) for w in echoed)
    whole = sum(length(w) for w in echoed)
    def shift(w, db):
        starts = _echo_spots(w["free"], w["span"], dur, (length(w) - (b(w) + db)) / 2)
        was, w["starts"] = b(w), starts
        return b(w) - was
    for w in echoed:
        if abs(total) > 1e-6:
            total += shift(w, -total * length(w) / whole)      # each wait's share, of what is left
        whole -= length(w)
    for w in echoed:
        if abs(total) > 1e-6:
            total += shift(w, -total)
    parts = []                                                 # the idles and moves of the waits without pulses
    for w in waits:
        if not w["starts"]:
            parts += [f1 - f0 for f0, f1 in w["free"]] + [w["free"][k + 1][0] - w["free"][k][1] for k in range(len(w["free"]) - 1)]
    return total * total < sum(t * t for t in parts)


def _echo_pulses(native_ops: list, n_atoms: int, record: dict, corr_loss: bool, leakage: str, min_us: float,
                 rule: str = "threshold", heat=None, total_us: float | None = None) -> tuple[list, dict]:
    """X(pi) pulses of the echo policy, and the echoed waits {atom: [(start, end)]}. A wait is the time of an atom between two of
    its gates, measurements or resets (moves do not end a wait); an echo is two pulses half the wait apart, or as near to that as
    the atom's moves allow (`_echo_spots`). The pair is the identity, so no Pauli frame is tracked. A wait with no room for both
    pulses gets none.
    Rule "threshold" (the program's `echo_min_us`): every wait at least `min_us` long gets an echo, unless its moves fill it so that
    it would refocus less than a balanced echo of `min_us` does (`idle.refocuses`). Rule "stretch" (the record's crossover): that
    choice is where a search over each stretch starts (`_choose_echoes`), which keeps the set of echoed waits that the compiler
    charges least. Either way the pulses of a stretch, the waits between ops that do not commute with Z, are then moved to balance
    the stretch as a whole (`_balance_stretch`); if that refocuses the waits without pulses as well, they count as echoed. What it
    leaves unrefocused of a static detuning is charged by `_detuning_noise`. `heat` (atom -> `_Quanta`, None: no `idle.thermal`)
    and `total_us` (the program's end) are for the stretch rule's charge."""
    dur = N.pulse_entry("rx", [math.pi], record)["duration_us"]
    pulse = lambda a: N.noise_for("rx", [a], record, corr_loss=corr_loss, leakage=leakage, params=[math.pi])
    out, nid, windows = [], max((o["op_id"] for o in native_ops), default=-1) + 1, {}
    for a in range(n_atoms):
        mine = sorted((o for o in native_ops if a in o["targets"]), key=lambda o: o["start_us"])
        anchors = [o for o in mine if o["name"] != "move"]
        stretches, openers = [[]], [None]
        for prev, nxt in zip(anchors, anchors[1:]):
            s, e = prev["start_us"] + prev["duration_us"], nxt["start_us"]
            if prev["name"] not in ("cz", "rz"):
                stretches.append([])
                openers.append(prev["name"])
            free, moves, t = [], [], s                     # free intervals of the atom inside the wait, and its moves
            for o in mine:
                if o["name"] == "move" and s <= o["start_us"] < e:
                    free.append((t, o["start_us"]))
                    moves.append(o)
                    t = o["start_us"] + o["duration_us"]
            free.append((t, e))
            spots = _echo_spots(free, (s, e), dur)
            starts = spots if spots and e - s >= min_us else None
            if starts and not IDLE.refocuses(e - s, IDLE.unrefocused_us(e - s, starts[1] - starts[0]), min_us):
                starts = None
            stretches[-1].append(dict(span=(s, e), free=free, moves=moves, spots=spots, starts=starts))
        if rule == "stretch":
            # as `_stretches` charges them: a stretch needs an op that opened it; the last one runs on to the program's end if
            # the atom's last op commutes with Z, and is then charged only if a gate (not a measurement or reset) opened it
            ends_open = bool(anchors) and anchors[-1]["name"] in ("cz", "rz") and total_us is not None
            end = anchors[-1]["start_us"] + anchors[-1]["duration_us"] if anchors else 0.0
            ctx = dict(record=record, dur=dur, p_pulse=sum(_error(c) for c in pulse(a)), heat=heat.get(a) if heat else None, atom=a)
            for k, waits in enumerate(stretches):
                last = k == len(stretches) - 1
                charged = openers[k] is not None and not (last and ends_open and openers[k] in ("measure", "reset"))
                tail = (end, total_us - end) if last and ends_open else None
                if any(w["spots"] for w in waits):
                    _choose_echoes(waits, dict(ctx, charged=charged, tail=tail))
        for waits in stretches:
            refocused = _balance_stretch(waits, dur)
            for w in waits:
                if w["starts"] or refocused:
                    windows.setdefault(a, []).append(w["span"])
                for t0 in w["starts"] or ():
                    out.append(dict(op_id=nid, name="rx", targets=[a], start_us=t0, duration_us=dur, source_op=-1, params=[math.pi],
                                    noise=[dict(c, origin=f"echo:{c['origin']}") for c in pulse(a)]))
                    nid += 1
    return out, windows


ERROR_ENTRIES = {"pauli1": (0, 1, 2), "loss": (0,), "leak": (0,), "amplitude_damping": (0,)}
"""Per kind of a one-atom channel, the entries of `p` that are error probabilities (a `leak` channel's second entry is the
probability that the leaked atom reads as one, not an error)."""


def _error(ch: dict) -> float:
    """The probability that one-atom channel `ch` does anything: the sum of its `ERROR_ENTRIES`."""
    if ch["kind"] not in ERROR_ENTRIES:
        raise ValueError(f"no error probability defined for a {ch['kind']} channel on an echo pulse")
    return sum(ch["p"][k] for k in ERROR_ENTRIES[ch["kind"]])


class _Quanta:
    """The added motional quanta of one atom over time, as `feasibility.walk_quanta` counts them: `before(t)` those an op starting
    at t carries in (every move or reset that started earlier has acted)."""

    def __init__(self, events: list):
        self.events = sorted(events)                       # (start_us, quanta once the op has acted)

    def before(self, t: float, eps: float = 1e-9) -> float:
        n = 0.0
        for t0, after in self.events:
            if t0 >= t - eps:
                break
            n = after
        return n


def _quanta(native_ops: list, pv: dict, motion_q) -> dict:
    """{atom: `_Quanta`} from the program's moves and resets, counted by `feasibility.walk_quanta` (echo pulses add none, so this
    holds before they are placed)."""
    out: dict = {}
    acted, nbar = [], {}
    for o, nbar in F.walk_quanta(native_ops, pv["move_heating_quanta"], bool(pv["reset_recools_motion"]), motion_q):
        for t0, a in acted:                                # the live count now holds the previous op's change
            out.setdefault(a, []).append((t0, nbar.get(a, 0.0)))
        acted = [(o["start_us"], a) for a in o["targets"]] if o["name"] in ("move", "reset") else []
    for t0, a in acted:
        out.setdefault(a, []).append((t0, nbar.get(a, 0.0)))
    return {a: _Quanta(ev) for a, ev in out.items()}


def _stretch_cost(waits: list, chosen: tuple, ctx: dict) -> tuple[float, list, bool]:
    """What the compiler charges a stretch's atom for its waits when the waits `chosen` (indices) carry an echo: the pulses, the idle
    of every piece (echoed T2 or unechoed T2*, `noise.idle_pauli1`, and its trap loss, since the pulses take time from the idles),
    the static detuning beyond the pieces' own T2* (`noise.detuning`, as `_detuning_noise`) and the heat dephasing
    (`noise.heat_dephasing`, as `_heat_noise`), each as the sum of its probabilities: a loss weighs as much as a Pauli error. A
    move's own loss and the CZs are the same for every choice and left out. The stretch is balanced
    first (`_balance_stretch`). Returns (cost, the balanced waits, whether the pulses refocus the waits without them).
    `tests/test_echo.py` checks this against the charges of compiled programs."""
    rec, dur, a = ctx["record"], ctx["dur"], ctx["atom"]
    ws = [dict(w, starts=w["spots"] if i in chosen else None) for i, w in enumerate(waits)]
    refocused = _balance_stretch(ws, dur)
    cost = 2 * len(chosen) * ctx["p_pulse"]
    parts = []                                             # (signed time, start, echoed) of its idles and moves, in time order
    for w in ws:
        echoed = bool(w["starts"]) or refocused
        cuts = sorted(w["starts"] or ())
        pieces = [(f0, f1, False) for f0, f1 in w["free"]] + [(o["start_us"], o["start_us"] + o["duration_us"], True) for o in w["moves"]]
        for f0, f1, is_move in sorted(pieces):
            segs = [(f0, f1)]
            if not is_move:                                # the pulses sit in free time and split its idle
                for c in cuts:
                    segs = [x for s0, s1 in segs for x in ((s0, min(s1, c)), (max(s0, c + dur), s1))]
            for s0, s1 in segs:
                if s1 - s0 > 1e-9 or is_move:              # `noise.fill_idle` makes no idle of 1e-9 us or less
                    sign = 1 - 2 * (sum(1 for c in cuts if c + dur <= s0 + 1e-9) % 2)
                    parts.append((sign * (s1 - s0), s0, echoed))
    if ctx["tail"] and ctx["tail"][1] > 1e-9:
        parts.append((ctx["tail"][1], ctx["tail"][0], False))   # the unechoed idle to the program's end
    for t, _, echoed in parts:
        cost += sum(N.idle_pauli1(abs(t), rec, echoed)) + N.idle_loss(abs(t), rec)
    if not ctx["charged"]:
        return cost, ws, refocused
    b = sum(t for t, *_ in parts)
    own = sum(t * t for t, _, echoed in parts if not echoed)
    cost += sum(sum(c["p"]) for c in N.detuning(a, b * b - own, rec))
    q, thermal = ctx["heat"], rec["idle"].get("thermal")
    if thermal and parts:
        left, var, after = 0.0, 0.0, None
        for t, t0, _ in reversed(parts):
            v = IDLE.heat_variance(q.before(t0) if q else 0.0, thermal)
            if after is not None:
                var += (after - v) * left * left
            after, left = v, left + t
        cost += sum(sum(c["p"]) for c in N.heat_dephasing(a, (var + after * left * left) / 2))
    return cost, ws, refocused


ECHO_SEARCH_PASSES = 20     # passes of `_choose_echoes` over a stretch's waits; each pass that changes nothing ends it


def _choose_echoes(waits: list, ctx: dict) -> None:
    """Set the `starts` of one stretch's waits to the set of echoed waits the compiler charges least (`_stretch_cost`): from the
    threshold rule's choice, toggle one wait at a time, in time order, and keep a toggle that lowers the cost by more than
    rounding; repeat until a pass keeps none. Only waits with room for the pulses (`spots`) take part."""
    cand = [i for i, w in enumerate(waits) if w["spots"]]
    if not cand:
        return
    chosen = {i for i in cand if waits[i]["starts"]}
    best = _stretch_cost(waits, tuple(sorted(chosen)), ctx)[0]
    for _ in range(ECHO_SEARCH_PASSES):
        kept = False
        for i in cand:
            trial = chosen ^ {i}
            c = _stretch_cost(waits, tuple(sorted(trial)), ctx)[0]
            if c < best - 1e-12 * max(best, 1e-300) - 1e-18:
                chosen, best, kept = trial, c, True
        if not kept:
            break
    for i, w in enumerate(waits):
        w["starts"] = w["spots"] if i in chosen else None


def _is_echo(o: dict) -> bool:
    return o["name"] == "rx" and o["source_op"] == -1


def _stretches(native_ops: list, n_atoms: int):
    """Yield (atom, its ops) of every stretch: the idles, moves, CZs, `rz` and echo pulses of an atom between two ops that do not
    commute with its Z (before its first op it carries no qubit). The program's end closes the last one if the atom still holds
    a qubit then: not after its last measurement or reset, which leave it in a Z eigenstate."""
    for a in range(n_atoms):
        mine = sorted((o for o in native_ops if a in o["targets"]), key=lambda o: (o["start_us"], o["op_id"]))
        stretch, opener = [], None
        for o in mine:
            if o["name"] in ("idle", "move", "cz", "rz") or _is_echo(o):
                stretch.append(o)
                continue
            if opener and stretch:
                yield a, stretch
            stretch, opener = [], o["name"]
        if opener not in (None, "measure", "reset") and stretch:
            yield a, stretch


def _signed(stretch: list):
    """(op, its signed time +-t) of the stretch's idles and moves, the sign flipped by every echo pulse."""
    sign = 1
    for o in stretch:
        if _is_echo(o):
            sign = -sign
        elif o["name"] in ("idle", "move"):
            yield o, sign * o["duration_us"]


def _charge(stretch: list, channels: list):
    """A Z anywhere in the stretch is the same error: the channels go on its last idle, or its last echo pulse or move if it has none."""
    if channels:
        host = [o for o in stretch if o["name"] == "idle"] or [o for o in stretch if _is_echo(o)] or [o for o in stretch if o["name"] == "move"]
        host[-1]["noise"] += channels


def _detuning_noise(native_ops: list, n_atoms: int, record: dict):
    """Charge each stretch of an atom its whole static detuning. Over the stretch the detuning acts for the signed time B = sum of +-t
    over its idles and moves (`_signed`), so the coherence is exp(-(B / T2*)^2). The ops alone carry sum(t^2) for the unechoed ones and
    nothing for the echoed ones (whose T2 is not the static part), so the rest, B^2 - sum(t^2), is one Z channel (`noise.detuning`,
    origin `detuning:static`). A `cz` and an `rz` commute with Z, so waits on both sides of one add coherently. Never negative: where
    the echoes refocus the stretch to less than that sum, its ops count as echoed (`_balance_stretch`). Not added up: a stretch with
    the next one, past a gate that rotates the Z (docs/gaps.md)."""
    for a, stretch in _stretches(native_ops, n_atoms):
        b = charged = 0.0
        for o, t in _signed(stretch):
            b += t
            if o.get("echoed") is False:
                charged += t * t
        _charge(stretch, N.detuning(a, b * b - charged, record))


def _heat_noise(native_ops: list, n_atoms: int, record: dict, pv: dict, motion_q):
    """Charge each stretch the dephasing of the motional quanta its atom carries, through the light shift of its trap (the record's
    `idle.thermal`, schema 0.8; an older record charges its moves instead). The quanta carried in shift the qubit for the stretch's
    signed time B; those a move adds inside it, from the move's end, for the signed time R left (an echo placed for B does not refocus
    them). With V the variance of the detuning (`idle.heat_variance`) and N the quanta before each op (`feasibility.walk_quanta`), the
    phase has variance V(N_first) B^2 + sum over moves of (V(N_after) - V(N_before)) R^2, one Z channel (origin `detuning:heat`). The
    quanta are counted at their means, and stretches are independent."""
    thermal = record["idle"].get("thermal")
    if not thermal:
        return
    quanta = {}
    for o, nbar in F.walk_quanta(native_ops, pv["move_heating_quanta"], bool(pv["reset_recools_motion"]), motion_q):
        for a in o["targets"]:
            quanta[o["op_id"], a] = nbar.get(a, 0.0)
    for a, stretch in _stretches(native_ops, n_atoms):
        parts = list(_signed(stretch))
        left, var, after = 0.0, 0.0, None                  # backwards: the signed time left, and the variance after the op
        for o, t in reversed(parts):
            v = IDLE.heat_variance(quanta[o["op_id"], a], thermal)
            if after is not None:
                var += (after - v) * left * left           # what the op added (a move), from its end
            after, left = v, left + t
        if after is not None:
            _charge(stretch, N.heat_dephasing(a, (var + after * left * left) / 2))


def _leg_noise(native_ops: list, record: dict):
    """A leg of a routed transfer before its last (`segment` [k, n], k < n) carries only the idle over its own duration, echoed or
    not: the atom stays in its tweezer, and L1's loss per move (and an older record's heating) go on the last leg."""
    for o in native_ops:
        seg = o.get("segment")
        if o["name"] == "move" and seg and seg[0] < seg[1]:
            echoed = o.get("echoed", True)
            o["noise"] = [dict(kind="pauli1", targets=list(o["targets"]), p=N.idle_pauli1(o["duration_us"], record, echoed),
                               origin=f"move:{'echoed' if echoed else 'unechoed'}:leg")]


def _motion_noise(native_ops: list, record: dict):
    """A record before schema 0.8: every move and every leg of a routed transfer adds the Z error of the motional quanta its own
    distance and duration give (`noise.move_motion`) to its Pauli channel, on top of the idle and the heating per transfer. A newer
    record charges the quanta by `_heat_noise`."""
    for o in native_ops:
        if o["name"] == "move":
            p = list(o["noise"][0]["p"])
            p[2] += N.move_motion(math.hypot(*o["params"][:2]), o["duration_us"], record)
            o["noise"][0]["p"] = p


def _cz_heating_noise(native_ops: list, record: dict, pv: dict, motion_q, diags: list):
    """Every CZ records the quanta its two atoms carry in (`added_quanta`, NativeProgram 1.2: L1's heating per transfer plus each
    move's own motion since the atom's last recooling, `feasibility.walk_quanta`) and its pauli2 channel adds the record's
    `heating` for them (`noise.cz_heating`: the wider Doppler shift and, schema 0.7, the wider spread of the pair distance). A
    record without `heating` (before schema 0.6) adds nothing. Past the record's
    `range_quanta` the linear form is unchecked: `L3-CZ-HEATING-RANGE`, a warning."""
    heat = N.primitives(record)["cz"].get("heating")
    if not heat:
        return
    worst = 0.0
    for o, nbar in F.walk_quanta(native_ops, pv["move_heating_quanta"], bool(pv["reset_recools_motion"]), motion_q):
        if o["name"] != "cz":
            continue
        q = [nbar.get(a, 0.0) for a in o["targets"]]
        o["added_quanta"] = q
        worst = max(worst, *q)
        if not any(q):
            continue
        ch = next(c for c in o["noise"] if c["kind"] == "pauli2" and list(c["targets"]) == list(o["targets"]))
        ch["p"] = [p + d for p, d in zip(ch["p"], N.cz_heating(q, record))]
        ch["origin"] = ch.get("origin", "record:cz") + "+heating"
    if worst > heat["range_quanta"] + 1e-12:
        diags.append(_diag("L3-CZ-HEATING-RANGE", "motional_heating", f"a CZ atom carries {worst:.2f} added quanta, more than the "
                           f"{heat['range_quanta']:g} up to which the record's heating slope is checked (reset_recools_motion = "
                           f"{pv['reset_recools_motion']:g})", severity="warning"))


def _resonant_moves(native_ops: list, pv: dict, motion_q, diags: list):
    """`L3-MOVE-RESONANT`, an ENVELOPE error: a move (or leg) of at most MOVE_RESONANT_PERIODS trap periods (f T <= 3, f = L1
    `trap_freq_radial_khz`) whose own motion adds more quanta (`oraql.contracts.transport.added_quanta`) than L1's heating per
    transfer, `move_heating_quanta`.

    Why this window: the sine profile's closed form has one pole, at w T = 2 pi (the drive's own frequency at the trap's); at
    w T = 2 pi n, n >= 2, the added quanta vanish, and the side lobes between those zeros shrink as the move lengthens. f T <= 3
    holds the resonance and its first two lobes, the "few trap periods" L1's `move_min_duration_us` is meant to keep moves
    above. Why this threshold: the heating model takes `move_heating_quanta` as what a transfer adds; a move whose own motion
    adds more is one that figure does not bound, so the threshold comes from L1, not from here. Together they keep every Rb
    program inside: at 104.2 kHz the shortest move (20 us) is 2.1 periods, inside the window, but a distance-timed move there
    adds at most about 0.01 quanta (the lobe near 23 us), a tenth of the threshold, and a fixed-timed one (200 us) is 21
    periods, outside it (`tests/test_compile.py` checks both). On Cs (60.9 kHz) a distance-timed move shorter than about 29 us,
    under 0.3 um, trips it (0.92 quanta at 20 us); no Cs check program has one. The location is the atom and start time (op
    ids are renumbered after this)."""
    per_us = pv["trap_freq_radial_khz"] * 1e-3
    for o in native_ops:
        if o["name"] != "move":
            continue
        periods, q = per_us * o["duration_us"], motion_q(o)
        if periods <= MOVE_RESONANT_PERIODS and q > pv["move_heating_quanta"]:
            diags.append(_diag("L3-MOVE-RESONANT", "move_resonant", f"a move of {math.hypot(*o['params'][:2]):.3g} um in "
                               f"{o['duration_us']:.4g} us ({periods:.2f} trap periods) adds {q:.3g} quanta, more than "
                               f"move_heating_quanta = {pv['move_heating_quanta']:g}",
                               f"atom {o['targets'][0]} at {o['start_us']:.4g} us"))


def _move_durations(ops, pv: dict) -> dict:
    """{op index: us} for move_timing="distance": every move of a pass lasts as long as the pass's longest move, since
    the AOD carries the whole pass together (`noise.move_duration`)."""
    longest: dict = {}
    for o in ops:
        if o.name == "move":
            longest[o.group] = max(longest.get(o.group, 0.0), math.hypot(*o.params))
    t = {g: N.move_duration(d, pv["move_max_accel_um_us2"], pv["move_min_duration_us"]) for g, d in longest.items()}
    return {i: t[o.group] for i, o in enumerate(ops) if o.name == "move"}


def _assemble(doc, record, layout, b: _Builder, lowered, diags, native_target, corr_loss, imaging_dephasing=False, pv=None,
              leakage="as_loss", move_timing="distance", policy=None, motion=M.DEFAULT) -> dict:
    """Schedule, attach noise, fill idles, renumber op ids by start time, and build the two contract documents."""
    pv = pv or PV.values()
    move_dur = _move_durations(b.ops, pv) if move_timing == "distance" else {}
    pulse_dur = {i: N.pulse_entry(o.name, o.params, record)["duration_us"] for i, o in enumerate(b.ops) if o.name in ROT.PULSES}
    rec = S.schedule(durations=RC.durations(record), ops=[(o.name, o.targets) for o in b.ops],
                     groups={i: o.group for i, o in enumerate(b.ops) if o.group is not None}, after=b.after, n_atoms=layout.n_atoms,
                     op_durations={**move_dur, **pulse_dur})
    total = max((r["start_us"] + r["duration_us"] for r in rec), default=0.0)
    native_ops = []
    for o, r in zip(b.ops, rec):
        nr = dict(op_id=r["op_id"], name=o.name, targets=o.targets, start_us=r["start_us"], duration_us=r["duration_us"],
                  source_op=o.stmt, noise=N.noise_for(o.name, o.targets, record, corr_loss=corr_loss, leakage=leakage, params=o.params))
        if r["op_id"] in move_dur:                  # a distance-timed move: dephasing over its own duration
            nr["noise"][0]["p"] = N.move_pauli1(r["duration_us"], record)
        for key, val in (("params", o.params), ("zone", o.zone), ("parallel_group", o.group), ("measure_slot", o.slot),
                         ("spectators", o.spectators), ("site_id", o.site), ("round_index", o.round), ("segment", o.segment)):
            if val is not None:
                nr[key] = val
        for a in o.spectators or []:
            nr["noise"] += N.spectator_channels(a, record, leakage)
        native_ops.append(nr)
    policy = policy or {"enabled": False, "source": "none"}
    windows = {}
    motion_q = (lambda o: TP.added_quanta(math.hypot(*o["params"][:2]), o["duration_us"], pv["trap_freq_radial_khz"],
                                          pv["atom_mass_amu"])) if "trap_freq_radial_khz" in pv else None
    if policy["enabled"]:
        rule = policy.get("rule", "threshold")
        heat = _quanta(native_ops, pv, motion_q) if rule == "stretch" and "thermal" in record["idle"] else None
        pulses, windows = _echo_pulses(native_ops, layout.n_atoms, record, corr_loss, leakage, policy["min_us"], rule, heat, total)
        native_ops += pulses
    if policy["source"] == "none":                  # a record before schema 0.4 and a silent program: every wait with T2
        _leg_noise(native_ops, record)
        _motion_noise(native_ops, record)
        N.fill_idle(native_ops, total, layout.n_atoms, lambda a, g: N.idle_channels(a, g, record))
    else:
        in_echo = lambda a, t0, t1: any(s - 1e-9 <= t0 and t1 <= e + 1e-9 for s, e in windows.get(a, ()))
        for o in native_ops:
            if o["name"] == "move":                 # the idle over the move, echoed or not (plus an older record's heating)
                o["echoed"] = in_echo(o["targets"][0], o["start_us"], o["start_us"] + o["duration_us"])
                o["noise"][0].update(p=N.move_pauli1(o["duration_us"], record, o["echoed"]),
                                     origin=f"move:{'echoed' if o['echoed'] else 'unechoed'}" + ("" if "thermal" in record["idle"] else "+heating"))
        _leg_noise(native_ops, record)
        _motion_noise(native_ops, record)
        N.fill_idle(native_ops, total, layout.n_atoms, lambda a, g, e: N.idle_channels(a, g, record, e), echoed=in_echo)
        _detuning_noise(native_ops, layout.n_atoms, record)
    if motion_q:
        _resonant_moves(native_ops, pv, motion_q, diags)
    _heat_noise(native_ops, layout.n_atoms, record, pv, motion_q)
    _cz_heating_noise(native_ops, record, pv, motion_q, diags)
    h = F.heating({"ops": native_ops}, pv["move_heating_quanta"], recool_on_reset=bool(pv["reset_recools_motion"]), motion=motion_q)
    if not h["in_range"]:
        diags.append(_diag("L3-HEATING-RANGE", "motional_heating", f"mean added quanta reach {h['max_nbar']:.2f} > 1 between resets "
                           f"(reset_recools_motion = {pv['reset_recools_motion']:g}); the linear heating model is out of range",
                           severity="warning"))
    if imaging_dephasing:
        _add_imaging_dephasing(native_ops, b.positions[0]["pos"], record["readout"]["duration_us"], pv["local_imaging_dephasing"],
                               layout.zone_at)
    native_ops.sort(key=lambda o: (o["start_us"], o["op_id"]))
    renum = {o["op_id"]: k for k, o in enumerate(native_ops)}
    for o in native_ops:
        o["op_id"] = renum[o["op_id"]]
    prog = {"schema_version": version("native_program.json"), "n_atoms": layout.n_atoms, "calibration_ref": sha(record), "ops": native_ops,
            "total_duration_us": total, "diagnostics": diags, "echo": policy, "motion": motion}
    for lo in lowered:
        lo["native_ops"] = sorted(renum[j] for j in lo["native_ops"])
    lowered.sort(key=lambda lo: lo["circuit_op"])
    cl = {"schema_version": version("circuit_lowering.json"), "circuit_ref": sha(doc), "native_target": native_target, "calibration_ref": sha(record),
          "qubit_map": [{"circuit_qubit": q, "atom_id": q} for q in range(doc["n_qubits"])], "lowered": lowered,
          "scheduler": "asap", "native_program_ref": sha(prog), "diagnostics": diags}
    return {"native_program": prog, "circuit_lowering": cl, "positions": b.positions, "diagnostics": diags}


def check_native_program(prog: dict) -> list[str]:
    """`NativeProgram` invariants 1-4 and 6 (01 spec). Returns the failures."""
    ops, fails = prog["ops"], []
    if abs(prog["total_duration_us"] - max((o["start_us"] + o["duration_us"] for o in ops), default=0.0)) > 1e-9:
        fails.append("inv 3: total_duration_us != max end")
    byg = {}
    for o in ops:
        if "parallel_group" in o:
            byg.setdefault(o["parallel_group"], []).append(o)
    for g, os_ in byg.items():
        atoms = [a for o in os_ for a in o["targets"]]
        if len({o["start_us"] for o in os_}) != 1 or len(atoms) != len(set(atoms)):
            fails.append(f"inv 1: parallel group {g} has unequal starts or shared targets")
    for a in range(prog["n_atoms"]):
        iv = sorted((o["start_us"], o["start_us"] + o["duration_us"]) for o in ops if a in o["targets"])
        if any(iv[k][1] > iv[k + 1][0] + 1e-9 for k in range(len(iv) - 1)):
            fails.append(f"inv 2: ops on atom {a} overlap")
        if abs(sum(e - s for s, e in iv) - prog["total_duration_us"]) > 1e-6:
            fails.append(f"inv 2: busy plus idle ops of atom {a} do not tile [0, T]")
    slots = [o["measure_slot"] for o in ops if o["name"] == "measure"]
    if sorted(slots) != list(range(len(slots))):
        fails.append("inv 6: measure_slot values are not unique and contiguous")
    for o in ops:
        for c in o["noise"]:
            p = c["p"]
            if len(p) not in N.P_LENGTHS.get(c["kind"], ()) or not all(0 <= x <= 1 for x in p):
                fails.append(f"inv 4: channel {c['kind']} of op {o['op_id']}")
            elif any(sum(p[i] for i in g) > 1 for g in N.CPTP_GROUPS[c["kind"]]):
                fails.append(f"inv 4: channel {c['kind']} of op {o['op_id']} sums above 1")
    if [o["op_id"] for o in ops] != list(range(len(ops))):
        fails.append("op_id is not increasing along the start-ordered list")
    return fails
