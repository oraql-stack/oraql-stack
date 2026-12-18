# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Noise attached to native ops from a CalibrationRecord (04 spec, sections 4 and 5).

The record is passed in as a dict, so callers can use a scaled or regenerated record. Move heating is part of the
record's move channel (L2); L3 checks the heating range between resets (`oraql.native.feasibility.heating`).
"""
from __future__ import annotations

import math

from oraql.contracts import idle as IDLE
from oraql.contracts import rotation as ROT
from oraql.contracts import transport as TR


def primitives(record: dict) -> dict:
    return {p["primitive"]: p for p in record["primitives"]}


def pauli1(p: dict) -> list:
    return [p["px"], p["py"], p["pz"]]


def idle_pauli1(t_us: float, record: dict, echoed: bool = True) -> list:
    """[px, py, pz] of an idle of `t_us`: the record's `IdleModel` at t (`oraql.contracts.idle`, the formula L2 uses), the twirl of
    T1 and T2 (T2* when not `echoed` and the record has it), or in an honest record (`record["honest"]`) its honest channel. Raises
    ValueError if it is not a distribution: the probabilities sum above 1 (an honest idle beyond its domain, T1 ln 3 where the
    dephasing is saturated), or one is negative (an echoed idle of a record with T2 > 2 T1, which no map with that T1 has)."""
    p = IDLE.idle_pauli1(t_us, record["idle"], honest=bool(record.get("honest")), echoed=echoed)
    if p[2] < 0 and p[2] >= -1e-12 * p[0]:      # rounding at T2 = 2 T1 exactly, where pz -> 0: not a negative probability
        p[2] = 0.0
    if any(x < 0 for x in p):
        raise ValueError(f"idle of {t_us:g} us: negative Pauli probability {min(p):.6g}; the record's T2 = {record['idle']['t2_us']:g} us "
                         f"is more than 2 T1 = {2 * record['idle']['t1_us']:g} us")
    if sum(p) > 1.0:            # the honest idle beyond t = T1 ln 3 (oraql.contracts.idle.idle_pauli1)
        raise ValueError(f"idle of {t_us:g} us: Pauli probabilities sum to {sum(p):.6g} > 1, outside the honest idle's domain")
    return p


def idle_loss(t_us: float, record: dict) -> float:
    return IDLE.idle_loss(t_us, record["idle"])


def idle_channels(atom: int, t_us: float, record: dict, echoed: bool | None = None) -> list:
    """An idle of `t_us`: `idle_pauli1`, then trap loss. `echoed` None: no echo policy (a record before schema 0.4), the record's
    T2, origin `idle:t2`."""
    tag = "t2" if echoed is None else ("echoed" if echoed else "unechoed")
    return [dict(kind="pauli1", targets=[atom], p=idle_pauli1(t_us, record, echoed is not False), origin=f"idle:{tag}"),
            dict(kind="loss", targets=[atom], p=[idle_loss(t_us, record)], origin="idle:trap_loss")]


DETUNING = "detuning:static"           # origin of the channel of `detuning`
DETUNING_MIN_US2 = 1e-3                # smaller extra exponents (B^2 - sum t^2) are rounding: below 1e-11 of Z at T2* = 10 ms


def detuning(atom: int, extra_us2: float, record: dict) -> list:
    """The Z channel of a stretch's static detuning beyond what its ops were charged (`oraql.contracts.idle.detuning_pz`); none when
    they were charged all of it."""
    if extra_us2 <= DETUNING_MIN_US2 or "t2star_us" not in record["idle"]:
        return []
    return [dict(kind="pauli1", targets=[atom], p=[0.0, 0.0, IDLE.detuning_pz(extra_us2, record["idle"])], origin=DETUNING)]


HEAT = "detuning:heat"                 # origin of the channel of `heat_dephasing`


def heat_dephasing(atom: int, half_phase_variance: float) -> list:
    """The Z channel of the detuning an atom's added motional quanta give it over a stretch (`oraql.contracts.idle.heat_pz`); none below
    1e-12, which no result resolves."""
    pz = IDLE.heat_pz(half_phase_variance)
    return [dict(kind="pauli1", targets=[atom], p=[0.0, 0.0, pz], origin=HEAT)] if pz > 1e-12 else []


def move_heating(record: dict) -> list:
    """Zero for a record with `idle.thermal` (schema 0.8): the quanta dephase over the stretch (`compile._heat_noise`). Before:
    [px, py, pz] of the record's move channel that does not depend on the move's duration (motional heating): the entry's
    `heating_pauli1` (schema 0.4), or for an older record its entry minus the idle over its own move duration (`idle_pauli1`, the
    same idle L2 added to it)."""
    if "thermal" in record["idle"]:
        return [0.0, 0.0, 0.0]
    mv = primitives(record)["move"]
    if "heating_pauli1" in mv:
        return pauli1(mv["heating_pauli1"])
    return [max(0.0, b - a) for b, a in zip(pauli1(mv["pauli1"]), idle_pauli1(mv["duration_us"], record))]


def cz_heating(quanta: list, record: dict, parts: tuple = TR.HEATING_PARTS) -> list:
    """What a CZ's pauli2 channel gains from the added quanta [first, second target] its atoms carry (`oraql.contracts.transport`,
    the record's cz `heating`: the wider Doppler shift, schema 0.6, and the wider spread of the pair distance, 0.7); 15 zeros for
    an older record. `parts`: which of the record's slopes (`transport.HEATING_PARTS`)."""
    return TR.cz_heating_pauli2(primitives(record)["cz"].get("heating"), *quanta, parts=parts)


def move_motion(displacement_um: float, t_us: float, record: dict) -> float:
    """Z error from the motional quanta one move adds, from its own distance and duration (`oraql.contracts.transport`, the
    record's move `transport`, schema 0.5); 0 for an older record. A routed transfer's legs are each charged: each one
    accelerates and stops the atom."""
    return TR.heating_pz(displacement_um, t_us, primitives(record)["move"].get("transport"))


def move_pauli1(t_us: float, record: dict, echoed: bool = True) -> list:
    """[px, py, pz] of a move lasting `t_us`: the idle over t_us, echoed or not, plus `move_heating`. Echoed and at the record's move
    duration it is the record's entry."""
    return [a + h for a, h in zip(idle_pauli1(t_us, record, echoed), move_heating(record))]


def move_duration(displacement_um: float, max_accel_um_us2: float, min_us: float) -> float:
    """Duration of a move over `displacement_um` with a sine-acceleration profile of peak `max_accel_um_us2`:
    a(t) = (2 pi d / T^2) sin(2 pi t / T), so T = sqrt(2 pi d / a_max), and at least `min_us`."""
    return max(min_us, math.sqrt(2 * math.pi * displacement_um / max_accel_um_us2))


# Per channel kind, the groups of entries of `p` whose sum must stay at most 1 for the channel to be CPTP (each group is
# one set of exclusive outcomes; the no-error outcome takes what is left). Read from the Kraus sets of
# `oraql.backend.dm_reference`: correlated_loss p0 (both lost) + 2 p1 (each alone) with both present, p2 when the partner
# is gone; correlated_leak_loss the 8 joint cells, then the 2 partner-gone cells, then p_one.
CPTP_GROUPS = {"pauli1": [(0, 1, 2)], "pauli2": [tuple(range(15))], "loss": [(0,)], "correlated_loss": [(0, 1, 1), (2,)],
               "asymmetric_loss": [(0,), (1,)], "reset_loss": [], "amplitude_damping": [(0,)], "readout_flip": [(0,), (1,)],
               "leak": [(0,), (1,)], "correlated_leak_loss": [tuple(range(8)), (8, 9), (10,)]}


# Valid lengths of `p` per kind (the NoiseChannel contract) for the channels `noise_for` emits. correlated_leak_loss has
# 11 entries (8 cells, 2 alone rates, p_one), plus the 6 of `p_depart_shape` (17), or the 3 of `p_lone_pauli` (14), or
# both (20). `compile.check_native_program` and `oraql.lab.programs.cptp_violations` both read these two tables.
P_LENGTHS = {"pauli1": (3,), "pauli2": (15,), "loss": (1,), "correlated_loss": (3,), "asymmetric_loss": (2,), "reset_loss": (0,),
             "amplitude_damping": (1,), "readout_flip": (2,), "leak": (2,), "correlated_leak_loss": (11, 14, 17, 20)}


LEAKAGE = ("as_loss", "track")
MOVE_TIMING = ("fixed", "distance")


def noise_for(name: str, targets: list, record: dict, corr_loss: bool = True, leakage: str = "as_loss", params: list | None = None) -> list:
    """Channels of one native op from the record (move heating is part of the record's move channel since 2026-10-15).
    `corr_loss` (default) uses the record's `p_loss_corr` for the CZ (PPVM `correlated_loss_channel`); False gives
    independent loss per atom. `leakage` "as_loss" (default) counts the record's leaked atoms (`p_leak`) as lost;
    "track" emits them as `leak` channels (a CZ with `corr_loss` as one `correlated_leak_loss` over the joint outcomes
    `p_out_joint`), which a backend keeps dark until a reset and reads as 1 with the record's `p_leak_reads_one`. A record
    built with `state_dependent=True` carries `p_depart_shape`, which is appended to the CZ's `correlated_leak_loss` (17
    entries): the departures then depend on the qubit state of the atoms. With leakage "as_loss" such a record gives the same
    channel with every leaked atom counted as lost (`fold_leak_into_loss`), so the state dependence stays. One built with `lone_atom=True` carries
    `p_lone_pauli`, appended last (14 entries, or 20 with the shape): the Pauli error of a live atom whose partner is gone.
    `params` are the op's; a one-qubit pulse's first is its angle, and its channel is the record's entry at that angle
    (`pulse_entry`). Without them the entry is used as it is (its own angle, pi/2). Every channel's `origin` names its source
    (`origin`)."""
    return [dict(c, origin=origin(name, params)) for c in _noise_for(name, targets, record, corr_loss, leakage, params)]


def origin(name: str, params: list | None = None) -> str:
    """The `NoiseChannel.origin` of the channels `noise_for` gives op `name`: `record:<primitive>`, with `@<angle>` for a one-qubit
    pulse (`record:rx@pi`, `record:ry@pi/2`, `record:rx@0.3927rad`), and `readout` for a measurement."""
    if name == "measure":
        return "readout"
    if name not in ROT.PULSES:
        return f"record:{name}"
    th = abs(params[0]) if params else ROT.DEFAULT_ANGLE
    k = th / (math.pi / 2)
    label = {1: "pi/2", 2: "pi", 3: "3pi/2", 4: "2pi"}.get(round(k)) if abs(k - round(k)) < 1e-9 else None
    return f"record:{name}@{label or f'{th:.4g}rad'}"


def _noise_for(name, targets, record, corr_loss, leakage, params) -> list:
    prim = primitives(record)
    track = leakage == "track"
    if name in ("rx", "ry", "r", "global_r", "rz", "reset", "move"):
        p = pulse_entry(name, params, record) if name in ROT.PULSES else prim[name]
        return [dict(kind="pauli1", targets=[a], p=pauli1(p["pauli1"])) for a in targets] + \
               [c for a in targets for c in _departure(p, 0, a, record, track)]
    if name == "cz":
        p = prim["cz"]
        out = [dict(kind="pauli2", targets=list(targets), p=p["pauli2"]["p"])]
        if corr_loss and track and "p_out_joint" in p:
            return out + [dict(kind="correlated_leak_loss", targets=list(targets),
                               p=list(p["p_out_joint"]) + list(p["p_out_alone"]) + [record["readout"]["p_leak_reads_one"]]
                               + list(p.get("p_depart_shape", [])) + list(p.get("p_lone_pauli", [])))]
        if corr_loss and "p_depart_shape" in p and "p_out_joint" in p:      # state-dependent departures, leaked counted as lost
            return out + [dict(kind="correlated_leak_loss", targets=list(targets),
                               p=fold_leak_into_loss(p["p_out_joint"], p["p_out_alone"]) + [record["readout"]["p_leak_reads_one"]]
                               + list(p["p_depart_shape"]) + list(p.get("p_lone_pauli", [])))]
        if corr_loss and "p_loss_corr" in p:
            return out + [dict(kind="correlated_loss", targets=list(targets), p=list(p["p_loss_corr"]))]
        return out + [c for i, a in enumerate(targets) for c in _departure(p, i, a, record, track)]
    if name == "measure":       # imaging loss, then the flip, [0 -> 1, 1 -> 0] (04 spec, section 5)
        ro = record["readout"]
        return [c for a in targets for c in (dict(kind="loss", targets=[a], p=[ro["p_loss_readout"]]),
                                             dict(kind="readout_flip", targets=[a], p=[ro["p_flip_0to1"], ro["p_flip_1to0"]]))]
    raise KeyError(name)


def fold_leak_into_loss(joint: list, alone: list) -> list:
    """The cells of a `correlated_leak_loss` with every leaked atom counted as lost: joint cells qk ql kq kk kl lq lk ll
    (q stays, k leaks, l lost) and the lone atom's [k, l]. Leaving the qubit stays state dependent with the record's
    `p_depart_shape`; only the leaked fate goes. Used for leakage "as_loss" when the record is state dependent."""
    qk, ql, kq, kk, kl, lq, lk, ll = joint
    return [0.0, qk + ql, 0.0, 0.0, 0.0, kq + lq, 0.0, kk + kl + lk + ll, 0.0, alone[0] + alone[1]]


def pulse_entry(name: str, params: list | None, record: dict) -> dict:
    """The record's entry of one-qubit pulse `name` for an op with `params` (angle first): the entry at that angle, longer and
    noisier for a larger rotation (`oraql.contracts.rotation`); the entry itself without params."""
    p = primitives(record)[name]
    return ROT.at_angle(p, params[0]) if params else p


def spectator_channels(atom: int, record: dict, leakage: str = "as_loss") -> list:
    """Channels of an atom that sits, unpaired, in the zone of a CZ (L3-ZONE-SPECTATOR): the CZ pulse drives it alone,
    as it drives the live atom of a CZ whose partner is dark, so it gets that atom's channel. Its Pauli part is the
    record's `p_lone_pauli` (records built with `lone_atom=True`; it assumes the spectator's single-atom phase is
    corrected in its frame, as a CZ target's is), its departures `p_out_alone` (leaked, lost). Without `p_lone_pauli`
    only the departures are applied. Blockade with the pair's atoms is not included (`oraql.lab.full_dm` crosstalk)."""
    p = primitives(record)["cz"]
    out = [dict(kind="pauli1", targets=[atom], p=list(p["p_lone_pauli"]))] if "p_lone_pauli" in p else []
    leaked, lost = p["p_out_alone"] if "p_out_alone" in p else (0.0, p["p_loss_corr"][2])
    if leakage == "track" and leaked > 0:
        out += [dict(kind="loss", targets=[atom], p=[lost]), dict(kind="leak", targets=[atom], p=[leaked, record["readout"]["p_leak_reads_one"]])]
    else:
        out += [dict(kind="loss", targets=[atom], p=[leaked + lost])]
    return [dict(c, origin="spectator:cz") for c in out]


def _departure(p: dict, i: int, atom: int, record: dict, track: bool) -> list:
    """Loss of target i of a primitive, split into lost and leaked when `track` and the record has `p_leak`."""
    loss = p["p_loss"][i]
    leak = p.get("p_leak", [0.0] * len(p["p_loss"]))[i] if track else 0.0
    out = [dict(kind="loss", targets=[atom], p=[max(loss - leak, 0.0)])]
    if leak > 0:
        out.append(dict(kind="leak", targets=[atom], p=[leak, record["readout"]["p_leak_reads_one"]]))
    return out


def fill_idle(ops: list, total: float, n_atoms: int, channels, next_id: int | None = None, echoed=None) -> list:
    """Append one `idle` op for every maximal gap of every atom, so busy plus idle ops tile [0, total] per atom.

    `channels(atom, gap_us)` returns the noise of one idle op. With `echoed(atom, start_us, end_us)` (whether the gap lies in an
    echoed wait), each idle op gets that as `echoed` and the noise is `channels(atom, gap_us, echoed)`. Returns the new ops (also
    appended to `ops`)."""
    nid = max((o["op_id"] + 1 for o in ops), default=0) if next_id is None else next_id
    new = []
    for a in range(n_atoms):
        iv = sorted((o["start_us"], o["start_us"] + o["duration_us"]) for o in ops if a in o["targets"])
        t = 0.0
        for s_, e in iv + [(total, total)]:
            if s_ - t > 1e-9:
                g = s_ - t
                if echoed is None:
                    new.append(dict(op_id=nid, name="idle", targets=[a], start_us=t, duration_us=g, source_op=-1, noise=channels(a, g)))
                else:
                    ech = bool(echoed(a, t, s_))
                    new.append(dict(op_id=nid, name="idle", targets=[a], start_us=t, duration_us=g, source_op=-1, noise=channels(a, g, ech),
                                    echoed=ech))
                nid += 1
            t = max(t, e)
    ops.extend(new)
    return new
