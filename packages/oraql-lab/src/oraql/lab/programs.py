# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Helpers on lowered programs shared by the reference studies and the sinter sampler: channel classes, the
decoder-ready Stim circuit (the lowered program plus the L5 detectors and observables) and the measurement order."""
from __future__ import annotations

import copy

import numpy as np
import stim

from oraql.logical import memory as MM
from oraql.native.noise import CPTP_GROUPS, P_LENGTHS

CLASSES = ("cz", "1q", "move", "idle", "reset", "readout", "loss")


def channel_class(op: dict, ch: dict) -> str:
    """Noise class of a channel. Class "loss" holds every channel that takes an atom out of the qubit, leakage included."""
    if "loss" in ch["kind"] or ch["kind"] == "leak":
        return "loss"
    if ch["kind"] == "readout_flip":
        return "readout"
    return {"cz": "cz", "idle": "idle", "move": "move", "reset": "reset"}.get(op["name"], "1q")


def keep_classes(prog: dict, keep) -> dict:
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        o["noise"] = [ch for ch in o["noise"] if channel_class(o, ch) in keep]
    return p


SCALED = {"correlated_loss": 2, "leak": 1, "correlated_leak_loss": 8}     # leading entries that scale; others: all

_FATES = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]        # cells of correlated_leak_loss: 0 stays, 1 leaks, 2 lost


def _state_dependent_totals(p: list) -> tuple[float, float]:
    """Largest probability that an atom of a correlated_leak_loss with `p_depart_shape` (p[11:17]) leaves, over the four pair inputs
    (sum of the cells, each scaled by the scale of the atoms that leave), and for a lone atom over its two states."""
    w = p[11:17]
    if not (sum(w[:4]) > 0 and sum(w[4:]) > 0):
        return 0.0, 0.0
    s2, s1 = [x / (sum(w[:4]) / 4) for x in w[:4]], [x / (sum(w[4:]) / 2) for x in w[4:]]
    pair = max(sum(c * (s2[2 * i + j] if fa else 1.0) * (s2[2 * j + i] if fb else 1.0) for (fa, fb), c in zip(_FATES, p[:8]))
               for i in (0, 1) for j in (0, 1))
    return pair, (p[8] + p[9]) * max(s1)


def cptp_violations(prog: dict) -> list[str]:
    """Channels of a native program that are not CPTP maps: a wrong number of entries, a negative probability, or a group of
    exclusive outcomes (CPTP_GROUPS) summing above 1; for a correlated_leak_loss also the lone-atom Pauli tail and the
    state-dependent departures. Scaling noise (`scale_classes`, `scale_atoms`, the record's `scale`) can produce them;
    `scale_classes` and `scale_atoms` raise on any."""
    out = []
    for o in prog["ops"]:
        for ch in o["noise"]:
            p, kind = ch["p"], ch["kind"]
            where = f"{kind} on atoms {ch['targets']} ({o['name']})"
            if kind not in P_LENGTHS:
                out.append(f"{where}: unknown kind")
                continue
            if len(p) not in P_LENGTHS[kind]:
                out.append(f"{where}: {len(p)} entries, expected {' or '.join(map(str, P_LENGTHS[kind]))}")
                continue
            if any(v < 0 for v in p):
                out.append(f"{where}: negative probability {min(p):.3g}")
            for g in CPTP_GROUPS[kind]:
                tot = sum(p[i] for i in g)
                if tot > 1 + 1e-12:
                    out.append(f"{where}: exclusive outcomes {list(g)} sum to {tot:.3g} > 1")
            if kind == "correlated_leak_loss":
                if len(p) in (14, 20) and sum(p[-3:]) > 1 + 1e-12:
                    out.append(f"{where}: lone-atom Pauli probabilities sum to {sum(p[-3:]):.3g} > 1")
                if len(p) in (17, 20):
                    pair, lone = _state_dependent_totals(p)
                    for what, tot in (("pair departures", pair), ("lone-atom departures", lone)):
                        if tot > 1 + 1e-12:
                            out.append(f"{where}: state-dependent {what} reach {tot:.3g} > 1")
    return out


def unphysical_idle(prog: dict) -> list[str]:
    """Idle dephasing above 1/2: CPTP, but no dephasing process gives it (p_z = (1 - exp(-t/T2))/2 < 1/2), so only a
    multiplier on the probability (`classes`, `atom_scale`) can. The record's `scale` scales the rate 1/T2 instead."""
    return [f"idle Z probability {ch['p'][2]:.3g} > 1/2 on atom {ch['targets'][0]} (op {o['op_id']})"
            for o in prog["ops"] if o["name"] == "idle" for ch in o["noise"] if ch["kind"] == "pauli1" and ch["p"][2] > 0.5]


def _scale(ch: dict, f: float):
    """Multiply the scaling entries of a channel by `f`. Conditional entries are kept: p2 of `correlated_loss`, the
    partner-gone cells of `correlated_leak_loss`, and the readout probability of leaked atoms. Nothing is clipped: the
    callers check the result with `cptp_violations` and raise."""
    k = SCALED.get(ch["kind"], len(ch["p"]))
    ch["p"] = [v * f for v in ch["p"][:k]] + list(ch["p"][k:])


def _checked(prog: dict, what: str) -> dict:
    bad = cptp_violations(prog)
    if bad:
        raise ValueError(f"{what} makes {len(bad)} channels non-CPTP (probabilities are multiplied, not clipped), e.g. "
                         f"{bad[0]}; use a smaller factor")
    return prog


def scale_classes(prog: dict, factors: dict) -> dict:
    """Multiply the probabilities of the channels of the named classes (`_scale`). Phenomenological: a multiplier on the
    twirled channel probabilities, not a change of any physical parameter (use L1 `overrides` for that). Raises if a
    channel stops being CPTP."""
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        for ch in o["noise"]:
            f = factors.get(channel_class(o, ch))
            if f is not None:
                _scale(ch, f)
    return _checked(p, f"classes {factors}")


def scale_atoms(prog: dict, atom_scale: dict) -> dict:
    """Per-atom noise: `atom_scale` maps an atom id (the circuit qubit: data atoms are 0..n-1) to a factor for all its
    channels, or to {class: factor}. Phenomenological, like `scale_classes`: it multiplies channel probabilities and
    names no physical cause (heating, a mispointed beam). Raises if a channel stops being CPTP. A channel scales when any of its targets is listed, so a two-qubit channel scales
    as a whole; with two listed atoms on one channel, the larger factor applies."""
    per = {int(a): (v if isinstance(v, dict) else {c: v for c in CLASSES}) for a, v in atom_scale.items()}
    bad = {c for v in per.values() for c in v} - set(CLASSES)
    if bad:
        raise ValueError(f"unknown channel classes {sorted(bad)} in atom_scale; known: {list(CLASSES)}")
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        for ch in o["noise"]:
            c = channel_class(o, ch)
            fs = [per[a][c] for a in ch["targets"] if a in per and c in per[a]]
            if fs:
                _scale(ch, max(fs))
    return _checked(p, f"atom_scale {atom_scale}")


def by_slot(out: np.ndarray, low) -> np.ndarray:
    """Sampler columns are in time order; L5 detectors index the Stim measurement order, which is `measure_slot`."""
    return out[:, np.argsort(low.measure_slots, kind="stable")]


def annotations(low, circuit: stim.Circuit) -> stim.Circuit:
    """The L5 detectors and observables, with rec offsets mapped from Stim measurement order to the time order of the
    lowered program."""
    out = stim.Circuit()
    pos = {s: k for k, s in enumerate(low.measure_slots)}
    n = len(low.measure_slots)
    dets, obs = MM.records(circuit)
    for idx, coords in dets:
        out.append("DETECTOR", [stim.target_rec(pos[i] - n) for i in idx], coords)
    for k, idx in obs:
        out.append("OBSERVABLE_INCLUDE", [stim.target_rec(pos[i] - n) for i in idx], k)
    return out


def decoder_ready_text(low, circuit: stim.Circuit) -> str:
    """Text of the decoder-ready circuit. The backend's Stim text keeps full float precision (repr); str() of a
    stim.Circuit would round probabilities to 6 significant digits."""
    return low.stim_text + "\n" + str(annotations(low, circuit)) + "\n"


def decoder_ready(low, circuit: stim.Circuit) -> stim.Circuit:
    """Noisy Stim circuit of the lowered program with the L5 detectors and observables appended. Its DEM is the input
    for a decoder (PyMatching, sinter)."""
    return stim.Circuit(decoder_ready_text(low, circuit))
