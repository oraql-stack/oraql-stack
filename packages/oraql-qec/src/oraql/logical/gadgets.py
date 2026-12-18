# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Syndrome-extraction gadgets: Stim instructions that measure a group of checks in parallel (L5).

A gadget is called as `gadget(b, checks, anc, r)`:
  b       the `Builder` of the circuit (appends instructions, counts measurements, emits detectors)
  checks  [(check index, Pauli word over the data qubits)], measured in parallel
  anc     the ancilla qubits of the circuit, in order; a gadget uses them from the start and may reuse them
  r       the round, for detector coordinates
It returns {check index: absolute measurement indices whose parity is the check value}. Extra detectors of its own
(a verifier, a flag) it emits with `b.detector(..., b.coords("gadget", r, check index))`.

Couplings by Pauli letter (ancilla prepared in |+>, measured in X): X -> CX ancilla data, Y -> CY, Z -> CZ.
`shor_cat` couples X letters by H on the data, CZ, H, so every Rydberg pulse is a transversal CZ layer.
"""
from __future__ import annotations

from typing import Callable

import stim

COUPLING = {"X": "CX", "Y": "CY", "Z": "CZ"}


def support(word: str) -> list[int]:
    return [i for i, c in enumerate(word) if c != "I"]


class Builder:
    """A Stim circuit under construction, with the measurement count that `rec[-k]` targets are relative to."""

    def __init__(self, coords: Callable):
        self.c = stim.Circuit()
        self.nmeas = 0
        self.coords = coords

    def append(self, name: str, targets, args=None):
        self.c.append(name, targets, args) if args is not None else self.c.append(name, targets)

    def tick(self):
        self.c.append("TICK")

    def measure(self, name: str, targets) -> list[int]:
        targets = list(targets)
        self.c.append(name, targets)
        self.nmeas += len(targets)
        return list(range(self.nmeas - len(targets), self.nmeas))

    def detector(self, abs_idx, coords):
        self.c.append("DETECTOR", [stim.target_rec(i - self.nmeas) for i in abs_idx], coords)

    def observable(self, abs_idx, k: int):
        self.c.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - self.nmeas) for i in abs_idx], k)


def bare_ancilla(b: Builder, checks, anc, r) -> dict:
    """One ancilla per check, all checks in parallel: RX a; one coupling layer per support position (the check's data
    qubits in increasing order); MX a. A fault on the ancilla between couplings spreads to the data still to come, so
    this is fault tolerant only for weight-2 checks or for codes whose such errors are harmless (Bacon-Shor gauges)."""
    return _bare(b, checks, anc, [support(w) for _, w in checks])


def scheduled(slots: dict) -> Callable:
    """`bare_ancilla` with a given coupling order: `slots[check index]` lists the check's data qubit per layer, None for
    a layer it sits out. With an order chosen against hook errors (surface codes: an ancilla fault after two couplings
    spreads along the direction that does not shorten the logical), bare ancillas keep the code distance."""

    def gadget(b: Builder, checks, anc, r) -> dict:
        sup = [list(slots[i]) for i, _ in checks]
        for (i, w), s in zip(checks, sup):
            if sorted(q for q in s if q is not None) != support(w):
                raise ValueError(f"slots of check {i} ({s}) are not its support {support(w)}")
        return _bare(b, checks, anc, sup)

    return gadget


def _bare(b: Builder, checks, anc, sup) -> dict:
    if len(checks) > len(anc):
        raise ValueError(f"{len(checks)} checks need as many ancillas, have {len(anc)}")
    a = anc[:len(checks)]
    b.append("RX", a)
    b.tick()
    for layer in range(max(len(s) for s in sup)):
        by_gate: dict = {}
        used = [s[layer] for s in sup if layer < len(s) and s[layer] is not None]
        if len(set(used)) != len(used):
            raise ValueError(f"coupling layer {layer} uses a data qubit twice ({used}); measure these checks in separate steps")
        for q, (_, w), s in zip(a, checks, sup):
            if layer < len(s) and s[layer] is not None:
                by_gate.setdefault(COUPLING[w[s[layer]]], []).extend([q, s[layer]])
        for gate, ts in by_gate.items():
            b.append(gate, ts)
        b.tick()
    m = b.measure("MX", a)
    return {i: [m[k]] for k, (i, _) in enumerate(checks)}


DEFAULT_CAT = {"layers": [[[0, 1]], [[0, 2], [1, 3]]], "verify": [0, 3]}


def shor_cat(verify: bool = True, cat: dict | None = None) -> Callable:
    """Shor-style measurement of one weight-4 CSS check: a 4-atom cat state (H on cat[layers[0][0][0]], then the CX
    layers), optionally checked by a verifier atom (Z parity of the cat pair `verify`; its outcome is a detector),
    coupled transversally (CZ cat_i d_i, with H on the data for an X check), and read out with MX on the cat atoms.
    Ancillas: cat atoms anc[0..3], verifier anc[4]."""
    cat = cat or DEFAULT_CAT

    def gadget(b: Builder, checks, anc, r) -> dict:
        if len(checks) != 1:
            raise ValueError("shor_cat measures one check at a time")
        (i, w), = checks
        data = support(w)
        letters = {w[q] for q in data}
        if len(data) != 4 or len(letters) != 1 or letters <= {"Y"}:
            raise ValueError(f"shor_cat needs a weight-4 X or Z check, got {w}")
        catq, v = anc[:4], anc[4] if verify else None
        b.append("R", catq + ([v] if verify else []))
        b.tick()
        b.append("H", [catq[cat["layers"][0][0][0]]])
        b.tick()
        for layer in cat["layers"]:
            b.append("CX", [catq[q] for pair in layer for q in pair])
            b.tick()
        if verify:
            b.append("CX", [catq[cat["verify"][0]], v])
            b.tick()
            b.append("CX", [catq[cat["verify"][1]], v])
            b.tick()
            b.detector(b.measure("M", [v]), b.coords("gadget", r, i))
            b.tick()
        x = letters == {"X"}
        if x:
            b.append("H", data)
            b.tick()
        b.append("CZ", [q for pair in zip(catq, data) for q in pair])
        b.tick()
        if x:
            b.append("H", data)
            b.tick()
        return {i: b.measure("MX", catq)}

    gadget.n_ancilla = 5 if verify else 4
    return gadget


def flagged(b: Builder, checks, anc, r) -> dict:
    """One ancilla and one flag per check, all checks in parallel (ancillas anc[2k], flags anc[2k+1]):
      RX a; R f; couple d1; CX a f; couple d2 .. d(w-1); CX a f; couple dw; MX a; M f
    The ancilla controls the couplings, so only an X component of an ancilla fault spreads to the data. A fault between
    the two CX a f flips the flag, which reads 1 (a detector); faults before the first or after the last coupling-flag
    pair spread to at most one data qubit. Checks of weight 2 or less get no flag CX (and their flag stays at 0)."""
    if 2 * len(checks) > len(anc):
        raise ValueError(f"{len(checks)} flagged checks need {2 * len(checks)} ancillas, have {len(anc)}")
    a, f = anc[0:2 * len(checks):2], anc[1:2 * len(checks):2]
    b.append("RX", a)
    b.append("R", f)
    b.tick()
    sup = [support(w) for _, w in checks]
    depth = max(len(s) for s in sup)

    def flag_layer(layer):
        ts = [x for q, fq, s in zip(a, f, sup) if len(s) > 2 and layer in (1, len(s) - 1) for x in (q, fq)]
        if ts:
            b.append("CX", ts)
            b.tick()

    for layer in range(depth):
        if layer:
            flag_layer(layer)
        by_gate: dict = {}
        used = [s[layer] for s in sup if layer < len(s)]
        if len(set(used)) != len(used):
            raise ValueError(f"coupling layer {layer} uses a data qubit twice ({used}); measure these checks in separate steps")
        for q, (_, w), s in zip(a, checks, sup):
            if layer < len(s):
                by_gate.setdefault(COUPLING[w[s[layer]]], []).extend([q, s[layer]])
        for gate, ts in by_gate.items():
            b.append(gate, ts)
        b.tick()
    m = b.measure("MX", a)
    mf = b.measure("M", f)
    for k, (i, _) in enumerate(checks):
        b.detector([mf[k]], b.coords("gadget", r, i))
    return {i: [m[k]] for k, (i, _) in enumerate(checks)}


flagged.n_ancilla_per_check = 2
