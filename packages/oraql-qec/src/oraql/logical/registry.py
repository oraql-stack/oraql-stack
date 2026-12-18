# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Memory experiments by name: a code plus its syndrome-extraction schedule, detector coordinates and loss policy.

`REGISTRY[name](**options)` returns a `MemorySpec`. Adding a code means adding a factory here (and its code in
`codes.py` if it is new); circuits, documents, decoding, checks and reports follow from the spec.
"""
from __future__ import annotations

import inspect

import numpy as np

from oraql.logical import codes as C
from oraql.logical.gadgets import bare_ancilla, flagged, scheduled, shor_cat
from oraql.logical.memory import MemorySpec


def css_4_2_2(verify: bool = True, cat: dict | None = None) -> MemorySpec:
    """[[4,2,2]] with Shor-style extraction (08): ZZZZ then XXXX each round, one cat state per stabilizer, an optional
    verifier. Detector coordinates (round, kind): kind 0 ZZZZ, 1 XXXX, 2 and 3 their verifiers, 4 final."""
    code = C.CSS_4_2_2                                  # stabilizers ("XXXX", "ZZZZ")
    kind = lambda s: 1 - s                              # stabilizer index -> 0 ZZZZ, 1 XXXX

    def coords(role, r, i):
        return [r, 4] if role == "final" else [r, kind(i) + (2 if role == "gadget" else 0)]

    g = shor_cat(verify, cat)
    return MemorySpec("css_4_2_2", code, ((g, (1,)), (g, (0,))), g.n_ancilla, coords=coords,
                      role_of=lambda co: {2: "gadget", 3: "gadget", 4: "final"}.get(int(co[1]), "stab"),
                      loss_policy="postselect", options={"verify": verify, "cat": cat})


def bacon_shor(L: int = 4) -> MemorySpec:
    """[[L^2,1,L]] Bacon-Shor (09): all X gauges in parallel, then all Z gauges, one bare ancilla per gauge, ancillas
    reused. Detector coordinates (round, kind, index): kind 0 X stabilizer, 1 Z stabilizer, 2 final."""
    code = C.bacon_shor(L)
    nx = L * (L - 1)

    def coords(role, r, s):
        return [r, 2 if role == "final" else (0 if s < L - 1 else 1), s % (L - 1)]

    return MemorySpec("bacon_shor", code, ((bare_ancilla, tuple(range(nx))), (bare_ancilla, tuple(range(nx, 2 * nx)))), nx,
                      coords=coords, role_of=lambda co: "final" if int(co[1]) == 2 else "stab",
                      loss_policy="erasure_decode", options={"L": L})


def five_qubit(flags: bool = True, readout_rounds: int = 3, prep_rounds: int = 2) -> MemorySpec:
    """[[5,1,3]], the smallest code that corrects any single error; not CSS (checks are cyclic shifts of XZZXI). One check
    per step (the checks overlap on every data atom), each with one ancilla and, with `flags`, one flag atom; the same
    two atoms are reused. No stabilizer is Z- or X-only, so neither R nor a transversal readout checks the code: the
    logical of the basis is measured as a check in the first `prep_rounds` rounds (against the preparation) and the last
    `readout_rounds` rounds (against each other; the last outcome is the observable), see memory.memory_circuit. BP+OSD decodes
    (the DEM is not graphlike: a Y error fires checks of both kinds). Detector coordinates (round, role, index): role
    0 stabilizer, 1 flag, 2 final, 3 logical check."""
    g = flagged if flags else bare_ancilla
    return MemorySpec("five_qubit", C.FIVE_QUBIT, tuple((g, (i,)) for i in range(4)), 2, readout="logical_check",
                      readout_rounds=readout_rounds, prep_rounds=prep_rounds, readout_gadget=g, loss_policy="erasure_decode",
                      decoder="bposd", erase_data="final", options={"flags": flags, "readout_rounds": readout_rounds, "prep_rounds": prep_rounds})


def repetition(n: int = 3) -> MemorySpec:
    """The n-atom bit-flip repetition code, Z basis only (an X error is corrected, a Z error is not): n - 1 ZZ checks in
    parallel, one bare ancilla each, ancillas reused every round. Detector coordinates (round, kind, index): kind 0
    stabilizer, 2 final."""
    code = C.css(f"repetition_{n}", np.zeros((0, n), np.uint8), C.repetition(n), distance=n, lz=[[1] * n], lx=[[1] + [0] * (n - 1)])
    return MemorySpec("repetition", code, ((bare_ancilla, tuple(range(n - 1))),), n - 1,
                      coords=lambda role, r, s: [r, 2 if role == "final" else 0, s],
                      role_of=lambda co: "final" if int(co[1]) == 2 else "stab", loss_policy="erasure_decode", options={"n": n})


# Coupling orders, as indices into the slots of codes.*_surface_checks. After two of the four couplings an ancilla fault
# spreads to the last two data atoms. In the rotated code that pair must lie across the logical it could shorten: 384
# of the 576 order pairs lose distance at d = 3. In the unrotated code the pair is a corner of the star, one step in
# each direction, and every order keeps distance d. tests/test_surface.py checks distance d of the circuit-level DEM.
ROTATED_ORDER = {"X": (0, 1, 2, 3), "Z": (0, 2, 1, 3)}          # slots NW NE SW SE: X "Z"-shaped, Z "N"-shaped
UNROTATED_ORDER = {"X": (0, 1, 2, 3), "Z": (0, 1, 2, 3)}        # slots N E S W


def _surface_memory(name: str, code, checks: list, order: dict, d: int) -> MemorySpec:
    """All X checks in parallel, then all Z checks, one bare ancilla each (ancillas reused), in `order`."""
    g = scheduled({k: [s[c] for c in order[p]] for k, (p, s) in enumerate(checks)})
    nx = sum(p == "X" for p, _ in checks)
    return MemorySpec(name, code, ((g, tuple(range(nx))), (g, tuple(range(nx, len(checks))))), max(nx, len(checks) - nx),
                      loss_policy="erasure_decode", options={"d": d})


def rotated_surface(d: int = 3) -> MemorySpec:
    """[[d^2,1,d]] rotated surface code: all X plaquettes in parallel, then all Z, one bare ancilla per plaquette in a
    hook-safe order (ROTATED_ORDER), ancillas reused. Detector coordinates (round, role, index), the defaults."""
    return _surface_memory("rotated_surface", C.rotated_surface(d), C.rotated_surface_checks(d), ROTATED_ORDER, d)


def unrotated_surface(d: int = 3) -> MemorySpec:
    """[[d^2+(d-1)^2,1,d]] unrotated (planar) surface code, scheduled as `rotated_surface` with UNROTATED_ORDER."""
    return _surface_memory("unrotated_surface", C.unrotated_surface(d), C.unrotated_surface_checks(d), UNROTATED_ORDER, d)


DISTANCE_OPTION = {"bacon_shor": "L", "rotated_surface": "d", "unrotated_surface": "d", "repetition": "n"}   # code families: their distance option


def distance_of(name: str, options: dict) -> int | None:
    """Code distance of a registered family from its options (None for a code without a distance option)."""
    opt = DISTANCE_OPTION.get(name)
    if opt is None:
        return None
    return int(options.get(opt, inspect.signature(REGISTRY[name]).parameters[opt].default))


REGISTRY = {"css_4_2_2": css_4_2_2, "bacon_shor": bacon_shor, "five_qubit": five_qubit, "repetition": repetition,
            "rotated_surface": rotated_surface, "unrotated_surface": unrotated_surface}


def get(name: str, **options) -> MemorySpec:
    return REGISTRY[name](**options)
