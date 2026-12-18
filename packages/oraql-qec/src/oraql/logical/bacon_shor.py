# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""[[16,1,4]] Bacon-Shor memory with weight-2 gauge measurements, written as a Stim circuit (L5).

Data q(r, c) = 4 r + c on a 4x4 grid; ancillas 16..27, one per gauge, reused for the X half-round and then the Z
half-round of every round.
  X gauges  X_{r,c} X_{r+1,c}  (r = 0..2, c = 0..3):  RX a; CX a d1; CX a d2; MX a
  Z gauges  Z_{r,c} Z_{r,c+1}  (r = 0..3, c = 0..2):  RX a; CZ a d1; CZ a d2; MX a
Each half-round is two CZ layers (every gauge with its first data atom, then with its second), so no data atom appears
twice in one layer. An ancilla fault between its two gates spreads to one data atom only (weight 1, up to gauge), so no
cat state or verifier is needed. Stabilizers are products of gauge outcomes: X on rows r, r+1 = product of the four X
gauges of row r; Z on columns c, c+1 = product of the four Z gauges of column c. Logicals: Z on column 0, X on row 0.

Detector coordinates are (round, kind, index): kind 0 X stabilizer, 1 Z stabilizer, 2 final data check.

The implementation is generic (`oraql.logical.memory`, `gadgets`, `decoders`, spec `registry.bacon_shor`); the functions
here keep the Bacon-Shor call signatures.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np
import stim

from oraql.logical import codes as C
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.logical.decoders import detection_events, erased_slots, measurement_edges  # noqa: F401  (re-exported)

L = 4
DATA = list(range(L * L))
ANC = list(range(L * L, L * L + (L - 1) * L))
CODE = C.bacon_shor(L)
SPEC = R.bacon_shor(L)
pool = DEC.Matching.pool


def q(r: int, c: int) -> int:
    return L * r + c


X_GAUGES = [(q(r, c), q(r + 1, c)) for r in range(L - 1) for c in range(L)]          # index 4 r + c
Z_GAUGES = [(q(r, c), q(r, c + 1)) for r in range(L) for c in range(L - 1)]          # index 3 r + c
GAUGES = CODE.checks


class Kind(IntEnum):
    X_STAB = 0
    Z_STAB = 1
    FINAL = 2


def check_code() -> list[str]:
    """Stabilizer and logical algebra, gauges commuting with stabilizers and logicals, stabilizers as gauge products."""
    return CODE.check()


def memory_circuit(rounds: int, basis: str = "z") -> stim.Circuit:
    return MM.memory_circuit(SPEC, rounds, basis)


def logical_lowering(circuit: stim.Circuit, rounds: int, program_document: dict) -> dict:
    return MM.logical_lowering(SPEC, circuit, rounds, program_document)


def measurement_roles(circuit: stim.Circuit) -> list[tuple]:
    """Per measurement (Stim order): ("anc", atom, data support) or ("data", atom, None)."""
    return DEC.measurement_roles(circuit, len(DATA))


def decode(outcomes: np.ndarray, circuit: stim.Circuit, noisy_text: str, measure_slots: list[int], erasure: bool = True,
           seed: int = 0) -> dict:
    """decoders.Matching on outcomes in Stim order. `measure_slots` is kept for callers that map time order to Stim order."""
    return DEC.Matching(circuit, noisy_text, len(DATA), erasure, seed).decode(outcomes)
