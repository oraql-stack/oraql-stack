# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""[[4,2,2]] quantum memory with Shor-style (cat-state) syndrome extraction, written as a Stim circuit (06 spec).

Qubits: data 0..3, cat ancillas 4..7, verifier 8. One stabilizer measurement:
  cat:     R a; H a0; CX a0 a1; CX a0 a2 a1 a3              (|0000> + |1111>, depth 2 after H)
  verify:  CX a0 v; CX a3 v; M v                            (Z_a0 Z_a3 = +1 on the ideal cat; a DETECTOR)
  couple:  CZ a_i d_i              for ZZZZ
           H d; CZ a_i d_i; H d    for XXXX (controlled-X from the ancilla)
  read:    MX a0..a3                                        (syndrome = parity of the four outcomes)
One round measures ZZZZ, then XXXX. A memory prepares |00>_L (basis "z": R data) or |++>_L (basis "x": RX data),
runs `rounds` rounds and reads the data out transversally in the same basis. The code has distance 2, so the
decoder postselects: a shot is kept when no detector fires and no atom is LOST (`loss_policy = postselect`).

Detector coordinates are (round, kind), kind a `Kind`: 0 ZZZZ, 1 XXXX, 2 verifier of ZZZZ, 3 verifier of XXXX, 4 final.

The implementation is generic (`oraql.logical.memory`, `gadgets`, `decoders`, spec `registry.css_4_2_2`); the functions
here keep the [[4,2,2]] call signatures.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np
import stim

from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.logical.codes import CSS_4_2_2
from oraql.logical.decoders import Postselect
from oraql.logical.gadgets import DEFAULT_CAT  # noqa: F401  (re-exported)
from oraql.logical.memory import records, sha, uniform_noise, undetectable_single_faults  # noqa: F401

DATA = [0, 1, 2, 3]
CAT = [4, 5, 6, 7]
VERIFIER = 8
CODE = CSS_4_2_2
pool = Postselect.pool


class Kind(IntEnum):
    """Second detector coordinate: which check a detector belongs to."""
    ZZZZ = 0
    XXXX = 1
    VERIFY_ZZZZ = 2
    VERIFY_XXXX = 3
    FINAL = 4


def memory_circuit(rounds: int, basis: str = "z", verify: bool = True, cat: dict | None = None) -> stim.Circuit:
    """Noiseless memory circuit with detectors and observables (module docstring). `cat` = {"layers": CX layers on cat
    indices 0..3 after H on cat[0], "verify": the cat pair whose Z parity the verifier checks}; default DEFAULT_CAT."""
    return MM.memory_circuit(R.css_4_2_2(verify, cat), rounds, basis)


def logical_lowering(circuit: stim.Circuit, rounds: int, program_document: dict) -> dict:
    """`LogicalLowering` contract document for one memory circuit and the `ProgramDocument` it was emitted as."""
    return MM.logical_lowering(R.css_4_2_2(), circuit, rounds, program_document)


def decode(outcomes: np.ndarray, circuit: stim.Circuit, erasure: bool = False) -> dict:
    """Postselection decoder (decoders.Postselect) on sampled outcomes (shots x measurements, 0, 1, 2 LOST)."""
    return Postselect(circuit, MM.detector_roles(R.css_4_2_2(), circuit), len(DATA), erasure).decode(outcomes)
