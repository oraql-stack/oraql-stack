# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Stim circuits as `ProgramDocument`s (dialect `stim`, 05 spec). Stim is the builder and the parser; this module
only maps instructions to `Statement` records and back. One statement per Stim instruction, REPEAT blocks flattened.
Stim has no instruction for a syndrome round, so `round` annotations (format 0.2) are statements only: the canonical text
leaves them out, and the round trip compares the other statements.
"""
from __future__ import annotations

import stim

from oraql.contracts.versions import version

KIND = {"R": "reset", "RX": "reset", "M": "measure", "MX": "measure", "DETECTOR": "detector",
        "OBSERVABLE_INCLUDE": "observable", "TICK": "tick"}
NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2"}


def statement(ins: stim.CircuitInstruction) -> dict:
    kind = KIND.get(ins.name, "noise" if ins.name in NOISE else "gate")
    st = {"kind": kind, "name": ins.name.lower(),
          "targets": [t.value for t in ins.targets_copy()]}   # qubit ids, or rec[-k] offsets (negative) for detectors
    args = list(ins.gate_args_copy())
    if args:
        st["args"] = args
    return st


def round_annotation(r: int) -> dict:
    """The statement that starts syndrome round `r`; the compiler tags the ops of later statements with `round_index` r."""
    return {"kind": "annotation", "name": "round", "targets": [], "args": [r]}


def to_document(circuit: stim.Circuit, round_starts: list | None = None) -> dict:
    """`round_starts[r]`: index of the first instruction of round r in `circuit` (`oraql.logical.memory.memory_circuit_rounds`),
    which then has no REPEAT block; a `round` annotation goes before it."""
    flat = circuit.flattened()
    sts = [statement(ins) for ins in flat]
    if round_starts:
        if len(flat) != len(circuit):
            raise ValueError("round_starts index the instructions of a circuit without REPEAT blocks")
        for r, i in sorted(enumerate(round_starts), key=lambda x: -x[1]):
            sts.insert(i, round_annotation(r))
    return {"format_version": version("program_document.json"), "dialect": "stim", "n_qubits": max(flat.num_qubits, 1),
            "statements": sts, "text": str(flat)}


def from_document(doc: dict) -> stim.Circuit:
    """Parse the canonical text and check that it reproduces the statements (round-trip invariant of `ProgramDocument`)."""
    if doc["dialect"] != "stim":
        raise ValueError(f"dialect {doc['dialect']} is not handled here")
    c = stim.Circuit(doc["text"])
    if [statement(i) for i in c.flattened()] != [st for st in doc["statements"] if st["kind"] != "annotation"]:
        raise ValueError("ProgramDocument text and statements disagree")
    return c
