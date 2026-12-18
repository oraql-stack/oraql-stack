# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The L1 values L3 reads, taken from a `PhysicalParameters` contract document (L1 -> L2/L3), not from L1's Python code.
Default: the Rb-87 example shipped with oraql.contracts (built from the default profile by scripts/physical.py)."""
import functools

from oraql.contracts.resources import example

DEFAULT = "PhysicalParameters_rb87"


@functools.cache
def _default_document() -> dict:
    return example(DEFAULT)


@functools.cache
def _default() -> dict:
    return values(_default_document())


def document(doc: dict | None = None) -> dict:
    """`doc`, or the packaged default PhysicalParameters document when None (do not mutate it)."""
    return _default_document() if doc is None else doc


def values(doc: dict | None = None) -> dict:
    """{name: value} of a PhysicalParameters document (None: the packaged default)."""
    if doc is None:
        return _default()
    return {e["name"]: e["value"] for e in doc["parameters"]}
