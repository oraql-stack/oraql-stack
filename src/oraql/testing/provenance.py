# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The provenance block of a stored study: what its numbers were computed from, so a reader can tell two runs of a study
apart and cite the inputs of each (the review's B13 and D14).

It holds no git SHA and no clock, so a clean rerun of a seeded study stays byte-identical (tests/test_reproducible.py):
the package version, the contract schema versions, the record's refs (`calibration_ref` as the compiler computes it, which
names the record's own `physical_ref`), the options the study passed, how its seeds are derived and, for studies that
sample with PPVM, the PPVM build's commit and patches (not its build time).
"""
from __future__ import annotations

import importlib.metadata as md

from oraql.backend import ppvm_env
from oraql.contracts.versions import SCHEMA_VERSIONS
from oraql.native.compile import sha

SEEDS_FROM_POINT = "Point.seed(salt): sha256(Point.key() + salt), 60 bits (oraql.testing.sweep); the program is not hashed into it"
SEEDS_SINTER = "unseeded: sinter seeds each batch in its workers, so a rerun draws new samples"


def ppvm_build() -> dict | None:
    """Commit, dirty flag and patches of the PPVM that `import ppvm` finds (its build stamp), without the build time."""
    info = ppvm_env.build_info()
    return None if info is None else {k: info.get(k) for k in ("commit", "dirty", "patches") if k in info}


def block(*, record: dict | None = None, options=None, seeds: str | None = None, ppvm: bool = False) -> dict:
    """The provenance of a study. `record`: the CalibrationRecord its programs were compiled from (the unscaled one for a
    noise sweep); `options`: what the study passed to the compiler and the record builder, JSON-able; `seeds`: how its
    seeds are derived (SEEDS_FROM_POINT, SEEDS_SINTER or a sentence); `ppvm`: whether it sampled with PPVM."""
    out = {"oraql_version": md.version("oraql-contracts"), "schema_versions": dict(SCHEMA_VERSIONS)}
    if record is not None:
        out["record"] = {"calibration_ref": sha(record), "physical_ref": record.get("physical_ref"),
                         "cz_protocol": record.get("cz_protocol"), "generated_at": record.get("generated_at")}
    if options is not None:
        out["options"] = options
    if seeds is not None:
        out["seeds"] = seeds
    if ppvm:
        out["ppvm"] = ppvm_build()
    return out
