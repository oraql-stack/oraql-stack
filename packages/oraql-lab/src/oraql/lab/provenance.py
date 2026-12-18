# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The software that produced a result (round 4 review, C19): the PPVM build and the versions of the packages that shape
the numbers, including the pydantic override (the workspace lets pydantic past bloqade-circuit's cap; CLAUDE.md).

`build()` holds no time and no repository commit, so every run on one environment gives the same value. Job documents
carry it in `provenance.build` (oraql.lab.jobs); the committed results carry it once, in design/regenerate_receipt.json
(scripts.regenerate).
"""
from __future__ import annotations

import importlib.metadata as md
import re

PACKAGES = ("oraql-contracts", "oraql-atoms", "oraql-native", "oraql-qec", "oraql-ppvm", "oraql-lab",
            "stim", "sinter", "numpy", "scipy", "bloqade-circuit", "pydantic")


def versions(names=PACKAGES) -> dict:
    """{distribution: installed version, or None when it is not installed}."""
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


def pydantic_override() -> dict | None:
    """{"pydantic": installed version, "required_by_bloqade_circuit": bloqade-circuit's pydantic requirement}, or None
    without bloqade-circuit. When the installed version is outside the requirement, the override is in effect."""
    try:
        reqs = md.requires("bloqade-circuit") or []
    except md.PackageNotFoundError:
        return None
    spec = next((m[1].strip() for r in reqs if (m := re.fullmatch(r"pydantic\s*([^;\[]*)", r))), None)   # no extras, no marker
    return {"pydantic": versions(("pydantic",))["pydantic"], "required_by_bloqade_circuit": spec}


THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")


def runtime() -> dict:
    """The machine side of a run (round 5, G4-T14): Python, OS and architecture, NumPy and SciPy, the BLAS and LAPACK NumPy
    was built against (`np.show_config(mode="dicts")`) and the thread-count variables. Not part of `build()`: it names
    where the numbers were computed, not the software that computed them, and a thread setting does not change a seeded
    result. No time and no host name."""
    import os
    import platform
    import numpy as np
    blas = None
    try:
        deps = np.show_config(mode="dicts")["Build Dependencies"]
        blas = {k: deps.get(k) for k in ("blas", "lapack")}
    except (TypeError, KeyError):
        pass
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "numpy": np.__version__, "scipy": versions(("scipy",))["scipy"], "blas": blas,
            "thread_env": {k: os.environ.get(k) for k in THREAD_ENV}}


def build() -> dict:
    """{"ppvm": oraql.backend.ppvm_env.build_identity(), "versions": versions(), "pydantic_override": pydantic_override()}."""
    from oraql.backend import ppvm_env
    return {"ppvm": ppvm_env.build_identity(), "versions": versions(), "pydantic_override": pydantic_override()}
