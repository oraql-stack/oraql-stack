# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Repository paths for scripts/ and tests. Library code never imports this module: an installed package has no repository.
Package data (schemas, examples, atomic data) is read with importlib.resources; the paths below are where scripts write it.

The environment variable ORAQL_OUT moves everything scripts write (and read back) from the repository to a directory laid out
like it: design/, the packaged schemas and examples, the atomic data and docs/notes. The check tier of the slow tests
(tests/test_pipeline.py) points it at a copy of those trees, so a script runs as usual but leaves the checkout alone. Library
code still reads the repository's package data through importlib.resources. ROOT, PACKAGES and REFERENCE never move."""
import os
import pathlib


def _find_root() -> pathlib.Path:
    for p in pathlib.Path(__file__).resolve().parents:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError("oraql repository root (pyproject.toml) not found")


ROOT = _find_root()
OUT = pathlib.Path(os.environ["ORAQL_OUT"]).resolve() if os.environ.get("ORAQL_OUT") else ROOT
DESIGN = OUT / "design"
PACKAGES = ROOT / "packages"
SCHEMAS = OUT / "packages" / "oraql-contracts" / "src" / "oraql" / "contracts" / "data" / "schemas"
SCHEMA_EXAMPLES = SCHEMAS / "examples"
EXAMPLES = DESIGN / "examples"
FIG = DESIGN / "fig"
VALIDATION = DESIGN / "validation"
ATOMIC_DATA = OUT / "packages" / "oraql-atoms" / "src" / "oraql" / "physical" / "data" / "atomic_data.json"
TEMPLATES = DESIGN / "templates"
FULL_DM = DESIGN / "full_dm"
NOTES = OUT / "docs" / "notes"
WRITTEN = (DESIGN, SCHEMAS, ATOMIC_DATA, NOTES)     # what ORAQL_OUT moves, as tests/test_pipeline.py copies it
REFERENCE = ROOT / "tests" / "reference"
