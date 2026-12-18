# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The pydantic override (pyproject.toml [tool.uv] override-dependencies): bloqade-circuit, needed by PPVM, caps pydantic
below 2.11, and the MCP SDK needs 2.11 or later. Decided 2026-10-17 to override the cap and let the full suite show that
bloqade and PPVM work with it. The canary fails once bloqade-circuit no longer caps pydantic, so the override can go."""
import importlib.metadata as md

import pytest
from packaging.requirements import Requirement
from packaging.version import Version


def test_override_is_still_needed():
    reqs = [Requirement(r) for r in md.requires("bloqade-circuit") or []]
    pyd = next((r for r in reqs if r.name == "pydantic" and not r.marker), None)
    capped = pyd is not None and not pyd.specifier.contains(Version("2.12"))
    assert capped, ("bloqade-circuit no longer caps pydantic below 2.12: remove override-dependencies from pyproject.toml "
                    "and this test")
    assert Version(md.version("pydantic")) >= Version("2.12")


def test_bloqade_and_pydantic_work_together():
    from bloqade.qasm2.dialects.noise import model  # the bloqade code oraql uses (scripts/check_profiles.py)
    assert model is not None
    import pydantic
    assert pydantic.VERSION.startswith("2.")


@pytest.mark.ppvm
@pytest.mark.slow
def test_ppvm_imports_with_the_override(ppvm_ready):
    import ppvm
    assert hasattr(ppvm, "GeneralizedTableau")
