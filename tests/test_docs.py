# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Every relative link in the design documents and top-level docs points at an existing file."""
import re

import pytest

from oraql.paths import DESIGN, ROOT

DOCS = sorted([*DESIGN.glob("*.md"), *ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), ROOT / "packages/oraql-ppvm/src/oraql/backend/ppvm_target.md"])
LINK = re.compile(r"\]\(([^)\s]+)\)")


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(doc):
    missing = []
    for target in LINK.findall(doc.read_text()):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        path = target.split("#")[0]
        if path and not (doc.parent / path).exists():
            missing.append(target)
    assert not missing, f"{doc.name}: {missing}"
