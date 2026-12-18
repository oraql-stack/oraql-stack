# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The architecture technical note (docs/notes/architecture.tex) is generated from code and stored results; the
committed copy must equal a fresh build, so its numbers cannot drift from the code."""
from oraql.paths import NOTES
from scripts import build_architecture_note as N


def test_note_builds_and_matches_committed_copy(tmp_path):
    assert N.main(["--no-pdf", "--out", str(tmp_path)]) == 0
    tex = (tmp_path / "architecture.tex").read_text()
    assert "<<" not in tex and "\\cite{ppvm}" in tex and "\\label{sec:twirl}" in tex
    assert tex == (NOTES / "architecture.tex").read_text(), "rerun python -m scripts.build_architecture_note"
