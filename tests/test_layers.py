# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Design rule 2 (adjacent layers talk only through contracts), checked by import-linter (see pyproject.toml)."""
import shutil
import subprocess
import sys
from pathlib import Path

from oraql.paths import ROOT


def test_import_contracts():
    exe = shutil.which("lint-imports", path=str(Path(sys.executable).parent)) or "lint-imports"
    p = subprocess.run([exe], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


def test_native_layer_has_no_import_time_io():
    code = "import oraql.native.record as R; import oraql.native.native_schedule; assert R.load.cache_info().currsize == 0"
    subprocess.run([sys.executable, "-c", code], check=True)
