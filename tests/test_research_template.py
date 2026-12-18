# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The research template (examples/research-template) works the way a project outside this repository would use oraql:
installed into a clean environment with its own pulse plugin and a Pulser sequence, swept with sinter, sampled by
PPVM. Slow: builds an environment and needs PPVM."""
import os
import re
import shutil
import subprocess
import sys

import pytest

from oraql.paths import PACKAGES, ROOT


@pytest.mark.ppvm
@pytest.mark.slow
def test_template_runs_from_a_clean_environment(tmp_path, ppvm_ready):
    ppvm_src = ROOT / "third_party" / "ppvm" / "ppvm-python"
    if not (ppvm_src / "pyproject.toml").exists():          # a fresh git worktree has no submodule checkout
        pytest.fail("the PPVM submodule is not checked out: run `git submodule update --init third_party/ppvm` "
                    "(scripts/install_ppvm.sh does it)", pytrace=False)
    proj = tmp_path / "proj"
    shutil.copytree(ROOT / "examples" / "research-template", proj, ignore=shutil.ignore_patterns("stats.csv", "*.png"))
    py = proj / "pyproject.toml"
    py.write_text(py.read_text().replace("../../packages/", f"{PACKAGES}/"))
    env = tmp_path / "venv"
    v = f"{sys.version_info.major}.{sys.version_info.minor}"
    # `uv sync` applies the project's [tool.uv.sources] to transitive dependencies too (oraql-lab's own requirements on
    # oraql-contracts and the rest); `uv pip install` honours them only for direct dependencies.
    subprocess.run(["uv", "sync", "-q", "--python", v], cwd=proj, check=True, env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env)})
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(env / "bin" / "python"), str(ppvm_src)], check=True)
    out = subprocess.run([str(env / "bin" / "python"), "run.py", "5000"], cwd=proj, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    labels = set(re.findall(r"^(oraql default|detuning x[\d.]+|Pulser sequence)\s", out.stdout, flags=re.M))
    assert labels == {"oraql default", "detuning x1", "detuning x0.98", "detuning x1.02", "Pulser sequence"}
    stats = subprocess.run([str(env / "bin" / "python"), "-c", "import sinter; print(len(sinter.read_stats_from_csv_files('stats.csv')))"],
                           cwd=proj, capture_output=True, text=True, check=True)
    assert int(stats.stdout) == 15
