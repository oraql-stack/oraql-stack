# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Run each pipeline script as `python -m scripts.<name>` and require exit code 0.

The scripts are the checks (they assert and exit non-zero on failure); these tests only make them discoverable by pytest.

Fast tests (CI) run each script at its own size and let it rewrite its outputs under design/, so CI's check that the generated
files are current covers them; outputs are deterministic, so a clean run leaves `git diff design/` empty.

Slow tests are the check tier (docs/plan_slow_suite.md step 4): each script runs on a small configuration (`--quick`, fewer
shots, one profile per test) with ORAQL_OUT pointing at a scratch copy of the trees scripts write (`oraql.paths.WRITTEN`), so
they answer "does the code still work and pass its own checks" and never touch the checkout. They can therefore run in
parallel: `uv run pytest -m slow -n 4`. The committed production numbers are rewritten by `python -m scripts.regenerate`,
not by any test. The slow tests give the scripts that take them workers (`workers()`) and the memory studies a cache of their
points (`memory_cache`, step 3): a rerun with unchanged code and physics only reads it. ORAQL_NO_CACHE=1 samples afresh.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

import pytest

from oraql.backend import ppvm_env
from oraql.lab.operations import PROFILES
from oraql.paths import ROOT, WRITTEN

MEMORY_CACHE = ROOT / ".cache" / "oraql" / "memory"     # gitignored
TIMING = re.compile(r"\(\d+(\.\d+)? ?s\)|\b\d+(\.\d+)? ?(s|min)\b")


def workers() -> str:
    """The cores less two, shared among pytest-xdist's workers; results do not depend on it (seeds per point or by order)."""
    return str(max(((os.cpu_count() or 2) - 2) // int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")), 1))


def run(module: str, *args: str, out=None) -> str:
    t0 = time.time()
    env = {**os.environ, "ORAQL_OUT": str(out)} if out else None
    p = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, capture_output=True, text=True, env=env)
    assert p.returncode == 0, f"{module} failed\n--- stdout\n{p.stdout[-3000:]}\n--- stderr\n{p.stderr[-3000:]}"
    print(f"{' '.join((module, *args))}: {time.time() - t0:.0f} s")           # shown with -rP or -s; the script's own timings follow
    for line in p.stdout.splitlines():
        if TIMING.search(line):
            print("  " + line[:200])
    return p.stdout


def code_fingerprint() -> str:
    """16 hex digits over everything a memory point's result can depend on besides its program (which its cache file is
    already keyed by, scripts/sweep.cache_path): the library and script sources, the lock file and the PPVM build. Any
    code change therefore samples afresh; only a rerun of unchanged code reads the cache."""
    h = hashlib.sha256()
    files = sorted([*ROOT.glob("packages/*/src/**/*.py"), *ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), ROOT / "uv.lock"])
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    h.update(repr(sorted((ppvm_env.build_info() or {}).items())).encode())
    return h.hexdigest()[:16]


def memory_cache(study: str) -> list[str]:
    """`--cache DIR` for `scripts.memory <study>`: .cache/oraql/memory/<study>/<fingerprint>, dropping the study's caches
    of other code. [] under ORAQL_NO_CACHE=1."""
    if os.environ.get("ORAQL_NO_CACHE") == "1":
        return []
    here = MEMORY_CACHE / study / code_fingerprint()
    if here.parent.exists():
        for old in here.parent.iterdir():
            if old != here:
                shutil.rmtree(old)
    return ["--cache", str(here)]


@pytest.fixture
def scratch(tmp_path):
    """A copy of what scripts write and read back (`oraql.paths.WRITTEN`), laid out like the repository, for ORAQL_OUT."""
    for src in WRITTEN:
        dst = tmp_path / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
    return tmp_path


FAST = ["scripts.build_architecture", "scripts.check_contracts", "scripts.physical", "scripts.native_schedule",
        "scripts.native_demo", "scripts.check_transpile_rules", "scripts.build_lowering_doc", "oraql.logical.logical_counts", ("scripts.check_memory", "css_4_2_2"), "scripts.check_feasibility", ("scripts.check_memory", "bacon_shor"), ("scripts.build_code_doc", "bacon_shor"), ("scripts.check_memory", "five_qubit"), ("scripts.build_code_doc", "five_qubit"),
        "scripts.build_phys_pulse_docs", "scripts.build_memory_doc", "scripts.build_inspector", "scripts.build_showcase",
        # atom paths and exact runs in CI, one test per profile so that CI's shards (tests/shards.toml) can share them out
        *[("scripts.check_operations", p, "--parts", "fast") for p in PROFILES], *[("scripts.check_circuits", p, "--parts", "fast") for p in PROFILES],
        "scripts.build_test_report"]                    # after both checks: the report reads what they wrote
# the check tier: small configurations of the production runs (scripts.regenerate runs them at the committed sizes)
SLOW = [("scripts.build_calibration",), ("scripts.check_dem", "200000"), ("scripts.check_sinter", "1000000"), ("scripts.check_profiles",),
        ("scripts.check_calibration",), ("scripts.check_twirl", "--quick"), ("scripts.laser_noise_sweep",), ("scripts.check_honest", "--quick"),
        ("scripts.build_gate_response",), *[("scripts.check_operations", p, "--parts", "slow,sweep", "--quick") for p in PROFILES],
        *[("scripts.check_circuits", p, "--parts", "sweep") for p in PROFILES]]
PPVM = [("scripts.ppvm_smoke",), ("scripts.check_ppvm_lowering",), ("scripts.validate_ppvm", "2000"), ("scripts.ghz_prototype", "10000"),
        ("scripts.memory", "css_4_2_2", "20000"), ("scripts.memory", "bacon_shor", "20000"), ("scripts.memory", "five_qubit", "20000"),
        ("scripts.check_422_backend", "10000"), ("scripts.check_random_circuits", "50"), ("scripts.check_ghz_compiled", "20000"),
        ("scripts.rus", "10000"), ("scripts.check_pauli_order", "20"), ("scripts.check_correlated_loss", "20000"),
        ("scripts.check_presampled", "5000"), ("scripts.halo_check", "10000"),
        *[("scripts.check_operations", p, "--parts", "ppvm") for p in PROFILES], ("scripts.check_circuits", "--parts", "ppvm", "--shots", "40000"),
        ("scripts.memory", "five_qubit_flags", "2000", "--max-shots", "2000"), ("scripts.paper2_supplements", "all", "--quick")]
TAKES_WORKERS = {"scripts.check_operations", "scripts.check_random_circuits", "scripts.memory"}


def check_tier(cmd: tuple, out) -> None:
    extra = ("--workers", workers()) if cmd[0] in TAKES_WORKERS else ()
    if cmd[0] == "scripts.memory":
        extra += tuple(memory_cache(cmd[1]))
    run(*cmd, *extra, out=out)


def command_id(module) -> str:
    return " ".join(module) if isinstance(module, tuple) else module


@pytest.mark.parametrize("module", FAST, ids=command_id)
def test_fast(module):
    run(*module) if isinstance(module, tuple) else run(module)


@pytest.mark.slow
@pytest.mark.parametrize("cmd", SLOW, ids=command_id)
def test_slow(cmd, scratch):
    check_tier(cmd, scratch)


@pytest.mark.ppvm
@pytest.mark.slow
@pytest.mark.parametrize("cmd", PPVM, ids=command_id)
def test_ppvm(cmd, scratch, ppvm_ready):
    check_tier(cmd, scratch)
