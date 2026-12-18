# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures, and `--shard N`: run only shard N of tests/shards.toml. CI runs one job per shard, each in its own
checkout, so no two tests rewrite the same tracked file at once. An entry is a test file (`test_x.py`, all of it) or one
test (`test_x.py::test_name[id]`, for a file whose tests are shared out). tests/test_shards.py checks that the shards
together collect every test exactly once."""
import json
import tomllib
from pathlib import Path

import pytest

from oraql.backend import ppvm_env

TESTS = Path(__file__).resolve().parent
SLOW_DURATIONS = TESTS / "slow_durations.json"
_slow_seconds: dict[str, list] = {}           # nodeid -> [seconds over setup, call and teardown, outcome of the call]


def shards() -> list[list[str]]:
    return tomllib.loads((TESTS / "shards.toml").read_text())["shards"]


def pytest_addoption(parser):
    parser.addoption("--shard", type=int, default=None, metavar="N",
                     help="run only shard N (1-based) of tests/shards.toml")


def pytest_configure(config):
    n = config.getoption("--shard")
    if n is None:
        return
    all_ = shards()
    if not 1 <= n <= len(all_):
        raise pytest.UsageError(f"--shard {n}: tests/shards.toml has shards 1 to {len(all_)}")
    entries = all_[n - 1]
    config.shard_whole = {e for e in entries if "::" not in e}
    config.shard_tests = {e for e in entries if "::" in e}
    config.shard_files = config.shard_whole | {e.split("::")[0] for e in config.shard_tests}


def pytest_ignore_collect(collection_path, config):
    files = getattr(config, "shard_files", None)
    if files is not None and collection_path.parent == TESTS and collection_path.suffix == ".py" and collection_path.name.startswith("test_"):
        return collection_path.name not in files
    return None


def pytest_collection_modifyitems(config, items):
    if getattr(config, "shard_files", None) is None:
        return
    keep, drop = [], []
    for item in items:
        name = f"{item.path.name}::{item.nodeid.split('::', 1)[1]}"
        (keep if item.path.name in config.shard_whole or name in config.shard_tests else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(scope="session")
def ppvm_ready():
    """Fail (not skip) when PPVM is missing or not built from the pinned commit, so a green PPVM run means
    PPVM really ran. Deselect with `-m "not ppvm"` on machines without Rust."""
    ok, msg = ppvm_env.status()
    if not ok:
        pytest.fail(msg, pytrace=False)


def pytest_runtest_logreport(report):
    """Time every slow test that runs (docs/plan_slow_suite.md, step 1)."""
    if "slow" not in report.keywords:
        return
    entry = _slow_seconds.setdefault(report.nodeid, [0.0, None])
    entry[0] += report.duration
    if report.when == "call":
        entry[1] = report.outcome


def pytest_sessionfinish(session, exitstatus):
    """Merge the slow tests' times into tests/slow_durations.json, a local sidecar that holds no results (gitignored: the
    times are this machine's). A run of part of the slow suite (`-m ppvm`, `-k`) updates only its tests; a test that was
    skipped before its call keeps its earlier time."""
    ran = {k: v for k, v in _slow_seconds.items() if v[1] is not None}
    if not ran or getattr(session.config, "workerinput", None) is not None:
        return
    old = json.loads(SLOW_DURATIONS.read_text())["tests"] if SLOW_DURATIONS.exists() else {}
    tests = {**old, **{k: {"seconds": round(s, 1), "outcome": o} for k, (s, o) in ran.items()}}
    tests = dict(sorted(tests.items()))
    total = sum(t["seconds"] for t in tests.values())
    SLOW_DURATIONS.write_text(json.dumps(dict(
        note="Seconds per slow test, from the latest run of each (tests/conftest.py). Not results: rewritten by every run "
             "of -m slow or -m ppvm, local to this machine (gitignored).",
        total_minutes=round(total / 60, 1), tests=tests), indent=1) + "\n")
