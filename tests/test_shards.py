# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""CI runs the fast suite as parallel jobs, one per shard of tests/shards.toml (`pytest --shard N`, tests/conftest.py). A test
left out of every shard would never run in CI, and one in two shards would run twice, so collect the suite as a whole and
shard by shard and check that the shards hold every test exactly once, and that CI's matrix runs every shard."""
import re
import subprocess
import sys
import tomllib
from collections import Counter

from oraql import paths

TESTS = paths.ROOT / "tests"


def shards() -> list[list[str]]:
    return tomllib.loads((TESTS / "shards.toml").read_text())["shards"]


def collect(*args: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
                            cwd=paths.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def ids(p: subprocess.Popen) -> list[str]:
    out = p.communicate()[0]
    assert p.returncode == 0, out[-3000:]
    return [line for line in out.splitlines() if "::" in line]


def test_the_shards_hold_every_test_exactly_once():
    procs = [collect()] + [collect("--shard", str(n)) for n in range(1, len(shards()) + 1)]   # in parallel: about 15 s each
    everything, *per_shard = [ids(p) for p in procs]
    counts = Counter(t for shard in per_shard for t in shard)
    assert not (missing := sorted(set(everything) - set(counts))), \
        f"in no shard (add the file, or these tests, to tests/shards.toml): {missing}"
    assert not (twice := sorted(t for t, n in counts.items() if n > 1)), f"in more than one shard: {twice}"
    assert set(counts) == set(everything)


def test_every_entry_names_a_test_file_or_test():
    """An entry that matches nothing (a renamed file or test) would leave that shard silently lighter."""
    files = {p.name for p in TESTS.glob("test_*.py")}
    entries = [e for shard in shards() for e in shard]
    assert all(shards()), "an empty shard"
    assert not (dup := [e for e, n in Counter(entries).items() if n > 1]), dup
    assert not (unknown := [e for e in entries if e.split("::")[0] not in files]), f"no such test file: {unknown}"
    tests = {e for e in entries if "::" in e}
    if tests:
        found = {t.removeprefix("tests/") for t in ids(collect(*sorted({str(TESTS / e.split('::')[0]) for e in tests})))}
        assert not (stale := sorted(tests - found)), f"no such test: {stale}"


def test_ci_runs_every_shard():
    ci = (paths.ROOT / ".github" / "workflows" / "ci.yml").read_text()
    m = re.search(r"^\s*shard: \[([\d, ]+)\]", ci, re.M)
    assert m, "ci.yml has no `shard: [...]` matrix"
    assert [int(x) for x in m.group(1).split(",")] == list(range(1, len(shards()) + 1))
    assert "--shard ${{ matrix.shard }}" in ci
