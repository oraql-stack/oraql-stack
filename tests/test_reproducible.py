# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""A clean rerun of a seeded study writes the same bytes: no wall clock, hash order or completion order reaches a stored result.

Each run is its own process with its own PYTHONHASHSEED and an empty output directory, so nothing is shared but the code.
Sinter results (`oraql.lab`) are unseeded on purpose and are not covered."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

from oraql.paths import ROOT
from oraql.pulse import twirl as T


def run(hash_seed: int, *argv: str) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONHASHSEED": str(hash_seed)})
    assert p.returncode in (0, 1) and "Traceback" not in p.stderr, f"{argv} crashed\n--- stderr\n{p.stderr[-3000:]}"
    return p


def tree(root: pathlib.Path, skip: tuple = ()) -> dict:
    return {f.relative_to(root).as_posix(): f.read_bytes() for f in sorted(root.rglob("*")) if f.is_file() and f.name not in skip}


def assert_same_tree(a: dict, b: dict):
    assert a, "the study wrote nothing"
    assert a.keys() == b.keys()
    assert [k for k in a if a[k] != b[k]] == []


def test_build_record_takes_no_time_from_the_clock():
    """`calibration_ref` hashes the whole record (design 01 section 4), so the stamp must be the caller's."""
    with pytest.raises(TypeError, match="generated_at"):
        T.build_record()
    assert T.build_record(generated_at="x")[0]["generated_at"] == "x"


# scripts.full_dm's main on a small job list: two twirled jobs and Monte Carlo draws in two chunks
SMALL_EXACT = """
import sys
from scripts import full_dm as S
from scripts.sweep import Point
z, x = Point("A", 1, "z", False, False), Point("A", 1, "x", False, False)
S.EXPERIMENTS["echo_422"] = lambda draws, quick: [(z, "twirled", 0), (x, "twirled", 0), (z, "ground_0.3", 0), (z, "ground_0.3", 1)]
sys.exit(S.main(["echo_422", "--out", sys.argv[1], "--workers", sys.argv[2]]))
"""


@pytest.mark.slow
def test_exact_study_repeats_byte_for_byte(tmp_path):
    """Through the job pool, the cache and the Monte Carlo draws; only the sidecar timing.json may hold seconds. A rerun from
    the cache leaves it; a job that runs again writes its new time."""
    def study(out, hash_seed, workers):
        run(hash_seed, "-c", SMALL_EXACT, str(out), str(workers))

    a, b = tmp_path / "a", tmp_path / "b"
    study(a, 1, 1), study(b, 2, 3)
    first = tree(a, skip=("timing.json",))
    assert_same_tree(first, tree(b, skip=("timing.json",)))
    assert "echo_422.json" in first and not [k for k, v in first.items() if b'"seconds"' in v]
    timing = (a / "timing.json").read_bytes()
    study(a, 3, 1)                                                 # everything cached
    assert (a / "timing.json").read_bytes() == timing
    assert_same_tree(first, tree(a, skip=("timing.json",)))
    for f in (a / "cache").iterdir():
        f.unlink()
    study(a, 4, 1)                                                 # every job runs again and is timed again
    assert json.loads((a / "timing.json").read_bytes()).keys() == json.loads(timing).keys()
    assert_same_tree(first, tree(a, skip=("timing.json",)))


def test_spectator_study_repeats_byte_for_byte(tmp_path):
    """scripts.full_dm spectator_graph at one pitch (no pool or cache): it builds its own record, so a clock in `build_record`
    would have to stay out of the result."""
    driver = ("import sys; from scripts import full_dm as S; S.SPECTATOR_PITCHES = (15.0,); "
              "sys.exit(S.main(['spectator_graph', '--ppvm-shots', '0', '--out', sys.argv[1]]))")
    for name, hash_seed in (("a", 1), ("b", 2)):
        run(hash_seed, "-c", driver, str(tmp_path / name))
    first = tree(tmp_path / "a")
    assert_same_tree(first, tree(tmp_path / "b"))
    assert "spectator_graph.json" in first and not [k for k, v in first.items() if b'"seconds"' in v]


@pytest.mark.ppvm
@pytest.mark.slow
def test_ppvm_study_repeats_byte_for_byte(tmp_path):
    """scripts.memory through the sweep, Stim and PPVM samplers and the decoders: results, examples and the point cache."""
    driver = ("import pathlib, sys; from scripts import memory as M; M.DESIGN = M.EXAMPLES = pathlib.Path(sys.argv[1]); "
              "sys.exit(M.main(['css_4_2_2', '2000', '--cache', sys.argv[2], '--workers', sys.argv[3]]))")

    def study(name, hash_seed, workers):
        out, cache = tmp_path / name / "out", tmp_path / name / "cache"
        out.mkdir(parents=True)
        run(hash_seed, "-c", driver, str(out), str(cache), str(workers))        # 2000 shots: the study's own checks may fail
        return tmp_path / name

    first = tree(study("a", 1, 2))
    assert_same_tree(first, tree(study("b", 2, 4)))
    assert "out/memory_422.json" in first and sum(k.startswith("cache/") for k in first) > 10
    assert not [k for k, v in first.items() if b'"seconds"' in v]


CHECK_OPERATIONS = ("import pathlib, shutil, sys; from scripts import check_operations as S; from oraql.paths import DESIGN; "
                    "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True); "
                    "shutil.copy(DESIGN / 'operations' / f'{sys.argv[2]}.json', out); "
                    "S.OUT, S.MD, S.DESIGN = out, out / 'operations.md', out; "
                    "sys.exit(S.main([sys.argv[2], '--parts', 'sweep', '--workers', sys.argv[3]]))")


@pytest.mark.slow
def test_check_operations_sweep_is_the_same_with_one_or_two_workers(tmp_path):
    """Round 4 review, C21: scripts.check_operations' input sweep (the part that uses the process pool) on one profile, with
    `--workers 1` and `--workers 2`, from a copy of the committed operations record: the same bytes, so the completion
    order of the pool reaches no stored result."""
    profile = "rb87_bluvstein2024"
    for name, hash_seed, workers in (("a", 1, 1), ("b", 2, 2)):
        run(hash_seed, "-c", CHECK_OPERATIONS, str(tmp_path / name), profile, str(workers))
    first = tree(tmp_path / "a")
    assert_same_tree(first, tree(tmp_path / "b"))
    assert set(first) == {f"{profile}.json", "operations.md"}
    assert json.loads(first[f"{profile}.json"])["sweep"]["varied"] > 0


PAPER2 = ("import pathlib, sys; from scripts import paper2_supplements as S; S.OUT = pathlib.Path(sys.argv[1]); "
          "sys.exit(S.main(sys.argv[2:]))")


def test_paper2_supplements_repeat_byte_for_byte(tmp_path):
    """scripts.paper2_supplements' entries that sample nothing (compiled schedules, records rebuilt from L1 overrides)."""
    for name, hash_seed in (("a", 1), ("b", 2)):
        run(hash_seed, "-c", PAPER2, str(tmp_path / name), "duty_cycle", "bbr_ejection")
    first = tree(tmp_path / "a")
    assert_same_tree(first, tree(tmp_path / "b"))
    assert set(first) == {"duty_cycle.json", "bbr_ejection.json"} and not [k for k, v in first.items() if b'"seconds"' in v]


@pytest.mark.ppvm
@pytest.mark.slow
def test_paper2_sampled_supplements_repeat_byte_for_byte(tmp_path):
    """The sampled and exact entries at their --quick sizes: the ablation's paired arms, full_dm, the state-dependent arm."""
    for name, hash_seed in (("a", 1), ("b", 2)):
        run(hash_seed, "-c", PAPER2, str(tmp_path / name), "all", "--quick")
    first = tree(tmp_path / "a")
    assert_same_tree(first, tree(tmp_path / "b"))
    assert len(first) == 7 and not [k for k, v in first.items() if b'"seconds"' in v]
