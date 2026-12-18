# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The split of docs/plan_slow_suite.md step 4: the slow tests check on small sizes in a scratch copy (ORAQL_OUT), and
scripts/regenerate.py rewrites the committed results at their committed sizes. These are fast checks of the wiring."""
import importlib.util
import json
import os
import subprocess
import sys

from oraql import paths
from scripts import regenerate as RG
from tests import test_pipeline as TP


def test_oraql_out_moves_what_scripts_write_and_nothing_else(tmp_path):
    code = "from oraql import paths as p; import json; print(json.dumps({k: str(getattr(p, k)) for k in dir(p) if k.isupper()}))"
    moved = json.loads(subprocess.run([sys.executable, "-c", code], env={**os.environ, "ORAQL_OUT": str(tmp_path)},
                                      capture_output=True, text=True, check=True).stdout)
    for name in ("DESIGN", "SCHEMAS", "SCHEMA_EXAMPLES", "EXAMPLES", "FIG", "VALIDATION", "TEMPLATES", "FULL_DM", "ATOMIC_DATA", "NOTES"):
        assert moved[name] == str(tmp_path / getattr(paths, name).relative_to(paths.ROOT)), name
    for name in ("ROOT", "PACKAGES", "REFERENCE"):
        assert moved[name] == str(getattr(paths, name)), name
    assert paths.OUT == paths.ROOT                        # this process has no ORAQL_OUT


def test_every_job_names_a_module_and_reads_a_committed_size():
    for job in RG.jobs():
        assert importlib.util.find_spec(job.cmd[0]) is not None, job.name
        assert RG.command(job, 4), job.name                  # reads design/<file>[key] where the job takes a committed size
    names = [j.name for j in RG.jobs()]
    assert len(names) == len(set(names))
    assert {j.stage for j in RG.jobs()} == {"setup", "studies", "documents"}


def test_every_checked_script_has_a_regeneration_job():
    """A script the check tier runs on small sizes writes a committed result, so regeneration must own it (on by default or
    named with --with), or its production numbers would go stale."""
    regenerated = {j.cmd[0] for j in RG.jobs()}
    assert not (orphans := sorted({c[0] for c in TP.SLOW + TP.PPVM} - regenerated)), orphans


def test_regeneration_takes_its_sizes_from_the_committed_files():
    by = {j.name: RG.command(j, 4) for j in RG.jobs()}
    assert by["memory css_4_2_2"][:3] == ["scripts.memory", "css_4_2_2", str(json.loads((paths.DESIGN / "memory_422.json").read_text())["shots"])]
    leak = [j for j in RG.jobs() if j.cmd[0] == "scripts.leakage_logical"]
    assert len(leak) == len(json.loads((paths.DESIGN / "leakage_logical.json").read_text()))


def test_the_default_leaves_out_what_a_physics_change_does_not_rewrite():
    picked = {j.name for j in RG.select(RG.jobs(), set(), set(), set())}
    assert not picked & {"halo_check", "rus", "validate_ppvm", "check_sinter --write", "kappa_sizing", "leakage_study"}
    assert "halo_check" in {j.name for j in RG.select(RG.jobs(), set(), set(), {"halo_check"})}
    assert {j.name for j in RG.select(RG.jobs(), {"memory"}, set(), set())} == {j.name for j in RG.jobs() if j.lane == "memory"}


def test_the_paper_supplements_are_jobs_and_the_long_or_timed_ones_are_opt_in():
    from scripts import paper2_supplements as S
    by = {j.name: j for j in RG.jobs()}
    for name, e in S.ENTRIES.items():
        j = by[f"paper2_supplements {name}"]
        assert j.default and j.lane == "paper2" and j.writes == (f"design/paper2/{e.out}",)
    picked = {j.name for j in RG.select(RG.jobs(), set(), set(), set())}
    assert not picked & {"memory five_qubit_flags", "paper2_supplements timings"}
    assert RG.command(by["memory five_qubit_flags"], 4) == ["scripts.memory", "five_qubit_flags", "100000", "--workers", "4"]
    assert {j.name for j in RG.select(RG.jobs(), {"paper2"}, set(), set())} >= {"paper2_supplements timings"}


def test_list_runs_nothing():
    p = subprocess.run([sys.executable, "-m", "scripts.regenerate", "--list"], cwd=paths.ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "memory css_4_2_2" in p.stdout and "documents" in p.stdout


def test_regeneration_never_runs_a_quick_check():
    """--quick shrinks a check for the check tier; the committed results are always the full one."""
    assert not [j.name for j in RG.jobs() if "--quick" in RG.command(j, 4)]
    assert [c for c in TP.SLOW if c[0] == "scripts.check_operations" and "--quick" in c]


def test_a_job_that_reads_another_lane_waits_for_it():
    """full_dm memory_422 compares with design/memory_422.json, which the memory lane rewrites: run side by side, it read the
    old file (the committed comparison of 2026-11-26 was made against the pre-#83 numbers)."""
    by = {j.name: j for j in RG.jobs()}
    for j in RG.jobs():
        for name in j.after:
            assert name in by and by[name].lane != j.lane and j.stage == by[name].stage == "studies", (j.name, name)
    assert "memory css_4_2_2" in by["full_dm memory_422"].after


def test_after_waits_and_skips_on_a_failed_prerequisite(tmp_path, monkeypatch):
    import threading
    import time
    monkeypatch.setattr(RG, "LOGS", tmp_path)
    slow = RG.Job("slow", ("timeit", "-n", "1", "import time; time.sleep(1)"), "studies", "a")
    bad = RG.Job("bad", ("no_such_module_here",), "studies", "a")
    after_slow = RG.Job("after_slow", ("json.tool", "--help"), "studies", "b", after=("slow",))
    after_bad = RG.Job("after_bad", ("json.tool", "--help"), "studies", "c", after=("bad",))
    r = RG.Runner(1, [slow, bad, after_slow, after_bad])
    finished = {}
    def go(j):
        r.run(j)
        finished[j.name] = time.time()
    ts = [threading.Thread(target=go, args=(j,)) for j in (after_slow, slow, bad, after_bad)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=60)
    assert finished["after_slow"] >= finished["slow"]
    assert set(r.failed) == {"bad", "after_bad"}
    stuck = RG.Job("stuck", ("json.tool", "--help"), "studies", "b", after=("never",))   # its prerequisite's lane stopped
    r2 = RG.Runner(1, [RG.Job("never", ("json.tool",), "studies", "a"), stuck])
    r2.not_run.add("never")
    r2.done["never"].set()
    assert r2.run(stuck) is False and "stuck" in r2.failed


def test_a_job_that_fails_before_it_starts_is_failed_before_its_dependents_are_released(tmp_path, monkeypatch):
    """ACT-34: a job whose command cannot be built (its committed size is missing) raised inside Runner.run, which released
    the jobs waiting on it before recording the failure, so they ran on its old output."""
    import threading
    monkeypatch.setattr(RG, "LOGS", tmp_path)
    bad = RG.Job("bad", ("json.tool", None), "studies", "a", size=("no_such_file.json", "shots"))
    waits = RG.Job("waits", ("json.tool", "--help"), "studies", "b", after=("bad",))
    r = RG.Runner(1, [bad, waits])
    got = {}
    t = threading.Thread(target=lambda: got.update(waits=r.run(waits)))
    t.start()
    assert r.run(bad) is False
    t.join(timeout=60)
    assert got == {"waits": False} and r.failed == ["bad", "waits"] and not r.ok
    assert not (tmp_path / "waits.log").exists()                  # never started


def receipt_with(tmp_path, upstream: "RG.Job", identity: str, files: dict | None = None):
    rc = RG.Receipt(tmp_path / "receipt.json")
    rc.doc["jobs"][upstream.name] = {"identity": identity, "commit": "c", "dirty": False, **({"files": files} if files else {})}
    return rc


def test_a_committed_output_feeds_a_job_only_from_the_same_build(tmp_path, monkeypatch):
    """ACT-35: a prerequisite outside the run feeds a job only when the receipt says its committed output came from this
    build and is unchanged; --allow-stale reads it anyway."""
    monkeypatch.setattr(RG, "LOGS", tmp_path)
    out = tmp_path / "upstream.json"
    out.write_text("{}")
    up = RG.Job("up", ("json.tool",), "studies", "a", writes=(str(out),))
    monkeypatch.setattr(RG, "jobs", lambda: [up])
    job = RG.Job("down", ("json.tool", "--help"), "studies", "b", after=("up",))
    same = {str(out): RG.file_ref(out)}
    cases = [(RG.Receipt(tmp_path / "none.json"), "no entry"), (receipt_with(tmp_path, up, "other"), "another build"),
             (receipt_with(tmp_path, up, "this", {str(out): "0" * 16}), "changed after up wrote it")]
    for rc, why in cases:
        assert why in rc.stale(up, "this")
        assert RG.Runner(1, [job], rc, "this").run(job) is False
        assert RG.Runner(1, [job], rc, "this", allow_stale=True).run(job) is True
    assert RG.Runner(1, [job], receipt_with(tmp_path, up, "this", same), "this").run(job) is True


def test_the_receipt_keeps_the_others_drops_the_failed_and_holds_no_time(tmp_path):
    rc = RG.Receipt(tmp_path / "receipt.json")
    a, b, c = (RG.Job(n, ("json.tool",), "studies", "a") for n in "abc")
    rc.record([a, b], [], {"build": 1}, {"commit": "c1", "dirty": False})
    rc = RG.Receipt(tmp_path / "receipt.json")
    rc.record([c], ["a"], {"build": 2}, {"commit": "c2", "dirty": True})
    doc = json.loads((tmp_path / "receipt.json").read_text())
    assert set(doc["jobs"]) == {"b", "c"} and doc["jobs"]["b"]["commit"] == "c1" and doc["jobs"]["c"]["dirty"] is True
    assert set(doc["identities"]) == {RG.ref({"build": 1}), RG.ref({"build": 2})}
    assert RG.identity() == RG.identity()                           # nothing in it moves with the clock
    assert set(RG.identity()) == {"ppvm", "versions", "pydantic_override", "ppvm_binary", "uv_lock", "source"}


def test_the_receipt_records_the_runtime_and_reads_older_receipts(tmp_path):
    """Round 5 (G4-T14): each entry names the machine it ran on; a receipt written before that has no runtimes and still reads."""
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"identities": {}, "jobs": {}}))                    # the pre-round-5 form
    rc = RG.Receipt(path)
    a, b = (RG.Job(n, ("json.tool",), "studies", "a") for n in "ab")
    rc.record([a], [], {"build": 1}, {"commit": "c1", "dirty": False})              # no runtime: the old form
    assert set(json.loads(path.read_text())) == {"identities", "jobs"}
    env = {"python": "3.12", "numpy": "2"}
    RG.Receipt(path).record([b], [], {"build": 1}, {"commit": "c1", "dirty": False}, env)
    doc = json.loads(path.read_text())
    assert doc["runtimes"] == {RG.ref(env): env} and doc["jobs"]["b"]["runtime"] == RG.ref(env)
    assert "runtime" not in doc["jobs"]["a"]


def git_repo(tmp_path):
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "t")
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages" / "a.py").write_text("x = 1\n")
    run("add", ".")
    run("commit", "-qm", "c")
    return tmp_path


def test_a_dirty_tree_is_named_by_the_digest_of_its_diff(tmp_path):
    """ACT-35: a run on uncommitted code records `dirty` and the sha256 of `git diff --binary HEAD`; a clean tree has no
    digest, and two different edits give two digests."""
    repo = git_repo(tmp_path)
    clean = RG.head(repo)
    assert clean["dirty"] is False and "diff_sha256" not in clean and len(clean["commit"]) == 40
    assert RG.unclean(repo) == []
    (repo / "packages" / "a.py").write_text("x = 2\n")
    first = RG.head(repo)
    assert first["dirty"] is True and len(first["diff_sha256"]) == 64
    (repo / "packages" / "a.py").write_text("x = 3\n")
    assert RG.head(repo)["diff_sha256"] != first["diff_sha256"]
    (repo / "packages" / "a.py").write_text("x = 1\n")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "new.py").write_text("")
    assert RG.head(repo)["dirty"] is False                          # untracked: not in the diff ...
    assert RG.unclean(repo) == ["?? scripts/new.py"]               # ... but --strict-clean refuses it


def test_strict_clean_refuses_a_dirty_tree_before_running_anything(monkeypatch):
    monkeypatch.setattr(RG, "unclean", lambda root=None: [" M packages/a.py"])
    monkeypatch.setattr(RG.ppvm_env, "status", lambda: (_ for _ in ()).throw(AssertionError("ran past the check")))
    try:
        RG.main(["--strict-clean", "--only", RG.jobs()[0].name])
    except SystemExit as e:
        assert "--strict-clean" in str(e) and "packages/a.py" in str(e)
    else:
        raise AssertionError("--strict-clean ran on a dirty tree")
