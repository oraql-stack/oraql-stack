# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the committed results after a physics change: every production study at its committed size, into design/
(docs/plan_slow_suite.md, step 4b). The slow tests only check that the scripts work, on small sizes in a scratch copy
(tests/test_pipeline.py); this is what rewrites the numbers.

Run: python -m scripts.regenerate [--list] [--only NAME,...] [--skip NAME,...] [--with NAME,...] [--workers N]
     (needs PPVM; about 2 hours on 10 cores: 2 h 07 min on 2026-11-27)

Three stages:
  setup      in order: the L1 documents, the packaged CalibrationRecord and gate response, and what reads them first
  studies    in parallel lanes, each lane in order; lanes write disjoint files, and a job that reads another lane's output
             waits for it (Job.after)
  documents  in order: the document builders and the viewer data, which quote the studies

Bump GENERATED_AT in scripts/build_calibration.py first when the physics changed (the packaged record's stamp).

Sizes come from the committed files (`shots`, `n`, the leakage runs' keys), so a study is rerun at the size it was committed
at, never at its script's default. Jobs that a physics change does not mean to rewrite are left out unless named with --with:
`halo_check`, `rus` (overnight/B8), `validate_ppvm`, `check_sinter --write`, `full_dm spectator_graph`, the leakage
study and spike, the overnight studies, the kappa sizing (it describes kappa, which is gone), the LaTeX note on full_dm, the
[[5,1,3]] flag study `memory five_qubit_flags` (adaptive, up to 1e7 shots a point: hours) and the paper's timing sidecar
`paper2_supplements timings` (wall-clock, not a result). The memory studies sample
afresh (no cache); `full_dm` reuses its committed cache, which is keyed by program (after a simulator change, delete the
affected entries first: handoff section 6).

Logs go to .cache/oraql/regenerate/<job>.log; times are printed, not stored. At the end it prints what changed under design/,
the packages' data and docs/notes. Review that with `git diff` before committing; nothing is committed or restored here.

The receipt, design/regenerate_receipt.json, records for each job that ran the build it ran with (`identity`: the PPVM
build and package versions of oraql.lab.provenance, the sha256 of the PPVM extension's bytes, the sha of uv.lock and of the
library's Python source), the machine (`runtime`: Python, OS, NumPy and its BLAS, thread settings), the commit and, for a
dirty tree, the sha256 of the uncommitted diff, and the refs of the files it writes (`Job.writes`). The binary, runtime and
diff entries date from round 5 (ACT-35, OQ-03); older entries have none. `--strict-clean` refuses to run on a dirty tree, so
a release receipt names a commit. It is merged across runs, so after `--only` it still describes the other jobs. A job
whose `after` prerequisite is not in the run reads that job's committed output; it runs only when the receipt says that
output came from the same build and is unchanged since, and `--allow-stale` lets it read it anyway. A job that fails, even
before it starts (a missing committed size, a log it cannot open), is recorded as failed before the
jobs waiting on it are released, so they never read its old output.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from oraql.backend import ppvm_env
from oraql.lab import provenance, publish
from oraql.paths import DESIGN, OUT, ROOT
from oraql.testing.studies import STUDIES
from scripts.paper2_supplements import ENTRIES as PAPER2

LOGS = ROOT / ".cache" / "oraql" / "regenerate"
RECEIPT = DESIGN / "regenerate_receipt.json"


@dataclasses.dataclass(frozen=True)
class Job:
    name: str
    cmd: tuple                       # module and arguments; `None` in it is replaced by the job's committed size
    stage: str                       # setup, studies, documents
    lane: str = ""                   # studies: the jobs of one lane run in order
    size: tuple = ()                 # (file under design/, key): the committed size that replaces None in cmd
    workers: bool = False            # takes --workers
    default: bool = True             # in the standard regeneration; False: only with --with
    after: tuple = ()                # studies: jobs in other lanes whose output this one reads; it waits for them when they run
    writes: tuple = ()               # files (relative to the root) whose refs the receipt keeps: the outputs `after` jobs read


def committed(file: str, key: str):
    return json.loads((DESIGN / file).read_text())[key]


def leakage_jobs() -> list[Job]:
    """One job per committed leakage_logical run, from its key (code|r<rounds>|x<scale>|<basis>|<path>[|variants]) and shots."""
    path = DESIGN / "leakage_logical.json"
    if not path.exists():
        return []
    jobs = []
    for key, rows in json.loads(path.read_text()).items():
        code, r, x, basis, mode, *variants = key.split("|")
        args = (code, r[1:], x[1:], mode, str(rows[0]["shots"]), basis, *variants)
        jobs.append(Job("leakage_logical " + " ".join(args), ("scripts.leakage_logical", *args), "studies", "leakage"))
    return jobs


def jobs() -> list[Job]:
    S, St, D = "setup", "studies", "documents"
    memory = [Job(f"memory {s}", ("scripts.memory", s, None), St, "memory", (STUDIES[s].out, "shots"), True,
                  writes=(f"design/{STUDIES[s].out}",) + (("design/examples/memory_422_noisy.stim",) if s == "css_4_2_2" else ()))
              for s in ("css_4_2_2", "bacon_shor", "five_qubit")]
    return [
        Job("build_architecture", ("scripts.build_architecture",), S),
        Job("check_contracts", ("scripts.check_contracts",), S),
        Job("physical", ("scripts.physical",), S),
        Job("build_calibration", ("scripts.build_calibration",), S),
        Job("build_gate_response", ("scripts.build_gate_response",), S),
        Job("transport_sizing", ("scripts.transport_sizing",), S),
        Job("check_feasibility", ("scripts.check_feasibility",), S),
        *[Job(f"check_memory {c}", ("scripts.check_memory", c), S) for c in ("css_4_2_2", "bacon_shor", "five_qubit")],
        # lane memory: the three studies, then the paired-loss study
        *memory,
        Job("paired_loss_unaware", ("scripts.paired_loss_unaware",), St, "memory", workers=True),
        # lane flags: the [[5,1,3]] flag break-even (C3), 1e5 shots in its first batch, adaptive up to its cap
        Job("memory five_qubit_flags", ("scripts.memory", "five_qubit_flags", "100000"), St, "flags", workers=True, default=False,
            writes=("design/memory_513_flags.json",)),
        # lane paper2: the paper's supplements (scripts/paper2_supplements.py), then its timing sidecar
        *[Job(f"paper2_supplements {n}", ("scripts.paper2_supplements", n), St, "paper2", writes=(f"design/paper2/{e.out}",))
          for n, e in PAPER2.items()],
        Job("paper2_supplements timings", ("scripts.paper2_supplements", "timings"), St, "paper2", default=False),
        # lane exact: the density-matrix runs (about 50 minutes each with a cold cache)
        Job("full_dm echo_422", ("scripts.full_dm", "echo_422"), St, "exact", workers=True),
        Job("full_dm memory_422", ("scripts.full_dm", "memory_422"), St, "exact", workers=True,
            after=("memory css_4_2_2",)),                                             # compares with design/memory_422.json
        Job("full_dm spectator_graph", ("scripts.full_dm", "spectator_graph"), St, "exact", workers=True, default=False),
        # lane operations: the operation and circuit checks at every level
        Job("check_operations", ("scripts.check_operations",), St, "operations", workers=True),
        Job("check_circuits", ("scripts.check_circuits",), St, "operations"),
        # lane gates: the twirl, the profiles and the honesty studies
        Job("check_twirl", ("scripts.check_twirl",), St, "gates"),
        Job("check_profiles", ("scripts.check_profiles",), St, "gates"),
        Job("laser_noise_sweep", ("scripts.laser_noise_sweep",), St, "gates"),
        Job("check_calibration", ("scripts.check_calibration",), St, "gates"),
        Job("check_honest", ("scripts.check_honest",), St, "gates"),
        Job("honest_twirl", ("scripts.honest_twirl",), St, "gates"),
        Job("honest_records", ("scripts.honest_records",), St, "gates"),
        Job("honest_twirl_clusters", ("scripts.honest_twirl_clusters",), St, "gates"),
        Job("hot_atom_sizing", ("scripts.hot_atom_sizing",), St, "gates"),
        # lane ppvm: PPVM's checks against the reference
        Job("ppvm_smoke", ("scripts.ppvm_smoke",), St, "ppvm"),
        Job("check_ppvm_lowering", ("scripts.check_ppvm_lowering",), St, "ppvm"),
        Job("ghz_prototype", ("scripts.ghz_prototype", None), St, "ppvm", ("ghz_comparison.json", "shots")),
        Job("check_ghz_compiled", ("scripts.check_ghz_compiled", None), St, "ppvm", ("check_ghz_compiled.json", "shots")),
        Job("check_dem", ("scripts.check_dem", None), St, "ppvm", ("check_dem.json", "shots")),
        Job("check_presampled", ("scripts.check_presampled",), St, "ppvm"),
        Job("check_correlated_loss", ("scripts.check_correlated_loss", None), St, "ppvm", ("check_correlated_loss.json", "shots")),
        Job("check_pauli_order", ("scripts.check_pauli_order", None), St, "ppvm", ("check_pauli_order.json", "n")),
        Job("check_random_circuits", ("scripts.check_random_circuits", None), St, "ppvm", ("check_random_circuits.json", "n"), True),
        Job("check_422_backend", ("scripts.check_422_backend", None), St, "ppvm", ("check_422_backend.json", "shots")),
        Job("check_sinter --write", ("scripts.check_sinter", None, "--write"), St, "ppvm", ("check_sinter.json", "shots"), default=False,
            after=("memory css_4_2_2",)),                                             # reads design/examples/memory_422_noisy.stim
        Job("validate_ppvm", ("scripts.validate_ppvm",), St, "ppvm", default=False),
        Job("rus", ("scripts.rus",), St, "ppvm", default=False),
        Job("halo_check", ("scripts.halo_check",), St, "ppvm", default=False),
        # lane leakage: the leakage runs (one file, in order), then the small studies of the 2026-11 heating work
        *leakage_jobs(),
        Job("leakage_rydberg_carry", ("scripts.leakage_rydberg_carry",), St, "leakage"),
        Job("heat_shape", ("scripts.heat_shape",), St, "leakage"),
        Job("echo_balance", ("scripts.echo_balance",), St, "leakage"),
        Job("kappa_removal", ("scripts.kappa_removal",), St, "leakage"),
        # the hand-built leakage studies of docs/ppvm_leakage_report.md, sections 4.2, 4.4 and 4.5 (none read another job)
        Job("leakage_lone_atom_phase", ("scripts.leakage_lone_atom_phase",), St, "leakage"),
        Job("leakage_state_dependent", ("scripts.leakage_state_dependent",), St, "leakage"),
        Job("leakage_twirl_residual", ("scripts.leakage_twirl_residual",), St, "leakage"),
        Job("kappa_sizing", ("scripts.kappa_sizing",), St, "leakage", default=False),
        Job("leakage_study", ("scripts.leakage_study",), St, "leakage", workers=True, default=False),
        # documents, in order: what quotes the studies
        Job("build_phys_pulse_docs", ("scripts.build_phys_pulse_docs",), D),
        Job("native_schedule", ("scripts.native_schedule",), D),
        Job("native_demo", ("scripts.native_demo",), D),
        Job("check_transpile_rules", ("scripts.check_transpile_rules",), D),
        Job("build_lowering_doc", ("scripts.build_lowering_doc",), D),
        Job("logical_counts", ("oraql.logical.logical_counts",), D),
        Job("build_code_doc bacon_shor", ("scripts.build_code_doc", "bacon_shor"), D),
        Job("build_code_doc five_qubit", ("scripts.build_code_doc", "five_qubit"), D),
        Job("build_memory_doc", ("scripts.build_memory_doc",), D),
        Job("build_full_dm_note", ("scripts.build_full_dm_note",), D, default=False),     # needs LaTeX; the PDF is committed
        Job("build_inspector", ("scripts.build_inspector",), D),
        Job("build_showcase", ("scripts.build_showcase",), D),
        Job("build_test_report", ("scripts.build_test_report",), D),
        Job("export_viz_data", ("scripts.export_viz_data",), D),
    ]


def command(job: Job, workers: int) -> list[str]:
    cmd = [str(committed(*job.size)) if a is None else a for a in job.cmd]
    return [*cmd, "--workers", str(workers)] if job.workers else cmd


def select(all_jobs: list[Job], only: set, skip: set, extra: set) -> list[Job]:
    names = {j.name for j in all_jobs}
    if unknown := (only | skip | extra) - names - {j.lane for j in all_jobs}:
        raise SystemExit(f"no such job or lane: {sorted(unknown)} (see --list)")
    picked = lambda j: j.name in only or j.lane in only if only else (j.default or j.name in extra or j.lane in extra)
    return [j for j in all_jobs if picked(j) and j.name not in skip and j.lane not in skip]


def ref(obj) -> str:
    """`*_ref` convention (01 section 4): 16 hex digits of the sha256 of the sorted-key JSON."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def file_ref(path) -> str | None:
    """16 hex digits of the sha256 of a file's bytes; None when it is missing."""
    p = ROOT / path
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None


def source_ref() -> str:
    """Ref of the library's source as it is on disk, committed or not: every Python file and pyproject.toml under packages/
    (git's tracked and untracked files, without the ignored ones). Package data is left out: setup rewrites it."""
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "packages"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.split()
    files = sorted(f for f in out if f.endswith((".py", "pyproject.toml")) and (ROOT / f).is_file())
    return ref({f: file_ref(f) for f in files})


def identity() -> dict:
    """The build a run uses: oraql.lab.provenance.build() (PPVM, package versions, the pydantic override), the bytes of the
    PPVM extension that runs (`ppvm_binary`: its sha256 and size, round 5 OQ-03; None without PPVM), uv.lock and the library
    source. The same for every run on one checkout and environment."""
    return dict(provenance.build(), ppvm_binary=ppvm_binary(), uv_lock=file_ref("uv.lock"), source=source_ref())


def ppvm_binary() -> dict | None:
    """{"sha256", "size"} of the loaded PPVM extension (oraql.backend.ppvm_env.binary, without its path, so two checkouts of
    one build agree), or None without PPVM."""
    try:
        b = ppvm_env.binary()
    except ppvm_env.PPVMNotInstalled:
        return None
    return {"sha256": b["sha256"], "size": b["size"]}


TRACKED = ("packages", "scripts")       # what `head` compares with HEAD: the code a run executes


def head(root=ROOT) -> dict:
    """{"commit": HEAD, "dirty": a tracked file of the library or the scripts differs from it, and when dirty "diff_sha256":
    the sha256 of `git diff --binary HEAD` over them (round 5, ACT-35), which names the uncommitted code the run used.
    Untracked files are not counted (the library's own are in `identity`'s source ref); `--strict-clean` refuses them too."""
    git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout
    out = {"commit": git("rev-parse", "HEAD").strip(),
           "dirty": bool(git("status", "--porcelain", "--untracked-files=no", *TRACKED).strip())}
    if out["dirty"]:
        diff = subprocess.run(["git", "diff", "--binary", "HEAD", "--", *TRACKED], cwd=root, capture_output=True, check=True).stdout
        out["diff_sha256"] = hashlib.sha256(diff).hexdigest()
    return out


def unclean(root=ROOT) -> list[str]:
    """What `--strict-clean` refuses: every change to the library or the scripts against HEAD, untracked files included."""
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *TRACKED], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    return out.splitlines()


class Receipt:
    """design/regenerate_receipt.json (module docstring): {"identities": {ref: identity}, "runtimes": {ref: runtime},
    "jobs": {name: {"identity", "runtime"?, "commit", "dirty", "diff_sha256"?, "files"?}}}. `runtime` is
    oraql.lab.provenance.runtime (Python, OS, NumPy and its BLAS, thread settings); entries written before round 5 have
    none, nor a diff digest. No times, so it changes only when a job reruns on another build, machine or commit."""

    def __init__(self, path=None):
        self.path = path or RECEIPT
        self.doc = publish.read_valid(self.path, lambda d: (d["identities"], d["jobs"])) or {"identities": {}, "jobs": {}}
        self.doc.setdefault("runtimes", {})

    def stale(self, job: Job, identity_ref: str) -> str:
        """Why the committed output of `job` may not feed another job of a run on build `identity_ref` ('' if it may)."""
        e = self.doc["jobs"].get(job.name)
        if e is None:
            return f"has no entry in {self.path.name}"
        if e["identity"] != identity_ref:
            return f"was made with another build (identity {e['identity']}, this run {identity_ref})"
        if changed := [f for f, r in e.get("files", {}).items() if file_ref(f) != r]:
            return f"changed after {job.name} wrote it ({', '.join(changed)})"
        return ""

    def record(self, jobs: list[Job], failed: list[str], ident: dict, at: dict, run_env: dict | None = None) -> None:
        """Enter the jobs that ran and succeeded, drop those that failed (their output may be half rewritten), then write
        the file in one step."""
        r = ref(ident)
        env = {"runtime": ref(run_env)} if run_env is not None else {}
        for name in failed:
            self.doc["jobs"].pop(name, None)
        for j in jobs:
            self.doc["jobs"][j.name] = dict(at, identity=r, **env,
                                            **({"files": {f: file_ref(f) for f in j.writes}} if j.writes else {}))
        self.doc["identities"][r] = ident
        if run_env is not None:
            self.doc["runtimes"][env["runtime"]] = run_env
        used = {e["identity"] for e in self.doc["jobs"].values()}
        self.doc["identities"] = {k: v for k, v in self.doc["identities"].items() if k in used}
        used = {e["runtime"] for e in self.doc["jobs"].values() if "runtime" in e}
        self.doc["runtimes"] = {k: v for k, v in self.doc["runtimes"].items() if k in used}
        keys = ("identities", "runtimes", "jobs") if self.doc["runtimes"] else ("identities", "jobs")
        publish.write_atomic(self.path, {k: self.doc[k] for k in keys})


class Runner:
    def __init__(self, workers: int, todo: list | None = None, receipt: Receipt | None = None, identity_ref: str = "",
                 allow_stale: bool = False):
        self.workers, self.lock, self.t0 = workers, threading.Lock(), time.time()
        self.failed: list[str] = []                      # names of the jobs that failed or could not run
        self.ok: list[Job] = []                          # jobs that ran and succeeded (the receipt's entries)
        self.done = {j.name: threading.Event() for j in todo or []}
        self.not_run: set[str] = set()                   # jobs of a lane that stopped before them
        self.receipt, self.identity_ref, self.allow_stale = receipt, identity_ref, allow_stale

    def run(self, job: Job) -> bool:
        """Run `job`; any failure, an exception included, is recorded before the jobs waiting on it are released."""
        try:
            try:
                ok = self._run(job)
            except Exception as e:                      # noqa: BLE001  (a failure of this job, not of the run)
                self.say(f"{job.name}: FAILED before it finished ({type(e).__name__}: {e})")
                ok = False
            with self.lock:
                if not ok:
                    self.failed.append(job.name)
                else:
                    self.ok.append(job)
            return ok
        finally:
            if job.name in self.done:
                self.done[job.name].set()

    def _run(self, job: Job) -> bool:
        for name in job.after:
            if name not in self.done:
                if not self._committed_ok(job, name):
                    return False
                continue
            self.done[name].wait()
            if name in self.failed or name in self.not_run:
                self.say(f"{job.name}: not run, as {name} {'failed' if name in self.failed else 'did not run'}")
                return False
        cmd = command(job, self.workers)
        log = LOGS / (job.name.replace(" ", "_").replace(",", "+") + ".log")
        t = time.time()
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        self.say(f"{job.name}: {'ok' if rc == 0 else f'FAILED (exit {rc}, {log})'} in {time.time() - t:.0f} s")
        return rc == 0

    def _committed_ok(self, job: Job, name: str) -> bool:
        """`name` is not in this run, so `job` reads its committed output: only if the receipt vouches for it."""
        upstream = next((j for j in jobs() if j.name == name), Job(name, (), "studies"))
        why = self.receipt.stale(upstream, self.identity_ref) if self.receipt else ""
        if not why:
            self.say(f"{job.name}: {name} is not in this run, so it reads the committed output of {name}")
            return True
        if self.allow_stale:
            self.say(f"{job.name}: reads the committed output of {name}, which {why} (--allow-stale)")
            return True
        self.say(f"{job.name}: not run: the committed output of {name} {why}; add {name} to the run or pass --allow-stale")
        return False

    def say(self, s: str):
        with self.lock:
            print(f"[{(time.time() - self.t0) / 60:5.1f} min] {s}", flush=True)


def changed() -> list[str]:
    paths = [str(p.relative_to(ROOT)) for p in (DESIGN, ROOT / "packages", ROOT / "docs" / "notes", ROOT / "oraql-visualizer")]
    out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT, capture_output=True, text=True).stdout
    return out.splitlines()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="print the jobs and their commands, run nothing")
    ap.add_argument("--only", default="", help="run only these jobs or lanes (comma-separated names from --list)")
    ap.add_argument("--skip", default="", help="leave out these jobs or lanes")
    ap.add_argument("--with", dest="extra", default="", help="add these jobs or lanes that are off by default")
    ap.add_argument("--allow-stale", action="store_true",
                    help="let a job read the committed output of a prerequisite outside the run that the receipt does not vouch for")
    ap.add_argument("--strict-clean", action="store_true",
                    help="refuse to run, and so to stamp the receipt, when the library or the scripts differ from HEAD "
                         "(untracked files included): a release receipt names a commit, not a working tree")
    ap.add_argument("--workers", type=int, default=None,
                    help="per job that takes --workers (default: half the cores less two; most lanes run one process)")
    a = ap.parse_args(argv)
    split = lambda s: {x.strip() for x in s.split(",") if x.strip()}
    todo = select(jobs(), split(a.only), split(a.skip), split(a.extra))
    lanes = list(dict.fromkeys(j.lane for j in todo if j.stage == "studies"))
    workers = a.workers or max(((os.cpu_count() or 2) - 2) // 2, 1)      # two lanes (memory, exact) use them at length
    if a.list:
        for stage in ("setup", "studies", "documents"):
            print(stage)
            for j in jobs():
                if j.stage == stage:
                    on = "   " if j in todo else " - "
                    print(f" {on}{(j.lane + ':') if j.lane else '':<9} {j.name:<44} python -m {' '.join(command(j, workers))}")
        print("(- not selected; --with NAME adds a job that is off by default)")
        return 0
    if OUT != ROOT:
        raise SystemExit("ORAQL_OUT is set: regeneration writes the repository's own results")
    if a.strict_clean and (dirt := unclean()):
        raise SystemExit(f"--strict-clean: {len(dirt)} change(s) to packages/ or scripts/ against HEAD; commit or remove them "
                         "first:\n  " + "\n  ".join(dirt))
    ok, msg = ppvm_env.status()
    if not ok:
        raise SystemExit(msg)
    if before := changed():
        print(f"note: {len(before)} file(s) under design/, packages/, docs/notes or oraql-visualizer/ already differ from HEAD; "
              "the diff at the end includes them", flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    ident, at, run_env, receipt = identity(), head(), provenance.runtime(), Receipt()
    r = Runner(workers, todo, receipt, ref(ident), a.allow_stale)
    r.say(f"{len(todo)} jobs; {len(lanes)} lanes ({', '.join(lanes)}), {workers} workers per job that takes them")
    for stage in ("setup", "studies", "documents"):
        mine = [j for j in todo if j.stage == stage]
        if stage == "studies":
            def lane(name):
                queue = [j for j in mine if j.lane == name]
                for i, j in enumerate(queue):
                    if not r.run(j):
                        r.say(f"lane {name}: stopped after {j.name}")
                        for rest in queue[i + 1:]:              # release what waits for them (Job.after)
                            r.not_run.add(rest.name)
                            r.done[rest.name].set()
                        return
            with ThreadPoolExecutor(max(len(lanes), 1)) as ex:
                list(ex.map(lane, lanes))
        else:
            for j in mine:
                if not r.run(j) and stage == "setup":
                    r.say("setup failed: the studies would read a stale record, so nothing else runs")
                    receipt.record(r.ok, r.failed, ident, at, run_env)
                    return 1
    receipt.record(r.ok, r.failed, ident, at, run_env)
    after = changed()
    r.say(f"done; {len(r.failed)} failed{': ' + ', '.join(r.failed) if r.failed else ''}. {len(after)} changed file(s):")
    for line in after:
        print("   " + line)
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
