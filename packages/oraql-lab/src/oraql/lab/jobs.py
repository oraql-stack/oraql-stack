# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Experiments as background jobs, for the MCP server and the command line (docs/mcp.md).

A job is a directory under ORAQL_LAB_JOBS (default ~/.oraql-lab/jobs) holding spec.json (the experiment, see
oraql.lab.experiment, plus max_shots and max_errors), stats.csv (sinter's resumable statistics), log.txt, pid and, at
the end, state.json and result.json (the rows as a result document, `result_document`). A subprocess runs
`sinter.collect` with PPVMSampler; the caller polls `status` and reads `results`. A spec with "race" runs
oraql.lab.experiment.run_race instead and logs each stage to race.json. Limits come from the environment:
ORAQL_LAB_MAX_TASKS (64), ORAQL_LAB_MAX_SHOTS per task (10**7) and ORAQL_LAB_WORKERS (4). The plugin allowlist
ORAQL_LAB_PLUGINS is inherited by the job.

Run: python -m oraql.lab.jobs start spec.json | status ID | results ID | cancel ID | list
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import traceback

from oraql.lab import publish

STATES = ("running", "done", "failed", "cancelled")
_procs: dict[str, subprocess.Popen] = {}       # children started by this process, polled so they do not linger as zombies


def root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("ORAQL_LAB_JOBS", pathlib.Path.home() / ".oraql-lab" / "jobs"))


def limits() -> dict:
    return dict(max_tasks=int(os.environ.get("ORAQL_LAB_MAX_TASKS", 64)), max_shots=int(os.environ.get("ORAQL_LAB_MAX_SHOTS", 10 ** 7)),
                workers=int(os.environ.get("ORAQL_LAB_WORKERS", min(4, os.cpu_count() or 1))))


_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")      # what start() makes, and nothing that names another folder


def _dir(job_id: str) -> pathlib.Path:
    """The directory of a job; a job_id comes from outside (the MCP tools), so it must name a job directly under root()."""
    base = root().resolve()
    d = (base / job_id).resolve() if isinstance(job_id, str) and _JOB_ID.fullmatch(job_id) else None
    if d is None or d.parent != base or not (d / "spec.json").exists():
        raise KeyError(f"no job {job_id!r} under {root()}")
    return d


def _tasks(spec: dict):
    """Tasks of a spec: an experiment object (base, axes, variants, decoders, level; oraql.lab.experiment) or the older
    pulse-list form (pulses, code, rounds, bases, ...)."""
    from oraql.lab import experiment as X
    if "pulses" in spec:
        keys = ("pulses", "code", "code_options", "rounds", "bases", "loss", "scale", "profile")
        return X.tasks(**{k: spec[k] for k in keys if k in spec})
    return X.tasks_for(spec)


def _stopping(spec: dict) -> dict:
    from oraql.lab import experiment as X
    return X.stopping(spec)


def start(spec: dict) -> dict:
    """Validate the spec (every task is built here, so bad pulses or codes fail now), write the job directory and start
    the run in a detached subprocess. Returns {"job_id", "tasks", "dir"}."""
    lim = limits()
    shots = _stopping(spec)["max_shots"]
    if shots > lim["max_shots"]:
        raise ValueError(f"max_shots {shots} exceeds the limit {lim['max_shots']} (ORAQL_LAB_MAX_SHOTS)")
    ts = _tasks(spec)
    if "race" in spec:
        from oraql.lab import experiment as X
        X.race_settings(spec)
    if len(ts) > lim["max_tasks"]:
        raise ValueError(f"{len(ts)} tasks exceed the limit {lim['max_tasks']} (ORAQL_LAB_MAX_TASKS)")
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    job_id = f"{stamp}-{hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]}"
    d = root() / job_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "spec.json").write_text(json.dumps(dict(spec, max_shots=shots), indent=1, sort_keys=True))
    log = open(d / "log.txt", "w")
    p = subprocess.Popen([sys.executable, "-m", "oraql.lab.jobs", "_run", str(d)], stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    (d / "pid").write_text(str(p.pid))
    _procs[job_id] = p
    return dict(job_id=job_id, tasks=len(ts), dir=str(d))


def _run(d: pathlib.Path):
    import sinter
    from oraql.lab.sinter_ppvm import DECODER, PPVMSampler
    spec = json.loads((d / "spec.json").read_text())
    try:
        if "race" in spec:
            from oraql.lab import experiment as X

            def collect(ts, shots):
                return sinter.collect(num_workers=limits()["workers"], tasks=ts, custom_decoders={DECODER: PPVMSampler()},
                                      save_resume_filepath=d / "stats.csv", max_shots=shots)
            X.run_race(spec, collect, on_stage=lambda log: (d / "race.json").write_text(json.dumps(log, indent=1, default=float)))
        else:
            sinter.collect(num_workers=limits()["workers"], tasks=_tasks(spec), custom_decoders={DECODER: PPVMSampler()},
                           save_resume_filepath=d / "stats.csv", **_stopping(spec))
        state = dict(state="done")
    except BaseException as e:                  # noqa: BLE001  (recorded for status, then re-raised)
        state = dict(state="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
        publish.write_atomic(d / "state.json", state)
        raise
    publish.write_atomic(d / "state.json", state)
    try:                                        # the document is a view of the rows; failing to draw it does not fail the job
        result_document(d.name)
    except Exception as e:                      # noqa: BLE001  (logged; result_document rebuilds it on request)
        print(f"result.json not written: {type(e).__name__}: {e}")


def _alive(job_id: str, d: pathlib.Path) -> bool:
    p = _procs.get(job_id)
    if p is not None:
        return p.poll() is None
    try:
        os.kill(int((d / "pid").read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def _stats(d: pathlib.Path) -> list:
    import sinter
    f = d / "stats.csv"
    return sinter.read_stats_from_csv_files(f) if f.exists() and f.stat().st_size else []


def stats(job_id: str) -> list:
    """The job's sinter statistics so far (read from stats.csv)."""
    return _stats(_dir(job_id))


def status(job_id: str) -> dict:
    """{"job_id", "state", "tasks", "progress": [{label, rounds, basis, shots, errors, discards}], "error"?}."""
    d = _dir(job_id)
    spec = json.loads((d / "spec.json").read_text())
    st = publish.read_valid(d / "state.json", lambda s: s["state"])
    if st is None:
        st = dict(state="running") if _alive(job_id, d) else dict(state="failed", error="the job process ended without a result; see log.txt")
    prog = [dict(label=s.json_metadata["label"], rounds=s.json_metadata["rounds"], basis=s.json_metadata["basis"],
                 shots=s.shots, errors=s.errors, discards=s.discards) for s in _stats(d)]
    out = dict(job_id=job_id, state=st["state"], tasks=len(_tasks(spec)), max_shots=spec["max_shots"], progress=prog)
    if "error" in st:
        out["error"] = st["error"]
    return out


def results(job_id: str) -> dict:
    """{"job_id", "state", "rows": oraql.lab.experiment.summarize(stats), "model_notes", "csv"}; rows so far while
    running."""
    from oraql.lab import experiment as X
    d = _dir(job_id)
    spec = json.loads((d / "spec.json").read_text())
    notes = X.model_notes(spec if "pulses" not in spec else {})
    out = dict(job_id=job_id, state=status(job_id)["state"], rows=X.summarize(_stats(d)), model_notes=notes,
               csv=str(d / "stats.csv"))
    if "race" in spec:
        out["race"] = json.loads((d / "race.json").read_text()) if (d / "race.json").exists() else {"stages": []}
    return out


AXES = ("rounds", "scale", "distance")


def result_document(job_id: str, x: str | None = None) -> dict:
    """The job as a result document (oraql.lab.views.from_stats; needs the `viz` extra): logical error and acceptance
    against `x` (default: the first of rounds, scale and distance that varies), one line per label (with the other axis
    and the basis in the name when they vary), one panel per decoder, and the model notes. Rows so far while it runs;
    cached as result.json once it is done (the default axis only). The job process and a server can both build it then:
    the first to finish writes the file, and the others return that document (oraql.lab.publish); a result.json that is
    cut short or not a valid document is rebuilt. `provenance.build` names the PPVM build and the package versions."""
    from oraql.lab import provenance
    from oraql.lab import views as V
    d = _dir(job_id)
    cache = d / "result.json"
    if x is None and status(job_id)["state"] == "done" and (cached := publish.read_valid(cache, V.check)) is not None:
        return cached
    r = results(job_id)
    rows = V.summary_rows(r["rows"])
    varies = [a for a in AXES if len({row.get(a) for row in rows}) > 1]
    x = x or (varies[0] if varies else "rounds")
    others = [a for a in varies if a != x] + (["basis"] if len({row.get("basis") for row in rows}) > 1 else [])
    for row in rows:
        row["series"] = " ".join([str(row["label"])] + [f"{a}={row.get(a)}" for a in others])
    notes = list(r["model_notes"]) + ([f"state: {r['state']} (rows so far)"] if r["state"] != "done" else [])
    common = dict(id=f"job:{job_id}", title=f"Experiment {job_id}", question=f"How does the logical error change with {x}?",
                  script=f"python -m oraql.lab.jobs results {job_id}", sources=[V.source(f"job:{job_id}", rows)], notes=notes,
                  generated=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), build=provenance.build())
    if not rows:                                    # nothing sampled yet: the document has no figure
        return V.document(tables=[V.table("points", [], columns=V.SUMMARY_COLUMNS)], figures=[], **common)
    doc = V.from_stats(rows, x=x, group="series", **common)
    if r["state"] == "done" and x == (varies[0] if varies else "rounds"):
        return publish.publish_first(cache, doc, V.check)
    return doc


def cancel(job_id: str) -> dict:
    d = _dir(job_id)
    if status(job_id)["state"] != "running":
        return status(job_id)
    try:
        os.killpg(int((d / "pid").read_text()), signal.SIGTERM)       # the job and its sinter workers
    except (OSError, ValueError):
        pass
    p = _procs.get(job_id)
    if p is not None:
        p.wait(timeout=30)
    publish.write_atomic(d / "state.json", dict(state="cancelled"))
    return status(job_id)


REPRODUCE = """\"\"\"Reproduce oraql-lab job {job_id} without an agent or server: the same experiment, the same stopping rule.

Needs the oraql packages of versions.json and, for level "full", PPVM built from source. Results go to stats.csv here;
a rerun resumes. Samples are drawn with fresh seeds, so results agree within statistical error.
Run: python reproduce.py
\"\"\"
import json
import pathlib

import sinter

from oraql.lab import experiment
from oraql.lab.sinter_ppvm import DECODER, PPVMSampler

HERE = pathlib.Path(__file__).parent

if __name__ == "__main__":
    spec = json.loads((HERE / "spec.json").read_text())
    tasks = experiment.tasks(**{{k: spec[k] for k in ("pulses", "code", "code_options", "rounds", "bases", "loss", "scale",
                                                     "profile") if k in spec}}) if "pulses" in spec else experiment.tasks_for(spec)
    stop = dict(max_shots=spec["max_shots"], max_errors=spec.get("max_errors")) if "pulses" in spec else experiment.stopping(spec)
    if "race" in spec:                      # the same successive halving as the job
        def collect(ts, shots):
            return sinter.collect(num_workers=4, tasks=ts, custom_decoders={{DECODER: PPVMSampler()}},
                                  save_resume_filepath=HERE / "stats.csv", max_shots=shots)
        print(json.dumps(experiment.run_race(spec, collect), indent=1, default=float))
    else:
        stats = sinter.collect(num_workers=4, tasks=tasks, custom_decoders={{DECODER: PPVMSampler()}},
                               save_resume_filepath=HERE / "stats.csv", **stop)
        for row in experiment.summarize(stats):
            print(json.dumps(row))
"""


def export(job_id: str) -> dict:
    """Write reproduce.py (a standalone script using oraql.lab) and versions.json (package versions and the PPVM build)
    into the job directory; return the paths and the script text. The directory then holds everything needed to rerun
    and cite the job: spec.json, stats.csv, reproduce.py, versions.json."""
    from oraql.backend import ppvm_env
    from oraql.lab import provenance
    d = _dir(job_id)
    script = REPRODUCE.format(job_id=job_id)
    (d / "reproduce.py").write_text(script)
    b = provenance.build()
    versions = dict(b["versions"], pydantic_override=b["pydantic_override"])
    ok, msg = ppvm_env.status()
    versions["ppvm"] = dict(ok=ok, status=msg, build=ppvm_env.build_info())
    (d / "versions.json").write_text(json.dumps(versions, indent=1, sort_keys=True))
    return dict(job_id=job_id, dir=str(d), files=sorted(p.name for p in d.iterdir()), script=script, versions=versions)


def list_jobs() -> list[dict]:
    r = root()
    ids = sorted((p.name for p in r.iterdir() if (p / "spec.json").exists()), reverse=True) if r.exists() else []
    return [dict(job_id=i, state=status(i)["state"]) for i in ids]


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        print(__doc__)
        return 2
    cmd, rest = a[0], a[1:]
    if cmd == "_run":
        _run(pathlib.Path(rest[0]))
        return 0
    out = {"start": lambda: start(json.loads(pathlib.Path(rest[0]).read_text())), "status": lambda: status(rest[0]),
           "results": lambda: results(rest[0]), "cancel": lambda: cancel(rest[0]), "list": list_jobs}[cmd]()
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
