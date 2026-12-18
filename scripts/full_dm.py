# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Exact density-matrix checks of small compiled experiments with `oraql.lab.full_dm` (no PPVM).

Run: python -m scripts.full_dm <experiment> [--workers N] [--draws K] [--quick]

Each experiment is a list of jobs (a `scripts.sweep.Point`, a noise mode, a seed chunk). Jobs run in a process pool and
are cached in design/full_dm/cache, so an interrupted run resumes. Writes design/full_dm/<experiment>.json and .log,
which hold no wall-clock data; seconds per job go to design/full_dm/timing.json (`run_jobs`).
A cached job is keyed by the point, mode, chunk and DEFAULTS (`job_key`, which also keys timing.json) and by the
`program_ref` of the program it simulates (the file name, checked against the row's own on load), so a change of the record, the L1 values behind it or the
compiler recomputes it. Each entry also holds `cache_schema`: one whose value is not CACHE_SCHEMA, or that lacks a key its
mode's result has (`required_keys`), is a miss and is recomputed (`load_cached`). A change of the simulator itself
(oraql.lab.full_dm) moves no program_ref: raise CACHE_SCHEMA if it changes results or keys in general, or delete the affected
entries (each holds its "mode") if it changes only those; the next run recomputes them.

Modes (see full_dm's docstring):
  twirled          the program's own Pauli and loss channels, as PPVM sees them (compared with the stored PPVM run)
  lindblad         untwirled L2 maps
  lindblad_rabi    plus a Rydberg Rabi scale per shot (Gauss-Hermite)
  lindblad_xtalk   plus pair-pair Rydberg crosstalk in every CZ layer
  ground_<s>       lindblad_rabi plus a ground detuning per atom and shot, s times the T2* value (Monte Carlo)

Experiments:
  spectator_graph  three-atom graph state (CZ 1 2, then CZ 0 2: each SLM atom is the zone spectator of the other's
               CZ, in |+>) at three spectator distances, record built with lone_atom=True: twirled with and without the
               spectators' channels, lindblad, lindblad with crosstalk (pair-spectator blockade), and PPVM on the
               twirled program (z against the exact value)
  echo_422     compile option echo against unechoed ground detuning: rounds 2, both bases, twirled and ground 0.3, 1,
               with and without the echo
  memory_422   twirled on every row of 08 table 4.1 (rounds 1-4, both bases, verifier on and off, loss on and off);
               the lindblad modes on rounds 2 (both bases, verifier on and off) and rounds 1, 3, 4 (Z, verifier on),
               with loss; ground detuning on rounds 2, Z and X, verifier on.
  circuits     the circuit checks on every profile (oraql.lab.circuits, scripts/check_circuits.py): GHZ-3, a ZZ check, the
               spectator graph, one round of [[4,2,2]] and of the repetition code; ledger, twirled, lindblad, crosstalk
               and PPVM. Writes design/circuits/ and design/circuits.md; arguments go to scripts.check_circuits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from oraql.lab import full_dm as F
from oraql.native import record as RC
from oraql.paths import DESIGN, FULL_DM
from oraql.physical import physical as ph
from oraql.testing import provenance as PV
from oraql.testing.analysis import untimed
from scripts.sweep import CLASSES, DEFAULTS, Point, build, keep_classes, main_sampler, program_ref

MODES = {
    "twirled": dict(noise="twirled"),
    "lindblad": dict(noise="lindblad"),
    "lindblad_rabi": dict(noise="lindblad", shot_correlated={"rabi": True}),
    "lindblad_xtalk": dict(noise="lindblad", shot_correlated={"rabi": True}, crosstalk=True),
}
GROUND_SCALES = (0.01, 0.03, 0.1, 0.3, 1.0)
CHUNK = 8                       # Monte Carlo draws per job
CACHE_SCHEMA = 2                # of a cached job: the results and keys the simulator and `run_job` write (1, unstamped: before 2026-11-24)



def ground_mode(s: float, draws: int, seed: int) -> dict:
    return dict(noise="lindblad", shot_correlated={"rabi": True, "ground_detuning": s}, draws=draws, seed=seed)


def memory_422_jobs(draws: int, quick: bool) -> list:
    jobs = []
    rounds = (1, 2) if quick else (1, 2, 3, 4)
    for r in rounds:
        for basis in "zx":
            for verify in (True, False):
                for loss in (False, True):
                    jobs.append((Point("A", r, basis, verify, loss), "twirled", 0))
    lind = [(2, b, v) for b in "zx" for v in (True, False)] + [(r, "z", True) for r in rounds if r != 2]
    for r, b, v in lind:
        for mode in ("lindblad", "lindblad_rabi", "lindblad_xtalk"):
            jobs.append((Point("A", r, b, v, True), mode, 0))
    for b in "zx":
        for s in GROUND_SCALES[:2] if quick else GROUND_SCALES:
            for c in range(max(draws // CHUNK, 1)):
                jobs.append((Point("A", 2, b, True, True), f"ground_{s:g}", c))
    return jobs


def echo_422_jobs(draws: int, quick: bool) -> list:
    """Compile option echo against unechoed ground detuning: rounds 2, both bases, verifier on, loss on; twirled and
    ground detuning at s = 0.3 and 1, with the echo (the default: waits at least the record's crossover; these jobs share
    memory_422's cache) and without (`echo` false)."""
    jobs = []
    for echo in (False, True):
        opts = () if echo else (("echo", False),)
        for b in "zx":
            pt = Point("A", 2, b, True, True, options=opts)
            jobs.append((pt, "twirled", 0))
            for s in (0.3,) if quick else (0.3, 1.0):
                for c in range(max(draws // CHUNK, 1)):
                    jobs.append((pt, f"ground_{s:g}", c))
    return jobs


EXPERIMENTS = {"memory_422": memory_422_jobs, "echo_422": echo_422_jobs, "spectator_graph": None, "circuits": None}

# ------------------------------------------------------------------ spectator_graph (runs on its own, no pool or cache)
SPECTATOR_GRAPH = ("R 0 1 2\nTICK\nH 0 1 2\nTICK\nCZ 1 2\nTICK\nCZ 0 2\nTICK\nH 0 1\nTICK\nM 0 1 2\n"
                   "OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-3] rec[-1]")   # X1 Z2 and X0 Z2
SPECTATOR_PITCHES = (15.0, 10.0, 8.0)    # um between the two SLM atoms (15: the layout's default)
SPECTATOR_MODES = {"twirled_no_spectator": dict(noise="twirled"), "twirled": dict(noise="twirled"),
                   "lindblad": dict(noise="lindblad"), "lindblad_xtalk": dict(noise="lindblad", crosstalk=True)}


def spectator_program(pitch: float, record: dict) -> dict:
    """The compiled spectator_graph circuit (atoms 0 and 1 in the SLM, 2 mobile) at SLM pitch `pitch`."""
    import stim
    from oraql.circuit import stim_doc
    from oraql.native import compile as CP
    c = stim.Circuit(SPECTATOR_GRAPH)
    out = CP.compile_program(stim_doc.to_document(c), record, CP.Layout(3, slm=[0, 1], pitch=pitch),
                             allow_blockade_violation=True)      # pitches below r_min + spacing on purpose: the study sizes them
    return dict(out, circuit=c)


def without_spectators(prog: dict) -> dict:
    """`prog` as main compiled it before zone spectators had channels: the spectators' channels and lists removed."""
    import copy
    prog = copy.deepcopy(prog)
    for o in prog["ops"]:
        sp = set(o.pop("spectators", []))
        o["noise"] = [c for c in o["noise"] if not set(c["targets"]) & sp]
    return prog


def ppvm_postselected(prog: dict, circuit, shots: int, seed: int) -> dict:
    """PPVM (GT) on `prog`: a shot is kept when no atom reads LOST; per observable the flip rate among kept shots."""
    from oraql.backend import ppvm_lowering as L
    from oraql.lab.programs import by_slot
    low = L.lower(prog, "GT")
    raw = by_slot(L.run_gt_presampled(low, shots, seed), low)
    keep = ~(raw == 2).any(axis=1)
    _, obs, _ = F.registers(circuit)
    regs = F.registers(circuit)[0][-len(obs):]
    k = int(keep.sum())
    out = dict(shots=shots, acceptance=k / shots, logical_error_per_observable=[], logical_error_se_per_observable=[])
    for r in regs:
        pl = float((raw[keep][:, r].sum(axis=1) % 2).mean())
        out["logical_error_per_observable"].append(pl)
        out["logical_error_se_per_observable"].append(math.sqrt(max(pl * (1 - pl), 1 / k) / k))
    return out


def spectator_graph(log, shots: int) -> dict:
    from oraql.pulse import twirl as T
    record = T.build_record(lone_atom=True, generated_at="full_dm")[0]
    rows, zs = [], []
    for pitch in SPECTATOR_PITCHES:
        out = spectator_program(pitch, record)
        for mode, kw in SPECTATOR_MODES.items():
            prog = without_spectators(out["native_program"]) if mode == "twirled_no_spectator" else out["native_program"]
            res = F.simulate(prog, out["circuit"], record=record, positions=out["positions"], **kw)
            row = dict(pitch_um=pitch, mode=mode, result=res,
                       diagnostics=sorted({d["code"] for d in out["diagnostics"]}))
            if mode == "twirled" and shots:
                pp = ppvm_postselected(prog, out["circuit"], shots, 11)
                row["ppvm"] = dict(pp, z_per_observable=[(a - b) / se for a, b, se in zip(
                    pp["logical_error_per_observable"], res["logical_error_per_observable"], pp["logical_error_se_per_observable"])])
                zs += row["ppvm"]["z_per_observable"]
            rows.append(row)
            log(f"pitch {pitch:g} um {mode:>20}: acc={res['acceptance']:.6f} pL per observable "
                + " ".join(f"{v:.4e}" for v in res["logical_error_per_observable"])
                + (f"  PPVM z {' '.join(f'{z:+.2f}' for z in row['ppvm']['z_per_observable'])}" if "ppvm" in row else ""))
    summary = dict(comparisons=len(zs), max_abs_z=max(map(abs, zs)) if zs else float("nan"))
    return dict(record_lone_atom=True, pitches_um=list(SPECTATOR_PITCHES), circuit=SPECTATOR_GRAPH, ppvm_shots=shots,
                ppvm_comparison=summary, rows=rows)


def job_key(job) -> str:
    pt, mode, chunk = job
    return hashlib.sha256(json.dumps([pt.key(), mode, chunk, DEFAULTS], sort_keys=True).encode()).hexdigest()[:16]


def job_program(job):
    """Record, experiment and the program a job simulates (loss channels dropped unless the point has loss)."""
    pt = job[0]
    rec, e, prog = build(pt)
    if not pt.loss:
        prog = keep_classes(prog, set(CLASSES) - {"loss"})
    return rec, e, prog


def run_job(job) -> dict:
    pt, mode, chunk = job
    t = time.time()
    rec, e, prog = job_program(job)
    kw = MODES.get(mode) or ground_mode(float(mode.split("_")[1]), CHUNK, 1000 * chunk + 17)
    res = F.simulate(prog, e["circuit"], record=rec, positions=e["positions"], params=pt.opt("profile", ph.DEFAULT), **kw)
    return dict(rounds=pt.rounds, basis=pt.basis, verify=pt.verify, loss=pt.loss, echo=bool(pt.opt("echo", True)), mode=mode, chunk=chunk,
                program_ref=program_ref(prog), total_duration_us=prog["total_duration_us"], seconds=time.time() - t, result=res)


def required_keys(mode: str) -> set:
    """The keys a job of `mode` must have in its `result` (what `full_dm.simulate` returns for it)."""
    need = {"noise", "shot_correlated", "crosstalk", "n_atoms", "n_detectors", "n_observables", "acceptance", "logical_error"}
    if mode.startswith("ground_"):               # Monte Carlo: the per-draw masses that `merge_chunks` pools
        return need | {"acceptance_se", "logical_error_se", "draws", "draw_acceptance", "draw_error_mass", "ground_detuning_sigma_rad_per_us"}
    need |= {"logical_error_per_observable", "p_observables"}
    if MODES[mode].get("shot_correlated"):
        need |= {"gauss_hermite_nodes"}
    else:
        need |= {"rejected_by_detectors", "branches", "peak_branches_pre_rejection", "peak_branches_post_merge"}
    return need | ({"crosstalk_layers"} if MODES[mode].get("crosstalk") else set())


def load_cached(path: str, job, want: str) -> dict | None:
    """The cached row at `path` of `job`, whose program is `want`, without its `cache_schema`; None (a miss) if there is no file,
    it has another CACHE_SCHEMA or it lacks a key of its mode. Raises RuntimeError if the row is of another program, mode or
    chunk than its file name says: that is not an old entry but a wrong one, which a rerun must not hide (review D14)."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        row = json.load(fh)
    for k, v in (("program_ref", want), ("mode", job[1]), ("chunk", job[2])):
        if row.get(k) != v:
            raise RuntimeError(f"{path}: cached {k} {row.get(k)} is not the job's {v}")
    result = row.get("result") or {}
    if row.pop("cache_schema", None) != CACHE_SCHEMA or any(result.get(k) is None for k in required_keys(job[1])):
        return None
    return row


def run_jobs(jobs: list, cache: str, workers: int) -> list:
    """Run the jobs not yet in `cache`, in a process pool; return the rows in the order of `jobs`. Progress is printed, not
    stored: which jobs ran and in what order they finished depends on the cache and the pool, and the seconds are wall clock.
    timing.json next to `cache` holds, per job, the seconds of the run that computed its cache entry (the note's cost paragraph
    reads it): a job that runs writes its time, a cached one leaves it. So it describes the code that made the stored results,
    and a simulator change, whose affected cache entries are deleted (module docstring), is timed again by the rerun."""
    os.makedirs(cache, exist_ok=True)
    timing_path = os.path.join(os.path.dirname(cache), "timing.json")
    timing = {}
    if os.path.exists(timing_path):
        with open(timing_path) as fh:
            timing = json.load(fh)
    refs = {job_key(j): program_ref(job_program(j)[2]) for j in jobs}      # compiled once per job
    path = {k: os.path.join(cache, f"{k}_{ref}.json") for k, ref in refs.items()}
    todo = [j for j in jobs if load_cached(path[job_key(j)], j, refs[job_key(j)]) is None]
    print(f"{len(jobs) - len(todo)} cached, {len(todo)} to run, {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            row = f.result()
            key = job_key(futs[f])
            seconds = row.pop("seconds")
            timing[key] = seconds
            with open(timing_path + ".tmp", "w") as fh:
                json.dump(timing, fh, indent=1, sort_keys=True)
            os.replace(timing_path + ".tmp", timing_path)
            p = path[key]
            with open(p + ".tmp", "w") as fh:
                json.dump(dict(row, cache_schema=CACHE_SCHEMA), fh)
            os.replace(p + ".tmp", p)
            r = row["result"]
            print(f"[{k}/{len(todo)} {time.time() - t0:.0f}s] r={row['rounds']} {row['basis']} v={row['verify']} loss={row['loss']} "
                  f"{row['mode']}#{row['chunk']}: acc={r['acceptance']:.5f} pL={r['logical_error']:.4e} ({seconds:.0f}s)", flush=True)
    rows = []
    for j in jobs:
        row = load_cached(path[job_key(j)], j, refs[job_key(j)])
        if row is None:                          # just computed, so the simulator no longer returns what `required_keys` says
            raise RuntimeError(f"{path[job_key(j)]}: the entry just written is not a valid one of schema {CACHE_SCHEMA}")
        rows.append(row)
    return rows


def merge_chunks(rows: list) -> list:
    """One row per (point, mode); Monte Carlo chunks pooled with `full_dm.monte_carlo`."""
    out = {}
    for r in rows:
        k = (r["rounds"], r["basis"], r["verify"], r["loss"], r.get("echo", False), r["mode"])
        if k not in out:
            out[k] = dict(r, chunks=1)
            continue
        o = out[k]
        acc = o["result"]["draw_acceptance"] + r["result"]["draw_acceptance"]
        err = o["result"]["draw_error_mass"] + r["result"]["draw_error_mass"]
        o["result"] = dict(o["result"], **F.monte_carlo(acc, err))
        o["chunks"] += 1
    return list(out.values())


def compare_ppvm(rows: list, log) -> dict:
    """Twirled rows against the PPVM rows of design/memory_422.json: z = (PPVM - exact) / SE(PPVM)."""
    R = json.loads((DESIGN / "memory_422.json").read_text())
    ppvm = {(r["rounds"], r["basis"], r["verify"], r["loss"]): main_sampler(r) for r in R["rows"] if r["experiment"] == "A"}
    zs = []
    for r in rows:
        s = ppvm.get((r["rounds"], r["basis"], r["verify"], r["loss"])) if r["mode"] == "twirled" else None
        if s is None:
            continue
        x = r["result"]
        za = (s["acceptance"] - x["acceptance"]) / s["acceptance_se"]
        zl = (s["logical_error"] - x["logical_error"]) / s["logical_error_se"] if s["logical_error_se"] > 0 else float("nan")
        r["ppvm"] = dict(acceptance=s["acceptance"], acceptance_se=s["acceptance_se"], logical_error=s["logical_error"],
                         logical_error_se=s["logical_error_se"], z_acceptance=za, z_logical_error=zl)
        zs += [za, zl]
    zs = [z for z in zs if z == z]
    out = dict(comparisons=len(zs), max_abs_z=max(map(abs, zs)) if zs else float("nan"), above_3=sum(abs(z) > 3 for z in zs))
    log(f"twirled vs PPVM: {out['comparisons']} comparisons, max |z| {out['max_abs_z']:.2f}, {out['above_3']} above 3")
    return out


def shifts(rows: list, log) -> list:
    """Each non-twirled row against the twirled row of the same point (and the PPVM SE of that row)."""
    key = lambda r: (r["rounds"], r["basis"], r["verify"], r["loss"], r.get("echo", False))
    base = {key(r): r for r in rows if r["mode"] == "twirled"}
    out = []
    for r in rows:
        b = base.get(key(r))
        if r["mode"] == "twirled" or b is None:
            continue
        x, y = r["result"], b["result"]
        se = b.get("ppvm", {}).get("logical_error_se", float("nan"))
        d = dict(rounds=r["rounds"], basis=r["basis"], verify=r["verify"], echo=r.get("echo", False), mode=r["mode"],
                 d_acceptance=x["acceptance"] - y["acceptance"], d_logical_error=x["logical_error"] - y["logical_error"],
                 ratio_logical_error=x["logical_error"] / y["logical_error"] if y["logical_error"] > 0 else float("nan"),
                 mc_se=x.get("logical_error_se"), ppvm_se=se,
                 flagged=bool(abs(x["logical_error"] - y["logical_error"]) > se) if se == se else False)
        out.append(d)
        log(f"{r['mode']:>16} r={r['rounds']} {r['basis']} v={r['verify']} echo={r.get('echo', False)}: dAcc {d['d_acceptance']:+.2e}  dPL {d['d_logical_error']:+.2e} "
            f"(x{d['ratio_logical_error']:.3f}){'  > PPVM SE' if d['flagged'] else ''}")
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["circuits"]:                 # the circuit checks on every profile (scripts/check_circuits.py)
        from scripts import check_circuits
        return check_circuits.main(argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    ap.add_argument("--draws", type=int, default=64, help="Monte Carlo draws per ground-detuning point")
    ap.add_argument("--quick", action="store_true", help="rounds 1 and 2 only, two ground-detuning scales")
    ap.add_argument("--out", default=None, help="output directory (default design/full_dm)")
    ap.add_argument("--ppvm-shots", type=int, default=400_000, help="spectator_graph: PPVM shots per twirled row (0: none)")
    a = ap.parse_args(argv)
    out_dir = a.out or str(FULL_DM)
    os.makedirs(out_dir, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    if a.experiment == "spectator_graph":
        doc = dict(experiment=a.experiment, profile=ph.DEFAULT, **spectator_graph(log, a.ppvm_shots))
        with open(os.path.join(out_dir, f"{a.experiment}.json"), "w") as fh:
            json.dump(doc, fh, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x)
        with open(os.path.join(out_dir, f"{a.experiment}.log"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        bad = doc["ppvm_comparison"]["max_abs_z"] > 3.5
        print("FAIL: twirled run disagrees with PPVM" if bad else "OK")
        return 1 if bad else 0
    jobs = EXPERIMENTS[a.experiment](a.draws, a.quick)
    rows = merge_chunks(run_jobs(jobs, os.path.join(out_dir, "cache"), a.workers))
    summary = compare_ppvm(rows, log) if a.experiment == "memory_422" else {}
    sh = shifts(rows, log)
    for r in rows:                              # the per-draw arrays stay in the cache
        r["result"].pop("draw_acceptance", None)
        r["result"].pop("draw_error_mass", None)
    doc = dict(experiment=a.experiment, defaults=DEFAULTS, draws=a.draws, quick=a.quick, profile=ph.DEFAULT,
               ground_scales=list(GROUND_SCALES), t2star_ground_us=ph.get("t2star_ground_us"),
               rabi_rel_sigma=ph.get("rabi_rel_sigma"), ppvm_comparison=summary, shifts=sh, rows=untimed(rows),
               provenance=PV.block(record=RC.load(), options={"per_row": ["mode", "program_ref"]}, seeds=PV.SEEDS_FROM_POINT))
    with open(os.path.join(out_dir, f"{a.experiment}.json"), "w") as fh:
        json.dump(doc, fh, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x)
    with open(os.path.join(out_dir, f"{a.experiment}.log"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    bad = summary.get("max_abs_z", 0) > 3.5
    print("FAIL: twirled run disagrees with PPVM" if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
