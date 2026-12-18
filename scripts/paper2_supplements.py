# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The paper's supplements (round 4 review C5, C9, C15, C16, MC-06, MC-10), each a registered entry that writes
design/paper2/<name>.json from the library's study helpers: `oraql.testing.sweep` points (with the `params`,
`state_dependent` and `class_scale` options) and `oraql.testing.ablation`. Replaces the untracked
paper2_v5/scripts/compute_v5_supplements.py; its flag-against-unflagged sweep is the study `five_qubit_flags`
(oraql.testing.studies, `python -m scripts.memory five_qubit_flags`).

Run: python -m scripts.paper2_supplements <entry ...|all> [--quick]      (entries below; `all` is every entry but timings)
     python -m scripts.paper2_supplements timings                      (writes the benchmark sidecar design/time_paper2_engines.json)

  duty_cycle           one compiled round of [[4,2,2]] and [[5,1,3]] (flags off, on): atom-time per op category, echo pulses
  error_budget         the ablation by origin group: [[4,2,2]] 1 and 2 rounds exact (full_dm), [[5,1,3]] 3 rounds flags off
                       and on sampled (Stim + BP+OSD, paired arms)
  cz_measured_scaling  the same budgets with the CZ's Pauli channel scaled by measured over modelled CZ error (C15): the factor
                       (1 - cz_fidelity_measured) / (1 - F_avg_leak of the model), from L1 and the twirl, applied as class_scale
  species              per profile: the CZ's modelled and measured error, coherence, readout, and the loss-free exact
                       [[4,2,2]] and repetition-3 single rounds where the compiler accepts the circuit (a Cs mid-circuit
                       readout is refused, L3-GLOBAL-READOUT: the profile stays gate-level)
  bbr_ejection         Fig. 2(c): the CZ's departures for five models of an atom left in the Rydberg manifold, each rebuilt
                       from L1 (`params` overrides): black-body transfer lumped into leakage, and tweezer ejection in 0, 4,
                       15 us and never; each configuration its own p_leak, p_loss_pure and total
  state_dependent      C9: [[4,2,2]] (2 rounds) and [[5,1,3]] (3 rounds, flags) with loss, the record's departures averaged
                       over the qubit state (default) and state dependent (PPVM GeneralizedTableau)
  assumed_sensitivity  C15: the error-budget points with one assumed L1 entry at each end of the review's range (T2* 5 and
                       20 ms, T 10 uK, transfer heating 0 and 0.5 quanta, reset 1 ms), the record and program rebuilt
  timings              MC-06: wall-clock times of the engines, per shot and per run, with the machine, CPU, OS, threads, BLAS
                       and library versions. The one output that holds times; it is not byte-identical by design.

--quick (the check tier and tests): 2000 sampled shots and the [[4,2,2]] budgets at one round. Every other entry is cheap and
the same. Results hold no wall-clock data, so a rerun is byte-identical (tests/test_reproducible.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Callable

import numpy as np

from oraql.contracts.estimands import P_FAIL_ANY
from oraql.lab import full_dm as F
from oraql.lab import pipeline as P
from oraql.logical import registry as R
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.testing import ablation as AB
from oraql.testing import provenance as PV
from oraql.testing.sweep import CLASSES, Point, build, built_record, keep_classes, run_point

OUT = DESIGN / "paper2"
TIMINGS = DESIGN / "time_paper2_engines.json"
SHOTS = {"budget": 300_000, "state_dependent": 200_000}
QUICK_SHOTS = 2000
ROUNDS_422 = (1, 2)
FIVE = lambda flags: (("code", "five_qubit"), ("flags", flags))


@dataclasses.dataclass(frozen=True)
class Entry:
    out: str                         # file under design/paper2/
    compute: Callable                # quick -> JSON-able dict
    ppvm: bool = False               # samples with PPVM (or Stim through the PPVM lowering)


# ------------------------------------------------------------------ duty cycle
CATEGORIES = ("cz", "1q_raman", "echo_rx", "move", "idle", "measure", "reset")


def op_category(op: dict) -> str:
    """cz, move, idle, measure, reset, echo_rx (a pulse the compiler inserted for an echo) or 1q_raman."""
    if op["name"] in ("rx", "ry", "rz"):
        echo = op.get("source_op") == -1 or any(str(c.get("origin", "")).startswith("echo:") for c in op.get("noise", []))
        return "echo_rx" if echo else "1q_raman"
    return op["name"]


def duty_cycle(quick: bool) -> dict:
    cases = {"css_4_2_2_verified": (), "five_qubit_unflagged": FIVE(False), "five_qubit_flagged": FIVE(True)}
    out = {}
    for label, opts in cases.items():
        prog1 = build(Point("A", 1, "z", True, False, options=opts))[2]
        prog2 = build(Point("A", 2, "z", True, False, options=opts))[2]
        n, total = int(prog1["n_atoms"]), float(prog1["total_duration_us"])
        atom_us = {c: 0.0 for c in CATEGORIES}
        count = {c: 0 for c in CATEGORIES}
        for op in prog1["ops"]:
            c = op_category(op)
            atom_us[c] = atom_us.get(c, 0.0) + float(op["duration_us"]) * len(op["targets"])
            count[c] = count.get(c, 0) + 1
        if abs(sum(atom_us.values()) - n * total) > 1e-6:
            raise ValueError(f"{label}: the ops cover {sum(atom_us.values())} atom-us of {n * total}")
        out[label] = dict(n_atoms=n, total_ops=len(prog1["ops"]), total_duration_us=total, total_atom_us=n * total,
                          marginal_round_duration_us=float(prog2["total_duration_us"]) - total,
                          echo_crossover_us=float(prog1["echo"]["min_us"]), echo_rx_pulses=count["echo_rx"],
                          cpmg2_sequences=count["echo_rx"] // 2,
                          echoed_idle_ops=sum(1 for o in prog1["ops"] if o["name"] == "idle" and o.get("echoed")),
                          echoed_move_ops=sum(1 for o in prog1["ops"] if o["name"] == "move" and o.get("echoed")),
                          categories={c: dict(atom_us=atom_us[c], per_atom_us=atom_us[c] / n, share=atom_us[c] / (n * total),
                                              op_count=count[c]) for c in atom_us})
    return dict(cases=out, rounds=1, basis="z", note="atom-us: an op's duration times its targets; share of n_atoms x total duration")


# ------------------------------------------------------------------ error budgets (C16) and the CZ at its measured error (C15)
def budget_points(quick: bool, class_scale: tuple = ()) -> dict:
    shots = QUICK_SHOTS if quick else SHOTS["budget"]
    extra = (("class_scale", class_scale),) if class_scale else ()
    pts = {f"css_4_2_2_r{r}": (Point("A", r, "z", True, False, options=extra), "exact") for r in (ROUNDS_422[:1] if quick else ROUNDS_422)}
    for flags in (False, True):
        opts = tuple(sorted(FIVE(flags) + extra))
        pts[f"five_qubit_r3_{'flagged' if flags else 'unflagged'}"] = (Point("A", 3, "z", True, False, shots, samplers=("stim",),
                                                                          options=opts), "sampled")
    return pts


def budgets(quick: bool, class_scale: tuple = ()) -> dict:
    out = {}
    for name, (pt, engine) in budget_points(quick, class_scale).items():
        out[name] = AB.ablate(pt, engine=engine)
        print(f"  {name} ({engine}): p_fail_any {out[name]['full']['p_fail_any_observable']:.3e}; removal effects "
              + ", ".join(f"{g} {v['removal_effect']:.2f}" for g, v in out[name]["removed"].items()), flush=True)
    return out


def error_budget(quick: bool) -> dict:
    return dict(budgets=budgets(quick), groups={g: list(p) for g, p in AB.GROUPS.items()},
                provenance=PV.block(record=RC.load(), options={"per_budget": ["point", "engine", "sampler", "prior"]},
                                    seeds=PV.SEEDS_FROM_POINT + "; every arm of a budget uses salt 'ablation'", ppvm=True))


def cz_measured_factor(params: ph.Params | None = None) -> dict:
    """(1 - cz_fidelity_measured) / (1 - F_avg_leak) of the profile's default CZ (twirl.cz_record, Doppler per atom; F_avg_leak
    counts departures from the qubit as error, as the measured fidelity does): the factor on the CZ's Pauli channel that
    scales the modelled CZ error up to the measured one in proportion. 1 - F_avg (trace-preserving part) is stored alongside."""
    params = ph.resolve(params)
    _, ex = T.cz_record(params=params)
    e = params.entry("cz_fidelity_measured")
    meas, leak = 1 - e.value, 1 - ex["F_avg_leak"]
    return dict(profile=params.profile_id, basis="(1 - F_measured) / (1 - F_avg_leak)", model_one_minus_F_avg_leak=leak,
                model_one_minus_F_avg=1 - ex["F_avg"], measured_one_minus_F=meas, factor=meas / leak,
                factor_trace_preserving=meas / (1 - ex["F_avg"]), entry=e.name, citation=e.citation, locator=e.locator)


def cz_measured_scaling(quick: bool) -> dict:
    f = cz_measured_factor()
    print(f"  CZ Pauli scaled by {f['factor']:.3f} (model 1 - F_avg_leak {f['model_one_minus_F_avg_leak']:.3e}, measured "
          f"{f['measured_one_minus_F']:.3e})")
    return dict(factor=f, class_scale={"cz": f["factor"]}, budgets=budgets(quick, (("cz", f["factor"]),)),
                note="class_scale multiplies the probabilities of every channel of class cz (the CZ's Pauli channel and a zone "
                     "spectator's; departures are class loss and stay): the unmodelled part of the measured CZ error taken as "
                     "Pauli error. Compare with error_budget.json, the same points at factor 1",
                provenance=PV.block(record=RC.load(), options={"class_scale": {"cz": f["factor"]}},
                                    seeds=PV.SEEDS_FROM_POINT + "; every arm of a budget uses salt 'ablation'", ppvm=True))


# ------------------------------------------------------------------ species
def species(quick: bool) -> dict:
    out = {}
    for prof in ph.PROFILES:
        params = ph.load(prof)
        rec = built_record(params)
        _, ex = T.cz_record(params=params)
        cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
        ro = rec["readout"]
        e = dict(profile=prof, cz_protocol=rec["cz_protocol"], cz_one_minus_F_avg=1 - ex["F_avg"], cz_one_minus_F_avg_leak=1 - ex["F_avg_leak"],
                 cz_one_minus_F_measured=1 - params.get("cz_fidelity_measured"), cz_duration_us=cz["duration_us"],
                 t2star_ground_us=rec["idle"]["t2star_us"], thermal_t2star_us=ph.thermal_t2star_us(params), t2_echo_us=rec["idle"]["t2_us"],
                 echo_crossover_us=rec["idle"]["echo"]["crossover_us"], readout_duration_us=ro["duration_us"],
                 readout_flip_0to1=ro["p_flip_0to1"], readout_flip_1to0=ro["p_flip_1to0"], circuits={})
        doc = ph.to_document(params=params)
        for cid, spec in (("css_4_2_2_r1", R.css_4_2_2(verify=True)), ("repetition_r1", R.repetition(3))):
            try:
                ex_ = P.memory_experiment(spec, 1, "z", rec, physical=doc)
            except ValueError as err:              # outside the profile's envelope (oraql.native.compile.ENVELOPE)
                codes = sorted(set(re.findall(r"L3-[A-Z-]+", str(err))) & set(CP.ENVELOPE))
                if not codes:
                    raise
                e["circuits"][cid] = dict(refused=codes)
                print(f"  {prof:18s} {cid:14s} refused: {', '.join(codes)}")
                continue
            prog = ex_["native_program"]
            lf = keep_classes(prog, set(CLASSES) - {"loss"})
            dm = F.simulate(lf, ex_["circuit"], "twirled", record=rec, positions=ex_["positions"], params=params)
            n_echo = sum(1 for o in prog["ops"] if op_category(o) == "echo_rx")
            e["circuits"][cid] = dict(n_atoms=int(prog["n_atoms"]), n_ops=len(prog["ops"]), total_duration_us=float(prog["total_duration_us"]),
                                      echo_rx_pulses=n_echo, cpmg2_sequences=n_echo // 2,
                                      loss_free_exact=dict(p_fail_any_observable=float(dm["logical_error"]),
                                                           p_fail_per_observable=[float(x) for x in dm["logical_error_per_observable"]],
                                                           acceptance=float(dm["acceptance"])))
            print(f"  {prof:18s} {cid:14s} {prog['total_duration_us']:8.1f} us, p_fail_any {dm['logical_error']:.3e}, "
                  f"acceptance {dm['acceptance']:.4f}", flush=True)
        out[prof] = e
    return dict(profiles=out, note="records rebuilt from each profile (oraql.testing.sweep.built_record); circuits loss-free, "
                                   "exact (oraql.lab.full_dm, twirled), postselected; with loss: design/circuits/<profile>.json")


# ------------------------------------------------------------------ Fig. 2(c): atoms left in the Rydberg manifold (MC-10)
RYDBERG = (("lumped", "black-body transfer counted as leakage: everything to |L>", {"rydberg_branch_bbr_fraction": 0.0}),
           ("tau_ej_0", "black-body split off as R', ejected at once (default)", {"rydberg_ejection_us": 0.0}),
           ("tau_ej_4", "ejection in 4 us", {"rydberg_ejection_us": 4.0}),
           ("tau_ej_15", "ejection in 15 us", {"rydberg_ejection_us": 15.0}),
           ("tau_ej_inf", "never ejected (1e9 us stands for infinity)", {"rydberg_ejection_us": 1e9}))


def bbr_ejection(quick: bool) -> dict:
    base = ph.load()
    rows = []
    for key, name, over in RYDBERG:
        pr = base.replace(**over)
        cz = next(p for p in built_record(pr)["primitives"] if p["primitive"] == "cz")
        leak, total = cz["p_leak"][0], cz["p_loss"][0]
        rows.append(dict(key=key, name=name, overrides=over, rydberg_ejection_us=pr.get("rydberg_ejection_us"),
                         rydberg_branch_bbr_fraction=pr.get("rydberg_branch_bbr_fraction"), fate_qkl=T.rydberg_fate(pr),
                         p_leak=leak, p_loss_pure=total - leak, total=total, pauli_sum=float(sum(cz["pauli2"]["p"]))))
        print(f"  {key:10s} p_leak {leak:.4e}  p_loss_pure {total - leak:.4e}  total {total:.4e}")
    return dict(profile=base.profile_id, configurations=rows,
                note="per atom per CZ, from the CZ entry of the CalibrationRecord rebuilt with each configuration's L1 overrides "
                     "(the default protocol, averaged over the pair distance): total = p_loss (every departure from the qubit), "
                     "p_leak the trapped part, p_loss_pure = total - p_leak. Each configuration has its own total.",
                provenance=PV.block(record=RC.load(), options={"overrides": {k: o for k, _, o in RYDBERG}}))


# ------------------------------------------------------------------ C9: departures that depend on the qubit state
def state_dependent(quick: bool) -> dict:
    shots = QUICK_SHOTS if quick else SHOTS["state_dependent"]
    codes = {"css_4_2_2": (2, ()), "five_qubit": (3, FIVE(True))}
    out = {}
    for code, (rounds, opts) in codes.items():
        arms = {}
        for sd in (False, True):
            pt = Point("A", rounds, "z", True, True, shots, samplers=("ppvm",),
                       options=tuple(sorted(opts + ((("state_dependent", True),) if sd else ()))))
            row = run_point(pt)
            arms["state_dependent" if sd else "averaged"] = dict(point=dataclasses.asdict(pt), key=row["key"],
                                                                program_ref=row["program_ref"], result=row["samplers"]["ppvm_gt_api"])
        a, s = arms["averaged"]["result"], arms["state_dependent"]["result"]
        se = math.hypot(a["logical_error_se"], s["logical_error_se"])
        cmp = dict(ratio=s["logical_error"] / a["logical_error"] if a["logical_error"] else float("nan"),
                   difference=s["logical_error"] - a["logical_error"],
                   z=(s["logical_error"] - a["logical_error"]) / se if se else float("nan"))
        out[code] = dict(rounds=rounds, arms=arms, state_dependent_over_averaged=cmp)
        print(f"  {code}: p_fail_any {a['logical_error']:.3e} averaged, {s['logical_error']:.3e} state dependent "
              f"(ratio {cmp['ratio']:.3f}, z {cmp['z']:+.2f})", flush=True)
    return dict(codes=out, shots=shots, note="independent samples (each arm's own seeds); p_fail_any_observable is the result's "
                                              "logical_error (oraql.contracts.estimands)",
                provenance=PV.block(record=RC.load(), options={"state_dependent": [False, True]}, seeds=PV.SEEDS_FROM_POINT, ppvm=True))


# ------------------------------------------------------------------ assumed-parameter sensitivity (C15, the review's M7 ranges)
ASSUMED = (("t2star_ground_us", (5000.0, 20000.0)), ("atom_temperature_uk", (10.0,)),
           ("move_heating_quanta", (0.0, 0.5)), ("reset_duration_us", (1000.0,)))
"""The review's ranges for four assumed L1 entries (T2* 5 to 20 ms, T 5 to 10 uK, transfer heating 0 to 0.5 quanta, reset
50 us to 1 ms), each end that is not the default, one entry at a time. T2* moves L2's echo crossover
(`oraql.contracts.idle.echo_crossover_us`, which weighs only the T2* decay against the echo's cost, not the static and heat
detuning an echo also refocuses), so its rows come twice: with the crossover the record derives (the stack as it runs) and
with the echo choice held at the default point's crossover (`echo_min_us`: T2* alone)."""
HOLD_ECHO = ("t2star_ground_us",)   # entries that move the echo crossover: also run with the default's echo choice
EVERYTHING = {"all": ("*",)}         # one group of every channel: the ablation's full arm is the point's own estimate


def assumed_sensitivity(quick: bool) -> dict:
    default = {k: ph.load(ph.DEFAULT).get(k) for k, _ in ASSUMED}
    settings = [("default", (), False)] + [(f"{k}={v:g}", ((k, v),), False) for k, vs in ASSUMED for v in vs]
    settings += [(f"{k}={v:g}, echo held", ((k, v),), True) for k, vs in ASSUMED if k in HOLD_ECHO for v in vs]
    out = {}
    for name, (pt0, engine) in budget_points(quick).items():
        rows = {}
        held = build(pt0)[2]["echo"]["min_us"]                    # the default point's crossover
        for label, over, hold in settings:
            extra = ((("params", over),) if over else ()) + ((("echo_min_us", held),) if hold else ())
            pt = dataclasses.replace(pt0, options=tuple(sorted(pt0.options + extra)))
            a = AB.ablate(pt, EVERYTHING, engine=engine)
            rows[label] = dict(params=dict(over), echo_min_us=held if hold else None, key=a["key"], program_ref=a["program_ref"],
                               full=a["full"])
        p0 = rows["default"]["full"]
        for r in rows.values():
            f = r["full"]
            r["ratio_to_default"] = f[P_FAIL_ANY] / p0[P_FAIL_ANY] if p0[P_FAIL_ANY] else float("nan")
            if engine == "sampled" and r is not rows["default"]:    # independent samples (each point its own seed)
                r["ratio_to_default_se"] = r["ratio_to_default"] * math.hypot(
                    f[P_FAIL_ANY + "_se"] / f[P_FAIL_ANY] if f[P_FAIL_ANY] else float("nan"),
                    p0[P_FAIL_ANY + "_se"] / p0[P_FAIL_ANY] if p0[P_FAIL_ANY] else float("nan"))
        out[name] = dict(engine=engine, settings=rows)
        print(f"  {name} ({engine}): " + ", ".join(f"{k} {v['ratio_to_default']:.3f}" for k, v in rows.items() if k != "default"),
              flush=True)
    return dict(codes=out, profile=ph.DEFAULT, default=default, ranges={k: list(v) for k, v in ASSUMED},
                note="p_fail_any_observable at each setting, one L1 entry overridden at a time (the record and the program "
                     "rebuilt from it); ratio_to_default against the default; sampled points are independent samples; "
                     "'echo held' rows keep the default point's echo crossover (echo_min_us), the others take the rebuilt record's",
                provenance=PV.block(record=RC.load(), options={"params": [dict(o) for _, o, _ in settings],
                                                                 "echo_held": [k for k, _, h in settings if h]},
                                    seeds=PV.SEEDS_FROM_POINT + "; salt 'ablation'", ppvm=True))


ENTRIES = {
    "duty_cycle": Entry("duty_cycle.json", duty_cycle),
    "error_budget": Entry("error_budget.json", error_budget, ppvm=True),
    "cz_measured_scaling": Entry("cz_measured_scaling.json", cz_measured_scaling, ppvm=True),
    "species": Entry("species.json", species),
    "bbr_ejection": Entry("bbr_ejection.json", bbr_ejection),
    "state_dependent": Entry("state_dependent.json", state_dependent, ppvm=True),
    "assumed_sensitivity": Entry("assumed_sensitivity.json", assumed_sensitivity, ppvm=True),
}


# ------------------------------------------------------------------ timings (MC-06): the declared wall-clock sidecar
def _bench(fn, repeats: int) -> dict:
    fn()                                                  # warm up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return dict(repeats=repeats, times_s=times, min_s=min(times), median_s=statistics.median(times))


def _cpu() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
        with open("/proc/cpuinfo") as fh:
            return next((ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model name")), platform.processor())
    except (OSError, subprocess.CalledProcessError, StopIteration):
        return platform.processor()


def machine() -> dict:
    """Machine, CPU, OS, threads, BLAS and library versions of this run."""
    import stim
    from oraql.lab import provenance
    blas = None
    try:
        cfg = np.show_config(mode="dicts")
        blas = {k: cfg["Build Dependencies"].get(k) for k in ("blas", "lapack")}
    except (TypeError, KeyError):
        pass
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for p in threadpool_info()]
    except ImportError:
        pools = None
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                          "RAYON_NUM_THREADS")}
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return dict(platform=platform.platform(), machine=platform.machine(), cpu=_cpu(), cpu_count=os.cpu_count(),
                load_average_1_5_15=load, python=platform.python_version(), numpy=np.__version__, stim=stim.__version__,
                blas=blas, threadpools=pools, thread_env=env, build=provenance.build())


def timings() -> dict:
    from oraql.backend import ppvm_env
    from oraql.backend import ppvm_lowering as L
    from oraql.logical import decoders as DEC
    from oraql.testing.sweep import by_slot, decoders, spec_of
    import stim
    ppvm_env.require_ppvm()
    pt_lf, pt_loss = Point("A", 1, "z", True, False), Point("A", 1, "z", True, True)
    rec, e_lf, prog_lf = build(pt_lf)
    _, e_loss, prog_loss = build(pt_loss)
    lf = keep_classes(prog_lf, set(CLASSES) - {"loss"})
    low = L.lower(lf, "GT")
    low_ext = L.lower(lf, "GT", L.Config(emit_mode="stim_extended", policy="ignore"))
    low_api = L.lower(prog_loss, "GT", L.Config(emit_mode="python_api"))
    p5 = Point("A", 4, "z", True, False, options=FIVE(True))
    _, e5, prog5 = build(p5)
    lf5 = keep_classes(prog5, set(CLASSES) - {"loss"})
    low5 = L.lower(lf5, "GT")
    dec5 = decoders(p5, spec_of(p5), e5["circuit"], lf5)[""]
    raw5 = by_slot(stim.Circuit(low5.stim_text).compile_sampler(seed=1).sample(20_000).astype(np.int8), low5)
    assert isinstance(dec5, DEC.BpOsd)
    per_shot = {}

    def shot(name, what, shots, fn, repeats=3):
        b = _bench(fn, repeats)
        per_shot[name] = dict(workload=what, shots=shots, **b, us_per_shot=1e6 * b["min_s"] / shots, shots_per_s=shots / b["min_s"])
        print(f"  {name}: {per_shot[name]['us_per_shot']:.3f} us/shot", flush=True)

    shot("stim_sample", "Stim compiled sampler, [[4,2,2]] 1 round, loss-free", 100_000,
         lambda: stim.Circuit(low.stim_text).compile_sampler(seed=42).sample(100_000), 5)
    shot("ppvm_sample_stim", "PPVM Stim-text fast path (stim_extended), [[4,2,2]] 1 round, loss-free", 20_000,
         lambda: L.run_gt_stim(low_ext, 20_000, seed=42))
    shot("ppvm_gt_presampled", "PPVM GeneralizedTableau, presampled channels, [[4,2,2]] 1 round, with loss", 20_000,
         lambda: L.run_gt_presampled(low_api, 20_000, seed=42))
    shot("ppvm_gt_api", "PPVM GeneralizedTableau, one tableau per shot, [[4,2,2]] 1 round, with loss", 200,
         lambda: L.run_gt_api(low_api, 200, seed=42))
    shot("bposd_decode_513_r4", "BP+OSD decoding (oraql.logical.decoders.BpOsd), [[5,1,3]] 4 rounds flagged, loss-free Stim samples",
         20_000, lambda: dec5.decode(raw5))
    params = ph.load()

    def cz_uncached():
        T._cz_record.cache_clear()
        T.cz_record(params=params)

    per_run = {}
    for name, what, fn in (("cz_record", "the CZ's five-level Lindblad map and twirl, uncached (twirl.cz_record)", cz_uncached),
                           ("full_dm_422_r1_twirled_loss", "exact density matrix, [[4,2,2]] 1 round, twirled, with loss (oraql.lab.full_dm)",
                            lambda: F.simulate(prog_loss, e_loss["circuit"], "twirled", record=rec, positions=e_loss["positions"])),
                           ("compile_513_r4", "L4 -> L3 compilation of [[5,1,3]] 4 rounds flagged (oraql.testing.sweep.build)",
                            lambda: build(p5))):
        per_run[name] = dict(workload=what, **_bench(fn, 3))
        print(f"  {name}: {per_run[name]['min_s']:.3f} s/run", flush=True)
    return dict(machine=machine(), per_shot=per_shot, per_run=per_run,
                note="benchmark sidecar (CLAUDE.md, stored-results exceptions): wall-clock seconds, min and median of repeats after "
                     "one warm-up; per_shot workloads scale with the shots, per_run ones are one evaluation. Times depend on the "
                     "machine and its load (load_average_1_5_15), not only on the code")


# ------------------------------------------------------------------ main
def write(path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("entries", nargs="+", help=f"{', '.join(ENTRIES)}, all, or timings")
    ap.add_argument("--quick", action="store_true", help="small sizes for the check tier and the tests")
    a = ap.parse_args(argv)
    names = [n for x in a.entries for n in (list(ENTRIES) if x == "all" else [x])]
    if unknown := [n for n in names if n not in ENTRIES and n != "timings"]:
        ap.error(f"unknown entries {unknown}")
    for name in names:
        t0 = time.time()
        print(f"{name}:", flush=True)
        if name == "timings":
            write(TIMINGS, timings())
        else:
            if ENTRIES[name].ppvm:
                from oraql.backend.ppvm_env import require_ppvm
                require_ppvm()
            write(OUT / ENTRIES[name].out, dict(entry=name, quick=a.quick, **ENTRIES[name].compute(a.quick)))
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
