# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Leakage spike (docs/leakage_spike.md): does leakage that spreads across gates matter, before any new modelling?

  q1  Leakage tracked (dark, repumped by a reset, read as a bit the decoder cannot see) against leakage counted as loss
      (an erasure), for [[4,2,2]], [[5,1,3]] and [[16,1,4]] Bacon-Shor at level full with loss, each with its default
      decoder, swept over the noise scale. The fault order of each mode, and of the extra logical error that tracking adds.
  q2  Is "a dark atom acts like control |0>" right? The CZ's channel on atom b when atom a starts dark (leaked) or in
      |r>, twirled (oraql.pulse.twirl.cz_partner_channel), next to what the backend applies today: no Pauli error and
      the single-atom departures p_out_alone.
  q3  Can an atom left in |r> at the end of a CZ blockade a later CZ? From the compiled schedules: the time from the end
      of each CZ to the next CZ with a target within the blockade radius of each of its atoms, against the |r> lifetime.
  q4  An exact check of `track` on compiled circuits: GHZ chains of 4 and 6 atoms compiled with leakage="track",
      every Z-product from oraql.backend.dm_reference (4 levels per atom) against both GT runners. Leak and loss
      channels are also scaled up (Q4_SCALE) so that leakage moves the expectations by many standard errors; the
      same programs with leakage="as_loss" show how far apart the two models are.
  q5  What would detecting leakage buy? How long leaked atoms stay leaked (the runners' leak log, at scale 1), and the
      Q1 headline points rerun with Config(leak_visible=True): a leaked atom reads LOST, so the erasure-aware decoders
      see it. That is an ideal leakage detector at every readout, an upper bound on what real detection gives.
  rydberg  Section R, atoms left in the Rydberg manifold (2026-10-18): black-body transfer split off as level R' (still
      Rydberg: blockades its partner during the gate, lost at once by default) and the fate split at the end of the
      gate, swept over `rydberg_ejection_us`. CZ record entries and the Q1 points at scale 1 for each model.
  md  design/leakage_spike.md from design/leakage_spike.json.
  report  docs/leakage_spike_report.md from design/templates/leakage_spike_report.template.md and the JSON (every
      number in it comes from the JSON or the compiled circuits).

Run: python -m scripts.leakage_spike q1 [--workers N] [--resume CSV]      (needs PPVM)
     python -m scripts.leakage_spike q2
     python -m scripts.leakage_spike q3
     python -m scripts.leakage_spike q4 [--shots N]      (needs PPVM; the 6-atom density matrix takes minutes)
     python -m scripts.leakage_spike q5 [--workers N]    (needs PPVM)
     python -m scripts.leakage_spike rydberg [--workers N] [--resume CSV]      (needs PPVM)
     python -m scripts.leakage_spike md
     python -m scripts.leakage_spike report
Each subcommand merges its section into design/leakage_spike.json. q1 shots are seeded per batch by sinter's workers, so
a rerun gives new samples; --resume tops up an earlier sinter CSV instead of starting again.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from oraql.lab import sinter_ppvm as SP
from oraql.paths import DESIGN, ROOT, TEMPLATES
from oraql.physical import physical as ph

OUT_JSON, OUT_MD = DESIGN / "leakage_spike.json", DESIGN / "leakage_spike.md"
OUT_REPORT, REPORT_TEMPLATE = ROOT / "docs" / "leakage_spike_report.md", TEMPLATES / "leakage_spike_report.template.md"
PULSE = "time_optimal_two_pulse"          # the larger leak and joint kl/lk cells (document 03, section 7)
ROUNDS = 4
MODES = ("track", "as_loss")
# Record options of every track-against-as_loss comparison (Q1, Q5, section R). The averaged record's as_loss channel has no
# lone-atom term (`p_lone_pauli`, oraql.native.noise), so with the default lone_atom=True only the tracked arm would carry it.
MATCHED = {"lone_atom": False}
SCALES = {"css_4_2_2": (0.125, 0.25, 0.5, 1.0), "five_qubit": (0.125, 0.25, 0.5, 1.0), "bacon_shor": (0.25, 0.5, 1.0)}
NAMES = {"css_4_2_2": "[[4,2,2]]", "five_qubit": "[[5,1,3]]", "bacon_shor": "[[16,1,4]] Bacon-Shor"}
MAX_SHOTS, MAX_ERRORS = 10_000_000, 200
# Q1 and Q5 quote ratios at scale 1 and fit slopes through them. At 200 errors a ratio has a standard error of 10%, enough
# to move the Bacon-Shor excess slope by several sigma between reruns, so the codes that afford it collect more.
MAX_ERRORS_BY_CODE = {"five_qubit": 1000, "bacon_shor": 1000}


def _with_error_targets(tasks: list) -> list:
    """Give each task the error target of its code. sinter takes the smaller of a task's target and the collection's, so
    the collection runs with the largest (_MOST_ERRORS)."""
    import sinter
    for t in tasks:
        code = t.json_metadata["label"].split("/")[0]
        t.collection_options = sinter.CollectionOptions(max_errors=MAX_ERRORS_BY_CODE.get(code, MAX_ERRORS))
    return tasks


_MOST_ERRORS = max(MAX_ERRORS, *MAX_ERRORS_BY_CODE.values())


def _provenance(tasks: list) -> dict:
    """A section's provenance (oraql.testing.provenance): its tasks' metadata, which fix how each record is built from L1."""
    from oraql.testing import provenance as PV
    return PV.block(options=[t.json_metadata for t in tasks], seeds=PV.SEEDS_SINTER, ppvm=True)


# ------------------------------------------------------------------ q1
def tasks_q1():
    return [SP.task(code=c, pulse=PULSE, rounds=ROUNDS, loss=True, scale=s, compile={"leakage": m, **MATCHED}, label=f"{c}/{m}")
            for c, scales in SCALES.items() for m in MODES for s in scales]


def z(a: dict, b: dict) -> float:
    return (a["logical_error"] - b["logical_error"]) / math.hypot(a["logical_error_se"], b["logical_error_se"])


def loglog_fit(xs, ys, se) -> dict:
    """Weighted least squares of log y against log x (SE of log y = se / y). Slope and its standard error."""
    x, y, s = (np.array(v, float) for v in (xs, ys, se))
    ok = y > 0
    x, y, s = np.log(x[ok]), np.log(y[ok]), s[ok] / y[ok]
    if len(x) < 2:
        return dict(error="needs two positive points")
    w = 1 / s ** 2
    A = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a, b = cov @ (A.T @ (w * y))
    return dict(slope=float(b), slope_se=float(math.sqrt(cov[1, 1])), points=int(len(x)))


def analyse_q1(rows: list) -> dict:
    at = {(r["label"], r["scale"]): r for r in rows}
    out = {}
    for c, scales in SCALES.items():
        tr = [at[(f"{c}/track", s)] for s in scales]
        al = [at[(f"{c}/as_loss", s)] for s in scales]
        excess = [t["logical_error"] - a["logical_error"] for t, a in zip(tr, al)]
        excess_se = [math.hypot(t["logical_error_se"], a["logical_error_se"]) for t, a in zip(tr, al)]
        fit = lambda g: loglog_fit(scales, [r["logical_error"] for r in g], [r["logical_error_se"] for r in g])
        out[c] = dict(decoder=tr[0]["decoder"], scales=list(scales),
                      ratio=[t["logical_error"] / a["logical_error"] for t, a in zip(tr, al)],
                      z=[z(t, a) for t, a in zip(tr, al)],
                      slope_track=fit(tr), slope_as_loss=fit(al),
                      excess=excess, excess_se=excess_se, slope_excess=loglog_fit(scales, excess, excess_se))
    return out


def run_q1(workers: int, resume: str | None):
    import sinter

    from oraql.backend.ppvm_env import require_ppvm
    from oraql.lab import experiment as X
    require_ppvm()
    stats = sinter.collect(num_workers=workers, tasks=_with_error_targets(tasks_q1()), custom_decoders={"ppvm": SP.PPVMSampler()},
                           max_shots=MAX_SHOTS, max_errors=_MOST_ERRORS, save_resume_filepath=resume)
    rows = X.summarize(stats)
    return dict(pulse=PULSE, rounds=ROUNDS, record_options=MATCHED, provenance=_provenance(tasks_q1()), max_shots=MAX_SHOTS, max_errors=MAX_ERRORS, max_errors_by_code=MAX_ERRORS_BY_CODE, rows=rows, analysis=analyse_q1(rows))


# ------------------------------------------------------------------ q2
Q2_CASES = {"rb87_evered2023": ("time_optimal_two_pulse", "smooth_phase_sinusoid"),
            "cs133_radnaev2024": ("time_optimal_two_pulse", "smooth_phase_sinusoid", "sinusoid_v3p43")}
START = {"dark": 3, "rydberg": 2}


def run_q2() -> list[dict]:
    from oraql.pulse import twirl as T
    out = []
    for prof, names in Q2_CASES.items():
        pr = ph.load(prof)
        for name in names:
            proto = T.PROTOCOLS[name]
            rec, _ = T.cz_record(proto, params=pr)
            for case, lvl in START.items():
                c = T.cz_partner_channel(lvl, proto, params=pr)
                out.append(dict(profile=prof, pulse=name, default=name == T.default_protocol(pr), case=case,
                                pauli=c["pauli"], departures=c["departures"], a_pops=c["a_pops"],
                                backend_departures=[float(v) for v in rec["p_out_alone"]],
                                cz_pauli=float(sum(rec["pauli2"]["p"])), p_leak=float(rec["p_leak"][0])))
    return out


# ------------------------------------------------------------------ q3
Q3_CODES = ("css_4_2_2", "five_qubit", "bacon_shor")


def manifold_lifetime_us(pr) -> float:
    """Lifetime of an atom in the Rydberg manifold without ejection: black-body transfer keeps it Rydberg (still
    blockading), so only radiative decay to the ground manifold ends it (`twirl.rydberg_fate`)."""
    return pr.get("rydberg_lifetime_us") / (1 - pr.get("rydberg_branch_loss") * pr.get("rydberg_branch_bbr_fraction"))


def cz_gaps(prog: dict, start: dict, r_b: float) -> list[dict]:
    """For each CZ and each of its atoms: the time from the end of that CZ to the start of the next CZ with a target
    within r_b of the atom (the atom itself included), with positions followed through the moves. An atom left in |r>
    is assumed to stay in its tweezer, so this is the shortest gap: ejection would only end the blockade sooner."""
    ops = sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    pos = {int(a): tuple(p) for a, p in start.items()}
    czs = []                                          # (start, end, targets, positions at the start of the CZ)
    for o in ops:
        if o["name"] == "move":
            a = o["targets"][0]
            pos[a] = (pos[a][0] + o["params"][0], pos[a][1] + o["params"][1])
        elif o["name"] == "cz":
            czs.append((o["start_us"], o["start_us"] + o["duration_us"], tuple(o["targets"]), dict(pos)))
    out = []
    for i, (_, end, tg, _) in enumerate(czs):
        for a in tg:
            gap, hit = None, None
            for s, _, tg2, p2 in czs[i + 1:]:
                if s < end - 1e-9:
                    continue                          # the same parallel layer
                if any(math.dist(p2[a], p2[b]) <= r_b for b in tg2):
                    gap, hit = s - end, list(tg2)
                    break
            out.append(dict(atom=a, cz_end_us=end, gap_us=gap, next_cz=hit))
    return out


def run_q3() -> dict:
    out = {}
    for c in Q3_CODES:
        meta = SP.task(code=c, pulse=PULSE, rounds=ROUNDS, loss=True).json_metadata
        b = SP.build(meta)
        pr = SP.params_of(meta)
        r_b, tau = ph.blockade_radius_um(params=pr), pr.get("rydberg_lifetime_us")
        cz = next(p for p in b["record"]["primitives"] if p["primitive"] == "cz")
        joint = [float(v) for v in cz["p_out_joint"]]           # cells qk ql kq kk kl lq lk ll
        p_r_left = joint[5] + joint[6] + joint[7]               # first atom lost: left in the Rydberg manifold (default fate)
        p_leak = joint[2] + joint[3] + joint[4]                 # first atom leaked
        rows = cz_gaps(b["experiment"]["native_program"], b["experiment"]["positions"][0]["pos"], r_b)
        gaps = np.array([r["gap_us"] for r in rows if r["gap_us"] is not None])
        surv = np.exp(-gaps / tau)                               # still in |r> at the next nearby CZ, no ejection
        out[c] = dict(profile=meta["profile"], blockade_radius_um=r_b, rydberg_lifetime_us=tau,
                      leak_trapped_fraction=pr.get("leak_trapped_fraction"), p_r_left=p_r_left, p_leak=p_leak,
                      cz_atom_ends=len(rows), with_next=int(len(gaps)),
                      gap_us=dict(min=float(gaps.min()), q10=float(np.quantile(gaps, 0.1)),
                                  median=float(np.median(gaps)), max=float(gaps.max())),
                      gap_hist=dict(edges=[0, 1, 10, 50, 100, 200, 500, 1000, 1e9],
                                    counts=np.histogram(gaps, [0, 1, 10, 50, 100, 200, 500, 1000, 1e9])[0].tolist()),
                      survival_mean=float(surv.mean()), survival_max=float(surv.max()),
                      p_blockade_per_cz_atom=float(p_r_left * surv.mean()),
                      tau_manifold_us=manifold_lifetime_us(pr),
                      p_blockade_per_cz_atom_manifold=float(p_r_left * np.exp(-gaps / manifold_lifetime_us(pr)).mean()),
                      cz_duration_us=float(next(o["duration_us"] for o in b["experiment"]["native_program"]["ops"]
                                                if o["name"] == "cz")))
    return out


# ------------------------------------------------------------------ q4
Q4_SCALE = 30
Q4_RUNS = [(4, "z", 1), (4, "x", 1), (4, "z", Q4_SCALE), (4, "x", Q4_SCALE), (6, "z", Q4_SCALE)]   # atoms, basis, scale


def ghz_program(n: int, basis: str, leakage: str, scale: float) -> dict:
    import stim

    from oraql.circuit import stim_doc
    from oraql.lab.programs import scale_classes
    from oraql.native import compile as CP
    from oraql.native import record as RC
    c = stim.Circuit("H 0\nTICK\n" + "".join(f"CX {i} {i + 1}\nTICK\n" for i in range(n - 1))
                     + ("M " if basis == "z" else "MX ") + " ".join(map(str, range(n))))
    out = CP.compile_program(stim_doc.to_document(c), RC.load(), CP.Layout(n, slm=[]), leakage=leakage)
    assert not out["diagnostics"], out["diagnostics"]
    prog = out["native_program"]
    return scale_classes(prog, {"loss": scale}) if scale != 1 else prog


def q4_observables(n: int, basis: str) -> list[list[int]]:
    return [[], [0, n - 1], [0, 1], list(range(n))] if basis == "z" else [list(range(n)), [0, 1]]


def run_q4(shots: int) -> list[dict]:
    from oraql.backend import ppvm_lowering as L
    from oraql.backend.dm_reference import run_program
    from oraql.backend.ppvm_env import require_ppvm
    require_ppvm()
    rows = []
    for k, (n, basis, scale) in enumerate(Q4_RUNS):
        prog = ghz_program(n, basis, "track", scale)
        dm, dm_loss = run_program(prog), run_program(ghz_program(n, basis, "as_loss", scale))
        low = L.lower(prog, "GT", L.Config(emit_mode="python_api"))
        raw = {r: getattr(L, r)(low, shots, seed=100 + k) for r in ("run_gt_api", "run_gt_presampled")}
        slot_atom = dict(zip(low.measure_slots, low.measure_atoms))
        for S in q4_observables(n, basis):
            cols = [low.measure_slots.index(sl) for sl in sorted(slot_atom) if slot_atom[sl] in S]
            row = dict(atoms=n, basis=basis, scale=scale, observable="".join(basis.upper() + str(a) for a in S) or "survival",
                       dm=dm.expectation(S), dm_as_loss=dm_loss.expectation(S), shots=shots)
            for r, out in raw.items():
                m, se = L.parity_estimate(out, cols)
                row[r] = dict(mean=float(m), se=float(se), z=float((m - row["dm"]) / se))
            row["model_gap_se"] = abs(row["dm"] - row["dm_as_loss"]) / row["run_gt_presampled"]["se"]
            rows.append(row)
            print(f"{n} {basis} x{scale:<3g} {row['observable']:>10}: DM {row['dm']:.5f} (as_loss {row['dm_as_loss']:.5f})  "
                  + "  ".join(f"{r[7:]} z {row[r]['z']:+.2f}" for r in raw), flush=True)
    return rows


# ------------------------------------------------------------------ q5
Q5_LOG_SHOTS = 20_000
ROUND_BINS = [0, 0.5, 1, 2, 3, 4, 1e9]


class VisibleSampler(SP.PPVMSampler):
    """PPVMSampler that runs tasks labelled ".../visible" with Config(leak_visible=True)."""

    def compiled_sampler_for_task(self, task):
        import dataclasses
        c = super().compiled_sampler_for_task(task)
        if task.json_metadata["label"].endswith("/visible"):
            low = c.b["low"]
            low.config = dataclasses.replace(low.config, leak_visible=True)
        return c


def tasks_q5():
    return [SP.task(code=c, pulse=PULSE, rounds=ROUNDS, loss=True, scale=1.0, compile={"leakage": "track", **MATCHED},
                    label=f"{c}/track/visible") for c in SCALES]


def leak_durations(code: str) -> dict:
    """Leaks of data atoms and ancillas at scale 1, from `run_gt_presampled`'s leak log. A leak's duration counts the
    syndrome rounds it spans, as ancilla readouts between its start and end over ancilla readouts per round."""
    from oraql.backend import ppvm_lowering as L
    from oraql.logical import decoders as DEC
    meta = SP.task(code=code, pulse=PULSE, rounds=ROUNDS, loss=True).json_metadata
    b = SP.build(meta)
    low, n_data = b["low"], SP.code_spec(code, {}).code.n
    roles = DEC.measurement_roles(b["experiment"]["circuit"], n_data)
    anc = np.cumsum([0] + [roles[sl][0] == "anc" for sl in low.measure_slots])     # ancilla readouts before each column
    per_round = anc[-1] / ROUNDS
    log = []
    L.run_gt_presampled(low, Q5_LOG_SHOTS, seed=11, leak_log=log)
    out = {}
    for kind, sel in (("data", lambda q: q < n_data), ("ancilla", lambda q: q >= n_data)):
        ev = [e for e in log if sel(e[0])]
        rounds = np.array([(anc[e[2]] - anc[e[1]]) / per_round for e in ev])
        out[kind] = dict(per_shot=len(ev) / Q5_LOG_SHOTS,
                         ended_by={h: sum(e[3] == h for e in ev) / max(len(ev), 1) for h in ("reset", "loss", "end")},
                         mean_rounds=float(rounds.mean()) if len(ev) else None,
                         hist=np.histogram(rounds, ROUND_BINS)[0].tolist())
    return out


def run_q5(workers: int, resume: str | None) -> dict:
    import sinter

    from oraql.backend.ppvm_env import require_ppvm
    from oraql.lab import experiment as X
    require_ppvm()
    durations = {c: leak_durations(c) for c in SCALES}
    stats = sinter.collect(num_workers=workers, tasks=_with_error_targets(tasks_q5()), custom_decoders={"ppvm": VisibleSampler()},
                           max_shots=MAX_SHOTS, max_errors=_MOST_ERRORS, save_resume_filepath=resume)
    return dict(record_options=MATCHED, provenance=_provenance(tasks_q5()), log_shots=Q5_LOG_SHOTS, round_bins=ROUND_BINS, durations=durations, rows=X.summarize(stats))


# ------------------------------------------------------------------ section R: atoms left in the Rydberg manifold
RYDBERG_MODELS = [("before", "black-body transfer counted as leakage (before 2026-10-18)", {"rydberg_branch_bbr_fraction": 0.0}),
                  ("default", "black-body split, ejected at once (default)", {}),
                  ("ej4", "ejection 4 us", {"rydberg_ejection_us": 4.0}),
                  ("ej15", "ejection 15 us", {"rydberg_ejection_us": 15.0}),
                  ("noej", "no ejection", {"rydberg_ejection_us": 1e9})]


def tasks_rydberg():
    return [SP.task(code=c, pulse=PULSE, rounds=ROUNDS, loss=True, scale=1.0, compile={"leakage": m, **MATCHED}, overrides=o,
                    label=f"{c}/{m}/{k}") for c in SCALES for m in MODES for k, _, o in RYDBERG_MODELS]


def run_rydberg(workers: int, resume: str | None) -> dict:
    import sinter

    from oraql.backend.ppvm_env import require_ppvm
    from oraql.lab import experiment as X
    from oraql.pulse import twirl as T
    require_ppvm()
    records = []
    for k, name, o in RYDBERG_MODELS:
        pr = ph.load().replace(**o)
        rec, _ = T.cz_record(T.PROTOCOLS[PULSE], params=pr)
        records.append(dict(key=k, name=name, overrides=o, fate=T.rydberg_fate(pr), p_leak=rec["p_leak"][0],
                            p_loss=rec["p_loss"][0], p_out_joint=rec["p_out_joint"], pauli=float(sum(rec["pauli2"]["p"]))))
    stats = sinter.collect(num_workers=workers, tasks=tasks_rydberg(), custom_decoders={"ppvm": SP.PPVMSampler()},
                           max_shots=MAX_SHOTS, max_errors=MAX_ERRORS, save_resume_filepath=resume)
    return dict(record_options=MATCHED, provenance=_provenance(tasks_rydberg()), records=records, rows=X.summarize(stats))


def answer_rydberg(q: dict) -> list[str]:
    rec = {r["key"]: r for r in q["records"]}
    at = {tuple(r["label"].split("/")): r for r in q["rows"]}
    b, d = rec["before"], rec["default"]
    ratio = lambda c, k: at[(c, "track", k)]["logical_error"] / at[(c, "as_loss", k)]["logical_error"]
    zz = lambda c, k: z(at[(c, "track", k)], at[(c, "as_loss", k)])
    pen = "; ".join(f"{NAMES[c]} {ratio(c, 'before'):.2f} before, {ratio(c, 'default'):.2f} now (z {zz(c, 'default'):+.1f})"
                    for c in SCALES)
    shift = "; ".join(f"{NAMES[c]} {at[(c, 'track', 'noej')]['logical_error'] / at[(c, 'track', 'default')]['logical_error']:.2f}"
                      for c in SCALES)
    return [(f"**Answer: tracking the Rydberg manifold lowers leakage by about "
             f"{100 * (1 - d['p_leak'] / b['p_leak']):.0f}%.** Splitting black-body transfer off as R' moves "
             f"{b['p_leak'] - d['p_leak']:.1e} per atom per CZ from leakage (dark, invisible) to atoms that stay Rydberg, "
             f"blockade their partner and are lost (visible): p_leak goes from {b['p_leak']:.2e} to {d['p_leak']:.2e}, and "
             f"the cells where a leak leaves the partner in |r> fall from {b['p_out_joint'][4]:.1e} to "
             f"{d['p_out_joint'][4]:.1e}. The penalty of tracked leakage over leakage as loss at scale 1 changes "
             f"accordingly: {pen}."), "",
            (f"How fast the tweezer ejects an atom left in the manifold matters as much as the split itself. Without "
             f"ejection the atom decays back to the ground manifold (leaked {rec['noej']['fate'][1]:.2f}, back in the "
             f"qubit and depolarized {rec['noej']['fate'][0]:.2f}); p_leak per atom becomes {rec['noej']['p_leak']:.2e}, "
             f"and P_L with tracked leakage, relative to instant ejection, is: {shift}. Ejection in 4 us or 15 us, the "
             f"range estimated for traps back on within 3 us of the gate (Evered et al.), gives p_leak "
             f"{rec['ej4']['p_leak']:.2e} and {rec['ej15']['p_leak']:.2e}, within "
             f"{100 * (rec['ej15']['p_leak'] / d['p_leak'] - 1):.0f}% of instant ejection, so instant ejection is a good "
             f"default for that trap sequence. A device that keeps its traps off for tens of microseconds after a gate "
             f"should set `rydberg_ejection_us`."), ""]


# ------------------------------------------------------------------ answers (prose computed from the data)
def _sig(a: dict, b: dict) -> float:
    return abs(a["slope"] - b["slope"]) / math.hypot(a["slope_se"], b["slope_se"])


def not_clear_of_first_order(an: dict) -> list[str]:
    """The codes whose excess slope is within 3 standard errors of 1, what one leak causing a failure would give. The excess slope
    against P_L's is not the test: the two differ by about 2 sigma on these sweeps, so that verdict would turn on the seed."""
    return [c for c, a in an.items() if min(a["ratio"]) > 1 and "slope" in a["slope_excess"]
            and a["slope_excess"]["slope"] - 1 < 3 * a["slope_excess"]["slope_se"]]


def answer_q1(q: dict) -> list[str]:
    an = q["analysis"]
    worse = [c for c, a in an.items() if min(a["ratio"]) > 1]
    better = [c for c, a in an.items() if max(a["ratio"]) < 1]
    lo, hi = min(min(an[c]["ratio"]) for c in worse), max(max(an[c]["ratio"]) for c in worse)
    z1 = ", ".join(f"{NAMES[c]} {an[c]['z'][an[c]['scales'].index(1.0)]:+.1f}" for c in worse)
    lower = not_clear_of_first_order(an)
    exc = "; ".join(f"{NAMES[c]} {_fit(an[c]['slope_excess'])} against {_fit(an[c]['slope_as_loss'])} "
                    f"({_sig(an[c]['slope_excess'], an[c]['slope_as_loss']):.1f} sigma apart, "
                    f"{(an[c]['slope_excess']['slope'] - 1) / an[c]['slope_excess']['slope_se']:.1f} sigma above 1)" for c in worse)
    bs = an["bacon_shor"]
    verdict = ("**Answer: no, tracked leakage does not lower the fault order of the codes tested.**" if not lower else
               f"**Answer: possibly; the excess is not clear of first order for {', '.join(NAMES[c] for c in lower)}.**")
    out = [verdict + f" For {' and '.join(NAMES[c] for c in worse)}, tracking raises P_L by a factor of {lo:.2f} to "
           f"{hi:.2f} at every scale (z at scale 1: {z1}). The slope of the excess it adds is {exc}. "
           f"A loss of effective distance would make the excess scale with a smaller slope, near 1 for Bacon-Shor where "
           f"ceil(d/4) = 1, and the ratio grow as the scale falls: with a first-order excess, the Bacon-Shor ratio of "
           f"{bs['ratio'][-1]:.2f} at scale 1 would become {1 + (bs['ratio'][-1] - 1) / bs['scales'][0]:.2f} at scale "
           f"{bs['scales'][0]:g}. It is {bs['ratio'][0]:.2f} (z = {bs['z'][0]:+.1f} against as_loss there). The factor may still grow at lower "
           f"noise, which an excess slope below P_L's would mean; these sweeps do not settle that.", ""]
    z1s = {c: an[c]["z"][an[c]["scales"].index(1.0)] for c in worse}
    zmax = max((zz, c, s_) for c in worse for zz, s_ in zip(an[c]["z"], an[c]["scales"]))
    crit = ("By the spike's criterion (a difference above 3 sigma at scale 1) leakage does matter, but as a factor on "
            "P_L, not as a lower distance." if max(z1s.values()) > 3 else
            f"By the spike's criterion (a difference above 3 sigma at scale 1) the difference is not significant at scale 1 "
            f"(z up to {max(z1s.values()):+.1f}); it reaches z = {zmax[0]:+.1f} for {NAMES[zmax[1]]} at scale {zmax[2]:g}. "
            f"Either way it is a factor on P_L, not a lower distance.")
    if not better:
        out += [crit, ""]
    if better:
        b = an[better[0]]
        out += [f"{crit} {', '.join(NAMES[c] for c in better)} goes the other way (ratio "
                f"{min(b['ratio']):.2f} to {max(b['ratio']):.2f}): its circuit already fails at first order (slope "
                f"{_fit(b['slope_as_loss'])} with leakage as loss), so it cannot show a change of order. Tracking "
                f"probably helps because a leaked ancilla is repumped at its next reset, while a lost one blanks every "
                f"later readout of its stabilizer (not checked separately). The test scales every channel together; the deferred `leak` noise class "
                f"would isolate leakage's own order.", ""]
    return out


SECTION_NAMES = {"q1": "Q1", "q5": "Q5", "rydberg": "section R"}


def answer_q2(q: list, matched: dict | None = None) -> list[str]:
    """`matched`: {section: its stored `record_options`} of the track-against-as_loss sections (absent: run before 2026-11-17)."""
    dark = [r for r in q if r["case"] == "dark"]
    ryd = [r for r in q if r["case"] == "rydberg"]
    rel = max(abs(x - y) / y for r in dark for x, y in zip(r["departures"], r["backend_departures"]))
    dd = [r for r in dark if r["default"]]
    pt = [sum(r["pauli"]) for r in dd]
    zfrac = min(r["pauli"][2] / sum(r["pauli"]) for r in dd)
    extra = max(r["p_leak"] * sum(r["pauli"]) for r in dd)
    out = [f"**Answer: yes for a dark (leaked) atom, up to a small Pauli error; no for an atom in the Rydberg "
           f"manifold, which the model now tracks.** With a dark atom the "
           f"partner's leak and loss equal the backend's `p_out_alone` to {rel:.0e} relative, for every profile and "
           f"pulse. That is expected: a dark atom does not couple to the laser, so its partner sees the single-atom "
           f"pulse, which is how `p_out_alone` is computed. That pulse's Pauli error on the partner is "
           f"{min(pt):.1e} to {max(pt):.1e} for the default pulses (at least {100 * zfrac:.0f}% Z), comparable to the "
           f"CZ's own Pauli error. It applies only on CZs after a leak, so it adds at most p_leak x {max(pt):.1e} = "
           f"{extra:.0e} per CZ: second order, and small next to the effect of the missing CZ itself. Since 2026-11-08 "
           f"the record carries it as `p_lone_pauli` (`lone_atom`, on by default), emitted with leakage tracked and, on a "
           f"state-dependent record, with leakage as loss; the averaged record's as_loss channel has no lone-atom term. "
           + ("The track-against-as_loss comparisons here (Q1, Q5, section R) therefore build both arms with `lone_atom=False`."
              if matched and all((m or {}).get("lone_atom") is False for m in matched.values()) else
              f"The stored rows of {', '.join(SECTION_NAMES[k] for k, m in (matched or {}).items() if (m or {}).get('lone_atom') is not False) or 'Q1, Q5 and section R'} "
              f"predate matched arms: their tracked arm carries this term and their as_loss arm does not, a difference of at "
              f"most {extra:.0e} per CZ. A rerun builds both arms with `lone_atom=False`."), ""]
    zs = [r["pauli"][2] for r in ryd]
    ls = [r["departures"][1] for r in ryd]
    back = [r["a_pops"][0] + r["a_pops"][1] for r in ryd]
    out += [f"**An atom in the Rydberg manifold does not act like control |0>,** and the model has to track it. It "
            f"blockades its partner, which then gets Z with probability {min(zs):.2f} to {max(zs):.2f} and is left in "
            f"|r> with {min(ls):.2f} to {max(ls):.2f}, while the atom itself returns to the qubit with {min(back):.2f} "
            f"to {max(back):.2f}. The model now tracks such atoms in two places (section R). During the gate, "
            f"black-body transfer is a separate level R' that keeps blockading its partner, instead of a dark leak. "
            f"At the end of the gate, an atom left in |r> or R' follows `twirl.rydberg_fate`: ejection by the tweezer "
            f"competes with radiative decay to the ground manifold. Whether it can still blockade a later gate is "
            f"Q3.", ""]
    return out


def answer_q3(q: dict) -> list[str]:
    gmin = min(a["gap_us"]["min"] for a in q.values())
    tau = next(iter(q.values()))["rydberg_lifetime_us"]
    tm = next(iter(q.values()))["tau_manifold_us"]
    worst = max(a["p_blockade_per_cz_atom_manifold"] for a in q.values())
    ratio = min(a["p_leak"] / a["p_blockade_per_cz_atom_manifold"] for a in q.values())
    t15 = max(a["p_r_left"] for a in q.values()) * math.exp(-gmin * (1 / tm + 1 / 15.0))
    rare = ratio > 5
    return [(f"**Answer: {'rarely, and not once the tweezer ejects the atom' if rare else 'yes, often enough to model'}.** "
             f"The next CZ near an atom that ends a CZ starts at least {gmin:.0f} us later in all three codes: "
             f"{gmin / tau:.1f} Rydberg lifetimes (tau_r = {tau:g} us), but only {gmin / tm:.1f} lifetimes of the whole "
             f"Rydberg manifold ({tm:.0f} us), because black-body transfer keeps the atom Rydberg and blockading. With "
             f"no ejection at all, an atom left in the manifold blockades a later CZ with probability up to "
             f"{worst:.1e} per CZ and atom, {ratio:.0f} times below the probability of a leak. With ejection in 15 us "
             f"(traps back on within about 3 us of the gate, Evered et al.) it is below {max(t15, 1e-300):.0e}. So on "
             f"these schedules the fate split at the end of the gate (`twirl.rydberg_fate`, section R) is enough, and "
             f"a runner state that blockades later gates is needed only if the traps stay off for times comparable to "
             f"the manifold lifetime, or for schedules with gaps near it."), ""]


def answer_q4(q: list) -> list[str]:
    runners = ("run_gt_api", "run_gt_presampled")
    worst = max(abs(r[k]["z"]) for r in q for k in runners)
    n = len(q) * len(runners)
    gap = max(r["model_gap_se"] for r in q)
    ok = worst < 3
    return [(f"**Answer: {'yes, the backend implements the model correctly' if ok else 'no, a runner disagrees'}.** "
             f"Over {n} comparisons on compiled circuits (moves, CZ with the joint leak and loss table, Raman gates, "
             f"idle loss, readout noise), both GT runners agree with the 4-level density matrix within {worst:.1f} "
             f"standard errors, and the check has the power to see a wrong model: the two leakage options differ by "
             f"up to {gap:.0f} standard errors on the same programs. `dm_reference` is written from the same model "
             f"description, so this checks the implementation, not the physics (that is Q2 and Q3). The GHZ chains "
             f"have no mid-circuit readout or reset; the repump at a reset is covered by the hand-built test."), ""]


def answer_q5(q: dict, q1: dict | None) -> list[str]:
    data = [dd["data"] for dd in q["durations"].values()]
    anc = [dd["ancilla"] for dd in q["durations"].values()]
    rows = {r["code"]: r for r in q["rows"]}
    at = {(r["label"], r["scale"]): r for r in (q1 or {}).get("rows", [])}
    good, bad = [], []
    for c, r in rows.items():
        t, al = at.get((f"{c}/track", 1.0)), at.get((f"{c}/as_loss", 1.0))
        if t and al:
            (good if r["logical_error"] < t["logical_error"] else bad).append(
                (c, r["logical_error"] / t["logical_error"], r["logical_error"] / al["logical_error"], z(r, al), z(r, t)))
    out = [f"**Answer: an ideal detector would remove the leakage penalty, where the decoder handles detected leaks "
           f"correctly.** "
           f"A leaked data atom is never reset, so it stays leaked to the end of the shot "
           f"({100 * min(a['ended_by']['end'] for a in data):.0f}% or more of data leaks), on average "
           f"{min(a['mean_rounds'] for a in data):.1f} to {max(a['mean_rounds'] for a in data):.1f} of {ROUNDS} rounds, "
           f"with {min(a['per_shot'] for a in data):.2f} to {max(a['per_shot'] for a in data):.2f} data leaks per shot "
           f"at scale 1. A leaked ancilla is repumped at its next reset "
           f"({100 * min(a['ended_by']['reset'] for a in anc):.0f}% or more), within one round. Making every leaked "
           f"atom read as lost lowers P_L for " + ", ".join(
               f"{NAMES[c]} to {x:.2f} of `track` (z = {zt:+.1f}), {y:.2f} of `as_loss` (z = {zz:+.1f})" for c, x, y, zz, zt in good)
           + (". That is the value with leakage as loss within the statistics: the detector recovers the factor that "
              "tracking costs, and no more, because a detected leak is still an erasure"
              + ("; with the Rydberg manifold tracked that factor is itself small, so detection buys little here."
                 if any(abs(zt) < 2 for *_, zt in good) else ".") if all(abs(zz) < 2 for *_, zz, _ in good)
              else ". The detector recovers part of the factor that tracking costs; the rest stays because a leaked "
                   "data atom still misses its CZs until the final readout, where it is only then seen."), ""]
    if bad:
        out += [", ".join(f"{NAMES[c]} gets worse ({x:.2f} of `track`)" for c, x, *_ in bad) + ". Its decoder treats a "
                "lost ancilla as lost for good and erases its later readouts, while a detected leaked ancilla is repumped "
                "at its next reset; that row is a decoder limit, not an upper bound.", ""]
    out += ["Real detection (a loss-detection unit after each round) would give less than this ideal, and resetting data "
            "atoms mid-circuit would shorten data leaks without any detection.", ""]
    return out


# ------------------------------------------------------------------ report
def _fit(f: dict) -> str:
    return f"{f['slope']:.2f} ± {f['slope_se']:.2f}" if "slope" in f else f.get("error", "")


def report(d: dict) -> str:
    out = ["# Leakage spike: does leakage matter?", "",
           "Generated by `python -m scripts.leakage_spike`; the questions are in "
           "[docs/leakage_spike.md](../docs/leakage_spike.md), the model in [docs/leakage.md](../docs/leakage.md). "
           "± is one standard error.", ""]
    if "q1" in d:
        q = d["q1"]
        out += ["## Q1. Tracked leakage against leakage as loss", "",
                f"Level full (PPVM) with loss, pulse `{q['pulse']}`, {q['rounds']} rounds, profile `rb87_evered2023`, "
                f"each code's default decoder, noise scale applied to every channel. `track`: a leaked atom is dark, "
                f"repumped by a reset and read as a bit the decoder cannot see. `as_loss`: it is lost, an erasure. "
                f"Up to {q['max_errors']} logical errors ("
                + ", ".join(f"{e} for {NAMES[c]}" for c, e in q.get("max_errors_by_code", {}).items())
                + f") or {q['max_shots']:,} shots per point.", "",
                "| Code | Decoder | Scale | Leakage | Shots | Acceptance | P_L |", "|---|---|---|---|---|---|---|"]
        for r in sorted(q["rows"], key=lambda r: (list(SCALES).index(r["code"]), r["scale"], r["label"])):
            out.append(f"| {NAMES[r['code']]} | {r['decoder']} | {r['scale']:g} | {r['label'].split('/')[1]} | "
                       f"{r['shots']:,} | {r['acceptance']:.4f} | {r['logical_error']:.3e} ± {r['logical_error_se']:.1e} |")
        out += ["", "Ratio track / as_loss and its z (positive: tracking is worse), and the log-log slopes (fault order) "
                "of P_L and of the excess P_L(track) - P_L(as_loss):", "",
                "| Code | Ratio (z) per scale | Slope track | Slope as_loss | Slope of excess |", "|---|---|---|---|---|"]
        for c, a in q["analysis"].items():
            rz = ", ".join(f"{s:g}: {r:.2f} ({zz:+.1f})" for s, r, zz in zip(a["scales"], a["ratio"], a["z"]))
            out.append(f"| {NAMES[c]} | {rz} | {_fit(a['slope_track'])} | {_fit(a['slope_as_loss'])} | "
                       f"{_fit(a['slope_excess'])} |")
        out += ["", "A leakage mechanism that lowers the effective distance would show as an excess with a smaller "
                "slope than P_L(as_loss), and a ratio that grows as the scale falls.", ""]
        out += answer_q1(q)
    if "q2" in d:
        out += ["## Q2. Does a dark atom act like control |0> for its CZ partner?", "",
                "The CZ's channel on atom b when atom a starts outside the qubit: dark (a leaked atom, level 3) or left "
                "in |r> (level 2). b's map is the two-atom Lindblad map with a traced out, twirled against the gate "
                "expected when a is absent (a CZ with control |0>). Pauli probabilities are given b stays in the qubit. "
                "The backend skips the CZ and applies `p_out_alone` (single-atom pulse departures) to b, plus the "
                "single-atom Pauli `p_lone_pauli` when the record carries it (`lone_atom`, below). For context, the CZ's own total Pauli error and p_leak per atom. `*` marks the profile's "
                "default pulse.", "",
                "| Profile | Pulse | a starts | b: X, Y, Z | b: leaked, lost | backend: leaked, lost | a ends in qubit / "
                "Rydberg (\\|r> or R') / ground outside the qubit | CZ Pauli total | p_leak |", "|---|---|---|---|---|---|---|---|---|"]
        for r in d["q2"]:
            pa = r["a_pops"]
            out.append(f"| `{r['profile']}` | `{r['pulse']}`{' *' if r['default'] else ''} | {r['case']} | "
                       + ", ".join(f"{v:.1e}" for v in r["pauli"]) + " | "
                       + ", ".join(f"{v:.2e}" for v in r["departures"]) + " | "
                       + ", ".join(f"{v:.2e}" for v in r["backend_departures"]) + " | "
                       f"{pa[0] + pa[1]:.3f} / {pa[2] + pa[4]:.3f} / {pa[3]:.3f} | {r['cz_pauli']:.1e} | {r['p_leak']:.1e} |")
        out.append("")
        out += answer_q2(d["q2"], {k: d[k].get("record_options") for k in ("q1", "q5", "rydberg") if k in d})
    if "q3" in d:
        q = d["q3"]
        out += ["## Q3. Can an atom left in |r> blockade the next gate?", "",
                "For each CZ and each of its atoms: the time from the end of the CZ to the next CZ with a target within "
                "the blockade radius of that atom (the atom's own next CZ included), with positions followed through "
                "the moves of the compiled schedule (4 rounds). The atom is assumed to stay in its tweezer while in "
                "|r>, so the gaps are the shortest possible. Survival is exp(-gap / tau_r), the chance it is still in "
                "|r> at that CZ without any ejection; p_r_left is the probability per CZ that an atom ends in |r> "
                "(the lost cells of `p_out_joint`: atoms left in |r> or moved to R' by black-body transfer, lost at once "
                "with the default `rydberg_ejection_us` = 0). The manifold column uses the lifetime of the whole Rydberg "
                "manifold without ejection, tau_r / (1 - black-body share), because black-body transfer keeps the atom "
                "Rydberg and blockading.", "",
                "| Code | R_b (um) | tau_r (us) | CZ (us) | CZ atom-ends with a next CZ | Gap min / 10% / median (us) "
                "| Mean survival | p_r_left | p_r_left x survival | same, manifold lifetime | p_leak |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, a in q.items():
            g = a["gap_us"]
            out.append(f"| {NAMES[c]} | {a['blockade_radius_um']:.2f} | {a['rydberg_lifetime_us']:g} | "
                       f"{a['cz_duration_us']:.3f} | {a['with_next']} / {a['cz_atom_ends']} | "
                       f"{g['min']:.0f} / {g['q10']:.0f} / {g['median']:.0f} | {a['survival_mean']:.2e} | "
                       f"{a['p_r_left']:.1e} | {a['p_blockade_per_cz_atom']:.1e} | {a['p_blockade_per_cz_atom_manifold']:.1e} | "
                       f"{a['p_leak']:.1e} |")
        edges = next(iter(q.values()))["gap_hist"]["edges"]
        labels = [f"{lo:g}-{hi:g}" if hi < 1e9 else f">{lo:g}" for lo, hi in zip(edges, edges[1:])]
        out += ["", "Gaps (us), counts per bin:", "", "| Code | " + " | ".join(labels) + " |",
                "|---|" + "---|" * len(labels)]
        for c, a in q.items():
            out.append(f"| {NAMES[c]} | " + " | ".join(str(n) for n in a["gap_hist"]["counts"]) + " |")
        out.append("")
        out += answer_q3(q)
    if "q4" in d:
        q = d["q4"]
        worst = max(abs(r[k]["z"]) for r in q for k in ("run_gt_api", "run_gt_presampled"))
        out += ["## Q4. Exact check of the `track` model on compiled circuits", "",
                "GHZ chains compiled with leakage=\"track\" (Rb-87 record: moves, CZ, Raman, idle, readout noise, loss "
                f"and leakage). Every Z-product (in the no-atom-lost sector; a leaked atom reads 1 with `leak_reads_one`) "
                f"from `oraql.backend.dm_reference` with 4 levels per atom, against both GT runners, {q[0]['shots']:,} "
                f"shots each. At scale {Q4_SCALE} the leak and loss channels are multiplied by {Q4_SCALE}; the "
                "`as_loss` column is the exact value of the same program with leakage as loss, and its gap is given in "
                f"standard errors of the sampled estimate, to show the check can tell the models apart. Largest |z| of "
                f"a runner against the reference: {worst:.2f}.", "",
                "| Atoms | Basis | Scale | Observable | Exact (track) | Exact (as_loss) | run_gt_api (z) | run_gt_presampled (z) "
                "| Model gap (SE) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in q:
            a, b = r["run_gt_api"], r["run_gt_presampled"]
            out.append(f"| {r['atoms']} | {r['basis']} | {r['scale']:g} | {r['observable']} | {r['dm']:.5f} | "
                       f"{r['dm_as_loss']:.5f} | {a['mean']:.5f} ± {a['se']:.5f} ({a['z']:+.2f}) | "
                       f"{b['mean']:.5f} ± {b['se']:.5f} ({b['z']:+.2f}) | {r['model_gap_se']:.1f} |")
        out.append("")
        out += answer_q4(q)
    if "q5" in d:
        q = d["q5"]
        edges = q["round_bins"]
        labels = [f"{lo:g}-{hi:g}" if hi < 1e9 else f">{lo:g}" for lo, hi in zip(edges, edges[1:])]
        out += ["## Q5. What would detecting leakage buy?", "",
                f"Leaks per shot and how they end, from the runners' leak log ({q['log_shots']:,} shots, scale 1, "
                f"{ROUNDS} rounds). A leaked ancilla is repumped at its next reset; a leaked data atom stays leaked "
                "until the end of the shot unless it is lost. Durations are in syndrome rounds (ancilla readouts during "
                "the leak over ancilla readouts per round).", "",
                "| Code | Atoms | Leaks per shot | Ended by reset / loss / end of shot | Mean rounds | "
                + " | ".join(labels) + " |", "|---|---|---|---|---|" + "---|" * len(labels)]
        for c, dd in q["durations"].items():
            for kind, a in dd.items():
                e = a["ended_by"]
                mr = f"{a['mean_rounds']:.2f}" if a["mean_rounds"] is not None else "--"
                out.append(f"| {NAMES[c]} | {kind} | {a['per_shot']:.4f} | {e['reset']:.2f} / {e['loss']:.2f} / "
                           f"{e['end']:.2f} | {mr} | " + " | ".join(str(n) for n in a["hist"]) + " |")
        out += ["", "The Q1 points at scale 1 with an ideal leakage detector (`leak_visible`: a leaked atom reads LOST, so "
                "the decoder treats it as an erasure; postselection discards the shot), next to Q1's `track` and "
                "`as_loss`:", "",
                "| Code | Decoder | track | track, visible | as_loss | visible / track (z) |", "|---|---|---|---|---|---|"]
        q1 = {(r["label"], r["scale"]): r for r in d.get("q1", {}).get("rows", [])}
        for r in sorted(q["rows"], key=lambda r: list(SCALES).index(r["code"])):
            c = r["code"]
            t, al = q1.get((f"{c}/track", 1.0)), q1.get((f"{c}/as_loss", 1.0))
            f = lambda x: (f"{x['logical_error']:.3e} ± {x['logical_error_se']:.1e} (acc. {x['acceptance']:.3f})"
                           if x else "--")
            rz = f"{r['logical_error'] / t['logical_error']:.2f} ({z(r, t):+.1f})" if t else "--"
            out.append(f"| {NAMES[c]} | {r['decoder']} | {f(t)} | {f(r)} | {f(al)} | {rz} |")
        out.append("")
        out += answer_q5(q, d.get("q1"))
    if "rydberg" in d:
        q = d["rydberg"]
        out += ["## R. Atoms left in the Rydberg manifold", "",
                "Following Q2: an atom in the Rydberg manifold blockades its partner, so the model tracks it. Evered et al. "
                "(Ext. Data Fig. 3a) split the Rydberg lifetime into radiative decay and black-body transfer to other "
                "Rydberg states, and count the latter as atom loss: 0.57 of the 0.894 Rydberg decay outside the qubit "
                "(`rydberg_branch_bbr_fraction`). During the gate that atom is now a level R', not driven and still "
                "blockading its partner; at the end of the gate an atom in |r> or R' follows `twirl.rydberg_fate`, where "
                "tweezer ejection (`rydberg_ejection_us`) competes with radiative decay. CZ record entries (Rb-87, "
                f"`{PULSE}`) for each model:", "",
                "| Model | Fate of an atom left in the manifold (qubit, leaked, lost) | p_leak | p_loss | leak with partner left in \\|r> (kl) | CZ Pauli |",
                "|---|---|---|---|---|---|"]
        for r in q["records"]:
            out.append(f"| {r['name']} | " + ", ".join(f"{v:.3f}" for v in r["fate"]) + f" | {r['p_leak']:.3e} | "
                       f"{r['p_loss']:.3e} | {r['p_out_joint'][4]:.2e} | {r['pauli']:.3e} |")
        out += ["", f"P_L at scale 1, {ROUNDS} rounds, level full with loss:", "",
                "| Code | Model | track | as_loss | track / as_loss (z) |", "|---|---|---|---|---|"]
        at = {tuple(r["label"].split("/")): r for r in q["rows"]}
        names = {k: n for k, n, _ in RYDBERG_MODELS}
        for c in SCALES:
            for k, _, _ in RYDBERG_MODELS:
                t, al = at[(c, "track", k)], at[(c, "as_loss", k)]
                out.append(f"| {NAMES[c]} | {names[k]} | {t['logical_error']:.3e} ± {t['logical_error_se']:.1e} | "
                           f"{al['logical_error']:.3e} ± {al['logical_error_se']:.1e} | "
                           f"{t['logical_error'] / al['logical_error']:.2f} ({z(t, al):+.1f}) |")
        out.append("")
        out += answer_rydberg(q)
    return "\n".join(out)


# ------------------------------------------------------------------ the report (docs/leakage_spike_report.md)
def circuit_features(code: str) -> dict:
    """CZs per data atom and per ancilla, and resets per ancilla, of the compiled memory experiment (ROUNDS rounds)."""
    import collections
    meta = SP.task(code=code, pulse=PULSE, rounds=ROUNDS, loss=True).json_metadata
    prog = SP.build(meta)["experiment"]["native_program"]
    n, na = SP.code_spec(code, {}).code.n, prog["n_atoms"]
    cz = collections.Counter(a for o in prog["ops"] if o["name"] == "cz" for a in o["targets"])
    res = collections.Counter(o["targets"][0] for o in prog["ops"] if o["name"] == "reset")
    return dict(cz_data=sum(cz[a] for a in range(n)) / n, cz_anc=sum(cz[a] for a in range(n, na)) / (na - n),
                res_anc=sum(res[a] for a in range(n, na)) / (na - n))


def _sl(f: dict) -> str:
    return f"{f['slope']:.2f} ± {f['slope_se']:.2f}"


def report_values(d: dict) -> dict:
    an, q5, ryd = d["q1"]["analysis"], d["q5"], d["rydberg"]
    at1 = {(r["label"], r["scale"]): r for r in d["q1"]["rows"]}
    rz = lambda c: f"{an[c]['ratio'][an[c]['scales'].index(1.0)]:.2f} (z {an[c]['z'][an[c]['scales'].index(1.0)]:+.1f})"
    vis = {r["code"]: r for r in q5["rows"]}
    rows = []
    feats = {c: circuit_features(c) for c in SCALES}
    for c in SCALES:
        a, f = an[c], feats[c]
        t = at1[(f"{c}/track", 1.0)]
        rows.append(f"| {NAMES[c]} | {a['decoder']} | {f['cz_data']:.1f} | {f['cz_anc']:.1f} | {f['res_anc']:.1f} | "
                    f"{q5['durations'][c]['data']['per_shot']:.3f} | {rz(c)} | {min(a['ratio']):.2f} to {max(a['ratio']):.2f} | "
                    f"{vis[c]['logical_error'] / t['logical_error']:.2f} |")
    rec = {r["key"]: r for r in ryd["records"]}
    rat = {tuple(r["label"].split("/")): r for r in ryd["rows"]}
    shift = [rat[(c, "track", "noej")]["logical_error"] / rat[(c, "track", "default")]["logical_error"] for c in SCALES]
    q2 = d["q2"]
    dark = [sum(r["pauli"]) for r in q2 if r["case"] == "dark" and r["default"]]
    ryz = [r["pauli"][2] for r in q2 if r["case"] == "rydberg"]
    q3 = d["q3"]
    q4r = ("run_gt_api", "run_gt_presampled")
    moves = [(c, vis[c]["logical_error"] / at1[(f"{c}/track", 1.0)]["logical_error"], z(vis[c], at1[(f"{c}/track", 1.0)]),
              vis[c]["logical_error"] / at1[(f"{c}/as_loss", 1.0)]["logical_error"], z(vis[c], at1[(f"{c}/as_loss", 1.0)])) for c in SCALES]
    bs, e422 = an["bacon_shor"], an["css_4_2_2"]
    sig = abs(bs["slope_excess"]["slope"] - bs["slope_as_loss"]["slope"]) / math.hypot(bs["slope_excess"]["slope_se"], bs["slope_as_loss"]["slope_se"])
    data = [dd["data"] for dd in q5["durations"].values()]
    return {
        "PULSE": PULSE, "ROUNDS": str(ROUNDS), "TABLE": "\n".join(rows),
        "S422_EX": _sl(e422["slope_excess"]), "S422_AL": _sl(e422["slope_as_loss"]),
        "SBS_EX": _sl(bs["slope_excess"]), "SBS_AL": _sl(bs["slope_as_loss"]), "SBS_SIG": f"{sig:.1f}",
        "Q2_PAULI": f"{min(dark):.1e} to {max(dark):.1e}", "Q2_RZ": f"{max(ryz):.2f}",
        "R_DROP": f"{100 * (1 - rec['default']['p_leak'] / rec['before']['p_leak']):.0f}",
        "R_LEAK_BEFORE": f"{rec['before']['p_leak']:.2e}", "R_LEAK_NOW": f"{rec['default']['p_leak']:.2e}",
        "R_LEAK_NOEJ": f"{rec['noej']['p_leak']:.2e}", "R_NOEJ_SHIFT": f"{min(shift):.2f}x to {max(shift):.2f}x",
        "R_EJ15": f"{100 * (rec['ej15']['p_leak'] / rec['default']['p_leak'] - 1):.0f}",
        "Q3_GAP": f"{min(a['gap_us']['min'] for a in q3.values()):.0f}",
        "Q3_TAU": f"{next(iter(q3.values()))['tau_manifold_us']:.0f}",
        "Q3_WORST": f"{max(a['p_blockade_per_cz_atom_manifold'] for a in q3.values()):.1e}",
        "Q3_RATIO": f"{min(a['p_leak'] / a['p_blockade_per_cz_atom_manifold'] for a in q3.values()):.0f}",
        "Q4_Z": f"{max(abs(r[k]['z']) for r in d['q4'] for k in q4r):.1f}", "Q4_N": str(len(d["q4"]) * len(q4r)),
        "Q4_GAP": f"{max(r['model_gap_se'] for r in d['q4']):.0f}",
        "Q5_ROUNDS": f"{min(a['mean_rounds'] for a in data):.1f} to {max(a['mean_rounds'] for a in data):.1f}",
        "P422_R1": rz("css_4_2_2"), "PBS_R1": rz("bacon_shor"),
        "P513_RANGE": f"{min(an['five_qubit']['ratio']):.2f} to {max(an['five_qubit']['ratio']):.2f}",
        "F513_CZA": f"{feats['five_qubit']['cz_anc']:.0f}", "F513_RES": f"{feats['five_qubit']['res_anc']:.0f}",
        "DL_RANGE": f"{min(a['per_shot'] for a in data):.3f} to {max(a['per_shot'] for a in data):.3f}",
        "DL_PER_CZ": _span(q5["durations"][c]["data"]["per_shot"] / (feats[c]["cz_data"] * SP.code_spec(c, {}).code.n) for c in SCALES),
        "BS_TREND": _bs_trend(bs, rz("bacon_shor"), sig),
        "Q5_MOVES": "; ".join(f"{NAMES[c]} {x:.2f} of `track` (z {zt:+.1f}), {y:.2f} of `as_loss` (z {zl:+.1f})" for c, x, zt, y, zl in moves),
        "Q5_READING": _q5_reading(moves),
        "RATIO_MAX": f"{max(max(a['ratio']) for c, a in an.items() if min(a['ratio']) > 1):.1f}",
    }


def _span(values) -> str:
    lo, hi = (lambda v: (min(v), max(v)))(list(values))
    return f"{lo:.1e}" if f"{lo:.1e}" == f"{hi:.1e}" else f"{lo:.1e} to {hi:.1e}"


def _bs_trend(bs: dict, ratio_1: str, sig: float) -> str:
    """The report's bullet on whether the penalty grows as the physical error rate falls, which is what a first-order
    excess would do. It says what the fit shows, so a rerun cannot leave the heading behind the numbers."""
    ex, al = bs["slope_excess"]["slope"], bs["slope_as_loss"]["slope"]
    grows = bs["ratio"][0] > bs["ratio"][-1] and ex < al
    head = ("Lower physical error rates may raise the factor for correcting codes." if grows
            else "These sweeps show no sign that the factor grows as the physical error rate falls.")
    return (f"- **{head}** For Bacon–Shor the ratio is {ratio_1} at scale 1 and {bs['ratio'][0]:.2f} at scale "
            f"{bs['scales'][0]:g} (z {bs['z'][0]:+.1f}). A first-order excess would give {1 + (bs['ratio'][-1] - 1) / bs['scales'][0]:.2f}. "
            f"The excess slope ({_sl(bs['slope_excess'])}) is {sig:.1f} sigma {'below' if ex < al else 'above'} P_L's. "
            f"This is one distance and all noise scaled together, so the case to recheck is d > 4 and a leak-only scale.")


def _q5_reading(moves: list) -> str:
    """What the detector rows mean. A rise or fall counts when it is at least 2 standard errors."""
    down = [NAMES[c] for c, _, zt, *_ in moves if zt <= -2]
    up = [NAMES[c] for c, _, zt, *_ in moves if zt >= 2]
    flat = [NAMES[c] for c, _, zt, *_ in moves if abs(zt) < 2]
    above = [NAMES[c] for c, *_, zl in moves if zl >= 2]
    out = []
    if down:
        out.append(f"It lowers P_L for {' and '.join(down)}.")
    if flat:
        out.append(f"For {' and '.join(flat)} the change is within 2 standard errors.")
    if up:
        out.append(f"For {' and '.join(up)} it raises P_L, because that decoder erases a lost ancilla's later readouts although the "
                   f"ancilla is repumped.")
    out.append("What detection can buy is the track/as_loss factor and no more"
               + (f"; {' and '.join(above)} stays above `as_loss` even with the detector." if above else "."))
    return " ".join(out)


def write_report(d: dict) -> str:
    if not_clear_of_first_order(d["q1"]["analysis"]):
        raise ValueError("the template says tracked leakage does not lower the fault order, and Q1 no longer shows that: edit the template")
    t = REPORT_TEMPLATE.read_text()
    for k, v in report_values(d).items():
        t = t.replace("{{" + k + "}}", v)
    assert "{{" not in t, t[t.index("{{"):t.index("{{") + 40]
    OUT_REPORT.write_text(t)
    return t


def _load() -> dict:
    return json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}


def _save(d: dict):
    OUT_JSON.write_text(json.dumps(d, indent=1, default=float))
    OUT_MD.write_text(report(d))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["q1", "q2", "q3", "q4", "q5", "rydberg", "md", "report"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shots", type=int, default=400_000, help="shots per runner (q4)")
    ap.add_argument("--resume", default=None, help="sinter CSV to top up (q1, q5)")
    a = ap.parse_args(argv)
    d = _load()
    if a.what == "report":
        print(write_report(d))
        return
    if a.what == "q1":
        d["q1"] = run_q1(a.workers, a.resume)
    elif a.what == "q2":
        d["q2"] = run_q2()
    elif a.what == "rydberg":
        d["rydberg"] = run_rydberg(a.workers, a.resume)
    elif a.what == "q5":
        d["q5"] = run_q5(a.workers, a.resume)
    elif a.what == "q4":
        d["q4"] = run_q4(a.shots)
    elif a.what == "q3":
        d["q3"] = run_q3()
    _save(d)
    print(report(d))


if __name__ == "__main__":
    main()
