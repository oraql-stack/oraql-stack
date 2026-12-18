# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""One experiment API for scripts, background jobs and the MCP server (docs/research.md, docs/mcp.md).

An experiment is plain JSON-able data (docs/mcp.md, "The experiment object"):
  base       one configuration: code, code_options, pulse, params (of the pulse), profile, overrides (measured L1
             values), compile (L3 options), classes (per-class noise multiplier), rounds, basis, loss, scale (a
             multiplier on all error probabilities; scale, classes and atom_scale are phenomenological, PHENOMENOLOGICAL_NOTE),
             layout ("fixed": data
             atoms stay in the SLM, "mobile": every atom moves, "auto"; absent: the code's own choice), atom_scale
             (per-atom noise: {atom: factor} or {atom: {class: factor}}; data atoms are 0..n-1), distance (sets the
             code's distance option, oraql.logical.registry.DISTANCE_OPTION: L of bacon_shor, d of the surface codes)
  axes       {field: [values]}: the tasks are the product of the axes; a dotted field sets a nested key
             ("overrides.rabi_rel_sigma"); labels come from the axis values (rounds and basis are row fields)
  variants   [{"label": ..., <partial configuration>}]: an axis of whole configurations, e.g. pulses with their params
  decoders   names decoded on the same samples (oraql.lab.sinter_ppvm); level "fast" (Stim) or "full" (PPVM)
  max_shots, max_errors, target_rse   stopping rule (target_rse: relative SE of P_L, so max_errors = 1/target_rse^2)
  race       optional {"z_drop", "first_shots", "metric"}: successive halving over the configurations (`run_race`),
             one task each; a job with "race" logs its stages and ranking
`tasks_for(experiment)` turns it into sinter tasks, `summarize(stats)` into result rows (one per task and decoder),
`model_notes(experiment)` lists what the model leaves out, and `describe_pulse` reports what the L2 twirl makes of a
pulse without sampling. `resource_estimate(stats, target)` extrapolates a sweep over rounds to a target logical error.
`tasks(pulses, ...)` is the older, pulse-list form.
"""
from __future__ import annotations

import copy
import itertools
import json
import math

import numpy as np

from oraql.lab import pulses as PU
from oraql.lab.sinter_ppvm import task
from oraql.logical import registry as R
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()
OUT_CELLS = "qk ql kq kk kl lq lk ll".split()          # cells of the CalibrationRecord's p_out_joint
FIELDS = ("code", "code_options", "pulse", "params", "profile", "physical", "overrides", "compile", "classes", "rounds",
          "basis", "loss", "scale", "label", "layout", "atom_scale", "distance")
ROW_AXES = ("rounds", "basis", "distance")   # row fields, never part of a label
LEAKAGE_WARNING = ("Compile option leakage='as_loss': leaked atoms count as lost, so leakage that spreads across later "
                   "gates is not modelled and decoders see every leaked atom as LOST. Logical errors from correlated "
                   "Rydberg-decay leakage, which Jandura and Pupillo (arXiv:2405.16621) show can reduce the effective "
                   "distance, are missing. Use leakage='track' (the default).")
LEAKAGE_NOT_SAMPLED = ("Loss and leakage are sampled only with loss=True at level 'full' (PPVM); configurations with "
                       "loss=False or level 'fast' drop both, so leakage that spreads across gates (Jandura and Pupillo, "
                       "arXiv:2405.16621) is missing from them.")
LEAKAGE_MODEL = ("Leakage is tracked: an atom that decays outside the qubit stays dark (its later CZs act on the partner "
                 "as if it were absent), is not flagged as lost, reads as 1 with leak_reads_one, and returns at the next "
                 "reset; population left in |r> is lost. Sensitivity: leak_trapped_fraction, leak_reads_one.")

INDEPENDENT_NOISE_NOTE = ("Noise is drawn independently for every gate, idle and atom: each use of a twirled channel is a "
                          "fresh draw. Control noise that a device shares (a laser intensity or detuning error common to "
                          "all atoms in a shot, slow drift from gate to gate) is averaged into each gate's channel, so its "
                          "correlations across atoms and gates, and the logical errors they cause, are not in these "
                          "results. full_dm's shot_correlated modes include them for programs of at most 11 atoms "
                          "(scripts/full_dm.py).")
PHENOMENOLOGICAL_NOTE = ("scale, classes and atom_scale are phenomenological: they multiply the probabilities of the twirled "
                         "channels (the record's scale also divides the idle T1 and T2), all errors of a kind in proportion. "
                         "No physical parameter moves the noise that way (Rabi noise enters as its variance, decay through "
                         "the gate time), so a slope fitted against them describes the code, not a device. Change L1 values "
                         "(overrides, physical) for a physical sweep. Scaled channels are checked to stay CPTP; "
                         "compile_report warns when idle dephasing passes 1/2, which no dephasing process reaches.")
ATOM_SCALE_NOTE = ("atom_scale multiplies the channels that touch a listed atom: a CZ channel scales as a whole when either "
                   "atom is listed, so a bad atom also raises its partners' gate error. It names no physical cause (a "
                   "mispointed beam, a hot atom), and it is relative: with scale it falls with the background, unlike a "
                   "bad qubit of fixed error. Decoders know it unless named '<decoder>@nominal'.")
MISCALIBRATION_NOTE = ("A miscalibrated CZ (pulse params) is a coherent error, and the record twirls it to a Pauli channel, "
                       "so repeated errors add in probability rather than amplitude. On [[4,2,2]] a 0.15 rad phase-jump "
                       "error is twirl-adequate for 1 round and gives 2.8x the twirled logical error at 4 rounds "
                       "(scripts/twirl_offsets.py): check the offsets and rounds of interest with validate_model.")


def _set(cfg: dict, key: str, value):
    head, _, rest = key.partition(".")
    if head not in FIELDS:
        raise ValueError(f"unknown experiment field {head!r}; known: {list(FIELDS)}")
    if rest:
        cfg[head] = dict(cfg.get(head) or {})
        cfg[head][rest] = value
    else:
        cfg[head] = value


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def expand(experiment: dict) -> list[dict]:
    """The configurations of an experiment: base, then each variant, then each combination of axis values."""
    base = dict(experiment.get("base") or {})
    for k in base:
        _set({}, k, None)                                   # validate field names
    variants = experiment.get("variants") or [{}]
    axes = dict(experiment.get("axes") or {})
    for k, vals in axes.items():
        _set({}, k, None)
        if not isinstance(vals, (list, tuple)) or not vals:
            raise ValueError(f"axis {k!r} needs a non-empty list of values")
    vlabels = [v.get("label") or (str(v.get("pulse")) if "pulse" in v else "") for v in variants]
    if len(set(vlabels)) != len(vlabels):
        raise ValueError(f"variant labels must be unique: {vlabels}")
    out = []
    keys = list(axes)
    for v, vl in zip(variants, vlabels):
        for combo in itertools.product(*(axes[k] for k in keys)):
            cfg = copy.deepcopy(base)
            for k, val in v.items():
                if k != "label":
                    _set(cfg, k, copy.deepcopy(val))
            parts = [vl] if vl else []
            for k, val in zip(keys, combo):
                _set(cfg, k, copy.deepcopy(val))
                if k not in ROW_AXES:
                    parts.append(f"{k.split('.')[-1]}={_fmt(val)}")
            cfg["label"] = ", ".join(parts) or base.get("label") or "default"
            out.append(cfg)
    return out


def tasks_for(experiment: dict) -> list:
    """sinter tasks for every configuration of an experiment (identical configurations collapse to one task)."""
    decoders, level = experiment.get("decoders"), experiment.get("level", "full")
    ts, seen = [], set()
    for c in expand(experiment):
        code, opts = c.get("code", "css_4_2_2"), c.get("code_options")
        if c.get("distance") is not None:
            if code not in R.DISTANCE_OPTION:
                raise ValueError(f"code {code!r} has no distance option; families: {sorted(R.DISTANCE_OPTION)}")
            opts = {**(opts or {}), R.DISTANCE_OPTION[code]: int(c["distance"])}
        t = task(code=code, code_options=opts, pulse=c.get("pulse"),
                 pulse_params=c.get("params"), profile=c.get("profile"), overrides=c.get("overrides"), physical=c.get("physical"),
                 compile=c.get("compile"), classes=c.get("classes"), rounds=int(c.get("rounds", 1)),
                 basis=c.get("basis", "z"), loss=bool(c.get("loss", False)), scale=float(c.get("scale", 1.0)),
                 decoders=decoders, level=level, label=c["label"], layout=c.get("layout"), atom_scale=c.get("atom_scale"))
        key = json.dumps(t.json_metadata, sort_keys=True)
        if key not in seen:
            seen.add(key)
            ts.append(t)
    return ts


def stopping(experiment: dict) -> dict:
    """sinter's max_shots and max_errors for an experiment (target_rse sets max_errors to 1/target_rse^2)."""
    max_errors = experiment.get("max_errors")
    if experiment.get("target_rse"):
        max_errors = math.ceil(1 / float(experiment["target_rse"]) ** 2)
    return dict(max_shots=int(experiment.get("max_shots", 10 ** 6)), max_errors=max_errors)


RESOURCE_ASSUMPTIONS = [
    "P_L grows linearly in rounds at the fitted error per round (the intercept is the preparation and readout part); "
    "rounds_to_target = (target - intercept) / error_per_round, extrapolated beyond the sampled rounds.",
    "Acceptance falls geometrically, A(r) = A0 q^r, fitted to the sampled rounds; with postselection each kept shot "
    "costs 1/A(r) attempts.",
    "Round time and atoms are those of the compiled program at the largest sampled rounds (time per round = total "
    "duration / rounds, so preparation and readout are spread over the rounds).",
    "The model notes of the job apply unchanged.",
]


def resource_estimate(stats, target: float) -> list[dict]:
    """Per (label, decoder, basis, distance) of a sweep over rounds: the error per round with its SE, the acceptance per round,
    atoms and time per round of the compiled program, and the rounds and wall time until the logical error reaches
    `target`, with the acceptance there. RESOURCE_ASSUMPTIONS lists what the extrapolation assumes."""
    from oraql.lab.analysis import fit_scaling
    from oraql.lab.sinter_ppvm import build
    if not 0 < target < 1:
        raise ValueError("target must be a logical error probability in (0, 1)")
    rows, metas = summarize(stats), {}
    for s in stats:
        m = s.json_metadata
        k = (m["label"], m["basis"], R.distance_of(m["code"], m["code_options"]))
        if k not in metas or m["rounds"] > metas[k]["rounds"]:
            metas[k] = m
    compiled = {}
    out = []
    for f in fit_scaling(stats, "rounds"):
        res = dict(label=f["label"], decoder=f["decoder"], basis=f["basis"], distance=f["distance"], target=target)
        if "error" in f:
            out.append(dict(res, error=f["error"]))
            continue
        m = metas[(f["label"], f["basis"], f["distance"])]
        key = json.dumps(m, sort_keys=True)
        if key not in compiled:
            prog = build(m)["experiment"]["native_program"]
            compiled[key] = (prog["n_atoms"], prog["total_duration_us"] / max(m["rounds"], 1))
        atoms, t_round = compiled[key]
        eps, a = f["error_per_round"], f["intercept"]
        g = [r for r in rows if (r["label"], r["decoder"], r["basis"], r["distance"]) ==
             (f["label"], f["decoder"], f["basis"], f["distance"])]
        pts = [(r["rounds"], math.log(r["acceptance"])) for r in g if r["acceptance"]]
        q, a0 = (math.exp(c) for c in np.polyfit(*zip(*pts), 1)) if len({x for x, _ in pts}) > 1 else (float("nan"),) * 2
        res.update(error_per_round=eps, error_per_round_se=f["error_per_round_se"], intercept=a,
                   acceptance_per_round=q, atoms=atoms, time_per_round_us=t_round)
        if eps <= 0 or eps < 2 * f["error_per_round_se"]:
            res["error"] = "the error per round is not resolved (below two standard errors): sample more shots or rounds"
        else:
            r_t = max((target - a) / eps, 0.0)
            res.update(rounds_to_target=r_t, time_to_target_us=r_t * t_round, acceptance_at_target=a0 * q ** r_t,
                       rounds_sampled=sorted({r["rounds"] for r in g}))
        out.append(res)
    return out


RACE_DEFAULTS = {"z_drop": 3.0, "first_shots": 10_000, "metric": "logical_error"}
RACE_METRICS = ("logical_error", "acceptance")       # lower logical error, or higher acceptance (postselection codes)


def race_settings(experiment: dict) -> dict:
    """The race options of an experiment ({"race": {"z_drop", "first_shots", "metric"}}) with defaults, checked against
    its tasks: a race needs at least two configurations, one task per label (one rounds, basis and loss each)."""
    r = {**RACE_DEFAULTS, **(experiment.get("race") or {})}
    bad = set(r) - set(RACE_DEFAULTS)
    if bad:
        raise ValueError(f"unknown race options {sorted(bad)}; known: {list(RACE_DEFAULTS)}")
    labels = [t.json_metadata["label"] for t in tasks_for(experiment)]
    if len(labels) < 2:
        raise ValueError("a race needs at least two candidates (variants or axis values)")
    if len(set(labels)) != len(labels):
        raise ValueError("a race compares one task per candidate: give each candidate one rounds, basis and loss value")
    if not float(r["z_drop"]) > 0 or not int(r["first_shots"]) > 0:
        raise ValueError("race z_drop and first_shots must be positive")
    if r["metric"] not in RACE_METRICS:
        raise ValueError(f"race metric {r['metric']!r}: use one of {RACE_METRICS}")
    return dict(z_drop=float(r["z_drop"]), first_shots=int(r["first_shots"]), metric=r["metric"])


def race_ranking(stats, z_drop: float, metric: str = "logical_error") -> list[dict]:
    """Candidates ranked by `metric` of the first decoder (lower logical error among kept shots, or higher acceptance),
    each with its z-score against the best (positive: worse; the SE of a candidate with no logical errors is floored at
    one event) and whether it is out (z > z_drop). Under postselection a worse gate mostly lowers acceptance, so race
    on "acceptance" there, or on both in two races."""
    from oraql.lab.analysis import _se_floor
    first = {}
    for r in summarize(stats):
        first.setdefault(r["label"], r)                     # rows of one task: the first decoder comes first
    if metric == "acceptance":
        key, se_of, sign = (lambda r: -r["acceptance"]), (lambda r: max(r["acceptance_se"], 1 / max(r["shots"], 1))), -1
    else:                                                   # a candidate with no kept shot has no logical error: last
        key, se_of, sign = (lambda r: math.inf if r["logical_error"] is None else r["logical_error"]), _se_floor, 1
    rows = sorted(first.values(), key=key)
    if not rows:
        return []
    best = rows[0]
    out = []
    for r in rows:
        se = math.hypot(se_of(r), se_of(best))
        if r is best:
            z = 0.0
        elif r[metric] is None or best[metric] is None:     # no kept shot yet: no evidence either way, keep it
            z = None
        else:
            z = sign * (r[metric] - best[metric]) / se
        out.append(dict(label=r["label"], decoder=r["decoder"], shots=r["shots"], acceptance=r["acceptance"],
                        logical_error=r["logical_error"], logical_error_se=r["logical_error_se"], z_vs_best=z,
                        out=z is not None and z > z_drop))
    return out


def run_race(experiment: dict, collect, on_stage=None) -> dict:
    """Successive halving over candidates (workflows.md, workflow 10): sample every remaining candidate up to
    first_shots, then twice as many, and so on up to max_shots, dropping a candidate once its metric (logical error or
    acceptance, `race_ranking`) is worse than the best by more than z_drop standard errors. `collect(tasks, max_shots)` runs sinter.collect (with a resume
    file, so each stage adds shots) and returns all statistics so far. `on_stage(log)` sees the log after each stage.
    Returns {"stages": [{shots, remaining, dropped}], "ranking", "winner"?}."""
    st = race_settings(experiment)
    cap = stopping(experiment)["max_shots"]
    alive = {t.json_metadata["label"]: t for t in tasks_for(experiment)}
    log, shots = {"settings": dict(st, max_shots=cap), "stages": []}, min(st["first_shots"], cap)
    while True:
        stats = collect(list(alive.values()), shots)
        ranking = race_ranking([s for s in stats if s.json_metadata["label"] in alive], st["z_drop"], st["metric"])
        dropped = [r["label"] for r in ranking if r["out"]]
        for k in dropped:
            alive.pop(k)
        log["stages"].append(dict(shots=shots, remaining=sorted(alive), dropped=dropped))
        log["ranking"] = race_ranking(stats, st["z_drop"], st["metric"])
        if len(alive) == 1:
            log["winner"] = next(iter(alive))
        if on_stage:
            on_stage(log)
        if len(alive) == 1 or shots >= cap:
            return log
        shots = min(2 * shots, cap)


def tasks(pulses: list[dict], code: str = "css_4_2_2", code_options: dict | None = None, rounds=(1,), bases=("z",),
          loss: bool = False, scale: float = 1.0, profile: str | None = None) -> list:
    """sinter tasks for every pulse x rounds x basis (the pulse-list form of `tasks_for`). Labels must be unique."""
    return tasks_for(dict(base=dict(code=code, code_options=code_options or {}, loss=loss, scale=scale, profile=profile),
                          variants=[dict(label=p.get("label") or str(p.get("pulse")), pulse=p.get("pulse"),
                                         params=p.get("params") or {}) for p in pulses],
                          axes=dict(rounds=list(rounds), basis=list(bases))))


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval of a binomial proportion k/n (95% at z = 1.96); [0, 1] when n = 0. Unlike p +- SE it stays
    in [0, 1] and is not zero-width at k = 0: with 1 error in 5000 shots it is [3.5e-5, 1.1e-3], not 2e-4 +- 2e-4."""
    if not n:
        return [0.0, 1.0]
    p, z2 = k / n, z * z
    mid, half = (p + z2 / (2 * n)) / (1 + z2 / n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def _rate(k: int, n: int) -> float | None:
    """k / n, or None when n = 0 (an empty class, or a task whose shots were all discarded)."""
    return k / n if n else None


def _classes(cc: dict, name: str, shots: int, errors: int, discards: int) -> dict | None:
    """Heralded classes of one decoder's shots: "clean" (no atom read LOST) and "loss". Per class: fraction of shots,
    kept shots, errors, and the logical error among its kept shots with a Wilson interval. The classes are disjoint, so
    kept-weighted, their logical errors add up to the total exactly; an empty class (every loss-free run) has logical
    error None. None for statistics sampled before the split."""
    if "shots:loss" not in cc and "shots:clean" not in cc:      # sinter drops zero counts: either marks the split
        return None
    n_loss, e_loss, d_loss = cc.get("shots:loss", 0), cc.get(f"errors:{name}:loss", 0), cc.get(f"discards:{name}:loss", 0)
    out = {}
    for cls, n, e, d in (("clean", shots - n_loss, errors - e_loss, discards - d_loss), ("loss", n_loss, e_loss, d_loss)):
        kept = n - d
        out[cls] = dict(fraction=_rate(n, shots), shots=n, kept=kept, errors=e, logical_error=_rate(e, kept),
                        logical_error_ci=wilson(e, kept))
    return out


def summarize(stats) -> list[dict]:
    """One row per task and decoder: the task's configuration (label, code, rounds, basis, distance of a code family,
    loss, scale, profile, level), shots, acceptance and the logical error rate among kept shots, with binomial standard
    errors and a 95% Wilson interval for the logical error (`logical_error_ci`: use it when there are few errors), and
    `classes` (`_classes`): the same split into shots with and without a LOST outcome. A rate with nothing to divide by
    (no shots, or no kept shots) is None, never NaN: rows compare equal and serialize as JSON null."""
    rows = []
    for s in stats:
        m = s.json_metadata
        names = m.get("decoders") or ["default"]
        cc = s.custom_counts or {}
        for i, name in enumerate(names):
            if f"errors:{name}" in cc or f"discards:{name}" in cc:
                errors, discards = cc.get(f"errors:{name}", 0), cc.get(f"discards:{name}", 0)
            elif i == 0:
                errors, discards = s.errors, s.discards
            else:
                continue
            kept = s.shots - discards
            acc, pl = _rate(kept, s.shots), _rate(errors, kept)
            rows.append(dict(label=m["label"], decoder=name, code=m["code"], rounds=m["rounds"], basis=m["basis"],
                             distance=R.distance_of(m["code"], m["code_options"]),
                             loss=m["loss"], scale=m["scale"], profile=m["profile"], level=m.get("level", "full"),
                             shots=s.shots, errors=errors, discards=discards,
                             acceptance=acc, acceptance_se=math.sqrt(acc * (1 - acc) / s.shots) if s.shots else None,
                             logical_error=pl, logical_error_se=math.sqrt(pl * (1 - pl) / kept) if kept else None,
                             logical_error_ci=wilson(errors, kept), classes=_classes(cc, name, s.shots, errors, discards)))
    return sorted(rows, key=lambda r: (r["label"], r["decoder"], r["basis"], r["distance"] or 0, r["rounds"], r["loss"],
                                       r["scale"]))


def physics_options(config: dict) -> dict:
    """{option: value} of every physics option (sinter_ppvm.PHYSICS_OPTIONS) for one configuration, defaults filled in."""
    from oraql.lab.sinter_ppvm import DEFAULT_COMPILE, PHYSICS_OPTIONS
    given = {**DEFAULT_COMPILE, **(config.get("compile") or {})}
    return {k: given.get(k, o["default"]) for k, o in PHYSICS_OPTIONS.items()}


def physics_note(configs: list[dict]) -> str:
    """One line naming every physics option in effect, with what each default assumes, so a reader sees what was off."""
    from oraql.lab.sinter_ppvm import PHYSICS_OPTIONS
    parts = []
    for k, o in PHYSICS_OPTIONS.items():
        vals = []
        for c in configs:
            v = physics_options(c)[k]
            if v not in vals:
                vals.append(v)
        txt = " | ".join(json.dumps(v) for v in vals)
        parts.append(f"{k}={txt}" + (f" ({o['default_assumes']})" if o["default"] in vals else ""))
    return "Physics options (compile; see list_options): " + "; ".join(parts) + "."


def model_notes(experiment: dict) -> list[str]:
    """What the model behind these results leaves out (attached to every result)."""
    rec, _ = T.build_record(generated_at="notes")
    configs = expand(experiment)
    notes = [physics_note(configs)] + [f"{a['kind']}: {a['note']}" for a in rec["approximations"]] + [INDEPENDENT_NOISE_NOTE]
    fast = experiment.get("level", "full") == "fast"
    if any(c.get("compile", {}).get("leakage") == "as_loss" for c in configs):
        notes.append(LEAKAGE_WARNING)
    if fast or not all(c.get("loss") for c in configs):
        notes.append(LEAKAGE_NOT_SAMPLED)
    if not fast and any(c.get("loss") and c.get("compile", {}).get("leakage", "track") == "track" for c in configs):
        notes.append(LEAKAGE_MODEL)
    if any(float(c.get("scale", 1.0)) != 1.0 or c.get("classes") or c.get("atom_scale") for c in configs):
        notes.append(PHENOMENOLOGICAL_NOTE)
    if any(c.get("atom_scale") for c in configs):
        notes.append(ATOM_SCALE_NOTE)
    if any(c.get("pulse") in T.PROTOCOLS and any((c.get("params") or {}).values()) for c in configs):
        notes.append(MISCALIBRATION_NOTE)
    if fast and any(c.get("loss") for c in configs):
        notes.append("Level 'fast' samples the loss-free program with Stim: loss and leakage channels were dropped. "
                     "Confirm at level 'full' (PPVM) to include them.")
    return notes


def _params(profile: str | None, overrides: dict | None, physical: dict | None = None) -> ph.Params:
    from oraql.lab.sinter_ppvm import physical_params
    return physical_params(physical, profile, overrides)


def describe_device(profile: str | None = None, overrides: dict | None = None, physical: dict | None = None) -> dict:
    """The L1 parameters of a profile (or of a PhysicalParameters document) with measured overrides applied: every entry
    (value, unit, source, citation or note), the derived rates the L2 model uses (1/us), and the twirled CZ of the
    profile's default pulse."""
    pr = _params(profile, overrides, physical)
    entries = [dict(name=e.name, value=e.value, unit=e.unit, source=e.source,
                    reference=e.citation or e.method or "", note=e.note) for e in pr.entries]
    title = ph.PROFILES[pr.profile_id].TITLE if pr.profile_id in ph.PROFILES else "from a PhysicalParameters document"
    r = ph.rates(pr)
    warnings = []
    try:                            # the default pulse is chosen from V/Omega (twirl.default_protocol); none may fit
        cz = describe_pulse(profile=profile, overrides=overrides, physical=physical)
    except ValueError as e:
        cz = None
        warnings.append(f"{e}; choose a pulse designed for this blockade ratio (list_options pulses, or a Pulser sequence)")
    return dict(profile=pr.profile_id, title=title, species=pr.species, overridden=sorted(overrides or {}),
                parameters=entries, rates_per_us=r, cz=cz, warnings=warnings)


def compile_report(config: dict) -> dict:
    """What L3 makes of one configuration (an experiment base), without sampling: atoms, duration, time per round,
    native ops by kind, move passes, compiler diagnostics, detectors and observables, and the size of the detector error
    model of the loss-free program (with the largest number of detectors one error flips: 2 or fewer is graphlike)."""
    import stim
    from oraql.lab.sinter_ppvm import build, lower
    t = tasks_for({"base": config})[0]
    b = build(t.json_metadata)
    e, m = b["experiment"], t.json_metadata
    prog = e["native_program"]
    ops: dict = {}
    for o in prog["ops"]:
        ops[o["name"]] = ops.get(o["name"], 0) + 1
    from oraql.lab.programs import CLASSES, decoder_ready, keep_classes, unphysical_idle
    dem = decoder_ready(lower(keep_classes(prog, set(CLASSES) - {"loss"}), "GT"), e["circuit"]).detector_error_model(
        approximate_disjoint_errors=True)
    widths = [sum(1 for t_ in ins.targets_copy() if t_.is_relative_detector_id())
              for ins in dem.flattened() if isinstance(ins, stim.DemInstruction) and ins.type == "error"]
    return dict(physics_options=physics_options(config), physics_note=physics_note([config]),
                code=m["code"], rounds=m["rounds"], basis=m["basis"], layout=m.get("layout", "code default"), atoms=prog["n_atoms"],
                total_duration_us=prog["total_duration_us"], round_time_us=prog["total_duration_us"] / max(m["rounds"], 1),
                native_ops=ops, move_passes=max(len(e["positions"]) - 1, 0),
                diagnostics=_dedupe(e["diagnostics"] + prog.get("diagnostics", []) + list(b["low"].diagnostics) +
                                    [dict(code="LAB-UNPHYSICAL-IDLE", severity="warning", construct="noise scaling", layer="lab",
                                          message=m) for m in unphysical_idle(b["program"])]),
                detectors=e["circuit"].num_detectors, observables=e["circuit"].num_observables,
                dem_errors=len(widths), dem_max_detectors_per_error=max(widths, default=0),
                graphlike=max(widths, default=0) <= 2)


def _dedupe(items: list) -> list:
    out, seen = [], set()
    for d in items:
        k = json.dumps(d, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def describe_pulse(pulse=None, params: dict | None = None, profile: str | None = None, allowed=None,
                   overrides: dict | None = None, physical: dict | None = None) -> dict:
    """What the L2 twirl makes of a CZ pulse on a profile (with measured overrides), without sampling: duration,
    fidelities, the 15 Pauli probabilities (given survival) and the largest five, loss (leaked atoms included),
    correlated loss, the leaked part of the loss, the joint outcomes of the pair (q qubit, k leaked, l lost; e.g. "kl":
    the first atom leaked, the second lost), the twirl residual and the noiseless infidelity of the pulse (how far it is
    from a CZ before any noise)."""
    pr = _params(profile, overrides, physical)
    proto = PU.protocol(pulse, allowed=allowed, **(params or {})) or T.PROTOCOLS[T.default_protocol(pr)]
    rec, ex = T.cz_spread_record(proto, params=pr)      # the record's entry: averaged over the pair distance
    _, ex0 = T.cz_record(proto, noise=False, params=pr)
    p = dict(zip(PAULI2, rec["pauli2"]["p"]))
    top = sorted(p.items(), key=lambda kv: -kv[1])[:5]
    return dict(name=proto.name, profile=pr.profile_id, segments=len(proto.segments(2 * np.pi * pr.get("rabi_two_photon_mhz"))),
                duration_us=rec["duration_us"], F_avg=ex["F_avg"], F_avg_leak=ex["F_avg_leak"], pauli_sum=sum(p.values()),
                pauli2=p, top_paulis=[{"pauli": k, "p": v} for k, v in top], p_loss=rec["p_loss"],
                p_loss_corr=rec["p_loss_corr"], p_leak=rec["p_leak"],
                p_out_joint=dict(zip(OUT_CELLS, rec["p_out_joint"])), p_out_alone=dict(zip(("k", "l"), rec["p_out_alone"])),
                twirl_residual=rec["twirl_residual"],
                noiseless_infidelity=1 - ex0["F_pro"])
