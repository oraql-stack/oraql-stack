# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Error-budget ablation (round 4 review C16, MC-03): how much of a memory point's logical failure each group of noise
channels causes, by removing one group at a time.

Groups are named by the channel `origin` tags the compiler writes (`oraql.native.noise.origin`, `oraql.native.compile`), as
shell-style patterns (`GROUPS`), so a group cannot drift from the code: every channel of the program must match exactly
one group's patterns, or `assign` raises. With `loss=False` the program is loss-free first (class "loss" dropped, as the
studies' loss-free samplers do), so a group removes only the Pauli and readout channels of its origins; with `loss=True` it
also removes the departures with those origins (a CZ's correlated loss with the CZ, the idle's trap loss with the idle).

For each arm (the full program and the program without each group) `ablate` returns, under the names of
`oraql.contracts.estimands`: `p_fail_any_observable`, `p_fail_per_observable` and `acceptance`. Against the full program,
per group: the removal effect 1 - P(without g) / P(full) of `p_fail_any_observable` (the marginal share of the failure that
group causes; the effects need not add to 1, `sum_of_removal_effects` says how far they do not), the difference
P(full) - P(without g), and delta acceptance, acceptance(without g) - acceptance(full).

Engines:
  exact    oraql.lab.full_dm, twirled (at most 11 atoms): exact probabilities, no standard errors.
  sampled  every arm sampled with the same seed (`Point.seed(salt)`): paired arms, with shot i of each arm a draw of the
           same per-shot stream as far as the sampler allows. Standard errors are delta-method ones from the per-shot
           influence functions (`decoders.*.shots`), so they include the covariance between arms the pairing gives and
           the covariance every effect shares through the one full-program baseline; `removal_effect_covariance` holds
           the effects' covariance matrix. Decoding: postselection, or the spec's correcting decoder with its prior
           built from the arm's own loss-free program (`prior="arm"`, the decoder re-fitted to the ablated noise) or
           from the full program's (`prior="full"`, one fixed decoder). Each arm carries its `failures` and `accepted`
           counts: a delta-method SE needs failures in both arms of a comparison (an arm with none gets SE 0 for its
           removal effect).

No I/O. Callers (scripts/paper2_supplements.py) store the result.
"""
from __future__ import annotations

import copy
import dataclasses
import fnmatch

import numpy as np

from oraql.contracts.estimands import ACCEPTANCE, P_FAIL_ANY, P_FAIL_PER
from oraql.lab import full_dm as F
from oraql.testing.sweep import CLASSES, Point, build, decoders, keep_classes, point_params, program_ref, raw, spec_of

GROUPS = {
    "cz_pauli": ("record:cz", "record:cz+heating", "spectator:cz"),
    "1q_and_echo": ("record:rx*", "record:ry*", "record:rz*", "record:r@*", "record:r", "record:global_r*", "echo:*"),
    "idle_move_dephasing": ("idle:*", "move:*", "record:move", "detuning:static"),
    "detuning_heat": ("detuning:heat",),
    "readout_reset": ("readout", "imaging", "record:reset"),
}
"""The five groups of the paper's error budget, by origin. `cz_pauli`: the CZ's channel (heated or not) and a zone
spectator's; `1q_and_echo`: Raman pulses, the echo pulses the compiler inserts included; `idle_move_dephasing`: waits and
moves, and the static detuning of a stretch of them; `detuning_heat`: the dephasing of the quanta moves add; `readout_reset`:
readout flips and loss, the imaging dephasing of atoms near a readout, and the reset."""

ENGINES = ("exact", "sampled")


def group_of(origin: str, groups: dict = GROUPS) -> str:
    """The one group whose patterns match `origin`; raises if none or several do."""
    hit = [g for g, pats in groups.items() if any(fnmatch.fnmatchcase(origin, p) for p in pats)]
    if len(hit) != 1:
        raise ValueError(f"channel origin {origin!r} matches {'no group' if not hit else 'groups ' + ', '.join(hit)} "
                         f"(oraql.testing.ablation.GROUPS); name it in exactly one")
    return hit[0]


def assign(prog: dict, groups: dict = GROUPS) -> dict:
    """{group: number of channels} of a NativeProgram; raises on a channel without an `origin` or one no group (or two) claim."""
    out = {g: 0 for g in groups}
    for o in prog["ops"]:
        for ch in o["noise"]:
            if "origin" not in ch:
                raise ValueError(f"a {ch['kind']} channel of op {o['op_id']} ({o['name']}) has no origin")
            out[group_of(ch["origin"], groups)] += 1
    return out


def without(prog: dict, group: str, groups: dict = GROUPS) -> dict:
    """A copy of `prog` with every channel of `group` removed."""
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        o["noise"] = [ch for ch in o["noise"] if group_of(ch["origin"], groups) != group]
    return p


# ------------------------------------------------------------------ estimates
def _arm_exact(prog, e, rec, params) -> dict:
    r = F.simulate(prog, e["circuit"], "twirled", record=rec, positions=e["positions"], params=params)
    return {P_FAIL_ANY: float(r["logical_error"]), P_FAIL_PER: [float(x) for x in r["logical_error_per_observable"]],
            ACCEPTANCE: float(r["acceptance"])}


def _influence(acc: np.ndarray, wrong: np.ndarray) -> dict:
    """Estimates of one arm and their per-shot influence functions (the delta method's linear terms): P = sum(W) / sum(A)
    has IF (W - P A) / mean(A); acceptance mean(A) has IF A - mean(A)."""
    a = acc.astype(float)
    abar = a.mean()
    w_any = wrong.any(axis=1).astype(float)
    p = w_any.sum() / a.sum() if a.sum() else float("nan")
    per = wrong.sum(axis=0) / a.sum() if a.sum() else np.full(wrong.shape[1], np.nan)
    return dict(p=float(p), per=per.astype(float), acc=float(abar), failures=int(w_any.sum()), accepted=int(a.sum()), if_p=(w_any - p * a) / abar,
                if_per=(wrong.astype(float) - per[None, :] * a[:, None]) / abar, if_acc=a - abar)


def _se(*ifs) -> float:
    """SE of the mean of an influence function (or of a sum of them)."""
    x = np.sum(ifs, axis=0)
    return float(np.sqrt(x.var(ddof=1) / len(x))) if len(x) > 1 else float("nan")


def _arm_sampled(stats: dict) -> dict:
    return {P_FAIL_ANY: stats["p"], P_FAIL_ANY + "_se": _se(stats["if_p"]),
            P_FAIL_PER: [float(x) for x in stats["per"]],
            P_FAIL_PER + "_se": [_se(stats["if_per"][:, j]) for j in range(stats["if_per"].shape[1])],
            ACCEPTANCE: stats["acc"], ACCEPTANCE + "_se": _se(stats["if_acc"]),
            "failures": stats["failures"], "accepted": stats["accepted"]}


def ablate(pt: Point, groups: dict = GROUPS, *, engine: str = "sampled", sampler: str = "stim", salt: str = "ablation",
           prior: str = "arm") -> dict:
    """Error budget of point `pt` (module docstring). `pt` sets the code, rounds, basis, noise scale, options (record
    rebuilds, `class_scale`, ...) and, for the sampled engine, the shots. `sampler`: "stim" or "ppvm" on a loss-free point
    (PPVM's sample_stim); a point with loss always samples with PPVM's GeneralizedTableau."""
    if engine not in ENGINES:
        raise ValueError(f"engine {engine!r}; one of {ENGINES}")
    if prior not in ("arm", "full"):
        raise ValueError(f"prior {prior!r}; 'arm' or 'full'")
    rec, e, prog = build(pt)
    if not pt.loss:
        prog = keep_classes(prog, set(CLASSES) - {"loss"})
    counts = assign(prog, groups)
    arms = {"full": prog, **{g: without(prog, g, groups) for g in groups}}
    out = dict(engine=engine, point=dataclasses.asdict(pt), key=pt.key(), program_ref=program_ref(prog),
               groups={g: list(p) for g, p in groups.items()}, channels=counts,
               estimands=dict(removal_effect=f"1 - {P_FAIL_ANY}(without group) / {P_FAIL_ANY}(full)",
                              delta_p_fail_any_observable=f"{P_FAIL_ANY}(full) - {P_FAIL_ANY}(without group)",
                              delta_acceptance=f"{ACCEPTANCE}(without group) - {ACCEPTANCE}(full)"))
    if engine == "exact":
        params = point_params(pt)
        res = {a: _arm_exact(p, e, rec, params) for a, p in arms.items()}
        full = res["full"]
        removed = {}
        for g in groups:
            r = res[g]
            pf, pg = full[P_FAIL_ANY], r[P_FAIL_ANY]
            removed[g] = dict(r, removal_effect=1 - pg / pf if pf > 0 else float("nan"), delta_p_fail_any_observable=pf - pg,
                              delta_acceptance=r[ACCEPTANCE] - full[ACCEPTANCE])
        total = sum(v["removal_effect"] for v in removed.values())
        for v in removed.values():
            v["share_of_sum"] = v["removal_effect"] / total if total else float("nan")
        return dict(out, full=full, removed=removed, sum_of_removal_effects=total)

    if pt.loss:
        sampler = "ppvm"
    elif sampler not in ("stim", "ppvm"):
        raise ValueError(f"sampler {sampler!r}; 'stim' or 'ppvm'")
    spec = spec_of(pt)
    full_lf = keep_classes(prog, set(CLASSES) - {"loss"})
    stats = {}
    for a, p in arms.items():
        lf = keep_classes(p, set(CLASSES) - {"loss"})
        dec = decoders(pt, spec, e["circuit"], lf if prior == "arm" else full_lf)[""]
        stats[a] = _influence(*dec.shots(raw(sampler, pt, p, lf, salt)))
    f = stats["full"]
    removed, eff_if = {}, {}
    for g in groups:
        s = stats[g]
        r = _arm_sampled(s)
        if f["p"] > 0:
            ratio = s["p"] / f["p"]
            eff_if[g] = -(s["if_p"] - ratio * f["if_p"]) / f["p"]
            r.update(removal_effect=1 - ratio, removal_effect_se=_se(eff_if[g]))
        else:
            eff_if[g] = np.zeros_like(f["if_p"])
            r.update(removal_effect=float("nan"), removal_effect_se=float("nan"))
        r.update(delta_p_fail_any_observable=f["p"] - s["p"], delta_p_fail_any_observable_se=_se(f["if_p"], -s["if_p"]),
                 delta_acceptance=s["acc"] - f["acc"], delta_acceptance_se=_se(s["if_acc"], -f["if_acc"]))
        removed[g] = r
    names = list(groups)
    M = np.vstack([eff_if[g] for g in names])
    cov = np.cov(M) / M.shape[1] if M.shape[1] > 1 else np.full((len(names), len(names)), np.nan)
    total = sum(removed[g]["removal_effect"] for g in names)
    total_if = M.sum(axis=0)
    for g in names:
        share = removed[g]["removal_effect"] / total if total else float("nan")
        removed[g]["share_of_sum"] = share
        removed[g]["share_of_sum_se"] = _se((eff_if[g] - share * total_if) / total) if total else float("nan")
    return dict(out, sampler=sampler, prior=prior, shots=pt.shots, salt=salt, full=_arm_sampled(f), removed=removed,
                removal_effect_covariance=dict(groups=names, matrix=np.atleast_2d(cov).tolist()),
                sum_of_removal_effects=total, sum_of_removal_effects_se=_se(total_if))
