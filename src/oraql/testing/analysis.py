# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Fits and scores shared by the studies: weighted linear fits, log-log slopes, PPVM-against-Stim z-scores."""
from __future__ import annotations

import math

import numpy as np


def main_sampler(row: dict) -> dict:
    """The result a row reports: PPVM with loss, else PPVM loss-free, else the first sampler."""
    s = row["samplers"]
    return s.get("ppvm_gt_api") or s.get("ppvm_sample_stim") or next(iter(s.values()))


def z_score(a: dict, b: dict, key: str) -> float:
    """(a - b) / combined SE, with the SEs from the `<key>_se` fields."""
    se = math.hypot(a[f"{key}_se"], b[f"{key}_se"])
    return (a[key] - b[key]) / se if se > 0 else 0.0


def fit(xs, ys, ses) -> tuple[float, float]:
    """Weighted linear fit; returns slope and its standard error."""
    w = 1 / np.maximum(np.asarray(ses), 1e-12) ** 2
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    xb = (w * x).sum() / w.sum()
    slope = float((w * (x - xb) * (y - (w * y).sum() / w.sum())).sum() / (w * (x - xb) ** 2).sum())
    return slope, float(((w * (x - xb) ** 2).sum()) ** -0.5)


def loglog_slope(xs, ps, events) -> tuple[float, float]:
    """Slope of log p against log x and its SE, weighted by sqrt(events) (the SE of log p is 1/sqrt(events))."""
    f, cov = np.polyfit(np.log(xs), np.log(ps), 1, w=np.sqrt(events), cov="unscaled")
    return float(f[0]), float(math.sqrt(cov[0, 0]))


def untimed(obj):
    """Drop wall-clock `seconds` fields, for rows from caches written before results stopped storing them (seeds are fixed
    per point, so everything else repeats exactly)."""
    if isinstance(obj, dict):
        return {k: untimed(v) for k, v in obj.items() if k != "seconds"}
    if isinstance(obj, list):
        return [untimed(v) for v in obj]
    return obj


# ------------------------------------------------------------------ generic summary of a memory study
def metrics(res: dict) -> dict:
    """The decoded logical error and the acceptance of one sampler result, for any decoder: postselection decoders
    report `accepted` (P_L among accepted shots); correcting decoders report P_L over all shots and the postselection
    on all detectors alongside (`postselect_*`)."""
    if "accepted" in res:
        return dict(p=res["logical_error"], se=res["logical_error_se"], errors=res["logical_errors"], n=res["accepted"],
                    acc=res["acceptance"], acc_se=res["acceptance_se"], shots=res["shots"],
                    ps=res["logical_error"], ps_errors=res["logical_errors"], ps_n=res["accepted"])
    n, a = res["shots"], res["postselect_acceptance"]
    return dict(p=res["logical_error"], se=res["logical_error_se"], errors=res["logical_errors"], n=n,
                acc=a, acc_se=math.sqrt(a * (1 - a) / n), shots=n,
                ps=res["postselect_logical_error"], ps_errors=res["postselect_logical_errors"], ps_n=res["postselect_accepted"])


def variant_of(row: dict, key: str | None):
    """The variant of a results row: a Point field (e.g. "verify"), an option ("opt:flags"), or None."""
    if not key:
        return None
    if key.startswith("opt:"):
        return dict(map(tuple, row["options"])).get(key[4:])
    return row[key]


def bare_error(row: dict, k: int) -> float | None:
    """P_L of the bare baseline: the first bit flipped (k = 1), or any of the first k bits."""
    if not isinstance(row.get("bare"), dict):
        return None
    b = main_sampler({"samplers": row["bare"]})
    return b["logical_error_per_observable"][0] if k == 1 else b["logical_error"]


def family_wise_bound(n: int, family_wise: float) -> float:
    """|z| bound for n two-sided comparisons that all pass by chance with probability 1 - family_wise (Sidak): one
    comparison exceeds it with probability 1 - (1 - family_wise)^(1/n). A fixed bound would fail more often the more
    comparisons a study makes: 3.0 over 64 fails by chance once in six runs."""
    from statistics import NormalDist
    p = 1 - (1 - family_wise) ** (1 / max(n, 1))
    return NormalDist().inv_cdf(1 - p / 2)


def summarize(rows: list[dict], shots: int, *, rounds_exp: str, noise_exp: str, variant_key: str | None, k: int,
              family_wise: float, loss_shots: int, decoder: str) -> dict:
    """Summary of a memory study, the same shape for every code:
      checks     PPVM sample_stim against Stim on every loss-free row: z of the decoded P_L and of the acceptance; each
                 passes below `z_bound`, set so that all of them pass by chance with probability 1 - `family_wise`
      per_round  [{basis, variant, loss, logical_error_per_round (+ _se), acceptance_per_round, loss_unaware_per_round,
                  bare_per_round}], weighted linear fits over the rounds experiment
      slopes     [{variant, metric "decoded" or "postselect", slope, se, points}]: log P_L against log noise scale over
                  the Stim high-statistics rows of the noise experiment (needs more than two scales with errors)
    `variant` is the row's variant (`variant_of`), or None for a single variant."""
    var = lambda r: variant_of(r, variant_key)
    variants = sorted({var(r) for r in rows}, key=lambda v: (v is None, not v if isinstance(v, bool) else v))
    checks = []
    for r in rows:
        s = r["samplers"]
        if "stim" in s:
            a, b = metrics(s["ppvm_sample_stim"]), metrics(s["stim"])
            for q, key, se in (("logical_error", "p", "se"), ("acceptance", "acc", "acc_se")):
                d = math.hypot(a[se], b[se])
                z = (a[key] - b[key]) / d if d > 0 else 0.0
                checks.append(dict(experiment=r["experiment"], rounds=r["rounds"], basis=r["basis"], variant=var(r),
                                   noise_scale=r["noise_scale"], classes=r["classes"], quantity=q, ppvm=a[key], stim=b[key],
                                   z=z))
    zb = family_wise_bound(len(checks), family_wise)
    for c in checks:
        c["passed"] = abs(c["z"]) < zb
    per_round = []
    for basis in "zx":
        for v in variants:
            for loss in (False, True):
                sel = sorted([r for r in rows if r["experiment"] == rounds_exp and r["basis"] == basis and var(r) == v
                              and r["loss"] == loss and r["keep"] is None], key=lambda r: r["rounds"])
                if len(sel) < 2:
                    continue
                x = [r["rounds"] for r in sel]
                m = [metrics(main_sampler(r)) for r in sel]
                slope, se = fit(x, [q["p"] for q in m], [q["se"] for q in m])
                d = dict(basis=basis, variant=v, loss=loss, logical_error_per_round=slope, logical_error_per_round_se=se,
                         acceptance_per_round=float(math.exp(np.polyfit(x, np.log([q["acc"] for q in m]), 1)[0])))
                if loss and "logical_error_loss_unaware" in main_sampler(sel[0]):
                    d["loss_unaware_per_round"], _ = fit(x, [main_sampler(r)["logical_error_loss_unaware"] for r in sel],
                                                         [main_sampler(r)["logical_error_loss_unaware_se"] for r in sel])
                bare = [bare_error(r, k) for r in sel]
                if not loss and all(b is not None for b in bare):
                    d["bare_per_round"], _ = fit(x, bare, [max(math.sqrt(b * (1 - b) / shots), 1e-9) for b in bare])
                per_round.append(d)
    slopes = []
    for v in variants:
        hs = sorted([(r["noise_scale"], metrics(r["samplers"]["stim_high_stat"])) for r in rows
                     if r["experiment"] == noise_exp and var(r) == v and "stim_high_stat" in r["samplers"]], key=lambda t: t[0])
        for metric, p, ev in (("decoded", "p", "errors"), ("postselect", "ps", "ps_errors")):
            if metric == "decoded" and decoder == "postselect":
                continue
            pts = [(x, q) for x, q in hs if q[ev] > 0]
            if len(pts) > 2:
                slope, se = loglog_slope([x for x, _ in pts], [q[p] for _, q in pts], [q[ev] for _, q in pts])
                slopes.append(dict(variant=v, metric=metric, slope=slope, se=se, points=len(pts)))
    return dict(shots=shots, loss_shots=loss_shots, decoder=decoder, variant_key=variant_key, rows=rows, checks=checks, z_bound=zb, family_wise=family_wise,
                per_round=per_round, slopes=slopes)


def find(items: list[dict], **kw) -> dict | None:
    """The first entry of `per_round` or `slopes` whose fields match."""
    return next((d for d in items if all(d.get(k) == v for k, v in kw.items())), None)
