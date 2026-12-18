# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Analysis of experiment results: per-decoder statistics, comparisons with significance, scaling fits and plots.

Works on sinter statistics (a job's stats.csv). A task decoded by several decoders becomes one sinter.TaskStats per
decoder here (counts from custom_counts), so sinter's own fitting and plotting apply to each decoder separately.
"""
from __future__ import annotations

import io
import math

import numpy as np
import sinter

from oraql.lab.experiment import summarize
from oraql.logical import registry as R


def decoder_stats(stats) -> list:
    """One sinter.TaskStats per task and decoder; the decoder name is added to the metadata as "decoder"."""
    out = []
    for s in stats:
        names = s.json_metadata.get("decoders") or ["default"]
        cc = s.custom_counts or {}
        for i, name in enumerate(names):
            if f"errors:{name}" in cc or f"discards:{name}" in cc:
                e, d = cc.get(f"errors:{name}", 0), cc.get(f"discards:{name}", 0)
            elif i == 0:
                e, d = s.errors, s.discards
            else:
                continue
            out.append(sinter.TaskStats(strong_id=f"{s.strong_id}:{name}", decoder=name,
                                        json_metadata=dict(s.json_metadata, decoder=name), shots=s.shots, errors=e,
                                        discards=d, seconds=s.seconds))
    return out


def select(rows: list[dict], where: dict) -> dict:
    """The one row matching every key of `where` (e.g. {"label": ..., "decoder": ..., "rounds": 2})."""
    hits = [r for r in rows if all(r.get(k) == v for k, v in where.items())]
    if len(hits) != 1:
        keys = sorted({k for r in rows for k in ("label", "decoder", "rounds", "basis")})
        raise ValueError(f"{where} matches {len(hits)} rows, not one; narrow it with {keys}")
    return hits[0]


def compare(stats, a: dict, b: dict, sigma: float = 3.0) -> dict:
    """Difference of logical error and acceptance between two result rows, with z-scores (independent binomial
    errors; for two decoders on the same samples the difference is correlated and this z is conservative)."""
    rows = summarize(stats)
    ra, rb = select(rows, a), select(rows, b)

    def diff(k):                                    # None when either row has no value (no kept shots)
        return None if ra[k] is None or rb[k] is None else ra[k] - rb[k]

    def z(k):
        d = diff(k)
        se = math.hypot(ra[k + "_se"], rb[k + "_se"]) if d is not None else 0.0
        return d / se if se > 0 else None

    zl, za = z("logical_error"), z("acceptance")
    return dict(a=ra, b=rb, logical_error_diff=diff("logical_error"), logical_error_z=zl,
                acceptance_diff=diff("acceptance"), acceptance_z=za,
                significant=any(v is not None and abs(v) >= sigma for v in (zl, za)), sigma=sigma,
                same_samples=ra["label"] == rb["label"] and ra["rounds"] == rb["rounds"] and ra["basis"] == rb["basis"]
                and ra["decoder"] != rb["decoder"])


GROUP = ("label", "decoder", "basis", "distance", "rounds")     # a fit's group: these fields, except its x
X_AXES = ("rounds", "scale", "distance")


def _without(label: str, x: str) -> str:
    """The label without its `x=` part (an axis over x puts it there), so the values of x share one group."""
    parts = [p for p in label.split(", ") if not p.startswith(f"{x}=")]
    return ", ".join(parts) or "default"


def fit_scaling(stats, x: str = "rounds") -> list[dict]:
    """Per group (label without its x part, decoder, basis, distance, rounds; all but x):
      x = "rounds":   weighted linear fit P_L = a + eps * rounds; eps (error per round) with its standard error.
      x = "scale":    log-log slope of P_L against the noise scale (the fault order), sinter.fit_line_slope with a
                      likelihood-ratio interval.
      x = "distance": weighted fit ln P_L = c + b d at fixed rounds; lambda = exp(-2 b) is the suppression factor from
                      d to d + 2 (Lambda), with its SE. It assumes exponential suppression across the sampled distances,
                      at a fixed number of rounds."""
    if x not in X_AXES:
        raise ValueError(f"x must be one of {X_AXES}, not {x!r}")
    rows = summarize(stats)
    keys = [k for k in GROUP if k != x]
    groups: dict = {}
    for r in rows:
        if r[x] is None:
            raise ValueError(f"row {r['label']!r} ({r['code']}) has no {x}: only code families have a distance")
        groups.setdefault(tuple(_without(r[k], x) if k == "label" else r[k] for k in keys), []).append(r)
    out = []
    for key, g in sorted(groups.items(), key=lambda kv: tuple(str(v) for v in kv[0])):
        # a point with no logical errors still bounds P_L (about 1/kept): floor its binomial SE at one event
        pts = sorted((r[x], r["logical_error"], _se_floor(r)) for r in g if r["logical_error"] is not None)
        res = dict(zip(keys, key), x=x, points=len(pts))
        xs = {p[0] for p in pts}
        if len(xs) < 2:
            res["error"] = f"needs at least two distinct values of {x}"
        elif x == "rounds":
            xs, ys, se = (np.array(c, float) for c in zip(*pts))
            (a, eps), cov = _wls(xs, ys, se)
            res.update(error_per_round=float(eps), error_per_round_se=float(math.sqrt(cov[1, 1])), intercept=float(a))
        elif x == "scale":
            ok = [(px, py) for px, py, _ in pts if py > 0]
            if len(ok) < 2:
                res["error"] = "needs at least two points with logical errors"
            else:
                f = sinter.fit_line_slope(xs=[math.log(p[0]) for p in ok], ys=[math.log(p[1]) for p in ok],
                                          max_extra_squared_error=1)
                res.update(slope=f.best, slope_low=f.low, slope_high=f.high)
        else:
            xs, ys, se = (np.array(c, float) for c in zip(*pts))
            pl = np.maximum(ys, se)                        # a zero-error point counts at its one-event floor
            (c, b), cov = _wls(xs, np.log(pl), se / pl)
            lam, lam_se = math.exp(-2 * b), 2 * math.exp(-2 * b) * math.sqrt(cov[1, 1])
            res.update({"log_slope": float(b), "log_slope_se": float(math.sqrt(cov[1, 1])), "lambda": lam,
                        "lambda_se": lam_se, "distances": sorted(int(v) for v in xs)})
        out.append(res)
    return out


def _wls(xs, ys, se):
    """Weighted least squares of y = c0 + c1 x: coefficients and their covariance."""
    w = 1 / se ** 2
    A = np.vstack([np.ones_like(xs), xs]).T
    cov = np.linalg.pinv(A.T @ (A * w[:, None]))
    return cov @ (A.T @ (w * ys)), cov


def _se_floor(r: dict) -> float:
    kept = r["shots"] - r["discards"]
    p = max(r["logical_error"], 1 / kept) if kept else 1.0
    return math.sqrt(p * (1 - p) / kept) if kept else 1.0


def plot_png(stats, x: str = "rounds", title: str = "") -> bytes:
    """PNG with the logical error and the discard rate against `x`, one curve per label and decoder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = decoder_stats(stats)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    group = lambda s: f"{s.json_metadata['label']} / {s.json_metadata['decoder']}"
    xf = lambda s: R.distance_of(s.json_metadata["code"], s.json_metadata["code_options"]) if x == "distance" else s.json_metadata[x]
    sinter.plot_error_rate(ax=ax[0], stats=ds, x_func=xf, group_func=group)
    sinter.plot_discard_rate(ax=ax[1], stats=ds, x_func=xf, group_func=group)
    for a, name in zip(ax, ("logical error (kept shots)", "discard rate")):
        a.set_xlabel(x)
        a.set_title(f"{title} {name}".strip())
        a.grid(True, alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()
