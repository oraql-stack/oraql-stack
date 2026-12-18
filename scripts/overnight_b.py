# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Overnight physics sweeps B1-B7 (the unattended run of 2026-10-14), on the sweep runner (needs PPVM).

Run: python -m scripts.overnight_b B1 [B2 ...] [--scale-shots F]
Each experiment writes design/overnight/<name>.json (rows plus a summary); per-point results are cached in
design/overnight/cache/<name>/, so a rerun only computes missing points.
  B1  rounds 1-10, both bases, verifier on: per-round logical error and acceptance
  B2  sensitivity: one channel class scaled by 0.5 and 2, at 2 and 6 rounds
  B3  timing: move 200/100/50 us, imaging 500/250 us, T2 1 s / 0.1 s
  B4  cat-state variants: every depth-2 CX tree x every verifier pair; distance screen, then simulation
  B5  correlated CZ loss (p_loss_corr) against independent loss, plus the exact loss-only acceptance check
  B6  device profiles rb87_bluvstein2024 and cs133_radnaev2024 (records built here from ph.load(profile))
  B7  erasure decoding of one final data loss against postselection, on the same shots
  B9  feasible AOD passes: cat-variant round-time screen with aod_split, then the memory for the fastest variants
  B10 imaging dephasing of atoms left in an imaged zone (04 section 3) against the default
  B11 confirmation of the best B4 cat variants with fresh seeds and 5x shots
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time

import numpy as np

from oraql.backend.ppvm_env import require_ppvm
from oraql.logical import memory_422 as M
from oraql import paths
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.lab import pipeline as P
from oraql.testing.analysis import untimed
from scripts.sweep import CLASSES, Point, build, keep_classes, main_sampler, run_all

OUT = DESIGN / "overnight"
SHOTS = {"big": 1_000_000, "mid": 200_000, "small": 100_000}


def opts(**kw) -> tuple:
    return tuple(sorted((k, v) for k, v in kw.items()))


def per_round_fit(rows, key=main_sampler):
    """Weighted linear fit of P_L against rounds, and exponential fit of acceptance. Returns slopes with SE."""
    x = np.array([r["rounds"] for r in rows], float)
    s = [key(r) for r in rows]
    y = np.array([q["logical_error"] for q in s])
    se = np.maximum(np.array([q["logical_error_se"] for q in s]), 1e-9)
    w = 1 / se ** 2
    xb = (w * x).sum() / w.sum()
    slope = float((w * (x - xb) * (y - (w * y).sum() / w.sum())).sum() / (w * (x - xb) ** 2).sum())
    slope_se = float(((w * (x - xb) ** 2).sum()) ** -0.5)
    acc = np.array([q["acceptance"] for q in s])
    a = np.polyfit(x, np.log(acc), 1)
    return dict(logical_error_per_round=slope, logical_error_per_round_se=slope_se, acceptance_per_round=float(math.exp(a[0])))


def run(name, pts, workers, summary_fn):
    t0 = time.time()
    rows = run_all(pts, str(OUT / "cache" / name), workers, log=lambda m: print(f"{name} {m}", flush=True))
    summary = summary_fn(rows)
    (OUT / f"{name}.json").write_text(json.dumps(untimed(dict(experiment=name, summary=summary, rows=rows)), indent=1))
    print(f"{name} done in {time.time() - t0:.0f} s: {json.dumps(summary)[:600]}", flush=True)


# ------------------------------------------------------------------ B1
def b1(f):
    pts = []
    for r in range(1, 11):
        for b in "zx":
            pts.append(Point("B1", r, b, True, False, int(SHOTS["big"] * f), samplers=("ppvm", "stim"), bare=True))
            pts.append(Point("B1", r, b, True, True, int(SHOTS["mid"] * f), bare=True))

    def summ(rows):
        out = {}
        for b in "zx":
            for loss in (False, True):
                sel = [r for r in rows if r["basis"] == b and r["loss"] == loss]
                out[f"{b}_loss{loss}"] = per_round_fit(sel)
                out[f"{b}_loss{loss}_bare"] = per_round_fit(sel, key=lambda r: main_sampler({"samplers": r["bare"]}))
        return out
    return pts, summ


# ------------------------------------------------------------------ B2
def b2(f):
    pts = []
    for r in (2, 6):
        pts.append(Point("B2", r, "z", True, False, int(SHOTS["big"] * f), samplers=("ppvm",)))
        pts.append(Point("B2", r, "z", True, True, int(SHOTS["mid"] * f)))
        for cls in CLASSES:
            for fac in (0.5, 2.0):
                loss = cls == "loss"
                pts.append(Point("B2", r, "z", True, loss, int(SHOTS["mid" if loss else "big"] * f), samplers=("ppvm",),
                                 options=opts(class_scale=((cls, fac),))))

    def summ(rows):
        base = {(r["rounds"], r["loss"]): main_sampler(r) for r in rows if not r["options"]}
        out = []
        for r in rows:
            if not r["options"]:
                continue
            (cls, fac), = dict(r["options"])["class_scale"]
            m, b0 = main_sampler(r), base[(r["rounds"], r["loss"])]
            el = lambda k: (math.log(m[k]) - math.log(b0[k])) / math.log(fac) if m[k] > 0 and b0[k] > 0 else float("nan")
            out.append(dict(rounds=r["rounds"], cls=cls, factor=fac, acceptance=m["acceptance"], logical_error=m["logical_error"],
                            logical_error_se=m["logical_error_se"], elasticity_rejection=(math.log(1 - m["acceptance"]) - math.log(1 - b0["acceptance"])) / math.log(fac),
                            elasticity_logical_error=el("logical_error")))
        return out
    return pts, summ


# ------------------------------------------------------------------ B3
def b3(f):
    pts = []
    for mv, im, t2 in itertools.product((200.0, 100.0, 50.0), (500.0, 250.0), (1e6, 1e5)):
        o = opts(durations=(("measure", im), ("move", mv)), t2_us=t2)
        pts.append(Point("B3", 2, "z", True, False, int(SHOTS["big"] * f), samplers=("ppvm",), bare=True, options=o))
        pts.append(Point("B3", 2, "z", True, True, int(SHOTS["mid"] * f), options=o))

    def summ(rows):
        out = []
        for r in rows:
            o = dict(r["options"]); d = dict(o["durations"])
            m = main_sampler(r)
            out.append(dict(move_us=d["move"], imaging_us=d["measure"], t2_us=o["t2_us"], loss=r["loss"], duration_us=r["total_duration_us"],
                            acceptance=m["acceptance"], logical_error=m["logical_error"], logical_error_se=m["logical_error_se"],
                            bare=main_sampler({"samplers": r["bare"]})["logical_error"] if r.get("bare") else None))
        return out
    return pts, summ


# ------------------------------------------------------------------ B4
def cat_variants():
    out = []
    for root in range(4):
        for first in [q for q in range(4) if q != root]:
            rest = [q for q in range(4) if q not in (root, first)]
            for x, y in (rest, rest[::-1]):
                for vp in itertools.combinations(range(4), 2):
                    out.append({"layers": [[[root, first]], [[root, x], [first, y]]], "verify": list(vp)})
    return out


def b4(f):
    screen = []
    for cat in cat_variants():
        d = {b: len(M.undetectable_single_faults(M.memory_circuit(2, b, True, cat))) for b in "zx"}
        screen.append(dict(cat=cat, undetectable_z=d["z"], undetectable_x=d["x"], distance2=d["z"] == 0 and d["x"] == 0))
    (OUT / "B4_screen.json").write_text(json.dumps(screen, indent=1))
    good = [s["cat"] for s in screen if s["distance2"]]
    print(f"B4 screen: {len(good)} of {len(screen)} variants keep circuit distance 2", flush=True)
    pts = []
    for cat in good:
        c = json.loads(json.dumps(cat))
        o = opts(cat=c) if c != M.DEFAULT_CAT else ()
        pts.append(Point("B4", 2, "z", True, False, int(SHOTS["mid"] * f), samplers=("ppvm",), options=o))
        pts.append(Point("B4", 2, "z", True, True, int(SHOTS["small"] * f), options=o))

    def summ(rows):
        out = []
        for r in rows:
            m = main_sampler(r)
            out.append(dict(cat=dict(r["options"]).get("cat", M.DEFAULT_CAT), loss=r["loss"], duration_us=r["total_duration_us"],
                            acceptance=m["acceptance"], logical_error=m["logical_error"], logical_error_se=m["logical_error_se"]))
        return dict(n_variants=len(screen), n_distance2=len(good), rows=out)
    return pts, summ


# ------------------------------------------------------------------ B5
def b5(f):
    pts = []
    for r in (1, 2, 3, 4):
        for corr in (False, True):
            o = opts(corr_loss=True) if corr else ()
            pts.append(Point("B5", r, "z", True, True, int(SHOTS["mid"] * f), options=o))
            pts.append(Point("B5", r, "z", True, True, int(SHOTS["mid"] * f), keep=("loss",), options=o))

    def summ(rows):
        out = []
        for r in rows:
            m = main_sampler(r)
            d = dict(r=r["rounds"], corr_loss=bool(dict(r["options"]).get("corr_loss")), loss_only=r["keep"] is not None,
                     acceptance=m["acceptance"], acceptance_se=m["acceptance_se"], logical_error=m["logical_error"])
            if d["loss_only"]:                   # exact: P(no loss) = prod (1 - p) over single, prod (1 - p0 - 2 p1) over correlated
                pt = Point("B5", r["rounds"], "z", True, True, r["shots"], keep=("loss",), options=tuple(map(tuple, r["options"])))
                _, _, prog = build(pt)
                exact = 1.0
                for o in keep_classes(prog, {"loss"})["ops"]:
                    for ch in o["noise"]:
                        exact *= (1 - ch["p"][0] - 2 * ch["p"][1]) if ch["kind"] == "correlated_loss" else (1 - ch["p"][0])
                d["exact"] = exact
                d["z"] = (m["acceptance"] - exact) / m["acceptance_se"]
            out.append(d)
        return out
    return pts, summ


# ------------------------------------------------------------------ B6
PROFILES = ("rb87_bluvstein2024", "cs133_radnaev2024")


def profile_record(pid) -> str:
    path = OUT / "records" / f"CalibrationRecord_{pid}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rec, _ = T.build_record(phys_hash=ph.doc_hash(ph.to_document(params=pid))[:16], generated_at="2026-10-14T00:00:00Z",
                                params=ph.load(pid))
        path.write_text(json.dumps(json.loads(json.dumps(rec, default=float)), indent=1))
    try:      # relative to the output root, so the point's key and seed do not depend on where the checkout is
        return path.resolve().relative_to(paths.OUT).as_posix()
    except ValueError:
        return str(path)


def b6(f):
    pts = []
    for pid in ("rb87_evered2023",) + PROFILES:
        o = opts(profile=pid, record=profile_record(pid), **({"allow": ("global_readout",)} if pid.startswith("cs133") else {})) \
            if pid != "rb87_evered2023" else ()      # Cs: its mid-circuit readout is outside the envelope (L3-GLOBAL-READOUT)
        for r in (1, 2, 3, 4):
            for v in (True, False):
                pts.append(Point("B6", r, "z", v, False, int(SHOTS["mid"] * f), samplers=("ppvm",), bare=True, options=o))
                pts.append(Point("B6", r, "z", v, True, int(SHOTS["small"] * f), bare=True, options=o))

    def summ(rows):
        out = {}
        for pid in ("rb87_evered2023",) + PROFILES:
            for v in (True, False):
                for loss in (False, True):
                    sel = [r for r in rows if dict(r["options"]).get("profile", "rb87_evered2023") == pid and r["verify"] == v and r["loss"] == loss]
                    fit = per_round_fit(sel)
                    fit["rounds_4"] = {k: main_sampler(sel[-1])[k] for k in ("acceptance", "logical_error", "logical_error_se")}
                    fit["round_time_us"] = (sel[-1]["total_duration_us"] - sel[0]["total_duration_us"]) / 3
                    out[f"{pid}_verify{v}_loss{loss}"] = fit
        return out
    return pts, summ


# ------------------------------------------------------------------ B7
def b7(f):
    pts = [Point("B7", r, b, True, True, int(SHOTS["mid"] * f), options=opts(erasure=True)) for r in (1, 2, 3, 4) for b in "zx"]

    def summ(rows):
        out = []
        for r in rows:
            p, e = r["samplers"]["ppvm_gt_api"], r["samplers"]["ppvm_gt_api_erasure"]
            out.append(dict(rounds=r["rounds"], basis=r["basis"], acceptance_postselect=p["acceptance"], acceptance_erasure=e["acceptance"],
                            logical_error_postselect=p["logical_error"], logical_error_postselect_se=p["logical_error_se"],
                            logical_error_erasure=e["logical_error"], logical_error_erasure_se=e["logical_error_se"],
                            erasures_recovered=e["erasures_recovered"]))
        return out
    return pts, summ


# ------------------------------------------------------------------ B9
def b9(f):
    """Feasible AOD passes (04 section 4): round time of every distance-2 cat variant with aod_split, then the memory
    for the three fastest variants and the default, all with aod_split."""
    from oraql.native import feasibility as FZ
    from oraql.native import record as RCm
    screen = json.loads((OUT / "B4_screen.json").read_text()) if (OUT / "B4_screen.json").exists() else None
    cats = [s_["cat"] for s_ in screen if s_["distance2"]] if screen else [c for c in cat_variants()
                                                                           if not M.undetectable_single_faults(M.memory_circuit(2, "z", True, c))
                                                                           and not M.undetectable_single_faults(M.memory_circuit(2, "x", True, c))]
    timing = []
    for cat in cats:
        e1 = P.memory_422(1, "z", True, RCm.load(), cat=cat, aod_split=True)
        e4 = P.memory_422(4, "z", True, RCm.load(), cat=cat, aod_split=True)
        rep = FZ.aod_report(e1["positions"])
        d1 = P.memory_422(1, "z", True, RCm.load(), cat=cat)
        timing.append(dict(cat=cat, round_us=(e4["native_program"]["total_duration_us"] - e1["native_program"]["total_duration_us"]) / 3,
                           passes_per_round=len(rep), infeasible_unsplit=sum(bool(r["violations"]) for r in FZ.aod_report(d1["positions"]))))
    timing.sort(key=lambda t: (t["round_us"], t["passes_per_round"]))
    (OUT / "B9_screen.json").write_text(json.dumps(timing, indent=1))
    default = next(t for t in timing if t["cat"] == M.DEFAULT_CAT)
    print(f"B9 screen: fastest feasible round {timing[0]['round_us']:.0f} us, default {default['round_us']:.0f} us; "
          f"{sum(t['infeasible_unsplit'] == 0 for t in timing)} variants need no split", flush=True)
    chosen = [t["cat"] for t in timing[:3]] + ([M.DEFAULT_CAT] if M.DEFAULT_CAT not in [t["cat"] for t in timing[:3]] else [])
    pts = []
    for cat in chosen:
        base = dict(aod_split=True) | ({} if cat == M.DEFAULT_CAT else {"cat": cat})
        for r in (1, 2, 3, 4):
            pts.append(Point("B9", r, "z", True, False, int(SHOTS["mid"] * f), samplers=("ppvm",), bare=True, options=opts(**base)))
            pts.append(Point("B9", r, "z", True, True, int(SHOTS["small"] * f), options=opts(**base)))

    def summ(rows):
        out = []
        for cat in chosen:
            for loss in (False, True):
                sel = [r for r in rows if dict(r["options"]).get("cat", M.DEFAULT_CAT) == cat and r["loss"] == loss]
                fit = per_round_fit(sel)
                fit.update(cat=cat, loss=loss, round_us=next(t["round_us"] for t in timing if t["cat"] == cat),
                           rounds_4={k: main_sampler(sel[-1])[k] for k in ("acceptance", "logical_error", "logical_error_se")})
                out.append(fit)
        return dict(screen_best=timing[:5], default=default, rows=out)
    return pts, summ


# ------------------------------------------------------------------ B10
def b10(f):
    """Imaging dephasing of spectators (04 section 3; compile_program(imaging_dephasing=True)) against the default."""
    pts = []
    for img in (False, True):
        o = opts(imaging_dephasing=True) if img else ()
        for r in (1, 2, 3, 4):
            pts.append(Point("B10", r, "z", True, False, int(SHOTS["big"] * f), samplers=("ppvm",), options=o))
            pts.append(Point("B10", r, "z", True, True, int(SHOTS["mid"] * f), options=o))

    def summ(rows):
        out = []
        for img in (False, True):
            for loss in (False, True):
                sel = [r for r in rows if bool(dict(r["options"]).get("imaging_dephasing")) == img and r["loss"] == loss]
                fit = per_round_fit(sel)
                fit.update(imaging_dephasing=img, loss=loss)
                out.append(fit)
        return out
    return pts, summ


# ------------------------------------------------------------------ B11
def b11(f):
    """Confirmation of B4 with fresh seeds and more shots (the best of 96 noisy estimates is biased low): the three best
    variants by loss-free P_L, the three best by acceptance with loss, and the default, at 2 rounds in both bases."""
    rows4 = json.loads((OUT / "B4.json").read_text())["summary"]["rows"]
    by_pl = [r["cat"] for r in sorted([r for r in rows4 if not r["loss"]], key=lambda r: r["logical_error"])[:3]]
    by_acc = [r["cat"] for r in sorted([r for r in rows4 if r["loss"]], key=lambda r: -r["acceptance"])[:3]]
    chosen = []
    for c in [M.DEFAULT_CAT] + by_pl + by_acc:
        if c not in chosen:
            chosen.append(c)
    pts = []
    for cat in chosen:
        o = () if cat == M.DEFAULT_CAT else opts(cat=cat)
        for b in "zx":
            pts.append(Point("B11", 2, b, True, False, int(SHOTS["big"] * f), samplers=("ppvm",), options=o))
            pts.append(Point("B11", 2, b, True, True, int(SHOTS["big"] * f // 2), options=o))

    def summ(rows):
        out = []
        for r in rows:
            m = main_sampler(r)
            cat = dict(r["options"]).get("cat", M.DEFAULT_CAT)
            out.append(dict(cat=cat, basis=r["basis"], loss=r["loss"], chosen_by="default" if cat == M.DEFAULT_CAT else
                            ("P_L" if cat in by_pl else "acceptance"), acceptance=m["acceptance"], acceptance_se=m["acceptance_se"],
                            logical_error=m["logical_error"], logical_error_se=m["logical_error_se"]))
        return out
    return pts, summ


EXPERIMENTS = {"B1": b1, "B2": b2, "B3": b3, "B4": b4, "B5": b5, "B6": b6, "B7": b7, "B9": b9, "B10": b10, "B11": b11}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=sorted(EXPERIMENTS))
    ap.add_argument("--scale-shots", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None, help="output directory (default design/overnight)")
    a = ap.parse_args(argv)
    require_ppvm()
    global OUT
    if a.out:
        import pathlib
        OUT = pathlib.Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        pts, summ = EXPERIMENTS[name](a.scale_shots)
        run(name, pts, a.workers, summ)
    return 0


if __name__ == "__main__":
    sys.exit(main())
