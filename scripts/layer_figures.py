# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The charts of the visualizer's layer pages as result documents (oraql.lab.views), built by scripts.export_viz_data from
the layer data it exports: L2 (CZ pulse, Pauli
channel, error budget), L5 (measured logical error per code, with the basis, loss, variant and bare-baseline filters as
Vega-Lite inputs) and the backend (sampled against exact, what the twirl leaves out). Each document goes inside its layer
file as `doc` and to results/layer_<id>.json, so the same figures open in the Results catalogue and in scripts.figure.
They reshape the layer data only.
"""
import json
import re

import altair as alt

from oraql.lab import views as V
from oraql.paths import ROOT

LOG_AXIS = alt.Axis(format="~g", tickCount=5)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# The stored files each layer page is computed from. A layer file itself cannot be the source: its simulated numbers (L2's
# budget) end in different last digits on macOS and Linux, and a hash of them would differ where the numbers agree.
LAYER_SOURCES = {
    "l2": ["packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json"],
    "l5": ["design/memory_422.json", "design/memory_bs.json", "design/memory_513.json"],
    "b": ["design/examples/ghz_native_program.json", "design/ghz_comparison.json", "design/full_dm/memory_422.json"],
}


def _sources(layer: str) -> list[dict]:
    return [V.source(f, json.loads((ROOT / f).read_text())) for f in LAYER_SOURCES[layer]]


def l2_doc(d: dict) -> dict:
    t, pulse = 0.0, []
    for s in d["cz_segments"]:
        a = t
        t += s["duration_us"]
        pulse += [{"t_us": a, "phase_rad": s["phase_rad"], "delta_rad_us": s["delta_rad_us"]},
                  {"t_us": t, "phase_rad": s["phase_rad"], "delta_rad_us": s["delta_rad_us"]}]
    kind = lambda p: "Y" if "Y" in p else "X" if "X" in p else "Z"
    pauli = [{"pauli": p, "probability": x, "kind": kind(p)} for p, x in zip(d["pauli2_order"], d["cz_pauli2"])]
    budget = sorted(({"source": k, "error": v["error"]} for k, v in d["cz_budget"]["sources"].items()), key=lambda r: -r["error"])
    line = alt.Chart().transform_fold(["phase_rad", "delta_rad_us"], as_=["quantity", "value"]).mark_line(strokeWidth=2).encode(
        x=alt.X("t_us:Q", title="time (µs)"), y=alt.Y("value:Q", title="phase (rad) / Δ (rad/µs)"), color=alt.Color("quantity:N", title=None),
        strokeDash=alt.StrokeDash("quantity:N", title=None))
    bars = V.bars("pauli", "probability", logy=True, sort=d["pauli2_order"], xtitle="two-qubit Pauli (PPVM order)")
    bars = bars.encode(color=alt.Color("kind:N", scale=alt.Scale(domain=["X", "Y", "Z"], range=["#E69F00", "#CC79A7", "#56B4E9"]), title="contains"))
    bud = alt.Chart().mark_bar().encode(y=alt.Y("source:N", sort="-x", title=None),
                                        x=alt.X("error:Q", title="average gate error removed by switching the source off"),
                                        tooltip=["source:N", "error:Q"])
    return V.document("layer_l2", "L2: the CZ gate", "Where does the CZ gate's error come from?", "python -m scripts.export_viz_data (L2)",
                      _sources("l2"),
                      [V.table("pulse", pulse, units={"t_us": "us", "phase_rad": "rad", "delta_rad_us": "rad/us"}),
                       V.table("pauli2", pauli, descriptions={"probability": "twirled CZ, conditional on survival"}),
                       V.table("budget", budget, descriptions={"error": "average gate error removed by switching the source off"})],
                      [V.figure("pulse", f"CZ pulse ({d['meta']['cz_protocol']}): laser phase and detuning", "pulse", line),
                       V.figure("pauli2", "CZ Pauli channel after the twirl (15 entries)", "pauli2", bars),
                       V.figure("budget", "Error budget of the CZ", "budget", bud)],
                      [f"Total 1 − F_avg = {d['cz_budget']['total']['error']:.4g}; sources interact, so the bars need not add up."])


def l5_doc(d: dict) -> dict:
    points, bare, figs = [], [], []
    for code, st in d["studies"].items():
        max_r = max(r["rounds"] for r in st["rows"])
        for r in st["rows"]:
            points.append({"code": code, "rounds": r["rounds"], "basis": r["basis"], "loss": r["loss"], "noise_scale": r["noise_scale"],
                           "variant": "none" if r["variant"] is None else str(r["variant"]), "p": r["p"], "p_se": r["se"],
                           "acceptance": r["acceptance"], "shots": r["shots"]})
            if (r.get("bare") or 0) > 0 and r["rounds"] == max_r:
                bare.append({"code": code, "basis": r["basis"], "loss": r["loss"], "noise_scale": r["noise_scale"], "bare": r["bare"]})
    for code, st in d["studies"].items():
        variants = [str(v) for v, _ in st["study"]["variants"] if v is not None]
        params = [alt.param(name="basis", value="z", bind=alt.binding_select(options=["z", "x"], name="basis ")),
                  alt.param(name="loss", value=False, bind=alt.binding_select(options=[False, True], labels=["without atom loss", "with atom loss"], name="")),
                  alt.param(name="bare_baseline", value=True, bind=alt.binding_checkbox(name="bare baseline "))]
        flt = f"datum.code == '{code}' && datum.basis == basis && datum.loss == loss && datum.p > 0"
        if variants:
            params.append(alt.param(name="variant", value="any", bind=alt.binding_select(
                options=["any", *variants], name=f"{st['study']['variant_header'] or 'variant'} ")))
            flt += " && (variant == 'any' || datum.variant == variant)"
        noise = alt.Chart().transform_filter(flt).transform_calculate(lo="max(datum.p - datum.p_se, datum.p / 3)", hi="datum.p + datum.p_se")
        x = alt.X("noise_scale:Q", scale=alt.Scale(type="log"), axis=LOG_AXIS, title="noise scale (1 = the profile's value)")
        y = alt.Y("p:Q", scale=alt.Scale(type="log"), axis=LOG_AXIS, title="logical error per run")
        by_noise = alt.layer(noise.mark_rule(opacity=0.6).encode(x=x, y=alt.Y("lo:Q", title="logical error per run"), y2="hi:Q", color="rounds:N"),
                             noise.mark_line().encode(x=x, y=y, color=alt.Color("rounds:N", title="rounds"), detail="variant:N"),
                             noise.mark_point(filled=True).encode(x=x, y=y, color="rounds:N", tooltip=["rounds:Q", "noise_scale:Q", "variant:N", "p:Q", "p_se:Q", "acceptance:Q"]),
                             alt.Chart(alt.Data(name="bare")).transform_filter(f"bare_baseline && datum.code == '{code}' && datum.basis == basis && datum.loss == loss")
                             .mark_point(shape="triangle", color="black", size=60).encode(x=x, y=alt.Y("bare:Q"), tooltip=["noise_scale:Q", "bare:Q"]))
        at1 = noise.transform_filter("datum.noise_scale == 1")
        xr = alt.X("rounds:Q", title="syndrome rounds", axis=alt.Axis(format="d", tickMinStep=1))
        by_rounds = alt.layer(at1.mark_rule(opacity=0.6).encode(x=xr, y=alt.Y("lo:Q"), y2="hi:Q"),
                              at1.mark_line().encode(x=xr, y=y, detail="variant:N"), at1.mark_point(filled=True).encode(x=xr, y=y, tooltip=["rounds:Q", "variant:N", "p:Q"]))
        chart = alt.hconcat(by_noise, by_rounds, data=alt.Data(name="points")).add_params(*params)
        figs.append(V.figure(f"measured_{code}", f"{st['code']['name']}: logical error against noise and rounds", "points", chart))
    return V.document("layer_l5", "L5: memory experiments", "How does the logical error of each code scale with noise and rounds?",
                      "python -m scripts.export_viz_data (L5, from design/memory_*.json)", _sources("l5"),
                      [V.table("points", points, descriptions={"p": "logical error per run (main sampler)", "variant": "the study's variant (verifier, flags, ...)"}),
                       V.table("bare", bare, descriptions={"bare": "bare-qubit baseline at the longest run (no encoding)"})], figs,
                      ["Filters (basis, loss, variant, bare baseline) are inputs under each figure; exports use their defaults."])


def b_doc(d: dict) -> dict:
    ghz = [{**r, "row": f"{r['sampler']} · {r['observable'][:14]}{' · loss' if r['loss'] else ''} · ×{r['noise_scale']}"} for r in d["ghz"]["rows"]]
    shifts = [{**r, "verifier": "on" if r["verify"] else "off"} for r in d["full_dm"]["shifts"] if not r["mode"].startswith("ground_")]
    ground = [{**r, "scale": float(r["mode"][7:])} for r in d["full_dm"]["shifts"] if r["mode"].startswith("ground_")]
    band = alt.Chart().transform_aggregate(n="count()").transform_calculate(lo="-3", hi="3").mark_rect(color="#000000", opacity=0.06).encode(
        x=alt.X("lo:Q", title="(sampled − exact) / standard error", scale=alt.Scale(domain=[-4, 4])), x2="hi:Q")
    sig = alt.layer(band, alt.Chart().mark_point(filled=True, size=50).encode(
        x="n_sigma:Q", y=alt.Y("row:N", sort=None, title=None), color=alt.Color("passed:N", scale=alt.Scale(domain=[True, False], range=["#0072B2", "#D55E00"])),
        tooltip=["row:N", "sampled:Q", "std_error:Q", "exact:Q", "exact_backend:N", "n_sigma:Q"]))
    one = alt.Chart().mark_rule(color="#999999").encode(y=alt.datum(1))
    shift = alt.layer(one, alt.Chart().mark_point(filled=True, size=60).encode(
        x=alt.X("rounds:O", title="syndrome rounds"), y=alt.Y("ratio_logical_error:Q", title="logical error: untwirled / twirled", scale=alt.Scale(zero=False)),
        color="mode:N", shape="verifier:N", tooltip=["mode:N", "basis:N", "verifier:N", "ratio_logical_error:Q", "flagged:N"]))
    figs = [V.figure("ghz", f"Sampled against exact (GHZ-4, {d['ghz']['shots']:,} shots per row)", "ghz", sig),
            V.figure("shifts", "What the Pauli twirl leaves out ([[4,2,2]], exact density matrix)", "shifts", shift)]
    tables = [V.table("ghz", ghz), V.table("shifts", shifts)]
    if ground:
        tables.append(V.table("ground", ground))
        figs.append(V.figure("ground", "Ground-state detuning: untwirled over twirled logical error", "ground", alt.layer(one, alt.Chart().mark_point(filled=True).encode(
            x=alt.X("scale:Q", scale=alt.Scale(type="log"), axis=LOG_AXIS, title="ground-state detuning scale (1 = the assumed value, unechoed)"),
            y=alt.Y("ratio_logical_error:Q", scale=alt.Scale(type="log"), axis=LOG_AXIS, title="logical error: untwirled / twirled"),
            color="rounds:N", tooltip=["mode:N", "rounds:Q", "basis:N", "ratio_logical_error:Q"]))))
    return V.document("layer_b", "Backend: lowering and checks", "Does PPVM sample what the exact methods compute, and what does the twirl leave out?",
                      "python -m scripts.export_viz_data (Backend, from design/ghz_comparison.json and design/full_dm/memory_422.json)",
                      _sources("b"), tables, figs,
                      [f"Exact density-matrix runs ({d['full_dm']['profile']}, {d['full_dm']['draws']} draws); PPVM against the exact twirled model: "
                       f"max |z| {d['full_dm']['ppvm_comparison']['max_abs_z']:.3g} over {d['full_dm']['ppvm_comparison']['comparisons']} comparisons."])


DOCS = {"l2": l2_doc, "l5": l5_doc, "b": b_doc}
