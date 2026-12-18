# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Result documents of the files the scripts write under design/ (oraql.lab.views; docs/research.md, "Figures and tables
for papers").

Each adapter reads one result file (or two) and reshapes it into tables and Vega-Lite figures: it renames, splits and
flattens, and computes nothing new, so every number in a document is a number in the source file. `RESULTS` maps a
document id to (topic, adapter). Used by scripts.export_viz_data (the visualizer's data) and scripts.figure (paper output).

Run: python -m scripts.result_views [id ...]     (prints the tables and figures of each document)
"""
import json
import sys

from oraql.contracts import estimands as E
from oraql.contracts.estimands import P_FAIL_ANY
from oraql.lab import views as V
from oraql.paths import DESIGN

NAMES = {"css_4_2_2": "[[4,2,2]]", "five_qubit": "[[5,1,3]]", "bacon_shor": "[[16,1,4]] Bacon–Shor", "repetition": "repetition"}
STATUS = {"q": "in the qubit", "k": "leaked", "l": "lost", "r": "in |r>"}


def load(name: str) -> tuple[dict, dict]:
    """(contents, ResultSource) of design/<name>.json."""
    d = json.loads((DESIGN / f"{name}.json").read_text())
    return d, V.source(f"design/{name}.json", d)


def split_label(rows: list[dict], *names: str) -> list[dict]:
    """Rows with the parts of `label` ("bacon_shor/as_loss/before") as columns `names`."""
    return [{**dict(zip(names, r["label"].split("/"))), **r} for r in rows]


def summary_table(name: str, rows: list[dict], first: tuple = ()) -> dict:
    rows = V.summary_rows(rows)
    cols = list(first) + [c for c in V.SUMMARY_COLUMNS if c in rows[0] and c not in first]
    return V.table(name, rows, columns=cols, descriptions=V.SUMMARY_DESCRIPTIONS)


# ------------------------------------------------------------------------------------------------------- the studies
def leakage() -> dict:
    d, src = load("leakage")
    t = summary_table("points", split_label(d["rows"], "pulse", "leakage"), ("pulse", "leakage"))
    figs = [V.figure("logical_error", "Logical error against rounds", "points",
                     V.lines("rounds", "logical_error", color="pulse", dash="leakage", facet="decoder", ytitle=V.P_FAIL_TITLE,
                             logy=True, xint=True)),
            V.figure("acceptance", "Acceptance against rounds", "points",
                     V.lines("rounds", "acceptance", color="pulse", dash="leakage", facet="decoder", xint=True))]
    return V.document("leakage", "Leakage across gates: [[4,2,2]] memory",
                      "Does tracking leaked atoms (dark until a reset, read as a bit) change the logical error of the [[4,2,2]] "
                      "memory, compared with counting leakage as loss?",
                      "python -m scripts.leakage_study", [src], [t], figs,
                      [f"Level full (PPVM) with loss, profile rb87_evered2023, {d['shots_per_point']:,} shots per point; ± one "
                       "standard error.", "Report: design/leakage.md; model: docs/leakage.md."])


def leakage_spike() -> dict:
    d, src = load("leakage_spike")
    q1 = d["q1"]
    t1 = summary_table("q1_points", split_label(q1["rows"], "code_", "leakage"), ("leakage",))
    ratio, slopes = [], []
    for c, a in q1["analysis"].items():
        for i, s in enumerate(a["scales"]):
            ratio.append({"code": c, "decoder": a["decoder"], "scale": s, "ratio": a["ratio"][i], "z": a["z"][i],
                          "excess": a["excess"][i], "excess_se": a["excess_se"][i]})
        for mode in ("track", "as_loss", "excess"):
            f = a[f"slope_{mode}"]
            slopes.append({"code": c, "of": mode, "slope": f.get("slope"), "slope_se": f.get("slope_se"), "points": f.get("points"),
                           "note": f.get("error")})
    q2 = [{"profile": r["profile"], "pulse": r["pulse"], "default": r["default"], "a_starts": r["case"],
           "b_x": r["pauli"][0], "b_y": r["pauli"][1], "b_z": r["pauli"][2], "b_leaked": r["departures"][0],
           "b_lost": r["departures"][1], "backend_leaked": r["backend_departures"][0], "backend_lost": r["backend_departures"][1],
           "a_ends_in_qubit": r["a_pops"][0] + r["a_pops"][1], "a_ends_rydberg": r["a_pops"][2] + r["a_pops"][4],
           "a_ends_outside": r["a_pops"][3], "cz_pauli": r["cz_pauli"], "p_leak": r["p_leak"],
           "setting": f"{r['profile']} / {r['pulse']}"} for r in d["q2"]]
    q3, hist = [], []
    for c, a in d["q3"].items():
        g = a["gap_us"]
        q3.append({"code": c, "blockade_radius_um": a["blockade_radius_um"], "rydberg_lifetime_us": a["rydberg_lifetime_us"],
                   "cz_duration_us": a["cz_duration_us"], "cz_atom_ends_with_next": a["with_next"], "cz_atom_ends": a["cz_atom_ends"],
                   "gap_min_us": g["min"], "gap_q10_us": g["q10"], "gap_median_us": g["median"], "gap_max_us": g["max"],
                   "survival_mean": a["survival_mean"], "p_r_left": a["p_r_left"], "p_blockade_per_cz_atom": a["p_blockade_per_cz_atom"],
                   "p_blockade_per_cz_atom_manifold": a["p_blockade_per_cz_atom_manifold"], "p_leak": a["p_leak"]})
        e = a["gap_hist"]["edges"]
        for lo, hi, n in zip(e, e[1:], a["gap_hist"]["counts"]):
            hist.append({"code": c, "gap_us": f"{lo:g}-{hi:g}" if hi < 1e9 else f">{lo:g}", "count": n})
    q4 = []
    for r in d["q4"]:
        row = {k: r[k] for k in ("atoms", "basis", "scale", "observable")}
        row.update(check=f"{r['atoms']} atoms {r['basis']} x{r['scale']:g} {r['observable']}", exact_track=r["dm"], exact_as_loss=r["dm_as_loss"],
                   shots=r["shots"], model_gap_se=r["model_gap_se"])
        for k in ("run_gt_api", "run_gt_presampled"):
            row.update({k: r[k]["mean"], f"{k}_se": r[k]["se"], f"{k}_z": r[k]["z"]})
        q4.append(row)
    q5 = d["q5"]
    e = q5["round_bins"]
    bins = [f"{lo:g}-{hi:g}" if hi < 1e9 else f">{lo:g}" for lo, hi in zip(e, e[1:])]
    leaks = [{"code": c, "atoms": kind, "leaks_per_shot": a["per_shot"], "ended_by_reset": a["ended_by"]["reset"],
              "ended_by_loss": a["ended_by"]["loss"], "ended_by_end_of_shot": a["ended_by"]["end"], "mean_rounds": a["mean_rounds"],
              **{f"rounds {b}": n for b, n in zip(bins, a["hist"])}}
             for c, dd in q5["durations"].items() for kind, a in dd.items()]
    ry = d["rydberg"]
    records = [{"model": r["key"], "name": r["name"], "fate_qubit": r["fate"][0], "fate_leaked": r["fate"][1], "fate_lost": r["fate"][2],
                "p_leak": r["p_leak"], "p_loss": r["p_loss"], "p_kl": r["p_out_joint"][4], "cz_pauli": r["pauli"]} for r in ry["records"]]
    tables = [t1, V.table("q1_ratio", ratio, descriptions={"ratio": "P_fail(track) / P_fail(as_loss)", "z": "z of the difference (positive: tracking is worse)",
                                                          "excess": "P_fail(track) - P_fail(as_loss)"}),
              V.table("q1_slopes", slopes, descriptions={"slope": "log-log slope of P_fail against the noise scale (fault order)"}),
              V.table("q2", q2, descriptions={"b_x": "Pauli X on b given b stays in the qubit", "backend_leaked": "what the backend applies today"}),
              V.table("q3", q3, units={k: "us" for k in ("rydberg_lifetime_us", "cz_duration_us", "gap_min_us", "gap_q10_us", "gap_median_us", "gap_max_us")}
                      | {"blockade_radius_um": "um"}),
              V.table("q3_gaps", hist, units={"gap_us": "us"}, descriptions={"count": "CZ atom-ends whose next blockading CZ is this far away"}),
              V.table("q4", q4, descriptions={"model_gap_se": "exact track - exact as_loss, in standard errors of the sampled estimate"}),
              V.table("q5_leaks", leaks, descriptions={"mean_rounds": "mean duration of a leak in syndrome rounds"}),
              summary_table("q5_visible", split_label(q5["rows"], "code_", "leakage", "detector"), ("leakage", "detector")),
              V.table("rydberg_records", records, descriptions={"p_kl": "leak with the partner left in |r>",
                                                                  "fate_qubit": "fate of an atom left in the manifold"}),
              summary_table("rydberg_points", split_label(ry["rows"], "code_", "leakage", "model"), ("leakage", "model"))]
    for t in tables:      # the split code name duplicates `code`
        if any(c["name"] == "code_" for c in t["columns"]):
            t["columns"] = [c for c in t["columns"] if c["name"] != "code_"]
            t["rows"] = [{k: v for k, v in r.items() if k != "code_"} for r in t["rows"]]
    figs = [V.figure("q1_logical_error", "Q1: logical error against the noise scale", "q1_points",
                     V.lines("scale", "logical_error", color="leakage", facet="code", logx=True, logy=True, xtitle="noise scale",
                             ytitle=V.P_FAIL_TITLE)),
            V.figure("q1_ratio", "Q1: P_fail(track) / P_fail(as_loss) against the noise scale", "q1_ratio",
                     V.lines("scale", "ratio", color="code", logx=True, errors=False, xtitle="noise scale", ytitle="ratio track / as_loss")),
            V.figure("q2_partner_pauli", "Q2: Pauli error on atom b when atom a starts outside the qubit", "q2",
                     V.bars("setting", "probability", color="pauli", facet="a_starts", fold=["b_x", "b_y", "b_z"], logy=True,
                            xtitle="profile / pulse", ytitle="probability given b stays in the qubit")),
            V.figure("q3_gaps", "Q3: time from the end of a CZ to the next CZ in blockade range", "q3_gaps",
                     V.bars("gap_us", "count", color="code", sort=[h["gap_us"] for h in hist[:len(e) - 1]], xtitle="gap (us)")),
            V.figure("q4_z", "Q4: sampled runners against the exact value (z)", "q4",
                     _q4_chart()),
            V.figure("rydberg_logical_error", "R: logical error per Rydberg-manifold model", "rydberg_points",
                     V.bars("model", "logical_error", color="leakage", facet="code", errors=True, logy=True, ytitle=V.P_FAIL_TITLE))]
    return V.document("leakage_spike", "Leakage spike: does leakage matter?",
                      "Does leakage that spreads across gates change the logical error of the small codes, before any new modelling?",
                      "python -m scripts.leakage_spike", [src], tables, figs,
                      ["Questions: docs/leakage_spike.md; report: design/leakage_spike.md; model: docs/leakage.md.",
                       f"Q1: level full with loss, pulse {q1['pulse']}, {q1['rounds']} rounds, each code's default decoder, up to "
                       f"{q1['max_errors']} errors or {q1['max_shots']:,} shots per point.",
                       f"Q5: leak log of {q5['log_shots']:,} shots at scale 1."])


def _q4_chart():
    """Q4's z of both runners: the two run columns folded into rows, a band at |z| <= 3."""
    import altair as alt
    base = alt.Chart().transform_fold(["run_gt_api_z", "run_gt_presampled_z"], as_=["runner", "z"])
    band = alt.Chart().transform_aggregate(n="count()").transform_calculate(lo="-3", hi="3").mark_rect(
        color="#000000", opacity=0.06).encode(y=alt.Y("lo:Q", title="z"), y2="hi:Q")
    pts = base.mark_point().encode(x=alt.X("check:N", title=None), y=alt.Y("z:Q", title="z"), color=alt.Color("runner:N"),
                                   tooltip=["check:N", "runner:N", "z:Q"])
    return alt.layer(band, pts)


def leakage_four_cases() -> dict:
    d, src = load("leakage_four_cases")
    c1, c2, c3, c4 = d["1"], d["2"], d["3"], d["4"]
    rows = [{"case": "1 single-qubit gate", "quantity": "atom leaks from |0>", "full": c1["full"]["departures"]["0"]["leak"],
             "base_ppvm": c1["ppvm"]["status"]["leak"], "our_ppvm": c1["ppvm"]["status"]["leak"]},
            {"case": "1 single-qubit gate", "quantity": "atom leaks from |1>", "full": c1["full"]["departures"]["1"]["leak"],
             "base_ppvm": c1["ppvm"]["status"]["leak"], "our_ppvm": c1["ppvm"]["status"]["leak"]},
            {"case": "1 single-qubit gate", "quantity": "atom lost", "full": c1["full"]["departures"]["0"]["lose"],
             "base_ppvm": c1["ppvm"]["status"]["lose"], "our_ppvm": c1["ppvm"]["status"]["lose"]}]
    rows += [{"case": "1 single-qubit gate", "quantity": f"Pauli {p}", "full": c1["full"]["pauli"][i], "base_ppvm": c1["ppvm"]["pauli"][i],
              "our_ppvm": c1["ppvm"]["pauli"][i]} for i, p in enumerate("XYZ")]
    rows.append({"case": "1 single-qubit gate", "quantity": "non-Pauli error", "full": c1["full"]["non_pauli"], "base_ppvm": 0.0, "our_ppvm": 0.0})
    for k in c2["full"]:
        rows.append({"case": "2 CZ, both in the qubit", "quantity": k, "full": c2["full"][k], "base_ppvm": c2["base"][k], "our_ppvm": c2["patch"][k]})
    rows.append({"case": "2 CZ, both in the qubit", "quantity": "Pauli total", "full": c2["pauli_total"], "base_ppvm": c2["pauli_total"],
                 "our_ppvm": c2["pauli_total"]})
    rows.append({"case": "2 CZ, both in the qubit", "quantity": "non-Pauli error", "full": c2["non_pauli"], "base_ppvm": 0.0, "our_ppvm": 0.0})
    for name, c in (("3 CZ after one atom leaked", c3), ("4 CZ after one atom lost", c4)):
        for k, q in (("live_stays", "live atom stays"), ("live_leaks", "live atom leaks"), ("live_lost", "live atom lost")):
            rows.append({"case": name, "quantity": q, "full": c["full"][k], "base_ppvm": c["base"][k], "our_ppvm": c["patch"][k]})
        if c["base"].get("gone_becomes_lost") is not None:
            rows.append({"case": name, "quantity": "the leaked atom is turned lost", "full": 0.0, "base_ppvm": c["base"]["gone_becomes_lost"],
                         "our_ppvm": c["patch"]["gone_becomes_lost"]})
        rows += [{"case": name, "quantity": f"Pauli {p} on the live atom", "full": c["full"]["pauli"][i], "base_ppvm": c["base"]["pauli"][i],
                  "our_ppvm": c["patch"]["pauli"][i]} for i, p in enumerate("XYZ")]
        rows.append({"case": name, "quantity": "non-Pauli error", "full": c["full"]["non_pauli"], "base_ppvm": 0.0, "our_ppvm": 0.0})
    t = V.table("cases", rows, descriptions={"full": "Lindblad map of the pulse, exact", "base_ppvm": "PPVM without our patch, upstream v0.2.0 (20,000,000 shots)",
                                             "our_ppvm": "base plus I_ERROR[leak_loss_joint] and [reset_leakage]"})
    import altair as alt
    chart = alt.Chart().transform_filter("datum.case == '2 CZ, both in the qubit' && datum.quantity != 'stay'").transform_fold(
        ["full", "base_ppvm", "our_ppvm"], as_=["model", "probability"]).transform_filter("datum.probability > 0").mark_point(
        filled=True, size=50).encode(
        x=alt.X("quantity:N", title="outcome of the pair"), y=alt.Y("probability:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=5)),
        color="model:N", xOffset="model:N", tooltip=["quantity:N", "model:N", "probability:Q"])
    return V.document("leakage_four_cases", "Four cases: full simulation, base PPVM and our PPVM",
                      "Where do base PPVM and the patched PPVM differ from the full simulation of a gate, case by case?",
                      "python -m scripts.leakage_four_cases", [src], [t],
                      [V.figure("cz_fates", "Case 2: fate of the pair after a CZ (zero cells are left out of the log scale)", "cases", chart)],
                      ["Default profile (Rb-87, time-optimal two-pulse CZ) at physical rates. Both PPVM columns are sampled with "
                       "20,000,000 shots: 1e-6 is about 20% statistical error, 1e-7 about two events.",
                       f"Case 3 and 4: theta = {c3['theta_pi']:.2f} pi, assumed removed by the calibrated Z rotation; base and our "
                       "PPVM skip the gate. Pauli rows of case 1 for both PPVM columns are the same sample.",
                       "Report: design/leakage_four_cases.md."])


def leakage_channel_comparison() -> dict:
    d, src = load("leakage_channel_comparison")
    status = [{"input": k, "a": STATUS[k[0]], "b": STATUS[k[1]], **v} for k, v in d["status"].items()]
    lone = [{"partner": k, "pauli_x_model": v["pauli_xyz_model"][0], "pauli_y_model": v["pauli_xyz_model"][1],
             "pauli_z_model": v["pauli_xyz_model"][2], "pauli_total_model": v["pauli_total_model"], "non_pauli_part": v["non_pauli_part"],
             "infidelity_vs_skip_corrected": v["infidelity_vs_skip_corrected"], "infidelity_vs_skip_uncorrected": v["infidelity_vs_skip_uncorrected"],
             "survival": v["survival"], **({"pauli_x_ppvm": v["ppvm_pauli_xyz"][0], "pauli_y_ppvm": v["ppvm_pauli_xyz"][1],
                                             "pauli_z_ppvm": v["ppvm_pauli_xyz"][2]} if "ppvm_pauli_xyz" in v else {})}
            for k, v in d["lone"].items() if isinstance(v, dict)]
    lo = d["lone"]
    controls = [{"what": "PPVM, both atoms live, atom 1 measured", "x": lo["control_both_live"][0], "y": lo["control_both_live"][1],
                 "z": lo["control_both_live"][2]},
                {"what": "pair marginal of the CZ record on atom 1", "x": lo["pair_marginal_xyz"][0], "y": lo["pair_marginal_xyz"][1],
                 "z": lo["pair_marginal_xyz"][2]}]
    qq = [{"input": "qq", **d["qq"]}]
    tables = [V.table("status", status, descriptions={"base_exact": "total variation distance of the fates, model vs base PPVM (exact)",
                                                      "ppvm_base": "same, sampled from the base build", "ppvm_patch": "same, sampled from the patched build",
                                                      "sampling_noise": "standard error of a sampled distance"}),
              V.table("lone", lone), V.table("controls", controls), V.table("both_in_qubit", qq)]
    figs = [V.figure("status_tv", "Distance of the pair's fates from the full model, per initial status", "status",
                     V.bars("input", "distance", color="build", fold=["ppvm_base", "ppvm_patch"], xtitle="initial status (a, b)",
                            ytitle="total variation distance"))]
    return V.document("leakage_channel_comparison", "The CZ channel: full model against base and patched PPVM",
                      "For every initial status of the pair (qubit q, leaked k, lost l), how far are base and patched PPVM from the "
                      "full model in where the atoms end up?",
                      "python -m scripts.leakage_channel_comparison", [src], tables, figs,
                      [f"theta = {d['theta_rad']:.4f} rad (the single-atom phase of the CZ). The full model is the untwirled "
                       "Lindblad map on five levels per atom; both PPVM builds get the same CalibrationRecord."])


def leakage_gate_comparison() -> dict:
    d, src = load("leakage_gate_comparison")
    cells = [{"cell": k, "a": STATUS[k[0]], "b": STATUS[k[1]], **v, "tv_by_input": d["tv_by_input"].get(k)} for k, v in d["cz_both_in_qubit"].items()]
    gone = [{"departure": k, **v} for k, v in d["cz_one_atom_gone"].items()]
    single = [{"primitive": k, **v} for k, v in d["single_atom_primitives"].items()]
    pl = d["pauli_live_atom_with_partner_gone"]
    pauli = [{"source": k, "x": v[0], "y": v[1], "z": v[2]} for k, v in pl.items() if isinstance(v, list) and len(v) == 3]
    scalars = [{"quantity": "CZ total variation distance, both in the qubit", "value": d["cz_tv_distance_both_in_qubit"]},
               {"quantity": "CZ marginal p_leak per atom", "value": d["cz_marginals"]["leak"]},
               {"quantity": "CZ marginal p_lose per atom", "value": d["cz_marginals"]["lose"]},
               {"quantity": "a leaked atom reads 1", "value": d["readout"]["p_leak_reads_one"]},
               {"quantity": "loss at readout", "value": d["readout"]["p_loss_readout"]},
               {"quantity": "CZ Pauli total, both in the qubit", "value": pl["both_in_qubit_total"]}]
    scalars += [{"quantity": f"departure with the partner in |r>: {n}", "value": v} for n, v in zip(("leak", "lost"), pl["departures_partner_in_r"])]
    tables = [V.table("cz_cells", cells, descriptions={"physical": "probability of the end status in the physical model",
                                                       "base": "what base PPVM gives", "ratio": "base / physical",
                                                       "tv_by_input": "total variation distance for this initial status"}),
              V.table("one_atom_gone", gone), V.table("single_atom_primitives", single), V.table("pauli_live_atom", pauli,
              descriptions={"source": "Pauli X, Y, Z on the live atom when its partner is gone"}), V.table("scalars", scalars)]
    figs = [V.figure("cz_cells", "End status of a CZ pair that starts in the qubit: physical model and base PPVM", "cz_cells",
                     V.bars("cell", "probability", color="model", fold=["physical", "base"], logy=True, xtitle="end status (a, b)"))]
    return V.document("leakage_gate_comparison", "Gate by gate: physical model, base PPVM and the patch",
                      "Gate by gate, how does what base PPVM can express differ from the physical model?",
                      "python -m scripts.leakage_gate_comparison", [src], tables, figs,
                      ["q: in the qubit, k: leaked, l: lost. Report: docs/ppvm_leakage_report.md, section 4."])


def leakage_logical() -> dict:
    d, src = load("leakage_logical")
    rows = []
    for key, runs in d.items():
        code, r, x, basis, path, *only = key.split("|")
        for v in runs:
            rows.append({"code": code, "rounds": int(r[1:]), "scale": float(x[1:]), "basis": basis, "path": v["path"],
                         "run": key, "variants_run": only[0] if only else "all", "variant": v["variant"], "atoms": v.get("atoms"),
                         "shots": v["shots"], "accepted": v["accepted"], "errors": v["errors"], P_FAIL_ANY: v[P_FAIL_ANY], f"{P_FAIL_ANY}_se": v["se"],
                         "minus_tracked": v.get("minus_tracked"), "z_vs_tracked": v.get("z_vs_tracked")})
    t = V.table("runs", rows, descriptions={P_FAIL_ANY: E.DESCRIPTIONS[P_FAIL_ANY],
                                            "minus_tracked": f"{P_FAIL_ANY} - {P_FAIL_ANY}(tracked) of the same run",
                                            "path": "fast: Rust stim_extended; python: the Python runner (reference)"})
    figs = [V.figure(P_FAIL_ANY, "Logical error per model variant", "runs",
                     V.dots("variant", P_FAIL_ANY, color="path", facet="code", errors=True, logy=True, ytitle=V.P_FAIL_TITLE))]
    return V.document("leakage_logical", "Logical error with and without the leakage changes to PPVM",
                      "How much do the leakage changes to PPVM (repump at reset, the joint CZ table) move the logical error?",
                      "python -m scripts.leakage_logical", [src], [t], figs,
                      ["Variants: as_loss (leakage counted as loss), tracked (the reference), no_repump, no_joint, neither, and "
                       "the state-dependent and lone-atom options. A run is code|rounds|scale|basis|path[|variants].",
                       "Report: docs/ppvm_leakage_report.md, section 7."])


def leakage_lone_atom_phase() -> dict:
    d, src = load("leakage_lone_atom_phase")
    phase = [{"pulse": p, **v} for p, v in d["phase"].items()]
    settings = []
    for k, states in d["settings"].items():
        scale, corr = k.split(" ", 1)
        for s, v in states.items():
            settings.append({"scale": scale, "z_correction": corr, "state": s, "acceptance": v["acceptance"], P_FAIL_ANY: v[P_FAIL_ANY]})
    tables = [V.table("phase", phase, units={"theta_rad": "rad", "dtheta_per_relative_rabi_error": "rad",
                                             "phase_error_for_1pct_rabi_error": "rad"}),
              V.table("uncorrected", d["uncorrected"], descriptions={"model": "exact value with the lone atom corrected",
                                                                     "uncorrected": "same without the Z rotation on a lone atom"}),
              V.table("settings", settings, descriptions={"z_correction": "Z rotation on a lone atom: none, the model's, or uncorrected",
                                                          P_FAIL_ANY: E.DESCRIPTIONS[P_FAIL_ANY] + ", exact"})]
    figs = [V.figure(P_FAIL_ANY, "Logical error of the ancilla-reuse memory by lone-atom correction", "settings",
                     V.bars("z_correction", P_FAIL_ANY, color="state", facet="scale", ytitle=V.P_FAIL_TITLE))]
    return V.document("leakage_lone_atom_phase", "The single-atom phase of a CZ and a lone atom",
                      "How large is the CZ's single-atom phase, and what would a lone atom do if its Z correction were not applied?",
                      "python -m scripts.leakage_lone_atom_phase", [src], tables, figs,
                      ["Report: docs/ppvm_leakage_report.md, section 4.2."])


def leakage_rydberg_carry() -> dict:
    rows, inputs, sources = [], [], []
    for name, label in (("leakage_rydberg_carry", "compiled schedule"), ("leakage_rydberg_carry_dense", "dense schedule")):
        d, src = load(name)
        sources.append(src)
        inputs.append({"schedule": label, "dense_gap_us": d["dense_gap_us"], "p_left_in_manifold": d["p_left_in_manifold"],
                       "extra_error_if_present": d["extra_error_if_present"], "rydberg_lifetime_us": d["rydberg_lifetime_us"],
                       "cz_pauli_error": d["cz_pauli_error"]})
        for code, c in d["codes"].items():
            for ej, v in c.items():
                if isinstance(v, dict):
                    rows.append({"schedule": label, "code": code, "rounds": c["rounds"], "cz": c["cz"], "min_gap_us": c["min_gap_us"],
                                 "ejection": ej, **v})
    import altair as alt
    t = V.table("bound", rows, units={"min_gap_us": "us"}, descriptions={
        "ejection": "time for the tweezer to eject an atom left in the manifold",
        "extra_faults_per_shot": "upper bound on the expected extra faults per shot", "relative": "extra faults / CZ Pauli faults per shot"})
    chart = alt.Chart().transform_filter("datum.schedule == 'dense schedule'").mark_bar().encode(
        x=alt.X("code:N"), y=alt.Y("relative:Q", title="extra faults relative to the CZ Pauli faults"), color="ejection:N",
        xOffset="ejection:N", tooltip=["code:N", "ejection:N", "relative:Q", "extra_faults_per_shot:Q"])
    return V.document("leakage_rydberg_carry", "Atoms carried in the Rydberg manifold to their next CZ",
                      "Can an atom left in the Rydberg manifold still matter at its next CZ, given the gaps of the schedule?",
                      "python -m scripts.leakage_rydberg_carry (and --dense)", sources,
                      [t, V.table("inputs", inputs, units={"dense_gap_us": "us", "rydberg_lifetime_us": "us"})],
                      [V.figure("dense_relative", "Upper bound with every gap set to the dense value", "bound", chart)],
                      ["A bound, no simulation. In the compiled schedules the gaps are hundreds of microseconds and the bound is "
                       "below 1e-14 for every ejection time; the figure shows the dense schedule."])


def leakage_state_dependent() -> dict:
    d, src = load("leakage_state_dependent")
    logical = [{"scale": r["scale"], "state": s, "model": m, **v} for r in d["rows"] for s in ("|00>", "|11>")
               for m, v in r[s].items()]
    eig = [{"input": k, "survival_exact": v["survival_exact"], "survival_runner": v["survival_runner"], "survival_runner_se": v["se"],
            "z": v["z"]} for k, v in d["eigenstate_check"].items()]
    ent = [{"observable": k, **{("runner_se" if a == "se" else a): b for a, b in v.items()}} for k, v in d["entangled_check"].items()]
    tables = [V.table("logical", logical, descriptions={"model": "averaged: departures averaged over the qubit state; "
                                                                 "state_dependent_exact: departures depending on it"}),
              V.table("eigenstate_check", eig), V.table("entangled_check", ent, descriptions={
                  "fraction_captured": "runner shift / exact shift"})]
    figs = [V.figure(P_FAIL_ANY, "Postselected logical error: averaged against state-dependent departures", "logical",
                     V.bars("state", P_FAIL_ANY, color="model", facet="scale", ytitle=V.P_FAIL_TITLE)),
            V.figure("entangled_shift", "Shift from the averaged record: exact and sampled runner", "entangled_check",
                     V.bars("observable", "shift", color="estimate", fold=["exact_shift", "runner_shift"]))]
    return V.document("leakage_state_dependent", "State-dependent departures on a small code",
                      "Does making the CZ's departures depend on the qubit state change the logical error, and does the runner "
                      "reproduce the exact answer?", "python -m scripts.leakage_state_dependent", [src], tables, figs,
                      [f"Two-data-atom parity check, ancilla reused for {d['rounds']} rounds. Report: docs/ppvm_leakage_report.md, section 4.4."])


def leakage_twirl() -> dict:
    d, src = load("leakage_twirl")
    dep = [{"input": k, **v} for k, v in d["departures_by_input"].items() if isinstance(v, dict)]
    dep_scalars = [{"quantity": k, "value": v} for k, v in d["departures_by_input"].items() if not isinstance(v, dict)]
    diffs, surv, rep = [], [], []
    for name, c in d["circuits"].items():
        if "values" not in c:
            for m in c["p_all_zero"]:
                rep.append({"circuit": name, "model": m, "p_all_zero": c["p_all_zero"][m], "tv_untwirled_vs": c["tv_untwirled_vs"].get(m)})
            continue
        for rule, vals in c["untwirled_minus"].items():
            for obs, v in vals.items():
                diffs.append({"circuit": name, "rule": rule, "observable": obs, "untwirled": c["values"]["untwirled"][obs],
                              "twirled": c["values"][rule][obs], "untwirled_minus_twirled": v,
                              "normalised": c["normalised_untwirled_minus"][rule].get(obs)})
        surv.append({"circuit": name, **c["survival"]})
    import altair as alt
    chart = alt.Chart().transform_filter("isValid(datum.normalised)").transform_calculate(abs_normalised="abs(datum.normalised)").mark_bar().encode(
        x=alt.X("circuit:N"), y=alt.Y("max(abs_normalised):Q", title="largest |untwirled - twirled| (normalised)"), color="rule:N",
        xOffset="rule:N", tooltip=["circuit:N", "rule:N", "max(abs_normalised):Q"])
    tables = [V.table("departures_by_input", dep), V.table("departure_scalars", dep_scalars),
              V.table("differences", diffs, descriptions={"rule": "how the twirled model treats a CZ whose partner is gone",
                                                          "normalised": "difference normalised by the survival"}),
              V.table("survival", surv), V.table("repetition_record", rep)]
    return V.document("leakage_twirl", "How much does the Pauli twirl change the answer?",
                      "How far is the untwirled Lindblad CZ from the twirled model on small circuits, in the exact density matrix?",
                      "python -m scripts.leakage_twirl", [src], tables,
                      [V.figure("largest_difference", "Largest normalised difference per circuit and partner rule", "differences", chart)],
                      [f"Noiseless fidelity to the ideal CZ {d['checks']['noiseless_fidelity_to_ideal_cz']:.6f}; theta = "
                       f"{d['checks']['theta_rad']:.4f} rad."])


def leakage_twirl_residual() -> dict:
    d, src = load("leakage_twirl_residual")
    circ = [{"circuit": name, "record": rec, "largest_observable": v["largest_normalised"]["observable"],
             "largest_normalised": v["largest_normalised"]["value"], "survival_diff": v["survival_diff"]}
            for name, c in d["circuits"].items() for rec, v in c.items()]
    logical = [{"state": s, "record": rec, "acceptance": v["acceptance"], P_FAIL_ANY: v[P_FAIL_ANY],
                "relative_to_untwirled": v.get("relative_to_untwirled")} for s, recs in d["logical"].items() for rec, v in recs.items()]
    tables = [V.table("circuits", circ, descriptions={"record": "averaged, state_dependent, or sd_lone (state-dependent and lone-atom Pauli)",
                                                      "largest_normalised": "largest normalised |untwirled - twirled| over the observables"}),
              V.table("logical", logical, descriptions={"relative_to_untwirled": f"({P_FAIL_ANY} - {P_FAIL_ANY}(untwirled)) / {P_FAIL_ANY}(untwirled)"})]
    figs = [V.figure("largest_difference", "Largest normalised difference to the untwirled CZ", "circuits",
                     V.bars("circuit", "largest_normalised", color="record", ytitle="largest normalised difference")),
            V.figure(P_FAIL_ANY, "Postselected logical error per record", "logical",
                     V.bars("record", P_FAIL_ANY, color="state", ytitle=V.P_FAIL_TITLE))]
    return V.document("leakage_twirl_residual", "What the twirl leaves out once state-dependent departures are in",
                      "Once the departures depend on the state, how much of the twirl's error is left?",
                      "python -m scripts.leakage_twirl_residual", [src], tables, figs)


VALIDATION = {"a1": "the joint channel's nine-by-nine kernel (chi-square, with controls)",
              "a2": "the pinned bit: a leaked atom reads 1 with probability p_one",
              "a3": "a leaked atom that was entangled: the partner is left at random",
              "a4": "repump matrix: R, reset_leakage and reset_loss",
              "b1": "random circuits: density matrix against the Python runner and the fast path",
              "b2": "repump at scale: sampled against exact", "c_pauli": "the Pauli rule for a CZ whose partner is gone",
              "c5": "fresh against pinned leaked bits"}


def leakage_validation() -> dict:
    d, src = load("leakage_validation")
    d = {k: v for k, v in d.items() if k != "provenance"}
    summary = [{"test": k, "what": VALIDATION.get(k, ""), "passed": v.get("passed"), "tests": v.get("tests", v.get("comparisons")),
                "min_p": v.get("min_p"), "worst_abs_z": v.get("worst_abs_z")} for k, v in d.items()]
    flat = lambda rows: [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]
    tables = [V.table("summary", summary)] + [V.table(k, flat(v["rows"])) for k, v in d.items() if "rows" in v]
    import altair as alt
    b1 = alt.Chart().mark_point().encode(x=alt.X("program:O"), y=alt.Y("max_abs_z:Q", title="max |z| of a run"), color="impl:N",
                                         shape="rule:N", tooltip=["program:O", "impl:N", "rule:N", "joint:N", "max_abs_z:Q"])
    a1 = V.dots("table", "p", color="start", ytitle="chi-square p value")
    return V.document("leakage_validation", "Physics tests of leakage in PPVM and the patches",
                      "Do PPVM and the patches do what the leakage model says, test by test?",
                      "python -m scripts.leakage_validation all", [src], tables,
                      [V.figure("b1_max_z", "B1: random circuits, largest |z| per run", "b1", b1),
                       V.figure("a1_p", "A1: chi-square p values of the joint channel", "a1", a1)],
                      ["Test plan: docs/ppvm_leakage_test_plan.md."])


# ------------------------------------------------------------------------------------------ shared reshaping helpers
def flat(d: dict, prefix: str = "") -> dict:
    """A nested dict as one flat row: keys joined with `_`, scalars kept, lists and leftover dicts as JSON text."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}".replace(" ", "_")
        if isinstance(v, dict) and all(not isinstance(x, (dict, list)) for x in v.values()):
            out.update(flat(v, key + "_"))
        elif isinstance(v, (dict, list)):
            out[key] = json.dumps(v, separators=(",", ":"))
        else:
            out[key] = v
    return out


def rows_of(summary, key: str = "key") -> list[dict]:
    """Rows from a summary that is a list of dicts, a dict of dicts (keys become column `key`) or one flat dict."""
    if isinstance(summary, list):
        return [flat(r) if isinstance(r, dict) else {"value": r} for r in summary]
    if isinstance(summary, dict) and summary and all(isinstance(v, dict) for v in summary.values()):
        return [{key: k, **flat(v)} for k, v in summary.items()]
    return [flat(summary)] if isinstance(summary, dict) else [{"value": summary}]


def memory_rows(rows: list[dict]) -> list[dict]:
    """Memory-experiment rows (oraql.testing.memory) as one row per row and sampler, bare-atom baselines included."""
    out = []
    for r in rows:
        base = {k: r.get(k) for k in ("rounds", "basis", "verify", "loss", "noise_scale", "total_duration_us") if k in r}
        base["config"] = r.get("key")
        for kind, group in (("encoded", r.get("samplers") or {}), ("bare", r.get("bare") or {})):
            for name, s in group.items():
                if isinstance(s, dict):
                    out.append({**base, "kind": kind, "sampler": name, "shots": s.get("shots"), "acceptance": s.get("acceptance"),
                                "acceptance_se": s.get("acceptance_se"), "logical_error": s.get("logical_error"),
                                "logical_error_se": s.get("logical_error_se")})
    return out


# ---------------------------------------------------------------------------------------------- honest twirl
HONEST_KINDS = ("twirl", "gain", "honest", "fit")


def honest_records() -> tuple[list[dict], dict]:
    """One row per channel and record kind of design/honest_records.json, and its source."""
    d, src = load("honest_records")
    ch = d["channels"]
    rows = []
    for name, recs in ch.items():
        for kind in HONEST_KINDS:
            if "dishonest" not in recs.get(kind, {}):        # no record of this kind (a gain with no honest g has no metrics)
                continue
            x = recs[kind]
            rows.append({"channel": name, "record": kind, "factor": x.get("g", x.get("lam")), "dishonest": x["dishonest"], "inputs": x["inputs"],
                         "dishonest_fraction": x["dishonest"] / x["inputs"], "worst_ratio": x["worst_ratio"], "worst_input": x["worst_input"],
                         "haar_mean_ratio": x["haar_mean_ratio"], "mean_infidelity_to_actual": x["mean_infidelity_to_actual"],
                         "accuracy_ratio": x["accuracy_ratio"], "accuracy_ratio_of_means": x["accuracy_ratio_of_means"],
                         "diamond_record_actual": x["diamond_record_actual"], "diamond_record_ideal": x["diamond_record_ideal"],
                         "diamond_actual_ideal": x["diamond_actual_ideal"]})
    return rows, src


def honest_twirl() -> dict:
    rows, src = honest_records()
    ch, chsrc = load("check_honest")
    ch = {k: v for k, v in ch.items() if k != "provenance"}
    tim, tsrc = load("time_honest_ppvm")
    ht, htsrc = load("honest_twirl")
    prof = []
    for conf, recs in ch.items():
        for rec, r in recs.items():
            g = r["gates"]
            h, p = r["circuits"]["honest"], r["circuits"]["plain"]
            prof.append({"configuration": conf, "record": rec, "ok": r["ok"], "structure_unchanged": r["structure_unchanged"],
                         "dishonest_inputs": sum(x["dishonest"] for x in g.values()), "worst_ratio": min(x["worst_ratio"] for x in g.values()),
                         "lam_pair": r["pair_lam"], "lam_lone": r["lone_lam"], "circuit_observables": h["n"],
                         "under_preserved": h["under"]["preserved"], "under_preserved_plain": p["under"]["preserved"],
                         "under_bias": h["under"]["bias"], "under_bias_plain": p["under"]["bias"],
                         **{f"pl_ratio_{k.strip('|>')}": v for k, v in h["logical"].items()},
                         **{f"pl_ratio_{k.strip('|>')}_plain": v for k, v in p["logical"].items()}})
    circ = []
    for name, recs in ht["results"]["circuits"].items():
        for rec, v in recs.items():
            circ.append({"circuit": name, "record": rec, **flat(v["honesty"])})
    gate = [{"record": rec, **flat({k: v for k, v in g.items() if not isinstance(v, dict)}),
             **({"n": g["unnormalised"]["n"], "n_under": g["unnormalised"]["n_under"], "max_deficit": g["unnormalised"]["max_deficit"]}
                if "unnormalised" in g else {})} for rec, g in ht["results"]["gate"].items()]
    logical = [{"state": s, "record": rec, **v} for s, recs in ht["results"]["logical"].items() for rec, v in recs.items()]
    timing = [{"record": k, **tim[k]} for k in ("plain", "honest")]
    tables = [V.table("channels", rows, descriptions={
                  "record": "twirl: the default record; gain: the twirl's probabilities times the smallest honest g; honest: build_record(honest=True); fit: fitted optimum (idle)",
                  "dishonest": "inputs on which the record's output is closer to the input than the actual output is (D' < D)",
                  "worst_ratio": "smallest D'/D over the inputs", "mean_infidelity_to_actual": "Haar-mean infidelity of record to actual output"}),
              V.table("profiles", prof, descriptions={"pl_ratio_00": "P_fail |00> of the record over the exact value"}),
              V.table("circuits", circ), V.table("gate", gate), V.table("logical", logical), V.table("ppvm_timing", timing, units={"seconds": "s"})]
    import altair as alt
    hon = alt.Chart().transform_filter("datum.record != 'fit'").mark_bar().encode(
        x=alt.X("channel:N", sort=None, title=None), y=alt.Y("dishonest_fraction:Q", title="dishonest fraction of the inputs", axis=alt.Axis(format="%")),
        color="record:N", xOffset="record:N", tooltip=["channel:N", "record:N", "dishonest:Q", "inputs:Q", "worst_ratio:Q"])
    acc = alt.Chart().transform_filter("datum.record != 'fit'").mark_point(filled=True, size=50).encode(
        x=alt.X("channel:N", sort=None, title=None), y=alt.Y("mean_infidelity_to_actual:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=5),
        title="Haar-mean infidelity, record to actual"), color="record:N", xOffset="record:N", tooltip=["channel:N", "record:N", "mean_infidelity_to_actual:Q"])
    figs = [V.figure("dishonesty", "How often each record is dishonest, channel by channel", "channels", hon),
            V.figure("accuracy", "How far each record is from the actual channel", "channels", acc),
            V.figure("profiles_worst", "Worst D'/D of the honest records, every profile and variant", "profiles",
                     V.bars("configuration", "worst_ratio", color="record", ytitle="worst D'/D (>= 1 is honest)"))]
    return V.document("honest_twirl", "Honest and accurate PPVM records",
                      "Is the record PPVM runs honest (never better than the actual gate) and accurate, channel by channel and in circuits?",
                      "python -m scripts.honest_twirl and scripts.honest_records (note: python -m scripts.build_honest_twirl_note)",
                      [src, chsrc, htsrc, tsrc], tables, figs,
                      ["Definitions and method: docs/honest_twirl.md. D' and D are the record's and the actual channel's distance from the "
                       "input; a record is honest on an input when D' >= D (within tol).",
                       f"Diamond distance of the exact CZ to ideal: {ht['results']['gate']['exact']['epsilon_diamond_lb']:.4g} (lower bound)."])


def honest_twirl_clusters() -> dict:
    d, src = load("honest_twirl_clusters")
    blocks = [{"circuit": c, "block": b, **v} for c, bl in d["blocks"]["circuits"].items() for b, v in bl.items()]
    blog = [{"state": s, "block": b, **(v if isinstance(v, dict) else {P_FAIL_ANY: v})} for s, bl in d["blocks"]["logical"].items() for b, v in bl.items()]
    sources = []
    for name, s in d["sources"].items():
        for circ, v in s["circuits"].items():
            sources.append({"sources": name, "circuit": circ, "largest_sd_lone": v["sd_lone"]["largest"], "observable": v["sd_lone"]["observable"]})
    diamond = [{"sources": n, "exact": s["diamond"]["exact"], "sd_lone": s["diamond"]["sd_lone"]} for n, s in d["sources"].items()]
    norms = [{"norm": k, "value": v} for k, v in d["cluster_norms"].items()]
    coh = [flat({k: v for k, v in d["coherent"].items()})]
    mix = [flat(d["dephasing_mixing"])]
    tables = [V.table("blocks", blocks, descriptions={"block": "which exact transitions of the pair are kept (twirl: the sd_lone record)",
                                                      "largest": "largest normalised difference to the untwirled CZ"}),
              V.table("blocks_logical", blog), V.table("sources", sources), V.table("diamond_by_source", diamond),
              V.table("cluster_norms", norms), V.table("coherent", coh), V.table("dephasing_mixing", mix)]
    figs = [V.figure("diamond_by_source", "Diamond distance of the exact CZ and the sd_lone record, by noise source", "diamond_by_source",
                     V.bars("sources", "distance", color="record", fold=["exact", "sd_lone"], xtitle="noise sources", ytitle="diamond distance (lower bound)"))]
    return V.document("honest_twirl_clusters", "Where the twirl's error comes from",
                      "Which transitions of the pair and which noise sources make the gap between the untwirled CZ and the twirled record?",
                      "python -m scripts.honest_twirl_clusters", [src], tables, figs, ["Discussion: docs/honest_twirl.md, section 7."])


# ---------------------------------------------------------------------------------------------- exact density matrix
def full_dm_echo() -> dict:
    d, src = load("full_dm/echo_422")
    rows = [flat(r) for r in d["shifts"]]
    for r in rows:
        r["case"] = f"{r['mode']}, verify {r.get('verify')}, echo {r.get('echo')}"
    t = V.table("shifts", rows, descriptions={"ratio_logical_error": "P_fail with the effect / P_fail without", "mc_se": "Monte Carlo standard error over the draws"})
    return V.document("full_dm_echo", "Ground-state detuning and the echo, [[4,2,2]] memory (exact)",
                      "How much does quasi-static ground-state detuning raise the [[4,2,2]] logical error, and does an echo remove it?",
                      "python -m scripts.full_dm echo_422", [src], [t],
                      [V.figure("ratio", "Logical error relative to no detuning", "shifts",
                                V.dots("case", "ratio_logical_error", color="rounds", ytitle="P_fail ratio", logy=True))],
                      [f"Exact density matrix (oraql.lab.full_dm), {d['draws']} draws, profile {d['profile']}; ground scales "
                       f"{', '.join(f'{x:g}' for x in d['ground_scales'])} of T2* = {d['t2star_ground_us']:g} us; rabi_rel_sigma {d['rabi_rel_sigma']:g}."])


def full_dm_spectators() -> dict:
    d, src = load("full_dm/spectator_graph")
    rows = []
    for r in d["rows"]:
        res = r["result"]
        rows.append({"pitch_um": r["pitch_um"], "mode": r["mode"], "acceptance": res["acceptance"], "logical_error": res["logical_error"],
                     **{f"p_{k}": v for k, v in res["p_observables"].items()}, "diagnostics": ", ".join(r.get("diagnostics", []))})
    t = V.table("rows", rows, units={"pitch_um": "um"})
    return V.document("full_dm_spectators", "Zone spectators in a three-atom graph state (exact)",
                      "How much error do zone spectators add as the atom pitch shrinks?", "python -m scripts.full_dm spectator_graph", [src], [t],
                      [V.figure("logical_error", "Error of the graph-state observables against pitch", "rows",
                                V.lines("pitch_um", "logical_error", color="mode", errors=False, xtitle="pitch (um)", ytitle="P(observable flipped)"))],
                      [f"Circuit: {' '.join(d['circuit'].split())}. PPVM against the exact value: {d['ppvm_comparison'].get('comparisons')} "
                       f"comparisons, max |z| {d['ppvm_comparison'].get('max_abs_z', float('nan')):.2f} ({d['ppvm_shots']:,} shots)."])


# ---------------------------------------------------------------------------------------------- codes
CODE_CHECKS = ("check_422", "check_bs", "check_513", "check_rotated_surface", "check_unrotated_surface")


def code_checks() -> dict:
    det, dist, comp, codes, srcs = [], [], [], [], []
    extra = {}
    for f in CODE_CHECKS:
        d, src = load(f)
        srcs.append(src)
        code = d["study"]
        variant = lambda r: ", ".join(f"{k}={r[k]}" for k in ("verify", "flags", "d") if k in r) or "default"
        codes.append({"code": code, "distance": d["code"]["distance"], "stabilizers": len(d["code"]["stabilizers"]),
                      "checks": len(d["code"]["checks"]), "round_time_us": json.dumps(d.get("round_time_us"))})
        det += [{"code": code, "variant": variant(r), **{k: v for k, v in r.items() if k not in ("verify", "flags", "d")}} for r in d["determinism"]]
        dist += [{"code": code, "variant": variant(r), **flat({k: v for k, v in r.items() if k not in ("verify", "flags", "d", "examples")}),
                  "examples": len(r.get("examples", []))} for r in d["distance"]]
        comp += [{"code": code, "variant": variant(r), **{k: v for k, v in r.items() if k not in ("verify", "flags", "d", "diagnostics")},
                  "diagnostics": len(r.get("diagnostics", []))} for r in d["compile"]]
        for k in ("ablations", "decoder"):
            if k in d:
                extra[f"{code}_{k}"] = [flat(r) for r in d[k]]
        if "mixed_basis_readout" in d:
            extra[f"{code}_mixed_basis_readout"] = [d["mixed_basis_readout"]]
    tables = [V.table("codes", codes), V.table("determinism", det), V.table("distance", dist, descriptions={
                  "distance": "circuit distance found by the detector error model", "expected": "the code's distance"}),
              V.table("compile", comp, units={"total_duration_us": "us"})] + [V.table(k, v) for k, v in extra.items()]
    figs = [V.figure("duration", "Compiled program length against rounds", "compile",
                     V.lines("rounds", "total_duration_us", color="code", dash="variant", errors=False, ytitle="duration (us)", xint=True)),
            V.figure("distance", "Circuit distance found against the code's distance (on the diagonal: full distance)", "distance",
                     _distance_chart())]
    return V.document("code_checks", "Noiseless checks of every registered code",
                      "Is each registered code's memory circuit deterministic, at full circuit distance, and how long is it once compiled?",
                      "python -m scripts.check_memory <code>", srcs, tables, figs,
                      ["The surface codes have their checks but no noisy study yet (no design/memory_*.json), so they have no L5 page."])


def _distance_chart():
    import altair as alt
    diag = alt.Chart().mark_line(color="#999999", strokeDash=[3, 3]).encode(x=alt.X("expected:Q", title="the code's distance"), y="expected:Q")
    pts = alt.Chart().mark_point(filled=True, size=70, opacity=0.8).encode(
        x="expected:Q", y=alt.Y("distance:Q", title="circuit distance found"), color="code:N", shape="basis:N",
        tooltip=["code:N", "variant:N", "basis:N", "rounds:Q", "expected:Q", "distance:Q", "dem_terms:Q"])
    return alt.layer(diag, pts)


# ---------------------------------------------------------------------------------------------- physics checks
def laser_noise() -> dict:
    d, src = load("laser_noise")
    rows = []
    for pid, r in d["profiles"].items():
        for knob, xs, ys, unit in (("intensity", d["sigmas"], r["sigma"], "%"), ("phase", d["widths_khz"], r["width"], "kHz")):
            for x, y in zip(xs, ys):
                rows.append({"profile": pid, "noise": knob, "x": 100 * x if knob == "intensity" else x, "x_unit": unit, "cz_error": y,
                             "measured": r["measured"], "assumed": 100 * r["sigma0"] if knob == "intensity" else r["width0"]})
    prof = [{"profile": pid, **{k: v for k, v in r.items() if not isinstance(v, list)}} for pid, r in d["profiles"].items()]
    import altair as alt

    def panel(knob, title):
        base = alt.Chart().transform_filter(f"datum.noise == '{knob}'")
        line = base.mark_line(point=True).encode(x=alt.X("x:Q", title=title), y=alt.Y("cz_error:Q", title="CZ error 1 − F", axis=alt.Axis(format="%")),
                                                 color="profile:N", tooltip=["profile:N", "x:Q", "cz_error:Q"])
        meas = base.mark_rule(strokeDash=[5, 3]).encode(y="mean(measured):Q", color="profile:N")
        assumed = base.mark_rule(strokeDash=[2, 2], color="#999999").encode(x="mean(assumed):Q")
        return alt.layer(line, meas, assumed)
    chart = alt.hconcat(panel("intensity", "shot-to-shot Rabi error, 1 sigma (%)"), panel("phase", "laser linewidth, white FWHM (kHz)"),
                        data=alt.Data(name="table"))
    return V.document("laser_noise", "CZ error against laser noise",
                      "How does the CZ error move with the assumed laser intensity and phase noise, against the measured error?",
                      "python -m scripts.laser_noise_sweep", [src],
                      [V.table("sweep", rows, units={"x": "% or kHz", "assumed": "% or kHz"}, descriptions={
                          "measured": "measured CZ error of the profile (dashed)", "assumed": "the profile's assumed value"}),
                       V.table("profiles", prof)],
                      [V.figure("overview", "CZ error against laser intensity and phase noise (dashed: measured; dotted: the profile's assumed value)", "sweep", chart)],
                      ["Other noise held at the profile's value. Design document 02, section 9.1."])


def twirl_checks() -> dict:
    d, src = load("twirl_checks")
    checks = [{"check": k, "pass": v["pass"], "detail": v["detail"]} for k, v in d.items() if isinstance(v, dict) and "pass" in v]
    budget = [{"source": k, "error_pct": v} for k, v in d["budget_pct"].items()]
    pauli = [{"pauli": p, "probability": x} for p, x in zip(PAULI2, d["cz"]["pauli2"])] if "pauli2" in d["cz"] else []
    deph = [{"t_us": t, "pz_twirl": z, "pz_analytic": a} for t, z, a in zip(*(d["dephasing"][k] for k in ("t_us", "pz", "pz_analytic")))] if "dephasing" in d else []
    cz = [{"protocol": "time_optimal_two_pulse", **flat({k: v for k, v in d["cz"].items() if k != "pauli2"})},
          {"protocol": "smooth_phase", **flat(d["smooth_phase"])}]
    import altair as alt
    tables = [V.table("checks", checks), V.table("budget", budget, units={"error_pct": "%"}), V.table("cz", cz, units={"duration_us": "us"})]
    figs = [V.figure("budget", "CZ error budget of the model", "budget",
                     alt.Chart().mark_bar().encode(y=alt.Y("source:N", sort="-x", title=None), x=alt.X("error_pct:Q", title="average gate fidelity lost (%)"),
                                                   tooltip=["source:N", "error_pct:Q"]))]
    if pauli:
        tables.append(V.table("pauli2", pauli, descriptions={"probability": "twirled CZ, conditional on survival (order IX..ZZ)"}))
        figs.append(V.figure("pauli2", "Twirled CZ: the 15-entry Pauli channel", "pauli2",
                             alt.Chart().mark_bar().encode(x=alt.X("pauli:N", sort=PAULI2, title="two-qubit Pauli (PPVM order)"),
                                                           y=alt.Y("probability:Q", title="probability"), tooltip=["pauli:N", "probability:Q"])))
    if deph:
        tables.append(V.table("dephasing", deph, units={"t_us": "us"}))
        line = alt.Chart().mark_line(color="black").encode(x=alt.X("t_us:Q", title="idle time t (us)"), y=alt.Y("pz_analytic:Q", title="p_z"))
        pts = alt.Chart().mark_point(filled=True, color="#D55E00").encode(x="t_us:Q", y="pz_twirl:Q", tooltip=["t_us:Q", "pz_twirl:Q", "pz_analytic:Q"])
        figs.append(V.figure("dephasing", f"Pure dephasing: Lindblad + twirl (points) against (1 − exp(−t/T2))/2, T2 = {d['dephasing']['T2_us']:g} us",
                             "dephasing", alt.layer(line, pts)))
    if pauli and deph:
        def sub(fig_id):
            f = next(x for x in figs if x["id"] == fig_id)
            return {**{k: v for k, v in f["spec"].items()}, "title": f["title"].split(":")[0]}
        concat = {"hconcat": [sub("dephasing"), sub("pauli2"), sub("budget")]}
        figs.insert(0, {"id": "overview", "title": "Twirl checks: dephasing, the twirled CZ and its error budget", "table": "dephasing", "spec": concat})
    return V.document("twirl_checks", "Twirl checks and the CZ error budget",
                      "Does the Lindblad-plus-twirl pipeline pass its analytic checks, and where does the CZ error come from?",
                      "python -m scripts.check_twirl", [src], tables, figs, ["Design document 03."])


PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()


def ppvm_validation() -> dict:
    s, ssrc = load("validation/validation_summary")
    neg, nsrc = load("validation/negative_control")
    rd = lambda f: csv_rows(f"validation/{f}")
    table, trunc, sweep = rd("validation_table.csv"), rd("truncation.csv"), rd("sweep_ghz.csv")
    srcs = [ssrc, nsrc] + [V.source(f"design/validation/{f}", rd(f)) for f in ("validation_table.csv", "truncation.csv", "sweep_ghz.csv")]
    import altair as alt
    tables = [V.table("summary", [s]), V.table("negative_control", [{"perturbation": k, "max_abs_diff": v} for k, v in neg.items()]),
              V.table("cases", table), V.table("truncation", trunc), V.table("sweep_ghz", sweep)]
    nsig = V.dots("case", "n_sigma", color="observable", band=3, ytitle="(sampled − reference) / se")
    def sweep_panel(axis: str):
        vals = [r["value"] for r in sweep if r["axis"] == axis]
        log = min(vals) > 0 and max(vals) / min(vals) > 20
        unit = next(r["unit"] for r in sweep if r["axis"] == axis)
        return alt.Chart().transform_filter(f"datum.axis == {axis!r}").transform_fold(["F_ppvm", "F_dm", "F_true_premeasure"], as_=["method", "F"]).mark_line(
            point=True).encode(x=alt.X("value:Q", scale=alt.Scale(type="log") if log else alt.Scale(zero=False), title=f"{axis} ({unit})"),
                               y=alt.Y("F:Q", scale=alt.Scale(zero=False), title="GHZ fidelity"), color="method:N", strokeDash="method:N",
                               tooltip=["axis:N", "value:Q", "method:N", "F:Q"])
    sw = alt.hconcat(*(sweep_panel(a) for a in dict.fromkeys(r["axis"] for r in sweep)), data=alt.Data(name="table"))
    return V.document("ppvm_validation", "PPVM against the density-matrix reference",
                      "Does PPVM reproduce the exact density-matrix values, sampled and exact, and do the negative controls fail as they should?",
                      "python -m scripts.validate_ppvm", srcs, tables,
                      [V.figure("n_sigma", "Sampled values against the reference, in standard errors", "cases", nsig),
                       V.figure("sweep_ghz", "GHZ fidelity: PPVM, density matrix and the true pre-measurement value", "sweep_ghz", sw)],
                      [f"{s['n_rows']} rows over {s['n_cases']} cases: max exact difference {s['max_exact_diff']:.2g}, max |n sigma| "
                       f"{s['max_abs_n_sigma']:.2f}."])


def csv_rows(path: str) -> list[dict]:
    """Rows of design/<path> (a CSV), numbers and booleans parsed; a CSV source's ref is the sha of these rows."""
    import csv
    with open(DESIGN / path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v: str):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"True": True, "False": False}.get(v, v)


def profile_checks() -> dict:
    d, src = load("profile_checks")
    rows = [{"profile": pid, "title": p["title"], **flat({k: v for k, v in p.items() if k != "title"})} for pid, p in d["profiles"].items()]
    for r in rows:
        r["cz_error_model"], r["cz_error_measured"] = 1 - r["cz_F_avg_model"], 1 - r["cz_F_measured"]
    bl = [{"channel": k, "value": v} for k, v in d["bloqade"].items() if k != "version"]
    import altair as alt
    chart = alt.Chart().transform_fold(["cz_error_model", "cz_error_measured"], as_=["which", "error"]).mark_bar().encode(
        x=alt.X("profile:N", title=None), y=alt.Y("error:Q", title="CZ error 1 − F_avg", axis=alt.Axis(format="%")), color="which:N", xOffset="which:N",
        tooltip=["profile:N", "which:N", "error:Q"])
    return V.document("profile_checks", "The twirl on every device profile",
                      "Does the unchanged L2 twirl give each profile a CZ error near its measured value?", "python -m scripts.check_profiles", [src],
                      [V.table("profiles", rows, descriptions={"cz_error_model": "1 − F_avg of the model (the profile's protocol)",
                                                               "cz_error_measured": "1 − measured CZ fidelity"}),
                       V.table("bloqade_defaults", bl, descriptions={"value": f"bloqade-circuit {d['bloqade']['version']} default channel (comparison only)"})],
                      [V.figure("cz_error", "CZ error: model against measured, per profile", "profiles", chart)],
                      [d["finding"], f"Tolerance |model − measured| <= {d['tol_cz']:g}. Design document 02."])


def twirl_offsets() -> dict:
    d, src = load("twirl_offsets")
    rows = [{"offset": ", ".join(f"{k}={v:g}" for k, v in r["params"].items()) or "none", **{k: v for k, v in r.items() if k != "params"}} for r in d["rows"]]
    return V.document("twirl_offsets", "Is the twirled CZ good enough at control offsets?",
                      "At systematic control errors, does the twirled CZ still give the Lindblad logical error?", "python -m scripts.twirl_offsets", [src],
                      [V.table("rows", rows, descriptions={"ratio": "Lindblad / twirled P_fail"})],
                      [V.figure("ratio", "Lindblad over twirled logical error, per offset", "rows",
                                V.dots("offset", "ratio", color="verdict", ytitle="P_fail Lindblad / twirled"))],
                      [f"{d['code']}, pulse {d['pulse']} (validate_model)."])


def move_timing() -> dict:
    d, src = load("move_timing")
    rows = [{**{k: v for k, v in r.items() if k not in ("options", "logical_error_ci")}, "options": json.dumps(r["options"]),
             "logical_error_lo": r["logical_error_ci"][0], "logical_error_hi": r["logical_error_ci"][1]} for r in d["rows"]]
    flags = [{"move_timing": k, **v} for k, v in d["five_qubit_flags"].items()]
    import altair as alt
    pts = alt.Chart().mark_point(filled=True).encode(x=alt.X("round_time_us:Q", title="round time (us)"),
                                                     y=alt.Y("logical_error:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=5), title="P_fail"),
                                                     color="code:N", shape="move_timing:N", tooltip=["label:N", "round_time_us:Q", "logical_error:Q"])
    ci = alt.Chart().mark_rule().encode(x="round_time_us:Q", y="logical_error_lo:Q", y2="logical_error_hi:Q", color="code:N")
    return V.document("move_timing", "Moves timed by their distance",
                      "What does timing each move by its distance (and a maximum acceleration) change in round time and logical error?",
                      "python -m scripts.move_timing", [src],
                      [V.table("rows", rows, units={"round_time_us": "us", "max_accel_um_us2": "um/us^2"},
                               descriptions={"logical_error_lo": "95% Wilson interval, low"}), V.table("five_qubit_flags", flags)],
                      [V.figure("pl_vs_round_time", "Logical error against round time (95% intervals)", "rows", alt.layer(ci, pts))],
                      [f"{d['rounds']} rounds, level {d['level']}, up to {d['stop']['max_shots']:,} shots or {d['stop']['max_errors']} errors."])


def repump_importance() -> dict:
    d, src = load("repump_importance")
    rows = []
    for case, models in d.items():
        reuses, scale = case.replace("reuses", "").split("_scale")
        for model, obs in models.items():
            for o, v in obs.items():
                rows.append({"case": case, "reuses": int(reuses), "scale": int(scale), "model": model, "observable": o, "value": v})
    return V.document("repump_importance", "Do the leakage features Stim text lacks matter?",
                      "At physical rates, how much do repump-at-reset and the joint CZ table change the exact observables?",
                      "python -m scripts.repump_importance", [src], [V.table("observables", rows)],
                      [V.figure("survival", "Survival by model", "observables",
                                alt_filter("datum.observable == 'survival'", V.bars("model", "value", color="case", ytitle="survival")))])


def _fold_dots(cols: list[str], name: str, value: str, title: str):
    """Dots of a few columns of one row (a before/after pair), on an axis that does not start at zero."""
    import altair as alt
    return alt.Chart().transform_fold(cols, as_=[name, value]).mark_point(filled=True, size=80).encode(
        x=alt.X(f"{name}:N", sort=cols, title=None), y=alt.Y(f"{value}:Q", scale=alt.Scale(zero=False), title=title), tooltip=[f"{name}:N", f"{value}:Q"])


def alt_filter(expr: str, chart):
    return chart.transform_filter(expr)


def calibration_demo() -> dict:
    d, src = load("calibration_demo")
    rows = [{"step": "Ramsey update", **flat(d["ramsey_update"])}, {"step": "inverse fit", **flat(d["inverse"])}]
    return V.document("calibration_demo", "A worked calibration update",
                      "What does a Ramsey fit and a CZ benchmark do to the L1 parameters and the CZ fidelity?", "python -m scripts.check_calibration", [src],
                      [V.table("steps", rows)],
                      [V.figure("fidelity", "CZ fidelity before and after the Ramsey update", "steps",
                                alt_filter("datum.step == 'Ramsey update'", _fold_dots(["F_before", "F_after"], "when", "F", "CZ average fidelity")))],
                      [d["bounds"]])


def transport_sizing() -> dict:
    d, src = load("transport_sizing")
    rows = [{**r, "profile": name, "trap": f"{r['trap_khz']} kHz trap", "case": f"{name}, {r['trap_khz']} kHz trap"}
            for name, prof in d["profiles"].items() for r in prof["rows"]]
    cz = [{"profile": name, "cz_pauli": prof["cz_pauli"], "cz_pauli_per_uk": prof["cz_pauli_per_uk"],
           "atom_temperature_uk": prof["atom_temperature_uk"], "assumed_move_heating_quanta": prof["assumed_move_heating_quanta"]} for name, prof in d["profiles"].items()]
    import altair as alt
    ch = alt.Chart().mark_line(point=True).encode(
        x=alt.X("distance_um:Q", title="move distance (um)"),
        y=alt.Y("next_cz_pauli_added:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=5), title="added to the next CZ's Pauli error"),
        color="case:N", tooltip=["case:N", "distance_um:Q", "duration_us:Q", "added_quanta:Q", "added_uk:Q", "next_cz_pauli_added:Q"])
    return V.document("transport_sizing", "Transport heating, sized",
                      "How many motional quanta does a move add, and what would they add to the next CZ?",
                      "python -m scripts.transport_sizing", [src],
                      [V.table("moves", rows, units={"distance_um": "um", "duration_us": "us", "trap_khz": "kHz", "added_uk": "uK"},
                               descriptions={"added_quanta": "quanta the move's acceleration profile leaves in a harmonic trap at that frequency",
                                             "next_cz_pauli_added": "the CZ Pauli error's slope per uK (L2) times the added temperature"}),
                       V.table("cz", cz, units={"atom_temperature_uk": "uK"})],
                      [V.figure("next_cz", "What a move would add to the next CZ, per trap frequency", "moves", ch)],
                      [d["note"], "a range of trap frequencies around L1's trap_freq_radial_khz; coherent motion is read as heat, an "
                       "order-of-magnitude estimate. Gap: docs/gaps.md, \"Transport physics\"."])


def hot_atom_sizing() -> dict:
    d, src = load("hot_atom_sizing")
    rows = [{**r, "profile": name} for name, prof in d["profiles"].items() for r in prof["rows"]]
    per = [{k: v for k, v in {"profile": name, **prof}.items() if k != "rows"} for name, prof in d["profiles"].items()]
    import altair as alt
    fold = alt.Chart().transform_fold(["cz_error_from_spread", "spread_charge", "doppler_charge"], as_=["effect", "added"]).mark_line(point=True).encode(
        x=alt.X("added_quanta:Q", title="quanta added by moves since the last reset, on each atom"),
        y=alt.Y("added:Q", title="added to the CZ's Pauli error"), color="profile:N", strokeDash="effect:N",
        tooltip=["profile:N", "effect:N", "added_quanta:Q", "added:Q"])
    return V.document("hot_atom_sizing", "Hot atoms, sized",
                      "What does a heated atom's CZ pay, and what does the record charge for it?",
                      "python -m scripts.hot_atom_sizing", [src],
                      [V.table("rows", rows, units={"position_sigma_um": "um", "pair_distance_sigma_um": "um", "light_shift_t2star_us": "us"},
                               descriptions={"cz_error_from_spread": "the CZ's Pauli error averaged over the pair's distance spread, less "
                                                                     "the error at the gate spacing",
                                             "spread_charge": "what the record charges for it: its averaged cold entry less the gate "
                                                              "spacing's, plus the position slope per quantum (charged)",
                                             "doppler_charge": "what the record's Doppler slope charges the CZ (charged)",
                                             "unechoed_wait_extra_pz": "an upper bound on the trap light shift's extra dephasing on the "
                                                                       "longest free wait (not charged)"}),
                       V.table("profiles", per, units={"x0_um": "um", "gate_spacing_um": "um", "longest_unechoed_wait_us": "us",
                                                       "t2star_ground_us": "us", "l1_position_sigma_um": "um", "thermal_position_sigma_um": "um",
                                                       "trap_freq_khz": "kHz"})],
                      [V.figure("cz", "Position spread (sized and charged) against the Doppler charge, per added quanta", "rows", fold)],
                      [d["note"], "the position spread takes move_pair_share (assumed) of the moves' motion along the pair; the "
                       "light-shift bound takes all of L1's T2* as thermal, so it is loose. Gap: docs/gaps.md, \"Heating fed forward\"."])


def halo_check() -> dict:
    d, src = load("halo_check")
    single = [{"h": r["h"], "light_shift_mhz": r["light_shift_mhz"], "sign": r["sign"], "pauli_x": r["pauli"][0], "pauli_y": r["pauli"][1],
               "pauli_z": r["pauli"][2], "pauli_total": sum(r["pauli"]), "departure": r["departure"],
               "case": f"light shift {r['light_shift_mhz']:.3g} MHz, sign {r['sign']:+d}"} for r in d["single_atom"]]
    circ = [{**r, "case": f"{r['code']}, light shift {r['light_shift_mhz']:.3g} MHz"} for r in d["circuits"]]
    import altair as alt
    x = alt.X("h:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g"), title="halo intensity fraction h")
    dep = alt.Chart().mark_line(point=True).encode(x=x, y=alt.Y("departure:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=5),
                                                                 title="halo atom's departure per CZ"), color="case:N", tooltip=["case:N", "h:Q", "departure:Q", "pauli_total:Q"])
    pl = alt.Chart().transform_filter("datum.h > 0").mark_line(point=True).encode(
        x=x, y=alt.Y("logical_error:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=5), title="logical error"),
        color="case:N", tooltip=["case:N", "method:N", "h:Q", "logical_error:Q", "acceptance:Q"])
    return V.document("halo_check", "Rydberg light outside the lit zone (halo check)",
                      "How much does Rydberg light leaking outside the lit zone cost an atom that is not in a CZ, and a memory experiment?",
                      "python -m scripts.halo_check", [src],
                      [V.table("single_atom", single, units={"light_shift_mhz": "MHz"}, descriptions={
                          "h": "intensity fraction of the lit zone at the halo atom", "departure": "loss of the halo atom per CZ (Rydberg population left counts as loss)"}),
                       V.table("circuits", circ, units={"light_shift_mhz": "MHz"})],
                      [V.figure("departure", "Halo atom's loss per CZ against the halo intensity", "single_atom", dep),
                       V.figure("logical_error", "Logical error with halo channels, against the halo intensity", "circuits", pl)],
                      list(d["notes"]) + [f"Profile {d['profile']} (light shift {d['light_shift_mhz']:.3g} MHz) in L3's zoned layout; Bluvstein et al. "
                                          f"2023: tail {d['bluvstein_2023']['tail_intensity']:g} behind a {d['bluvstein_2023']['light_shift_mhz']:g} MHz light shift. "
                                          "Gap: docs/gaps.md, \"Zoned layout with single-zone gate parameters\"."])


# ---------------------------------------------------------------------------------------------- checks and overnight
def checks() -> dict:
    """Every z-score the checks report, and the pass or flag of each correctness check (the inspector's overnight list)."""
    zs, verdicts, srcs = [], [], []

    def add(src_name: str, check: str, z, group: str = ""):
        if isinstance(z, (int, float)) and z == z:
            zs.append({"source": src_name, "group": group or src_name, "check": check, "z": z, "abs_z": abs(z)})
    b, s = load("check_422_backend"); srcs.append(s)
    for i, r in enumerate(b["a3"]):
        add("check_422_backend", f"a3 #{i}", r["z"], "PPVM Python API vs sample_stim")
    for i, r in enumerate(b["a4"]):
        add("check_422_backend", f"a4 #{i}", r["z"], "loss-only acceptance vs exact")
        for q in r["per_atom"]:
            add("check_422_backend", f"a4 #{i} atom", q["z"], "per-atom lost fraction vs analytic")
    verdicts.append({"check": "PPVM Python-API path against sample_stim", "passed": max(abs(x["z"]) for x in b["a3"]) < 3, "source": "check_422_backend"})
    cl, s = load("check_correlated_loss"); srcs.append(s)
    for k in ("atom0_lost_first", "atom1_lost_first"):
        add("check_correlated_loss", k, cl[k]["z"], "correlated loss with p2 > 0")
    verdicts.append({"check": "Correlated loss with p2 > 0 (partner already lost)", "passed": not cl["failures"], "source": "check_correlated_loss"})
    g, s = load("check_ghz_compiled"); srcs.append(s)
    for i, r in enumerate(g["rows"]):
        add("check_ghz_compiled", f"row {i}", r["z"], "compiled GHZ vs density matrix")
    verdicts.append({"check": "Compiled GHZ against the density-matrix reference", "passed": g["failures"] == 0, "source": "check_ghz_compiled"})
    po, s = load("check_pauli_order"); srcs.append(s)
    add("check_pauli_order", "max |z| over programs", po["max_abs_z"], "15-entry Pauli order vs density matrix")
    verdicts.append({"check": "Asymmetric Pauli channels (15-entry order) against the density-matrix reference", "passed": po["passed"], "source": "check_pauli_order"})
    for name in ("check_dem", "check_sinter", "check_random_circuits", "check_presampled", "check_feasibility"):
        x, s = load(name); srcs.append(s)
        passed = x.get("passed", not x.get("failures") if not isinstance(x.get("failures"), int) else x["failures"] == 0)
        verdicts.append({"check": name.removeprefix("check_").replace("_", " "), "passed": bool(passed), "source": name})
        if name == "check_sinter":
            for q, z in x["z"].items():
                add(name, q, z, "L5 decoding vs sinter postselection")
        if name == "check_dem":
            for q, z in x["dem_vs_circuit"]["z"].items():
                add(name, q, z, "detector error model vs circuit")
    for f in ("memory_422", "memory_513", "memory_bs"):
        m, s = load(f); srcs.append(s)
        for c in m["checks"]:
            add(f, f"{c.get('experiment', '')} r={c.get('rounds', '')} {c.get('basis', '')} {c.get('quantity', '')}".strip(), c["z"], f"{f}: samplers agree")
        verdicts.append({"check": f"{f}: sampler cross-checks", "passed": all(c["passed"] for c in m["checks"]), "source": f})
    b5, s = load("overnight/B5"); srcs.append(s)
    for i, r in enumerate(b5["summary"]):
        if "z" in r:
            add("overnight/B5", f"summary #{i}", r["z"], "B5 correlated CZ loss vs exact")
    t = V.table("z", zs, descriptions={"z": "(sampled − reference) / standard error, or (a − b) / se of the difference"})
    v = V.table("verdicts", verdicts)
    import altair as alt
    band = alt.Chart().transform_aggregate(n="count()").transform_calculate(lo="-3", hi="3").mark_rect(color="#000000", opacity=0.06).encode(
        x=alt.X("lo:Q", title="z"), x2="hi:Q")
    pts = alt.Chart().mark_tick(thickness=2, opacity=0.7).encode(
        y=alt.Y("group:N", title=None, axis=alt.Axis(labelLimit=320)), x=alt.X("z:Q", title="z"), color="source:N",
        tooltip=["source:N", "group:N", "check:N", "z:Q"])
    return V.document("checks", "Every cross-check, one page",
                      "Do the samplers, backends and models agree with their references, check by check?",
                      "the check_* scripts and the memory studies (python -m scripts.check_memory, scripts.memory, ...)", srcs, [t, v],
                      [V.figure("z", "z-scores of every cross-check (band: |z| <= 3)", "z", alt.layer(band, pts))],
                      [f"{len(zs)} z-scores; largest |z| {max(r['abs_z'] for r in zs):.2f}. A few |z| near 3 are expected among this many."])


OVERNIGHT = {"B1": "Long memories, rounds 1 to 10", "B2": "Sensitivity to each channel class", "B3": "Move time, imaging time and T2",
             "B4": "Cat-preparation variants", "B4_screen": "Cat-preparation variants (screen)", "B5": "Correlated CZ loss",
             "B6": "Device profiles", "B7": "Erasure decoding of a final data loss", "B8": "Repeat-until-success cat preparation",
             "B9": "Feasible AOD passes", "B9_screen": "Feasible AOD passes (screen)", "B10": "Imaging dephasing of spectators",
             "B11": "Cat variants, chosen schedules"}


def overnight() -> dict:
    tables, srcs, notes = [], [], []
    for name, title in OVERNIGHT.items():
        d, s = load(f"overnight/{name}")
        srcs.append(s)
        if isinstance(d, list):
            tables.append(V.table(f"{name}_rows", rows_of(d)))
            continue
        if "summary" in d:
            summ = d["summary"]
            if isinstance(summ, dict) and "rows" in summ:           # B9: a summary with its own rows
                tables.append(V.table(f"{name}_summary", rows_of(summ["rows"])))
                if summ.get("screen_best"):
                    tables.append(V.table(f"{name}_best", rows_of(summ["screen_best"])))
            else:
                tables.append(V.table(f"{name}_summary", rows_of(summ)))
        if d.get("rows") and isinstance(d["rows"][0], dict) and "samplers" in d["rows"][0]:
            tables.append(V.table(f"{name}_points", memory_rows(d["rows"]), units={"total_duration_us": "us"}))
        elif d.get("rows"):
            tables.append(V.table(f"{name}_rows", rows_of(d["rows"])))
        notes.append(f"{name}: {title}.")
    b1 = V.lines("rounds", "logical_error", color="basis", dash="kind", facet="loss", logy=True, ytitle="P_fail (accepted shots)", xint=True)
    b8 = V.lines("rounds", "acceptance", color="k", dash="loss", ytitle="accepted fraction", xint=True)
    figs = [V.figure("B1", "B1: long memories, encoded against two bare atoms", "B1_points",
                     alt_filter("datum.sampler == 'ppvm_sample_stim' || datum.sampler == 'ppvm_gt_api'", b1)),
            V.figure("B8", "B8: repeat-until-success, acceptance against rounds", "B8_rows", b8)]
    return V.document("overnight", "Overnight checks and sweeps (2026-10-14)",
                      "What did the unattended run of 2026-10-14 find about the [[4,2,2]] memory's knobs?",
                      "python -m scripts.overnight_b (B1 to B11)", srcs, tables, figs,
                      ["Tables: design/08_memory_422.md, section 6."] + notes)


RESULTS = {"leakage": ("leakage", leakage), "leakage_spike": ("leakage", leakage_spike),
           "leakage_four_cases": ("leakage", leakage_four_cases), "leakage_channel_comparison": ("leakage", leakage_channel_comparison),
           "leakage_gate_comparison": ("leakage", leakage_gate_comparison), "leakage_logical": ("leakage", leakage_logical),
           "leakage_lone_atom_phase": ("leakage", leakage_lone_atom_phase), "leakage_rydberg_carry": ("leakage", leakage_rydberg_carry),
           "leakage_state_dependent": ("leakage", leakage_state_dependent), "leakage_twirl": ("leakage", leakage_twirl),
           "leakage_twirl_residual": ("leakage", leakage_twirl_residual), "leakage_validation": ("leakage", leakage_validation),
           "honest_twirl": ("twirl", honest_twirl), "honest_twirl_clusters": ("twirl", honest_twirl_clusters),
           "twirl_checks": ("twirl", twirl_checks), "twirl_offsets": ("twirl", twirl_offsets), "laser_noise": ("physics", laser_noise),
           "profile_checks": ("physics", profile_checks), "calibration_demo": ("physics", calibration_demo),
           "full_dm_echo": ("exact", full_dm_echo), "full_dm_spectators": ("exact", full_dm_spectators),
           "ppvm_validation": ("checks", ppvm_validation), "checks": ("checks", checks), "code_checks": ("codes", code_checks),
           "move_timing": ("codes", move_timing), "repump_importance": ("leakage", repump_importance),
           "halo_check": ("physics", halo_check), "transport_sizing": ("physics", transport_sizing), "hot_atom_sizing": ("physics", hot_atom_sizing), "overnight": ("history", overnight)}


# Result files under design/ that no document above reads, and where they are shown instead or why they are not shown.
# The coverage guard (tests/test_result_views.py) fails when a new result file is in none of these.
SHOWN_IN_LAYERS = {
    "memory_422.json": "visualizer L5 (and the [[4,2,2]] inspector page)", "memory_513.json": "visualizer L5",
    "memory_bs.json": "visualizer L5", "ghz_comparison.json": "visualizer Backend", "full_dm/memory_422.json": "visualizer Backend",
    "showcase.json": "the showcase page (design/inspector/showcase.html)",
}
NOT_VIEWED = {
    "architecture_diagram_nodes.json": "the diagram's node list, read by scripts.check_contracts; not a result",
    "regenerate_receipt.json": "the build and commit each regeneration job ran with (scripts.regenerate); provenance, not a result",
    "env_receipt_v020.json": "the commit, PPVM binary digest and machine of the v0.2.0 checkout (scripts.env_receipt, round 5); provenance, not a result",
    "extra_codes_distance_v020.json": "circuit distance to weight 2, durations and heating of the three Paper 2 v6 codes at r = 3 "
                                      "(scripts.extra_codes_distance, round 5 OQ-04); cited in docs/review_2026-11_round5",
    "twirl_warning_diagnostic.json": "the six twirl.py matmuls checked for floating-point flags against an einsum reference "
                                     "(scripts.diagnose_twirl_warnings, round 5 NQ-07); cited in docs/gaps.md",
    "lost_fill.json": "the bias of a fill that was reused per batch (scripts.check_lost_fill), a defect fixed in the decoders; cited in its PR, no number of the stack",
    "paired_loss_unaware.json": "the 2 x 2 counts of the two decoders on the loss rows of memory_bs and memory_513 (scripts.paired_loss_unaware, "
                                "review round 2); its marginals are those rows', shown on their pages",
    "kappa_sizing.json": "the sizing of move_heating_kappa before it was removed (2026-11-25; the script needs 450096d), an input to that decision",
    "kappa_removal.json": "the same programs with kappa, with no heat dephasing and with the trap light shift (scripts.kappa_removal), an input to "
                          "the ruling of 2026-11-25",
    "echo_balance.json": "what balancing the echoes and charging whole stretches changed (scripts.echo_balance), a before and after of the compiler; cited in docs/gaps.md",
    "heat_shape.json": "the Gaussian heat charge against the exact thermal shape on compiled programs (scripts.heat_shape), the size of an approximation; "
                       "cited in docs/gaps.md and oraql.contracts.idle.heat_pz",
    "native_worked_example.json": "the schedule printed in document 04 (scripts.native_schedule); the L3 view shows schedules",
    "full_dm/timing.json": "wall-clock seconds per job, the sidecar scripts.full_dm keeps and the note's cost paragraph reads; not a result",
    "paper2/": "the paper's supplement entries (scripts.paper2_supplements: duty cycle, error budget, CZ scaling, species, BBR and ejection, "
               "state-dependent codes), read by the paper's revision report (docs/review_2026-11_round4/v020_changes_report.md)",
    "time_paper2_engines.json": "the paper's engine times with the machine they ran on (scripts.paper2_supplements timings), a benchmark "
                                "whose result is the time; not a result of the stack",
    "memory_513_flags.json": "the round 4 review's C3 flag study on the five-qubit code at r = 4 (scripts.memory five_qubit_flags: flagged, "
                             "unflagged and duration-padded arms), read by the paper's revision report",
    "overnight/records/": "CalibrationRecords built for the B6 profiles: inputs of the run, not results",
    "operations/": "the operation checks (scripts.check_operations), summarised in design/operations.md; the single-operation viewer pages "
                   "that read them are step 3 of the technical-note plan",
    "circuits/": "the circuit checks (scripts.check_circuits), summarised in design/circuits.md; the small-circuit viewer pages that read "
                 "them are step 3 of the technical-note plan",
}
SKIP_DIRS = ("examples/", "cache/", "bs_cache/")


def coverage() -> tuple[dict, list]:
    """({result file: what shows it}, [result files nothing covers]) over every JSON under design/ outside SKIP_DIRS."""
    read = {s["path"].removeprefix("design/"): f"result {k}" for k in RESULTS for s in build(k)["provenance"]["sources"]}
    shown, missing = {}, []
    for f in sorted(DESIGN.rglob("*.json")):
        rel = f.relative_to(DESIGN).as_posix()
        if any(part in rel for part in SKIP_DIRS):
            continue
        where = read.get(rel) or SHOWN_IN_LAYERS.get(rel) or next((why for k, why in NOT_VIEWED.items() if rel == k or rel.startswith(k)), None)
        shown[rel] = where
        if where is None:
            missing.append(rel)
    return shown, missing


def build(id: str) -> dict:
    if id not in RESULTS:
        raise SystemExit(f"no result {id!r}; results are {sorted(RESULTS)}")
    return RESULTS[id][1]()


def index(docs: dict) -> dict:
    """The catalogue the visualizer lists: id, title, question, topic, figures and tables of each document."""
    return {"results": [{"id": k, "topic": RESULTS[k][0] if k in RESULTS else "layers", "title": d["title"], "question": d["question"],
                         "figures": [f["id"] for f in d["figures"]], "tables": [t["name"] for t in d["tables"]]}
                        for k, d in docs.items()]}


def main(argv=None):
    for id in (sys.argv[1:] if argv is None else argv) or RESULTS:
        d = build(id)
        print(f"{id}: {d['title']}")
        for t in d["tables"]:
            print(f"  table {t['name']}: {len(t['rows'])} rows x {len(t['columns'])} columns")
        for f in d["figures"]:
            print(f"  figure {f['id']}: {f['title']}")


if __name__ == "__main__":
    main()
