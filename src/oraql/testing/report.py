# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Markdown for the generated design document of a memory study: the same sections for every code.

`substitutions(study, check, summary)` returns the `{{name}}` values a document template can use:
  check_table, compile_table, rounds_table, per_round_table, sweep_table, slopes, crosscheck,
  shots, loss_shots, hs_shots, round_ms (first variant) and round_ms_<label> per variant, passes, heat_round;
  with ablations also ablation_table, distance_<default|unflagged>_<rounds>, distance_caveats (the distance rows' caveats,
  verbatim) and witness_unflagged
"""
from __future__ import annotations

from oraql.testing.analysis import bare_error, main_sampler, metrics, variant_of


def e(x, d=2) -> str:
    if x is None or x != x:
        return "–"
    return "0" if x == 0 else (f"{x:.{d}e}" if abs(x) < 1e-2 else f"{x:.{d + 2}f}")


def table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pl(p, se, errors, n) -> str:
    return f"0 of {n:,}" if errors == 0 else f"{e(p)} ± {e(se, 1)}"


def _variants(study, items, key):
    """Header and cell function for the variant column, or nothing for a single-variant study."""
    if not study.variant_key:
        return [], lambda x: []
    return [study.variant_header], lambda x: [study.variant_label(x[key.removeprefix("opt:")])]


def check_table(study, ck: dict) -> str:
    vh, vc = _variants(study, ck["distance"], study.variant_key)
    vs = f", {study.variant_header.lower()} " + " and ".join(study.variant_label(v) for v, _ in study.variant_names) if vh else ""
    rows = [["code algebra: checks commute with stabilizers and logicals, stabilizers are check products, logical pairs", "pass"],
            [f"detectors deterministic, rounds 1–3, both bases{vs}", f"{sum(d['ok'] for d in ck['determinism'])} of {len(ck['determinism'])}"]]
    for d in ck["distance"]:
        label = f"circuit distance, basis {d['basis'].upper()}" + (f", {study.variant_header.lower()} {vc(d)[0]}" if vh else "")
        rows.append([label, f"{d['distance']} ({'exact' if d['distance_exact'] else 'upper bound, at least 3 proved'}; expected {d['expected']}; "
                            f"witness {', '.join(x['fault'] for x in d['examples'])})"])
    rows.append(["contract documents validate, NativeProgram invariants, ProgramDocument round trip, every statement lowered once, "
                 "feasible AOD passes, only allowed L3 diagnostics",
                 f"{len(ck['compile'])} programs (rounds {', '.join(str(r) for r in sorted({c['rounds'] for c in ck['compile']}))}{vs})"])
    return table(["Check (noiseless, `python -m scripts.check_memory " + study.name + "`)", "Result"], rows)


def distance_caveats(study, rows: list) -> str:
    """The distance rows' caveats verbatim, one bullet each; one that holds for some variants only names them first."""
    _, vc = _variants(study, rows, study.variant_key)
    who: dict = {}
    for d in rows:
        for c in d["caveats"]:
            who.setdefault(c, []).append(d)
    out = []
    for c, ds in who.items():
        if len(ds) < len(rows):
            vs = list(dict.fromkeys(v for d in ds for v in vc(d)))
            c = (f"{study.variant_header} {' and '.join(vs)}, " if vs else "") + f"basis {' and '.join(d['basis'].upper() for d in ds)}: {c}"
        out.append(f"- {c}")
    return "\n".join(out)


def compile_table(study, ck: dict) -> str:
    vh, vc = _variants(study, ck["compile"], study.variant_key)
    return table(["Rounds"] + vh + ["Duration (ms)", "Native ops", "CZ", "Moves", "Move passes", "Measurements", "Diagnostics"],
                 [[c["rounds"]] + vc(c) + [f"{c['total_duration_us'] / 1e3:.2f}", c["n_ops"], c["n_cz"], c["n_move"], c["move_passes"],
                                           c["n_measure"], ", ".join(c["diagnostics"]) or "none"] for c in ck["compile"]])


def _row_variant(study, r):
    return [study.variant_label(variant_of(r, study.variant_key))] if study.variant_key else []


def rounds_table(study, R: dict) -> str:
    vh = [study.variant_header] if study.variant_key else []
    ps = R["decoder"] == "postselect"
    head = ["Basis"] + vh + ["Loss", "Rounds", "Duration (ms)"] + (
        ["Accepted", "$P_L$ (accepted)"] if ps else ["$P_L$ decoded", "$P_L$ loss-unaware", "Postselect accepted", "$P_L$ postselected"]) + ["Bare $P_L$"]
    rows = []
    key = lambda r: (r["basis"], not variant_of(r, study.variant_key), r["loss"], r["rounds"])
    for r in sorted([r for r in R["rows"] if r["experiment"] == study.rounds_exp and r["keep"] is None], key=key):
        s = main_sampler(r)
        m = metrics(s)
        cells = [r["basis"].upper()] + _row_variant(study, r) + ["yes" if r["loss"] else "no", r["rounds"], f"{r['total_duration_us'] / 1e3:.2f}"]
        if ps:
            cells += [f"{m['acc']:.4f}", pl(m["p"], m["se"], m["errors"], m["n"])]
        else:
            cells += [pl(m["p"], m["se"], m["errors"], m["n"]), e(s.get("logical_error_loss_unaware")) if r["loss"] else "–",
                      f"{m['acc']:.4f}", e(m["ps"]) if m["ps_n"] else "–"]
        cells.append(e(bare_error(r, study.k)))
        rows.append(cells)
    return table(head, rows)


def per_round_table(study, R: dict) -> str:
    vh = [study.variant_header] if study.variant_key else []
    ps = R["decoder"] == "postselect"
    head = ["Basis"] + vh + ["Loss", "$P_L$ per round"] + ([] if ps else ["Loss-unaware per round"]) + ["Bare per round", "Acceptance per round"]
    return table(head, [[d["basis"].upper()] + ([study.variant_label(d["variant"])] if vh else []) +
                        ["yes" if d["loss"] else "no", f"{e(d['logical_error_per_round'])} ± {e(d['logical_error_per_round_se'], 1)}"] +
                        ([] if ps else [e(d.get("loss_unaware_per_round"))]) + [e(d.get("bare_per_round")), f"{d['acceptance_per_round']:.4f}"]
                        for d in R["per_round"]])


def sweep_table(study, R: dict) -> str:
    vh = [study.variant_header] if study.variant_key else []
    ps = R["decoder"] == "postselect"
    rows = sorted([r for r in R["rows"] if r["experiment"] == study.noise_exp],
                  key=lambda r: (not variant_of(r, study.variant_key), r["noise_scale"]))
    head = vh + ["Noise scale"] + (["Accepted", "$P_L$ (accepted)"] if ps else ["$P_L$ decoded", "Postselect accepted", "$P_L$ postselected (events)"]) + ["Bare $P_L$"]
    out = []
    for r in rows:
        m = metrics(r["samplers"].get("stim_high_stat") or main_sampler(r))
        cells = _row_variant(study, r) + [f"{r['noise_scale']:g}"]
        cells += [f"{m['acc']:.4f}", pl(m["p"], m["se"], m["errors"], m["n"])] if ps else \
            [pl(m["p"], m["se"], m["errors"], m["n"]), f"{m['acc']:.4f}", f"{e(m['ps'])} ({m['ps_errors']})"]
        out.append(cells + [e(bare_error(r, study.k))])
    return table(head, out)


def slopes_text(study, R: dict) -> str:
    if not R["slopes"]:
        return "Too few scales had logical errors to fit a slope."
    parts = []
    for d in R["slopes"]:
        who = f" ({study.variant_header.lower()} {study.variant_label(d['variant'])})" if study.variant_key else ""
        what = "postselected $P_L$" if d["metric"] == "postselect" else "decoded $P_L$"
        parts.append(f"{what}{who}: **{d['slope']:.2f} ± {d['se']:.2f}** over {d['points']} scales")
    return ("The slope of $\\log P_L$ against $\\log s$, fitted with weights $\\sqrt{\\text{events}}$, is " + "; ".join(parts) +
            ". A slope near $t$ means $t$ faults are needed for a logical error.")


def crosscheck_text(study, R: dict) -> str:
    c = R["checks"]
    ok = sum(x["passed"] for x in c)
    return (f"PPVM `sample_stim` and Stim sampled the same lowered circuits with independent seeds: {ok} of {len(c)} comparisons "
            f"(decoded $P_L$ and acceptance) are within {R['z_bound']:.2f} combined SE, the bound at which all {len(c)} pass by "
            f"chance with probability {1 - R['family_wise']:g}, and the largest \\|z\\| is "
            f"{max(abs(x['z']) for x in c):.2f}. Programs with loss run on `run_gt_presampled`, which samples the same distribution "
            "as `run_gt_api` ([check_presampled.py](../scripts/check_presampled.py)).")


def variant_ratio(study, R: dict) -> str:
    """For a two-variant study: range over the noise sweep of P_L(second variant) / P_L(first variant)."""
    if len(study.variant_names) != 2:
        return "–"
    (a, _), (b, _) = study.variant_names
    by = {}
    for r in R["rows"]:
        if r["experiment"] == study.noise_exp:
            m = metrics(r["samplers"].get("stim_high_stat") or main_sampler(r))
            by.setdefault(r["noise_scale"], {})[variant_of(r, study.variant_key)] = m["p"]
    q = [v[b] / v[a] for v in by.values() if a in v and b in v and v[a] > 0]
    return f"{min(q):.2f} to {max(q):.2f}" if q else "–"


def substitutions(study, ck: dict, R: dict) -> dict:
    sub = {"check_table": check_table(study, ck), "compile_table": compile_table(study, ck),
           "rounds_table": rounds_table(study, R), "per_round_table": per_round_table(study, R), "sweep_table": sweep_table(study, R),
           "slopes": slopes_text(study, R), "crosscheck": crosscheck_text(study, R),
           "shots": f"{R['shots']:,}", "loss_shots": f"{R['loss_shots']:,}", "hs_shots": f"{50 * R['shots']:,}",
           "variant_ratio": variant_ratio(study, R)}
    rt = ck["round_time_us"]
    sub["round_ms"] = f"{next(iter(rt.values())) / 1e3:.2f}"
    for k, v in rt.items():
        sub[f"round_ms_{k}"] = f"{v / 1e3:.2f}"
    sub["passes"] = ck["compile"][0]["move_passes"]
    if "ablations" in ck:
        sub["ablation_table"] = table(["Variant", "Preparation checks", "Readout checks", "Flags", "Rounds", "Circuit distance (Z / X)", "Exact"],
                                      [[a["label"], a.get("prep_rounds", "default"), a.get("readout_rounds", "default"),
                                        "off" if a.get("flags") is False else "on", a["rounds"], f"{a['distance_z']} / {a['distance_x']}",
                                        "yes" if a["distance_exact"] else "upper bound"]
                                       for a in ck["ablations"]])
        for a in ck["ablations"]:                # the circuit as a whole, flags on ("default") or off ("unflagged"), nothing else removed
            if "prep_rounds" not in a and "readout_rounds" not in a:
                sub[f"distance_{'unflagged' if a.get('flags') is False else 'default'}_{a['rounds']}"] = f"{a['distance_z']} / {a['distance_x']}"
        for flags in (True, False):              # the distance checks proper, at their own length
            by = {d["basis"]: d for d in ck["distance"] if d.get("flags") is flags}
            if set(by) == {"z", "x"}:
                sub[f"distance_{'default' if flags else 'unflagged'}_{by['z']['rounds']}"] = f"{by['z']['distance']} / {by['x']['distance']}"
        sub["distance_caveats"] = distance_caveats(study, ck["distance"])
        w = next((d for d in ck["distance"] if d.get("flags") is False and d["basis"] == "z"), None)
        if w:
            sub["witness_unflagged"] = " and ".join(f"`{x['fault']}`" for x in w["examples"])
    if "mixed_basis_readout" in ck:
        m = ck["mixed_basis_readout"]
        sub["mixed_assignments"], sub["mixed_best"] = m["assignments"], m["best_checked_with_logical"]
    if "decoder" in ck:
        sub["decoder_table"] = table(["Basis", "Rounds", "Test noise", "Shots", "Distinct syndromes", "Covered by the table", "Agreement",
                                      "$P_L$ BP+OSD", "$P_L$ lookup"],
                                     [[d["basis"].upper(), d["rounds"], f"{d['p']:g}", f"{d['shots']:,}", f"{d['syndromes']:,}",
                                       f"{d['known_fraction']:.3f}", f"{d['agreement']:.4f}", e(d["logical_error_bposd"]), e(d["logical_error_lookup"])]
                                      for d in ck["decoder"]])
    sub["heat_round"] = min((c["rounds"] for c in ck["compile"] if "L3-HEATING-RANGE" in c["diagnostics"]), default="–")
    return sub


def render(template: str, sub: dict) -> str:
    for k, v in sub.items():
        template = template.replace("{{" + k + "}}", str(v))
    assert "{{" not in template, template[template.index("{{"):template.index("{{") + 40]
    return template
