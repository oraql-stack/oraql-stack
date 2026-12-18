# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Build the two layer inspector pages: the [[4,2,2]] memory and the [[16,1,4]] Bacon-Shor memory.

Run: python -m scripts.build_inspector [--artifact DIR]
     (after scripts.check_memory and scripts.memory, for css_4_2_2 and bacon_shor)
Reads the check and memory JSON files, the CalibrationRecord and the example documents, draws the Stim diagrams, and fills
design/templates/inspector.template.html and inspector_bs.template.html (sharing inspector_common.css and .js) into
design/inspector/index.html and design/inspector/bacon_shor.html, which link to each other. With --artifact DIR the
same pages are also written to DIR with the cross-links pointing at the published artifacts.
"""
import json
import sys
from pathlib import Path

from oraql.logical import memory as MM
from oraql.logical import registry as Rg
from oraql.logical import memory_422 as M
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import DESIGN, EXAMPLES, TEMPLATES
from oraql.physical import physical as ph
from oraql.testing.analysis import bare_error, main_sampler, metrics, variant_of
from oraql.testing.studies import CHECKS, STUDIES

OUT = DESIGN / "inspector"
# study -> (template, page under design/inspector, title); the [[4,2,2]] page has its own L5 and overnight tabs
PAGES = {"css_4_2_2": ("inspector.template.html", "index.html", "[[4,2,2]] memory"),
         "bacon_shor": ("inspector_bs.template.html", "bacon_shor.html", "[[16,1,4]] Bacon–Shor"),
         "five_qubit": ("inspector_513.template.html", "five_qubit.html", "[[5,1,3]] five-qubit")}
ARTIFACTS = {"css_4_2_2": "https://claude.ai/artifact/EJCkfn8tjeyxcqTRxx3uuz", "bacon_shor": "https://claude.ai/artifact/3EMZAVN1vJ53TdmfizSFXM",
             "five_qubit": "https://claude.ai/artifact/DdE33SpoMVtVk7nAXtyrQt"}


def overnight() -> dict:
    """Summaries of the overnight checks and sweeps (rows dropped to keep the page small); missing files are skipped."""
    out = {}
    for name in ("check_random_circuits", "check_422_backend", "check_dem", "check_ghz_compiled", "check_feasibility", "check_sinter", "check_pauli_order", "check_correlated_loss"):
        f = DESIGN / f"{name}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if name == "check_422_backend":
                d = {"a3_max_z": max(abs(x["z"]) for x in d["a3"]), "a3_n": len(d["a3"]), "a4_max_z": max(abs(x["z"]) for x in d["a4"]),
                     "a4_atom_max_z": max(abs(q["z"]) for x in d["a4"] for q in x["per_atom"]), "persistence": all(x["persistence"] for x in d["a4"])}
            out[name] = d
    for name in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"):
        f = DESIGN / "overnight" / f"{name}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if name == "B1":
            d["points"] = [{"rounds": r["rounds"], "basis": r["basis"], "loss": r["loss"],
                            "enc": {k: (r["samplers"].get("ppvm_gt_api") or r["samplers"]["ppvm_sample_stim"])[k] for k in ("logical_error", "logical_error_se", "acceptance")},
                            "bare": {k: (r["bare"].get("ppvm_gt_api") or r["bare"]["ppvm_sample_stim"])[k] for k in ("logical_error", "logical_error_se")}}
                           for r in d["rows"]]
        out[name] = {k: v for k, v in d.items() if k != "rows"}
    return out


def common(rec: dict, positions: list, atoms: list) -> dict:
    """Fields the shared L4/L3/L2 panels read."""
    return {"calibration": rec, "positions": positions, "atoms": atoms, "zones": CP.zone_geometry()["zone_y"],
            "spacing_um": ph.get("gate_spacing_um"), "r_min_um": CP.r_min_um(),
            "cz_us": next(p["duration_us"] for p in rec["primitives"] if p["primitive"] == "cz"),
            "heating_quanta": ph.get("move_heating_quanta")}


def examples(prefix: str) -> dict:
    return {k: json.loads((EXAMPLES / f"{prefix}_{k}.json").read_text())
            for k in ("logical_lowering", "program_document", "native_program", "circuit_lowering", "positions")}


def data_422(rec: dict) -> dict:
    one = M.memory_circuit(1, "z", True)
    ex = examples("memory_422")
    atoms = ([{"id": str(i), "label": f"d{i}", "kind": "data"} for i in range(4)]
             + [{"id": str(4 + i), "label": f"a{i}", "kind": "ancilla"} for i in range(4)] + [{"id": "8", "label": "v", "kind": "verifier"}])
    return {**common(rec, ex.pop("positions"), atoms), **ex,
            "results": json.loads((DESIGN / "memory_422.json").read_text()),
            "check": json.loads((DESIGN / "check_422.json").read_text()),
            "timeline_svg": str(one.diagram("timeline-svg")), "detslice_svg": str(one.diagram("detslice-svg")),
            "overnight": overnight()}


def reduce_row(r: dict, k: int, variant_key) -> dict:
    """A results row cut to what the generic page plots (metrics of the main and high-statistics samplers, bare P_L)."""
    s = r["samplers"]
    m = main_sampler(r)
    row = {key: r[key] for key in ("experiment", "rounds", "basis", "loss", "noise_scale", "total_duration_us", "keep")}
    row["variant"] = variant_of(r, variant_key)
    mm = metrics(m)
    row["main"] = {**{key: mm[key] for key in ("p", "se", "acc", "ps", "errors", "n")},
                   "loss_unaware": m.get("logical_error_loss_unaware"), "shots_with_loss": m.get("shots_with_loss"), "shots": m["shots"]}
    if "stim_high_stat" in s:
        h = metrics(s["stim_high_stat"])
        row["hs"] = {key: h[key] for key in ("p", "se", "acc", "ps", "errors", "ps_errors")}
    row["bare"] = bare_error(r, k)
    return row


def data_code(rec: dict, name: str) -> dict:
    """Generic page of one study: code, checks, example documents, results with reduced rows."""
    st, plan = STUDIES[name], CHECKS[name]
    R = json.loads((DESIGN / st.out).read_text())
    kw, rounds, prefix = plan.example
    spec = Rg.get(name, **kw)
    ex = examples(prefix)
    atoms = ([{"id": str(q), "label": f"d{q}", "kind": "data"} for q in spec.data]
             + [{"id": str(a), "label": f"a{k}", "kind": "ancilla"} for k, a in enumerate(spec.ancillas)])
    pre = DESIGN / "check_presampled.json"
    code = spec.code
    return {**common(rec, ex.pop("positions"), atoms), **ex,
            "study": {"name": name, "decoder": st.decoder, "variant_key": st.variant_key,
                      "check_key": (st.variant_key or "").removeprefix("opt:") or None, "variant_names": [list(v) for v in st.variant_names],
                      "variant_header": st.variant_header, "rounds_exp": st.rounds_exp, "noise_exp": st.noise_exp, "z_bound": round(R["z_bound"], 2), "k": st.k},
            "code": {"name": code.name, "n": code.n, "coords": [list(c) for c in code.coords], "checks": list(code.checks),
                     "stabilizers": list(code.stabilizers), "stabilizer_checks": [list(c) for c in code.stabilizer_checks],
                     "logical_z": list(code.logical_z), "logical_x": list(code.logical_x), "distance": code.distance},
            "results": {**{key: R[key] for key in ("per_round", "slopes", "checks", "shots", "loss_shots", "decoder")},
                        "rows": [reduce_row(r, st.k, st.variant_key) for r in R["rows"]]},
            "check": json.loads((DESIGN / plan.out).read_text()),
            "presampled": json.loads(pre.read_text()) if pre.exists() else None,
            "timeline_svg": str(MM.memory_circuit(spec, rounds, "z").diagram("timeline-svg"))}


def render(template: str, data: dict, links: dict) -> str:
    html = (TEMPLATES / template).read_text()
    for k, v in {"COMMON_CSS": (TEMPLATES / "inspector_common.css").read_text(),
                 "COMMON_JS": (TEMPLATES / "inspector_common.js").read_text(), **links}.items():
        html = html.replace("{{" + k + "}}", v)
    html = html.replace("{{DATA}}", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    assert "{{" not in html.replace("{{DATA}}", ""), template
    return html


def links(current: str, hrefs: dict) -> str:
    return "".join(f'<a href="{hrefs[k]}" target="_top">{PAGES[k][2]} inspector ↗</a>' for k in PAGES if k != current)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = RC.load()
    data = {k: data_422(rec) if k == "css_4_2_2" else data_code(rec, k) for k in PAGES}
    targets = [(OUT, {k: v[1] for k, v in PAGES.items()})]
    if argv[:1] == ["--artifact"]:
        targets.append((Path(argv[1]), ARTIFACTS))
    for out, hrefs in targets:
        out.mkdir(parents=True, exist_ok=True)
        for key, (template, page, _) in PAGES.items():
            html = render(template, data[key], {"LINKS": links(key, hrefs)})
            f = out / page
            f.write_text(html)
            print(f"wrote {f} ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
