# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Result documents (oraql.lab.views, scripts.result_views, scripts.figure): each document is valid, its numbers are the
source file's, every figure renders with marks in it, and the CSV and LaTeX exports carry the values."""
import json
import re

import pytest

from oraql.contracts import estimands as E
from oraql.contracts.estimands import P_FAIL_ANY
from oraql.lab import views as V
from oraql.paths import DESIGN, ROOT
from scripts import figure as FG
from scripts import layer_figures as LF
from scripts import result_views as RV

DOCS = {k: RV.build(k) for k in RV.RESULTS}


def rows(doc: dict, table: str, **match) -> list[dict]:
    return [r for r in V.get_table(doc, table)["rows"] if all(r[k] == v for k, v in match.items())]


def one(doc: dict, table: str, **match) -> dict:
    found = rows(doc, table, **match)
    assert len(found) == 1, (table, match, len(found))
    return found[0]


def src(name: str):
    return json.loads((DESIGN / f"{name}.json").read_text())


@pytest.mark.parametrize("id", RV.RESULTS)
def test_document_is_valid_and_names_its_sources(id):
    d = DOCS[id]
    V.check(d)
    assert d["id"] == id and d["figures"] and d["tables"]
    for s in d["provenance"]["sources"]:
        contents = RV.csv_rows(s["path"].removeprefix("design/")) if s["path"].endswith(".csv") else json.loads((ROOT / s["path"]).read_text())
        assert s["ref"] == V.sha(contents), s["path"]


def test_contract_example_is_a_valid_document():
    from oraql.contracts import resources
    V.check(resources.example("ResultDocument"))


def test_exported_documents_are_valid():
    out = ROOT / "oraql-visualizer" / "public" / "data" / "results"
    index = json.loads((out / "index.json").read_text())
    ids = [r["id"] for r in index["results"]]
    assert ids[:len(RV.RESULTS)] == list(RV.RESULTS)
    assert ids[len(RV.RESULTS):] == [f"layer_{k}" for k in LF.DOCS]           # the layer pages' charts (scripts.layer_figures)
    for r in index["results"]:
        doc = json.loads((out / f"{r['id']}.json").read_text())
        V.check(doc)
        for s in doc["provenance"]["sources"]:     # stored files, so the refs are the same on every platform (CI checks them)
            assert (ROOT / s["path"]).exists(), (r["id"], s["path"])
            contents = RV.csv_rows(s["path"].removeprefix("design/")) if s["path"].endswith(".csv") else json.loads((ROOT / s["path"]).read_text())
            assert s["ref"] == V.sha(contents), (r["id"], s["path"])


def test_numbers_are_the_source_files():
    d, s = DOCS["leakage"], src("leakage")
    r = next(x for x in s["rows"] if x["label"] == "time_optimal_two_pulse/track" and x["decoder"] == "postselect" and x["rounds"] == 1)
    got = one(d, "points", pulse="time_optimal_two_pulse", leakage="track", decoder="postselect", rounds=1)
    assert (got["logical_error"], got["logical_error_se"], got["acceptance"]) == (r["logical_error"], r["logical_error_se"], r["acceptance"])
    assert f"{got['logical_error']:.3e}" in (DESIGN / "leakage.md").read_text()

    d, s = DOCS["leakage_four_cases"], src("leakage_four_cases")
    got = one(d, "cases", case="2 CZ, both in the qubit", quantity="one leaks, one lost")
    assert (got["full"], got["base_ppvm"], got["our_ppvm"]) == (s["2"]["full"]["one leaks, one lost"], s["2"]["base"]["one leaks, one lost"],
                                                                 s["2"]["patch"]["one leaks, one lost"])
    assert one(d, "cases", case="3 CZ after one atom leaked", quantity="Pauli Z on the live atom")["full"] == s["3"]["full"]["pauli"][2]

    d, s = DOCS["leakage_spike"], src("leakage_spike")
    a = s["q1"]["analysis"]["five_qubit"]
    assert [r["ratio"] for r in rows(d, "q1_ratio", code="five_qubit")] == a["ratio"]
    assert one(d, "q1_slopes", code="five_qubit", of="excess")["note"] == "needs two positive points"
    q4 = s["q4"][0]
    got = one(d, "q4", check=f"{q4['atoms']} atoms {q4['basis']} x{q4['scale']:g} {q4['observable']}")
    assert (got["exact_track"], got["run_gt_api_z"]) == (q4["dm"], q4["run_gt_api"]["z"])
    assert [h["count"] for h in rows(d, "q3_gaps", code="bacon_shor")] == s["q3"]["bacon_shor"]["gap_hist"]["counts"]
    assert one(d, "rydberg_records", model="ej4")["p_kl"] == next(r for r in s["rydberg"]["records"] if r["key"] == "ej4")["p_out_joint"][4]

    d, s = DOCS["leakage_logical"], src("leakage_logical")
    v = s["css_4_2_2|r2|x2|z|fast"][0]
    got = one(d, "runs", run="css_4_2_2|r2|x2|z|fast", variant=v["variant"])
    assert (got[P_FAIL_ANY], got[f"{P_FAIL_ANY}_se"], got["scale"], got["rounds"]) == (v[P_FAIL_ANY], v["se"], 2.0, 2)

    d = DOCS["leakage_rydberg_carry"]
    dense = src("leakage_rydberg_carry_dense")["codes"]["css_4_2_2"]["15 us"]
    assert one(d, "bound", schedule="dense schedule", code="css_4_2_2", ejection="15 us")["relative"] == dense["relative"]

    d, s = DOCS["leakage_twirl_residual"], src("leakage_twirl_residual")
    assert one(d, "logical", state="|11>", record="sd_lone")[P_FAIL_ANY] == s["logical"]["|11>"]["sd_lone"][P_FAIL_ANY]

    d, s = DOCS["leakage_validation"], src("leakage_validation")
    assert {r["test"]: r["passed"] for r in V.get_table(d, "summary")["rows"]} == {k: v.get("passed") for k, v in s.items() if k != "provenance"}


def _marks(svg: str) -> int:
    """Drawn marks: a mark group of Vega's SVG that holds at least one shape (an empty mark group has none)."""
    return len(re.findall(r'<g class="mark-(?:symbol|rect|line|rule)[^"]*"[^>]*><(?:path|line)', svg))


@pytest.mark.parametrize("id,fig", [(k, f["id"]) for k, d in DOCS.items() for f in d["figures"]])
def test_every_figure_renders_with_marks(id, fig):
    svg = V.to_svg(DOCS[id], fig)
    assert _marks(svg) >= 1, f"{id}/{fig} draws nothing"
    assert V.to_pdf(DOCS[id], fig).startswith(b"%PDF")


def test_csv_round_trip_and_header():
    for d in DOCS.values():
        for t in d["tables"]:
            text = V.to_csv(d, t["name"], ["commit: test"])
            assert "# commit: test" in text and f"# source: {d['provenance']['sources'][0]['path']}" in text
            assert V.read_csv(text) == t["rows"], (d["id"], t["name"])


def test_latex_values_with_errors():
    assert V.fmt_se(2.235e-4, 1.2e-5) == "2.23(12)\\times10^{-4}"
    assert V.fmt_se(0.8432, 0.0003) == "0.84320(30)"
    assert V.fmt_se(1234, 56) == "1234(56)"
    assert V.fmt_se(0.0996, 0.00996) == "0.100(10)"
    assert V.fmt_se(1.0, None) == "1"
    tex = V.to_latex(DOCS["leakage"], "points", ["pulse", "rounds", "logical_error", "shots"])
    assert "logical\\_error" in tex and "logical\\_error\\_se" not in tex and "2{,}000{,}000" in tex
    r = next(r for r in V.get_table(DOCS["leakage"], "points")["rows"]
             if (r["pulse"], r["leakage"], r["decoder"], r["rounds"]) == ("smooth_phase_sinusoid", "as_loss", "postselect", 1))
    assert f"${V.fmt_se(r['logical_error'], r['logical_error_se'])}$" in tex
    assert tex.count("\\\\") == 1 + len(V.get_table(DOCS["leakage"], "points")["rows"])


def test_check_rejects_broken_documents():
    good = DOCS["leakage"]
    bad = json.loads(json.dumps(good))
    bad["figures"][0]["spec"]["facet"]["column"]["field"] = "no_such_column"
    with pytest.raises(ValueError, match="no_such_column"):
        V.check(bad)
    bad = json.loads(json.dumps(good))
    bad["figures"][0]["table"] = "nope"
    with pytest.raises(ValueError, match="no table"):
        V.check(bad)
    bad = json.loads(json.dumps(good))
    bad["figures"][0]["spec"]["mark"] = "not_a_mark"
    with pytest.raises(ValueError, match="Vega-Lite"):
        V.check(bad)
    bad = json.loads(json.dumps(good))
    del bad["question"]
    with pytest.raises(ValueError, match="question"):
        V.check(bad)


def test_figure_script_writes_files_and_reads_a_sinter_csv(tmp_path):
    import sinter
    out = tmp_path / "figs"
    assert FG.main(["leakage", "logical_error", "points", "--fmt", "pdf,svg,png,csv,tex", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["leakage_logical_error.pdf", "leakage_logical_error.png", "leakage_logical_error.svg",
                                                      "leakage_points.csv", "leakage_points.tex"]
    meta = lambda label, r: dict(label=label, code="css_4_2_2", code_options={}, rounds=r, basis="z", loss=False, scale=1.0,
                                 profile="rb87_evered2023", level="fast")
    stats = [sinter.TaskStats(strong_id=f"{label}{r}", decoder="ppvm", json_metadata=meta(label, r), shots=10_000, errors=10 * r + k,
                              discards=100, seconds=1.0) for k, label in enumerate(("a", "b")) for r in (1, 2, 3)]
    csv = tmp_path / "stats.csv"
    csv.write_text(sinter.CSV_HEADER + "\n" + "\n".join(s.to_csv_line() for s in stats) + "\n")
    assert FG.main(["--stats", str(csv), "--fmt", "svg,csv", "--out", str(out)]) == 0
    doc = json.loads((out / "stats.json").read_text())
    V.check(doc)
    pts = V.get_table(doc, "points")["rows"]
    assert len(pts) == 6 and {r["label"] for r in pts} == {"a", "b"}
    assert one(doc, "points", label="b", rounds=3)["errors"] == 31
    assert (out / "stats_logical_error.svg").exists() and (out / "stats_points.csv").exists()
    with pytest.raises(SystemExit, match="no figure or table"):
        FG.main(["leakage", "nope", "--out", str(out)])


def test_every_result_file_has_a_page_or_a_reason():
    """The coverage guard: a new JSON under design/ needs an adapter in scripts/result_views.py, a layer view, or a reason."""
    shown, missing = RV.coverage()
    assert not missing, f"no result document reads {missing}; add an adapter, or an entry in SHOWN_IN_LAYERS or NOT_VIEWED"
    assert len(shown) > 50


def test_numbers_of_the_phase_3_documents():
    d, s = DOCS["profile_checks"], src("profile_checks")
    got = one(d, "profiles", profile="rb87_evered2023")
    assert (got["counts_entries"], got["cz_F_measured"]) == (s["profiles"]["rb87_evered2023"]["counts"]["entries"], 0.9948)
    assert got["cz_error_model"] == pytest.approx(1 - s["profiles"]["rb87_evered2023"]["cz"]["F_avg_model"])

    d, s = DOCS["laser_noise"], src("laser_noise")
    assert [r["cz_error"] for r in rows(d, "sweep", profile="cs133_radnaev2024", noise="phase")] == s["profiles"]["cs133_radnaev2024"]["width"]

    d, s = DOCS["honest_twirl"], src("honest_records")
    got = one(d, "channels", channel="CZ pair", record="twirl")
    assert (got["dishonest"], got["inputs"]) == (s["channels"]["CZ pair"]["twirl"]["dishonest"], s["channels"]["CZ pair"]["twirl"]["inputs"])

    d = DOCS["code_checks"]
    assert {r["code"] for r in V.get_table(d, "codes")["rows"]} == {"css_4_2_2", "bacon_shor", "five_qubit", "rotated_surface", "unrotated_surface"}
    assert all(r["distance"] == r["expected"] for r in V.get_table(d, "distance")["rows"])

    d = DOCS["checks"]
    z = V.get_table(d, "z")["rows"]
    assert len([r for r in z if r["source"] == "memory_422"]) == len(src("memory_422")["checks"])
    assert max(r["abs_z"] for r in z if r["source"] == "check_ghz_compiled") == pytest.approx(max(abs(r["z"]) for r in src("check_ghz_compiled")["rows"]))

    d, s = DOCS["overnight"], json.loads((DESIGN / "overnight" / "B1.json").read_text())
    pts = V.get_table(d, "B1_points")["rows"]
    r0 = s["rows"][0]
    got = next(p for p in pts if p["config"] == r0["key"] and p["kind"] == "encoded" and p["sampler"] == "ppvm_sample_stim")
    assert got["logical_error"] == r0["samplers"]["ppvm_sample_stim"]["logical_error"]

    d, s = DOCS["halo_check"], src("halo_check")
    assert [r["departure"] for r in V.get_table(d, "single_atom")["rows"]] == [r["departure"] for r in s["single_atom"]]

    d, s = DOCS["full_dm_spectators"], src("full_dm/spectator_graph")
    assert [r["logical_error"] for r in V.get_table(d, "rows")["rows"]] == [r["result"]["logical_error"] for r in s["rows"]]


def test_design_figures_come_from_the_documents():
    """fig/laser_noise.png and fig/twirl_checks.png are the documents' overview figures (the scripts call views.to_png)."""
    for doc in ("laser_noise", "twirl_checks"):
        assert V.get_figure(DOCS[doc], "overview")
    for script, doc in (("laser_noise_sweep", "laser_noise"), ("check_twirl", "twirl_checks")):
        text = (ROOT / "scripts" / f"{script}.py").read_text()
        assert f'RV.build("{doc}"), "overview"' in text and "matplotlib" not in text


def test_failure_columns_name_their_estimand():
    """C4 (round 4): `p_L` meant the any-observable failure in one place and the per-observable mean in another. A column
    names the estimand, and a document with a `p_L` or `p_l` column is refused."""
    names = {c["name"] for d in DOCS.values() for t in d["tables"] for c in t["columns"]}
    assert not names & E.FORBIDDEN and P_FAIL_ANY in names
    doc = V.document("x", "x", "x", "python -m x", [], [V.table("t", [{P_FAIL_ANY: 1e-3}])], [])
    for bad in ("p_L", "p_l_se"):
        doc["tables"][0] = V.table("t", [{bad: 1e-3}])
        with pytest.raises(ValueError, match="ambiguous"):
            V.check(doc)
    assert E.describe("logical_error").endswith(f"({P_FAIL_ANY})")
