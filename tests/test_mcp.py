# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The oraql-lab MCP server (docs/mcp.md), through the in-memory MCP client and once over a real stdio subprocess.

The tools are thin wrappers over oraql.lab; these tests check the protocol surface: tool list and schemas, structured
results, tool errors with their messages, the job lifecycle at level "fast" (Stim, no PPVM needed), images and
resources."""
import asyncio
import json
import sys
import time

import pytest

TOOLS = {"list_options", "describe_device", "describe_pulse", "compile_report", "start_experiment", "experiment_status",
         "experiment_results", "compare", "fit_scaling", "plot_experiment", "export_job", "cancel_experiment",
         "list_experiments", "fit_parameter", "compare_detectors", "export_samples", "error_budget", "budget_report",
         "pulse_budget", "race_pulses", "validate_model", "check_operations", "check_circuits", "resource_estimate", "view_show", "view_load", "view_get_state"}
PROMPTS = {"model_vs_measurement", "decoder_comparison", "export_for_my_decoder", "compare_pulses_for_code",
           "architecture_tradeoff", "guide_technical_note"}


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAQL_LAB_PLUGINS", "")             # what the server sets; restored after the test
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setenv("ORAQL_LAB_WORKERS", "2")
    monkeypatch.setenv("ORAQL_LAB_DATA", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    from oraql.lab.mcp_server import server as s
    return s


def run(server, calls):
    """Run `calls(client)` (an async function) against the server in memory."""
    from mcp import Client

    async def main():
        async with Client(server) as c:
            return await calls(c)
    return asyncio.run(main())


def call(server, name, args=None):
    async def calls(c):
        return await c.call_tool(name, args or {})
    return run(server, calls)


def ok(result) -> dict:
    assert not result.is_error, [getattr(b, "text", b) for b in result.content]
    return result.structured_content


def error_text(result) -> str:
    assert result.is_error
    return " ".join(getattr(b, "text", "") for b in result.content)


def test_tools_and_schemas(server):
    async def calls(c):
        return (await c.list_tools()).tools
    tools = {t.name: t for t in run(server, calls)}
    assert set(tools) == TOOLS
    schema = tools["start_experiment"].input_schema
    assert schema["required"] == ["experiment"]
    assert tools["describe_pulse"].description.startswith("What the L2 twirl makes of a CZ pulse")


def test_catalogue_and_reports(server):
    o = ok(call(server, "list_options"))
    assert {p["id"] for p in o["profiles"]} >= {"rb87_evered2023", "cs133_radnaev2024"}
    assert {c["name"] for c in o["codes"]} == {"css_4_2_2", "bacon_shor", "five_qubit", "repetition", "rotated_surface", "unrotated_surface"}
    rs = next(c for c in o["codes"] if c["name"] == "rotated_surface")
    assert rs["options"]["d"] == {"default": 3, "type": "int"} and rs["distance_option"] == "d"
    assert "pymatching" in o["decoders"]["sinter"] and o["plugins"] == [] and o["levels"] == ["fast", "full"]
    d = ok(call(server, "describe_pulse"))
    assert d["name"] == "time_optimal_two_pulse" and d["top_paulis"][0]["pauli"] in ("IZ", "ZI", "ZZ")
    dev = ok(call(server, "describe_device", {"overrides": {"t2star_rydberg_us": 100.0}}))
    assert dev["overridden"] == ["t2star_rydberg_us"] and dev["cz"]["F_avg"] > d["F_avg"]
    r = ok(call(server, "compile_report", {"config": {"code": "five_qubit", "rounds": 2}}))
    assert r["atoms"] == 7 and r["detectors"] == 20 and {x["code"] for x in r["diagnostics"]} >= {"L3-HEATING-RANGE"}


@pytest.mark.parametrize("name, args, needle", [
    ("describe_pulse", {"pulse": "os:getcwd"}, "allowlist"),
    ("describe_pulse", {"pulse": "no_such_pulse"}, "unknown pulse reference"),
    ("describe_pulse", {"pulse": '{"version": "1"}'}, "not a valid Pulser sequence"),
    ("describe_device", {"overrides": {"no_such_parameter": 1.0}}, "not in profile"),
    ("start_experiment", {"experiment": {"base": {"nonsense": 1}, "level": "fast"}}, "unknown experiment field"),
    ("start_experiment", {"experiment": {"decoders": ["nope"], "level": "fast"}}, "unknown decoder"),
    ("start_experiment", {"experiment": {"level": "fast", "max_shots": 10 ** 12}}, "ORAQL_LAB_MAX_SHOTS"),
    ("experiment_status", {"job_id": "no-such-job"}, "no job"),
    ("experiment_results", {"job_id": "../outside"}, "no job"),
    ("experiment_results", {"job_id": "..\\outside"}, "no job"),
    ("experiment_status", {"job_id": "a/../../outside"}, "no job"),
    ("compare_detectors", {"config": {"code": "css_4_2_2"}, "measured": {"path": "../x.b8"}}, "outside the data directory"),
    ("compare_detectors", {"config": {"code": "css_4_2_2"}, "measured": {"path": "missing.b8"}}, "not found"),
    ("export_samples", {"config": {"code": "css_4_2_2"}, "format": "csv"}, "format"),
    ("export_samples", {"config": {"code": "css_4_2_2"}, "shots": 10 ** 12}, "ORAQL_LAB_MAX_SHOTS"),
    ("fit_parameter", {"measured": {"value": 0.5}, "parameter": "t2star_rydberg_us", "bounds": [2, 4]}, "widen them"),
    ("fit_parameter", {"measured": {"quantity": "t1", "value": 1}, "parameter": "t2star_rydberg_us", "bounds": [2, 4]}, "supported"),
    ("check_circuits", {"circuits": ["no_such_circuit"]}, "unknown circuits"),
    ("check_circuits", {"levels": ["slow"]}, "use fast, ppvm"),
    ("check_circuits", {"shots": 10 ** 12}, "ORAQL_LAB_MAX_SHOTS"),
])
def test_errors_say_what_to_change(server, name, args, needle):
    assert needle in error_text(call(server, name, args))


def test_check_circuits_reproduces_the_committed_check(server):
    """Seeded as scripts.check_circuits is, a call on a reference profile returns the committed document's sections."""
    from oraql.paths import DESIGN
    from scripts.note_acceptance import differences
    r = ok(call(server, "check_circuits", {"profile": "rb87_evered2023", "circuits": ["ghz3"]}))
    doc = r["circuits"]["ghz3"]
    assert r["passed"] and doc["trajectory"]["violations"] == []
    stored = json.loads((DESIGN / "circuits" / "rb87_evered2023.json").read_text())["circuits"]["ghz3"]
    assert differences(doc, stored, exact=True) == []


def test_job_lifecycle_at_the_fast_level(server):
    exp = {"base": {"code": "css_4_2_2"}, "axes": {"rounds": [1, 2]}, "decoders": ["postselect", "postselect_erasure"],
           "level": "fast", "max_shots": 4000}
    job = ok(call(server, "start_experiment", {"experiment": exp}))
    assert job["tasks"] == 2
    t0 = time.time()
    while (st := ok(call(server, "experiment_status", {"job_id": job["job_id"]})))["state"] == "running":
        assert time.time() - t0 < 300
        time.sleep(1)
    assert st["state"] == "done", st
    res = ok(call(server, "experiment_results", {"job_id": job["job_id"]}))
    assert len(res["rows"]) == 4 and {r["decoder"] for r in res["rows"]} == {"postselect", "postselect_erasure"}
    assert any("Jandura and Pupillo" in n for n in res["model_notes"])
    cmp = ok(call(server, "compare", {"job_id": job["job_id"], "a": {"decoder": "postselect", "rounds": 2},
                                      "b": {"decoder": "postselect_erasure", "rounds": 2}}))
    assert cmp["same_samples"] and cmp["logical_error_diff"] == 0 and not cmp["significant"]    # no loss at level fast
    fit = ok(call(server, "fit_scaling", {"job_id": job["job_id"], "x": "rounds"}))
    assert len(fit["fits"]) == 2 and all("error_per_round" in f for f in fit["fits"])
    est = ok(call(server, "resource_estimate", {"job_id": job["job_id"], "target": 1e-3}))
    assert len(est["estimates"]) == 2 and est["assumptions"] and all(e["atoms"] == 9 for e in est["estimates"])
    img = call(server, "plot_experiment", {"job_id": job["job_id"]})
    assert not img.is_error and type(img.content[0]).__name__ == "ImageContent"
    from oraql.lab import jobs as J
    from oraql.lab import views
    doc = json.loads((J.root() / job["job_id"] / "result.json").read_text())        # written when the job finished
    views.check(doc)
    assert doc == J.result_document(job["job_id"]) and len(doc["tables"][0]["rows"]) == 4
    ex = ok(call(server, "export_job", {"job_id": job["job_id"]}))
    assert {"spec.json", "stats.csv", "reproduce.py", "versions.json"} <= set(ex["files"])
    assert any(j["job_id"] == job["job_id"] for j in ok(call(server, "list_experiments"))["jobs"])
    big = ok(call(server, "start_experiment", {"experiment": dict(exp, max_shots=10 ** 7, axes={"rounds": [3]})}))
    assert ok(call(server, "cancel_experiment", {"job_id": big["job_id"]}))["state"] == "cancelled"


@pytest.fixture
def finished_job(tmp_path, monkeypatch):
    """A job directory whose sampling is over (stats fixed, no state.json yet), and a `generated` that counts the
    documents built, so two builds of the same rows never compare equal, whatever the clock says."""
    import itertools

    import sinter

    from oraql.lab import experiment as X
    from oraql.lab import jobs as J
    from oraql.lab import views as V
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path / "jobs"))
    spec = {"base": {"code": "css_4_2_2"}, "axes": {"rounds": [1, 2]}, "decoders": ["postselect"], "level": "fast", "max_shots": 1000}
    d = tmp_path / "jobs" / "j"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(spec))
    stats = [sinter.TaskStats(strong_id=f"x{i}", decoder="ppvm", json_metadata=t.json_metadata, shots=1000, errors=3 + i, discards=10)
             for i, t in enumerate(X.tasks_for(spec))]
    monkeypatch.setattr(J, "_stats", lambda d: stats)
    monkeypatch.setattr(sinter, "collect", lambda **kw: stats)
    build, builds = V.from_stats, itertools.count(1)
    monkeypatch.setattr(V, "from_stats", lambda rows, **kw: build(rows, **dict(kw, generated=f"2026-11-24T00:00:{next(builds):02d}Z")))
    return d


@pytest.mark.parametrize("x", [None, "rounds"])
def test_the_first_result_document_of_a_job_is_kept(finished_job, monkeypatch, x):
    """A server asked for the document (or for its figure: plot_experiment names the default axis) between the job
    process's state.json and its result.json: whoever finishes first writes the file, and both get that document."""
    from oraql.lab import jobs as J
    from oraql.lab import views as V
    build, served = V.from_stats, []

    def while_the_job_builds(rows, **kw):
        doc = build(rows, **kw)                                  # the job process has its document, not yet written
        monkeypatch.setattr(V, "from_stats", build)
        served.append(J.result_document("j", x))                 # the server builds and writes one meanwhile
        return doc
    monkeypatch.setattr(V, "from_stats", while_the_job_builds)
    J._run(finished_job)
    first = json.loads((finished_job / "result.json").read_text())
    assert served == [first] and first["provenance"]["generated"].endswith(":02Z")
    assert J.result_document("j") == J.result_document("j", "rounds") == first     # and later requests do not replace it
    assert json.loads((finished_job / "result.json").read_text()) == first
    assert {p.name for p in finished_job.iterdir()} == {"spec.json", "state.json", "result.json"}


def test_an_interrupted_write_leaves_no_partial_result_document(finished_job, monkeypatch):
    import pathlib

    from oraql.lab import jobs as J
    (finished_job / "state.json").write_text(json.dumps({"state": "done"}))

    def interrupted(path, text, *a, **kw):
        with open(path, "w") as f:
            f.write(text[:len(text) // 2])
        raise OSError("disk full")
    with monkeypatch.context() as m:
        m.setattr(pathlib.Path, "write_text", interrupted)
        with pytest.raises(OSError, match="disk full"):
            J.result_document("j")
    assert {p.name for p in finished_job.iterdir()} == {"spec.json", "state.json"}
    assert J.result_document("j") == json.loads((finished_job / "result.json").read_text())


def test_the_first_document_is_kept_without_hard_links(finished_job, monkeypatch):
    """Some file systems have none: the document is still written, whole, and a later build does not replace it."""
    import os

    from oraql.lab import jobs as J
    (finished_job / "state.json").write_text(json.dumps({"state": "done"}))

    def unsupported(*a, **kw):
        raise PermissionError("no hard links here")
    monkeypatch.setattr(os, "link", unsupported)
    first = J.result_document("j")
    assert J.result_document("j", "rounds") == first == json.loads((finished_job / "result.json").read_text())
    assert {p.name for p in finished_job.iterdir()} == {"spec.json", "state.json", "result.json"}


@pytest.mark.parametrize("left", ['{"schema_version": "0.2.0", "id": "job:j", "tit', "", '{"id": "job:j"}', '{"state": "done"}'])
def test_a_cut_short_or_invalid_result_document_is_rebuilt(finished_job, left):
    """ACT-36: a result.json left cut short (a crash before the atomic write), empty or not a result document is read as
    missing: the document is rebuilt and replaces it, and is kept from then on."""
    from oraql.lab import jobs as J
    (finished_job / "state.json").write_text(json.dumps({"state": "done"}))
    (finished_job / "result.json").write_text(left)
    doc = J.result_document("j")
    assert doc["id"] == "job:j" and json.loads((finished_job / "result.json").read_text()) == doc == J.result_document("j")
    assert {p.name for p in finished_job.iterdir()} == {"spec.json", "state.json", "result.json"}


def test_a_cut_short_state_file_is_no_state(finished_job):
    from oraql.lab import jobs as J
    (finished_job / "state.json").write_text('{"sta')
    assert J.status("j")["state"] == "failed"                # no process: ended without a result


def test_a_job_document_names_its_build(finished_job):
    """C19: provenance.build carries the PPVM build (or None without one) and the package versions."""
    from oraql.lab import jobs as J
    (finished_job / "state.json").write_text(json.dumps({"state": "done"}))
    b = J.result_document("j")["provenance"]["build"]
    assert set(b) == {"ppvm", "versions", "pydantic_override"} and b["versions"]["oraql-lab"]
    assert "built_at" not in (b["ppvm"] or {})


def test_resources(server):
    async def calls(c):
        guide = await c.read_resource("oraql://guide/experiment")
        schema = await c.read_resource("oraql://schemas/calibration_record.json")
        return guide.contents[0].text, schema.contents[0].text
    guide, schema = run(server, calls)
    assert "axes" in guide and json.loads(schema)["title"] == "CalibrationRecord"


def test_the_server_runs_over_stdio(tmp_path):
    from mcp import Client, StdioServerParameters

    async def main():
        params = StdioServerParameters(command=sys.executable, args=["-m", "oraql.lab.mcp_server"],
                                       env={"ORAQL_LAB_JOBS": str(tmp_path), "PATH": "/usr/bin:/bin"})
        async with Client(params) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            opts = (await c.call_tool("list_options", {})).structured_content
            return names, opts
    names, opts = asyncio.run(main())
    assert names == TOOLS and opts["plugins"] == []


def test_a_pulser_sequence_can_be_sent_as_an_object_or_as_text(server):
    pytest.importorskip("pulser")
    from test_lab import time_optimal_pulser
    text = time_optimal_pulser().to_abstract_repr()
    as_obj = ok(call(server, "describe_pulse", {"pulse": json.loads(text)}))
    as_text = ok(call(server, "describe_pulse", {"pulse": text}))
    assert as_obj["segments"] == as_text["segments"] == 2 and as_obj["noiseless_infidelity"] < 1e-3


def test_prompts(server):
    async def calls(c):
        names = {p.name for p in (await c.list_prompts()).prompts}
        text = (await c.get_prompt("model_vs_measurement", {"measured_summary": "CZ 0.9948"})).messages[0].content.text
        return names, text
    names, text = run(server, calls)
    assert names == PROMPTS and "fit_parameter" in text and "CZ 0.9948" in text


def test_data_tools_through_mcp(server, tmp_path):
    import shutil
    cfg = {"code": "css_4_2_2", "rounds": 2}
    ex = ok(call(server, "export_samples", {"config": cfg, "shots": 20000}))
    assert "README.md" in ex["files"] and ex["postselection"]["shots"] == 20000
    shutil.copy(f"{ex['dir']}/detection_events.b8", tmp_path / "data" / "measured.b8")
    cmp = ok(call(server, "compare_detectors", {"config": cfg, "measured": {"path": "measured.b8"}, "shots": 40000}))
    assert cmp["consistent"] and cmp["detectors"] == 8 and any("Jandura" in n for n in cmp["model_notes"])
    from oraql.physical import physical as ph
    doc = dict(ph.to_document(), profile_id="lab_x")                             # a lab's own copy of the Rb-87 profile
    dev = ok(call(server, "describe_device", {"physical": doc}))
    assert dev["profile"] == "lab_x" and dev["warnings"] == []


def test_error_budget_job_through_mcp(server):
    job = ok(call(server, "error_budget", {"config": {"code": "css_4_2_2"}, "max_shots": 40000, "target_rse": 0.0}))
    assert job["tasks"] == 7
    t0 = time.time()
    while ok(call(server, "experiment_status", {"job_id": job["job_id"]}))["state"] == "running":
        assert time.time() - t0 < 600
        time.sleep(1)
    rep = ok(call(server, "budget_report", {"job_id": job["job_id"]}))
    (b,) = rep["budget"]
    assert {c["cls"] for c in b["classes"]} == {"cz", "1q", "move", "idle", "reset", "readout"}
    gain = {c["cls"]: c["acceptance_gain"] for c in b["classes"]}
    # measured at 200k shots on 2026-11-13 (lane-routing motion compiler, a longer round): without reset noise acceptance rises
    # 2.6 points, without idle noise 2.0, without CZ noise 2.0 (idle and CZ tie), the rest <= 0.9
    ranked = sorted(gain, key=gain.get)
    assert ranked[-1] == "reset" and set(ranked[-3:]) == {"reset", "idle", "cz"}


def wait(server, job_id, limit=1800):
    """Poll a job until it leaves `running`. `limit` guards against a hung job, not against a slow runner: the pulse race
    takes about 3 minutes on a laptop and about 10 on the CI runners, where 600 s failed three runs of 2026-11."""
    t0 = time.time()
    while (st := ok(call(server, "experiment_status", {"job_id": job_id})))["state"] == "running":
        assert time.time() - t0 < limit
        time.sleep(1)
    return st


def test_pulse_designer_tools_through_mcp(server):
    b = ok(call(server, "pulse_budget", {}))
    assert b["name"] == "time_optimal_two_pulse" and "Rydberg T1" in b["sources"] and b["total"]["error"] > 0
    job = ok(call(server, "race_pulses", {"base": {"code": "css_4_2_2", "rounds": 1}, "level": "fast",
                                          "pulses": [{"label": "to", "pulse": "time_optimal_two_pulse"},
                                                     {"label": "not a cz here", "pulse": "sinusoid_v3p43"}],
                                          "max_shots": 80_000, "first_shots": 5_000, "metric": "acceptance"}))
    assert wait(server, job["job_id"])["state"] == "done"
    race = ok(call(server, "experiment_results", {"job_id": job["job_id"]}))["race"]
    assert race["winner"] == "to" and race["stages"][0]["dropped"] == ["not a cz here"]
    # the happy path is tests/test_design_tools.py::test_validate_model_on_the_422_memory; here the tool's refusal
    assert "11 atoms" in error_text(call(server, "validate_model", {"config": {"code": "bacon_shor"}}))


def test_architect_layout_axis_through_mcp(server):
    rep = ok(call(server, "compile_report", {"config": {"code": "bacon_shor", "rounds": 1, "layout": "fixed"}}))
    assert rep["layout"] == "fixed"
    opts = ok(call(server, "list_options"))
    assert opts["layouts"] == ["auto", "fixed", "mobile"] and opts["race_defaults"]["z_drop"] == 3.0


def test_physics_options_are_shown_everywhere(server):
    """Every physics option, with what its default assumes, is in list_options, in the model notes of a result, in
    compile_report and in docs/mcp.md."""
    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import PHYSICS_OPTIONS
    from oraql.paths import ROOT
    o = ok(call(server, "list_options"))
    assert set(o["physics_options"]) == set(PHYSICS_OPTIONS)
    note = X.model_notes({"base": {"code": "css_4_2_2"}, "level": "fast"})[0]
    rep = X.compile_report({"code": "css_4_2_2", "compile": {"echo": True}})
    doc = (ROOT / "docs" / "mcp.md").read_text()
    for k, opt in PHYSICS_OPTIONS.items():
        assert k in note and opt["default_assumes"] in note
        assert k in rep["physics_options"] and opt["default_assumes"] in doc
    assert rep["physics_options"]["echo"] is True and "echo=true" in rep["physics_note"]
