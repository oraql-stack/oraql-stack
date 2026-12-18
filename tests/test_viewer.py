# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The viewer server (oraql.lab.viewer) and the view_* MCP tools: state validation, the HTTP surface, the event stream
that carries an agent's move to a page, path and Host safety."""
import http.client
import json

import pytest

from oraql.lab import viewer as V


@pytest.fixture
def viewer(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "l1.json").write_text('{"x": 1}')
    (tmp_path / "index.html").write_text("<html></html>")
    (tmp_path.parent / "secret.txt").write_text("no")
    v = V.Viewer(tmp_path, 0)
    yield v
    v.close()


def call(v, method, path, body=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", v.httpd.server_address[1], timeout=60)
    c.request(method, path, body=body, headers={"Host": host} if host else {})
    r = c.getresponse()
    return r.status, r.read()


def test_normalize_checks_fields():
    assert V.normalize({"layer": "L2", "prim": "cz"})["prim"] == "cz"
    for bad in ({"layer": "L9"}, {"job": "../x"}, {"job": ""}, {"layer": "L0"}, {"check": "A b"}, {"profile": "x" * 41}, {"op": -1}, {"op": True}, {"frame": "1"}, {"atom": ""}, {"nope": 1}, {"inject": "1:2:Q"}, {"code": "../x"}):
        with pytest.raises(ValueError):
            V.normalize(bad)


def test_l5_state_and_permalink():
    s = V.normalize({"layer": "L5", "code": "five_qubit", "inject": "1:2:X,2:0:Z"})
    assert V.permalink(s, "http://x") == "http://x/#/L5?code=five_qubit&inject=1%3A2%3AX%2C2%3A0%3AZ"


def test_permalink():
    s = V.normalize({"layer": "L3", "atom": "4", "op": 12})
    assert V.permalink(s, "http://x") == "http://x/#/L3?atom=4&op=12"


def test_result_state_and_permalink():
    s = V.normalize({"layer": "R", "result": "leakage", "figure": "logical_error"})
    assert V.permalink(s, "http://x") == "http://x/#/R?result=leakage&figure=logical_error"
    for bad in ({"result": "../x"}, {"figure": "Logical Error"}, {"result": 3}):
        with pytest.raises(ValueError, match="result|figure"):
            V.normalize(bad)


def test_state_roundtrip_and_agent_pending(viewer):
    viewer.show({"layer": "L3", "op": 7})
    code, body = call(viewer, "GET", "/api/state")
    got = json.loads(body)
    assert code == 200 and got["layer"] == "L3" and got["op"] == 7 and got["agent_pending"] is True
    assert json.loads(call(viewer, "GET", "/api/state")[1])["agent_pending"] is False       # delivered once
    code, _ = call(viewer, "POST", "/api/state", json.dumps({"layer": "L1", "atom": "4"}))
    assert code == 200 and viewer.state["layer"] == "L1" and viewer.state["atom"] == "4" and viewer.state["op"] is None
    assert call(viewer, "POST", "/api/state", json.dumps({"layer": "bad"}))[0] == 400


def test_event_stream_carries_agent_moves(viewer):
    c = http.client.HTTPConnection("127.0.0.1", viewer.httpd.server_address[1], timeout=5)
    c.request("GET", "/api/events")
    r = c.getresponse()
    assert r.status == 200
    import time
    for _ in range(50):
        if viewer.clients:
            break
        time.sleep(0.05)
    viewer.show({"layer": "L2", "prim": "cz"})
    line = r.fp.readline()
    assert line.startswith(b"data: ") and json.loads(line[6:])["prim"] == "cz"
    c.close()


def test_static_files_data_and_safety(viewer):
    assert call(viewer, "GET", "/api/data/L1")[1] == b'{"x": 1}'
    assert call(viewer, "GET", "/")[0] == 200
    assert call(viewer, "GET", "/../secret.txt")[0] == 404
    assert call(viewer, "GET", "/%2e%2e/secret.txt")[0] == 404
    assert call(viewer, "GET", "/api/state", host="evil.example")[0] == 403


def test_tools_over_mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAQL_VIEWER_PORT", "0")
    monkeypatch.setenv("ORAQL_VIEWER_DIR", str(tmp_path))
    monkeypatch.setattr(V, "_viewer", None)
    import asyncio

    from mcp import Client

    from oraql.lab.mcp_server import server

    async def go():
        async with Client(server) as c:
            shown = await c.call_tool("view_show", {"layer": "L2", "prim": "cz"})
            got = await c.call_tool("view_get_state", {})
            bad = await c.call_tool("view_show", {"layer": "L9"})
            nojob = await c.call_tool("view_load", {"job_id": "no-such-job"})
            stored = await c.call_tool("view_load", {"job_id": "leakage"})
            return shown, got, bad, nojob, stored
    (tmp_path / "data" / "results").mkdir(parents=True)
    (tmp_path / "data" / "results" / "leakage.json").write_text("{}")
    shown, got, bad, nojob, stored = asyncio.run(go())
    assert nojob.is_error and "no job" in nojob.content[0].text
    assert stored.structured_content["state"]["layer"] == "R" and "#/R?result=leakage" in stored.structured_content["url"]
    assert shown.structured_content["state"]["prim"] == "cz" and "#/L2?prim=cz" in shown.structured_content["url"]
    assert got.structured_content["state"]["layer"] == "L2"
    assert bad.is_error
    V._viewer.close()


def test_job_route(viewer, tmp_path, monkeypatch):
    jobs = tmp_path / "jobs" / "j1"
    jobs.mkdir(parents=True)
    (jobs / "spec.json").write_text(json.dumps({"base": {"code": "css_4_2_2"}, "axes": {"rounds": [1]}, "decoders": ["postselect"], "level": "fast", "max_shots": 100}))
    (jobs / "state.json").write_text(json.dumps({"state": "done"}))
    (jobs / "stats.csv").write_text("")
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path / "jobs"))
    from oraql.lab import jobs as J
    monkeypatch.setattr(J, "_stats", lambda d: [])
    code, body = call(viewer, "GET", "/api/job/j1")
    got = json.loads(body)
    assert code == 200 and got["job_id"] == "j1" and got["state"] == "done" and got["rows"] == [] and got["model_notes"]
    assert got["doc"]["id"] == "job:j1" and got["doc"]["figures"] == []           # nothing sampled: a document with no figure
    assert call(viewer, "GET", "/api/job/nope")[0] == 404
    assert call(viewer, "GET", "/api/job/..%2Fx")[0] == 404


def test_job_route_serves_loss_free_rows_as_strict_json(viewer, tmp_path, monkeypatch):
    """A loss-free job's empty `loss` class has no logical error: it must arrive as null, since a bare NaN makes the
    page's r.json() throw."""
    import collections

    import sinter

    from oraql.lab import experiment as X
    from oraql.lab import jobs as J
    spec = {"base": {"code": "css_4_2_2"}, "level": "fast", "max_shots": 1000}
    jobs = tmp_path / "jobs" / "j2"
    jobs.mkdir(parents=True)
    (jobs / "spec.json").write_text(json.dumps(spec))
    (jobs / "state.json").write_text(json.dumps({"state": "done"}))
    (jobs / "stats.csv").write_text("")
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path / "jobs"))
    t = X.tasks_for(spec)[0]
    st = sinter.TaskStats(strong_id="x", decoder="ppvm", json_metadata=t.json_metadata, shots=1000, errors=3, discards=10,
                          custom_counts=collections.Counter({"shots:clean": 1000, "errors:postselect": 3, "discards:postselect": 10}))
    monkeypatch.setattr(J, "_stats", lambda d: [st])
    code, body = call(viewer, "GET", "/api/job/j2")

    def no_nan(c):
        raise AssertionError(f"non-JSON constant {c}")
    got = json.loads(body, parse_constant=no_nan)
    assert code == 200 and got["rows"][0]["classes"]["loss"]["logical_error"] is None
    from oraql.lab import views
    views.check(got["doc"])
    assert [f["id"] for f in got["doc"]["figures"]] == ["logical_error", "acceptance"]
    assert got["doc"]["tables"][0]["rows"][0]["errors"] == 3


def test_result_route(viewer, tmp_path, monkeypatch):
    """GET /api/result/<id>: a job's document built from its rows, or an exported document of the site."""
    import collections

    import sinter

    from oraql.lab import experiment as X
    from oraql.lab import jobs as J
    spec = {"base": {"code": "css_4_2_2"}, "axes": {"rounds": [1, 2]}, "level": "fast", "max_shots": 1000}
    jobs = tmp_path / "jobs" / "j3"
    jobs.mkdir(parents=True)
    (jobs / "spec.json").write_text(json.dumps(spec))
    (jobs / "state.json").write_text(json.dumps({"state": "done"}))
    (jobs / "stats.csv").write_text("")
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path / "jobs"))
    stats = [sinter.TaskStats(strong_id=f"x{i}", decoder="ppvm", json_metadata=t.json_metadata, shots=1000, errors=3 + i, discards=10,
                              custom_counts=collections.Counter({"errors:postselect": 3 + i, "discards:postselect": 10}))
             for i, t in enumerate(X.tasks_for(spec))]
    monkeypatch.setattr(J, "_stats", lambda d: stats)
    for path in ("/api/result/j3", "/api/result/job:j3"):
        code, body = call(viewer, "GET", path)
        doc = json.loads(body)
        assert code == 200 and doc["id"] == "job:j3" and doc["question"].endswith("with rounds?")
    assert [r["errors"] for r in doc["tables"][0]["rows"]] == [3, 4]
    assert (jobs / "result.json").exists()                                          # cached once the job is done
    (tmp_path / "data" / "results").mkdir()
    (tmp_path / "data" / "results" / "leakage.json").write_text('{"id": "leakage"}')
    assert json.loads(call(viewer, "GET", "/api/result/leakage")[1]) == {"id": "leakage"}
    assert call(viewer, "GET", "/api/result/nope")[0] == 404
    assert call(viewer, "GET", "/api/result/..%2Fsecret")[0] == 404


def test_check_pages_state_and_permalink():
    s = V.normalize({"layer": "O", "profile": "cs133_radnaev2024", "check": "cz_per_atom"})
    assert V.permalink(s, "http://x") == "http://x/#/O?profile=cs133_radnaev2024&check=cz_per_atom"
    assert V.normalize({"layer": "C", "check": "ghz3"})["check"] == "ghz3"
    for bad in ({"profile": "Cs-133"}, {"check": "../x"}):
        with pytest.raises(ValueError):
            V.normalize(bad)
