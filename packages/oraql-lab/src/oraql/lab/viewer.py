# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Local viewer server: serves the oraql-visualizer site and holds the one shared view state, so a user in the browser and
an agent calling `view_show` / `view_get_state` (oraql.lab.mcp_server) look at the same thing.

The state is a small dict (layer, atom, op, prim, frame), the same object the page keeps in its URL hash. The browser pushes
its changes with POST /api/state and receives the agent's through the event stream GET /api/events (server-sent events).
GET /api/data/<layer> serves the exported layer data from the site directory, GET /api/result/<id> a result document (a
job's, built from its rows, or an exported one), GET /api/job/<id> a job's rows and document. Everything binds to 127.0.0.1, rejects other
Host headers (DNS rebinding) and reads only inside the site directory. Standard library only; no jobs are run here.

Site directory: the environment variable ORAQL_VIEWER_DIR (a built oraql-visualizer, i.e. `dist/`, or its `public/`).
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

LAYERS = ("home", "L1", "L2", "L3", "L4", "L5", "B", "R", "O", "C")
DEFAULT = {"layer": "home", "atom": None, "op": None, "prim": None, "frame": 0, "code": None, "inject": None, "job": None,
           "result": None, "figure": None, "profile": None, "check": None}
NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
ID = re.compile(r"[a-z0-9_]{1,60}")             # result document and figure ids
JOB = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]{0,59}")
INJECT = re.compile(r"\d{1,3}:\d{1,3}:[XYZ](,\d{1,3}:\d{1,3}:[XYZ]){0,19}")
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml"}


def normalize(patch: dict, base: dict | None = None) -> dict:
    """The state with `patch` merged over `base`, each field checked; raises ValueError naming the bad field."""
    s = dict(DEFAULT if base is None else base)
    for k, v in patch.items():
        if k == "layer":
            if v not in LAYERS:
                raise ValueError(f"layer must be one of {', '.join(LAYERS)}")
        elif k in ("atom", "prim"):
            if v is not None and not (isinstance(v, str) and 0 < len(v) <= 40):
                raise ValueError(f"{k} must be a short string or null")
        elif k == "code":
            if v is not None and not (isinstance(v, str) and re.fullmatch(r"[a-z0-9_]{1,40}", v)):
                raise ValueError("code must be a registry name like css_4_2_2, or null")
        elif k == "inject":
            if v is not None and not (isinstance(v, str) and INJECT.fullmatch(v)):
                raise ValueError('inject must look like "1:2:X,2:0:Z" (round:qubit:X|Y|Z), or null')
        elif k in ("profile", "check"):
            if v is not None and not (isinstance(v, str) and NAME.fullmatch(v)):
                raise ValueError(f"{k} must be a lower-case id like cs133_radnaev2024 or cz_per_atom, or null")
        elif k in ("result", "figure"):
            if v is not None and not (isinstance(v, str) and ID.fullmatch(v)):
                raise ValueError(f"{k} must be an id like leakage or logical_error, or null")
        elif k == "job":
            if v is not None and not (isinstance(v, str) and JOB.fullmatch(v)):
                raise ValueError("job must be a job id from start_experiment, or null")
        elif k == "op":
            if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
                raise ValueError("op must be a non-negative integer or null")
        elif k == "frame":
            if not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
                raise ValueError("frame must be a non-negative integer")
        else:
            raise ValueError(f"unknown field {k}")
        s[k] = v
    return s


def permalink(state: dict, base: str) -> str:
    from urllib.parse import urlencode
    q = {k: state[k] for k in ("atom", "op", "prim", "code", "inject", "job", "result", "figure", "profile", "check")
         if state[k] is not None}
    if state["frame"]:
        q["frame"] = state["frame"]
    return f"{base}/#/{state['layer']}" + (f"?{urlencode(q)}" if q else "")


class Viewer:
    def __init__(self, site: Path | None, port: int = 0):
        self.site = site
        self.state = dict(DEFAULT)
        self.agent_pending = False       # the agent set the state and no page has fetched it yet
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _ok_host(self) -> bool:
                host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
                if host not in ("127.0.0.1", "localhost", "[::1]"):
                    self.send_error(403, "bad host")
                    return False
                return True

            def _send(self, code: int, body: bytes, ctype: str = "application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self._ok_host():
                    return
                path = urlsplit(self.path).path
                if path == "/api/state":
                    with viewer.lock:
                        body = {**viewer.state, "agent_pending": viewer.agent_pending}
                        viewer.agent_pending = False
                    return self._send(200, json.dumps(body).encode())
                if path == "/api/events":
                    return self._events()
                if path.startswith("/api/job/"):
                    return self._job(path[len("/api/job/"):])
                if path.startswith("/api/result/"):
                    return self._result(path[len("/api/result/"):])
                if path.startswith("/api/data/"):
                    return self._file(f"data/{path[len('/api/data/'):].lower()}.json")
                return self._file(path.lstrip("/") or "index.html")

            def _job(self, job_id: str):
                """Results of an experiment job (rows so far while it runs, and the model notes); read-only."""
                from oraql.lab import jobs
                if not JOB.fullmatch(job_id):
                    return self._send(404, b'{"error":"no such job"}')
                try:
                    r = jobs.results(job_id)
                except KeyError:
                    return self._send(404, b'{"error":"no such job"}')
                body = {k: r[k] for k in ("job_id", "state", "rows", "model_notes")}
                try:
                    body["doc"] = jobs.result_document(job_id)
                except ImportError:     # no `viz` extra: the page shows the rows without a chart
                    body["doc"] = None
                try:                    # strict JSON: a bare NaN would make the page's r.json() throw
                    text = json.dumps(body, allow_nan=False)
                except ValueError as e:
                    return self._send(500, json.dumps({"error": f"job results are not valid JSON: {e}"}).encode())
                self._send(200, text.encode())

            def _result(self, rid: str):
                """A result document: a job's (its id) or an exported one (results/<id>.json of the site); read-only."""
                from oraql.lab import jobs
                rid = rid.removeprefix("job:")
                if JOB.fullmatch(rid):
                    try:
                        return self._send(200, json.dumps(jobs.result_document(rid), allow_nan=False).encode())
                    except KeyError:
                        pass
                if not ID.fullmatch(rid):
                    return self._send(404, b'{"error":"no such result"}')
                return self._file(f"data/results/{rid}.json")

            def _file(self, rel: str):
                if viewer.site is None:
                    return self._send(404, b'{"error":"ORAQL_VIEWER_DIR is not set"}')
                f = (viewer.site / rel).resolve()
                if viewer.site.resolve() not in f.parents or not f.is_file():
                    return self._send(404, b'{"error":"not found"}')
                self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

            def _events(self):
                q: queue.Queue = queue.Queue()
                with viewer.lock:
                    viewer.clients.append(q)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        try:
                            msg = q.get(timeout=15)
                        except queue.Empty:
                            msg = None
                        self.wfile.write(b": keepalive\n\n" if msg is None else b"data: " + json.dumps(msg).encode() + b"\n\n")
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    with viewer.lock:
                        viewer.clients.remove(q)

            def do_POST(self):
                if not self._ok_host():
                    return
                if urlsplit(self.path).path != "/api/state":
                    return self._send(404, b"{}")
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n > 4096:
                        raise ValueError("body too large")
                    state = normalize(json.loads(self.rfile.read(n)), dict(DEFAULT))
                except (ValueError, json.JSONDecodeError) as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode())
                with viewer.lock:
                    viewer.state = state             # the user moved: remember it, do not echo it back
                self._send(200, json.dumps(state).encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def show(self, patch: dict) -> dict:
        """Change the view as the agent; pages connected to the event stream follow."""
        with self.lock:
            self.state = normalize(patch, self.state)
            self.agent_pending = not self.clients
            for q in self.clients:
                q.put(self.state)
            return dict(self.state)

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


_viewer: Viewer | None = None


def get_viewer() -> Viewer:
    """The process's viewer, started on first use (port ORAQL_VIEWER_PORT, default 5202; 0 picks a free one)."""
    global _viewer
    if _viewer is None:
        d = os.environ.get("ORAQL_VIEWER_DIR")
        _viewer = Viewer(Path(d) if d else None, int(os.environ.get("ORAQL_VIEWER_PORT", "5202")))
    return _viewer
