# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Acceptance for the technical note (plan step 5): every tool call the note makes, through the MCP server over stdio, on
every reference profile, with every check passing.

It acts as the note's agent does: it starts `oraql-mcp` from a temporary folder outside the repository (no CLAUDE.md, no
design/ files), as a stdio MCP client, and for each profile calls
  describe_device and describe_pulse      the L1 inputs with their sources, the CZ pulse and its twirl (goal 1 and 2 inputs);
  check_operations, levels fast+slow+ppvm the operation cases, one call per case (goals 1 and 2);
  check_circuits, levels fast+ppvm        the small circuits, the atom paths included (goal 3);
  view_show on pages O and C              the viewer opens on a case and a circuit, and serves both pages' data (goal 4).
It passes when every call succeeds, every expectation of every case and circuit passes, every circuit has a path check with
no breach, and each result equals the committed one (design/operations/<profile>.json, design/circuits/<profile>.json,
compared section by section), so that a number the note cites from a tool call is the number the repository records.
Writes nothing; prints one line per call and a summary.

Run: python -m scripts.note_acceptance [profile ...] [--server PATH] [--quick]
  --server  the oraql-mcp to test (default: this environment's); PPVM comes from PYTHONPATH, as for the server
  --quick   levels fast only (minutes), for a smoke test; the full run takes about an hour
The viewer is served from ORAQL_VIEWER_DIR if set, else oraql-visualizer/dist (build it with `npm run build`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
import urllib.request

from oraql.lab import circuits as C
from oraql.lab import operations as O
from oraql.paths import DESIGN, ROOT

PROFILES = ["rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024"]
SHOW = {"O": "cz_per_atom", "C": "css_4_2_2_r1"}


class Run:
    def __init__(self):
        self.failures: list[str] = []

    def check(self, ok: bool, what: str) -> bool:
        if not ok:
            self.failures.append(what)
        return ok


def _within(got, stored) -> bool:
    """Every value in `got` is in `stored`, at the same place."""
    if isinstance(got, dict):
        return isinstance(stored, dict) and all(k in stored and _within(v, stored[k]) for k, v in got.items())
    return got == stored


def differences(got: dict, stored: dict, exact: bool) -> list[str]:
    """The sections of a tool result that differ from the committed document. Only the sections the call produced are
    compared (the committed document may hold more, e.g. the input sweep's `sensitivity`). `exact`: such a section must
    equal the committed one, keys included; otherwise (--quick, fewer levels) its values must be among the committed ones
    and verdicts are not compared. Verdicts are compared level by level, expectations by name."""
    out = []
    for k, v in got.items():
        old = stored.get(k)
        if k == "passed":
            continue
        if k == "verdict":                   # a level's verdict reads the slower levels' results too, so only a full run compares it
            out += [f"verdict.{lv}" for lv, w in v.items() if exact and (old or {}).get(lv) != w]
        elif k == "expectations":
            by = {e["name"]: e for e in old or []}
            out += [f"expectations[{e['name']}]" for e in v if by.get(e["name"]) != e]
        elif not (v == old if exact else _within(v, old)):
            out.append(k)
    return out


async def main_async(profiles: list[str], server: str, quick: bool, viewer_dir: str | None) -> int:
    from mcp import Client, StdioServerParameters

    run = Run()
    ops_levels, circ_levels = (["fast"], ["fast"]) if quick else (["fast", "slow", "ppvm"], ["fast", "ppvm"])
    with tempfile.TemporaryDirectory() as tmp:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", tmp),
               "ORAQL_LAB_JOBS": f"{tmp}/jobs", "ORAQL_LAB_DATA": f"{tmp}/data", "ORAQL_VIEWER_PORT": "0"}
        for k in ("PYTHONPATH",):
            if os.environ.get(k):
                env[k] = os.environ[k]
        if viewer_dir:
            env["ORAQL_VIEWER_DIR"] = viewer_dir
        pathlib.Path(f"{tmp}/data").mkdir()
        params = StdioServerParameters(command=server, args=[], env=env, cwd=tmp)
        async with Client(params) as c:
            async def call(name, args, label):
                t = time.time()
                r = await c.call_tool(name, args)
                text = " ".join(getattr(b, "text", "") for b in r.content)[:300] if r.is_error else ""
                run.check(not r.is_error, f"{label}: tool error {text}")
                print(f"  {label:<46} {'error' if r.is_error else 'ok':<6} {time.time() - t:7.1f} s", flush=True)
                return None if r.is_error else r.structured_content

            opts = await call("list_options", {}, "list_options")
            if opts:
                ids = {p["id"] for p in opts["profiles"]}
                run.check(set(profiles) <= ids, f"list_options lacks profiles {set(profiles) - ids}")
            for pid in profiles:
                print(pid, flush=True)
                dev = await call("describe_device", {"profile": pid}, "describe_device")
                if dev:
                    entries = dev.get("parameters") or []
                    run.check(bool(entries) and all(e.get("source") for e in entries),
                              f"{pid}: describe_device gives entries without a source")
                pulse = await call("describe_pulse", {"profile": pid}, "describe_pulse")
                if pulse:
                    run.check(0 < pulse.get("F_avg", 0) < 1 and pulse.get("pauli2"), f"{pid}: describe_pulse has no fidelity or twirl")

                stored_ops = json.loads((DESIGN / "operations" / f"{pid}.json").read_text())["cases"]
                for case in O.CASES:
                    cid = case["id"]
                    r = await call("check_operations", {"profile": pid, "cases": [cid], "levels": ops_levels}, f"check_operations {cid}")
                    if not r:
                        continue
                    run.check(r["passed"], f"{pid} {cid}: failed {r['failed']}")
                    diff = differences(r["cases"][cid], stored_ops.get(cid, {}), not quick)
                    run.check(not diff, f"{pid} {cid}: differs from design/operations in {diff}")

                stored_c = json.loads((DESIGN / "circuits" / f"{pid}.json").read_text())["circuits"]
                for cid in C.CIRCUITS:
                    r = await call("check_circuits", {"profile": pid, "circuits": [cid], "levels": circ_levels}, f"check_circuits {cid}")
                    if not r:
                        continue
                    doc = r["circuits"][cid]
                    run.check(r["passed"], f"{pid} {cid}: failed {r['failed']}")
                    tr = doc.get("trajectory") or {}
                    run.check("violations" in tr and not tr["violations"], f"{pid} {cid}: no path check, or atoms pass too close: {tr.get('violations')}")
                    diff = differences(doc, stored_c.get(cid, {}), not quick)
                    run.check(not diff, f"{pid} {cid}: differs from design/circuits in {diff}")

                for layer, check in SHOW.items():
                    v = await call("view_show", {"layer": layer, "profile": pid, "check": check}, f"view_show {layer} {check}")
                    if not v:
                        continue
                    run.check(v["site_configured"], "view_show: no viewer site (set ORAQL_VIEWER_DIR or build oraql-visualizer/dist)")
                    run.check(v["state"]["layer"] == layer and v["state"]["profile"] == pid and v["state"]["check"] == check,
                              f"view_show {layer}: state {v['state']}")
                    if v["site_configured"]:
                        base = v["url"].split("/#/")[0]
                        try:
                            with urllib.request.urlopen(f"{base}/api/data/{layer.lower()}", timeout=30) as f:
                                page = json.loads(f.read())
                            items = page["profiles"][pid]["cases" if layer == "O" else "circuits"]
                            run.check(check in items, f"viewer page {layer} lacks {pid} {check}")
                        except Exception as e:  # noqa: BLE001  (any failure to serve the page's data is the finding)
                            run.check(False, f"viewer page {layer} data for {pid}: {e}")
    print()
    if run.failures:
        print(f"FAIL: {len(run.failures)} problem(s)")
        for f in run.failures:
            print(f"  - {f}")
        return 1
    print(f"PASS: {', '.join(profiles)}; levels {'+'.join(ops_levels)} (operations), {'+'.join(circ_levels)} (circuits)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profiles", nargs="*", default=PROFILES)
    ap.add_argument("--server", default=shutil.which("oraql-mcp") or str(pathlib.Path(sys.executable).parent / "oraql-mcp"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    dist = ROOT / "oraql-visualizer" / "dist"
    viewer_dir = os.environ.get("ORAQL_VIEWER_DIR") or (str(dist) if dist.exists() else None)
    print(f"server {a.server}; viewer {viewer_dir}; PYTHONPATH {os.environ.get('PYTHONPATH', '(unset)')}")
    return asyncio.run(main_async(a.profiles, a.server, a.quick, viewer_dir))


if __name__ == "__main__":
    raise SystemExit(main())
