# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Agent acceptance tests for the oraql-lab MCP server (docs/mcp.md, test plan level 4). Run by hand: they call Claude
through Claude Code (`claude -p`), which uses your account, and take several minutes.

Each scenario asks a research question headlessly with only the oraql server available and checks which tools Claude
called, in order, and that the answer mentions the model notes. It runs in a temporary directory outside the repository,
as a user's agent would, so Claude cannot read this repository's CLAUDE.md or source. Nothing needs registering first:
the server comes from a temporary --mcp-config with --strict-mcp-config.

Run: python -m scripts.agent_acceptance [scenario ...]      (scenarios: experimentalist, decoders; default both)
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile


SCENARIOS = {
    "experimentalist": dict(
        prompt=("Our measured CZ fidelity is 0.9948 and T2* of the Rydberg state is 3 us. What explains the gap to the "
                "oraql model, and what limits our [[4,2,2]] logical error? Use the oraql tools; keep shots small."),
        expect=["describe_device", "fit_parameter", "error_budget", "budget_report"],
        answer_mentions=["leakage"]),
    "decoders": dict(
        prompt=("Compare postselection with erasure repair on the [[4,2,2]] memory with atom loss, using the oraql tools. "
                "Start at the fast level, then confirm at the full level; keep shots small."),
        expect=["start_experiment", "compare", "start_experiment"],
        answer_mentions=["erasure"]),
}


def tool_calls(stream: str) -> tuple[list[str], str]:
    """Names of the oraql tools called (in order) and the final answer, from Claude Code's stream-json output."""
    calls, answer = [], ""
    for line in stream.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "tool_use" and block.get("name", "").startswith("mcp__oraql__"):
                    calls.append(block["name"].removeprefix("mcp__oraql__"))
        elif ev.get("type") == "result":
            answer = ev.get("result", "")
    return calls, answer


def in_order(expected: list[str], calls: list[str]) -> bool:
    it = iter(calls)
    return all(any(c == e for c in it) for e in expected)


def run(name: str) -> bool:
    sc = SCENARIOS[name]
    server = shutil.which("oraql-mcp") or str(pathlib.Path(sys.executable).parent / "oraql-mcp")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = pathlib.Path(tmp) / "mcp.json"
        cfg.write_text(json.dumps({"mcpServers": {"oraql": {"command": server,
                                                            "env": {"ORAQL_LAB_JOBS": f"{tmp}/jobs", "ORAQL_LAB_DATA": f"{tmp}/data"}}}}))
        p = subprocess.run(["claude", "-p", sc["prompt"], "--mcp-config", str(cfg), "--strict-mcp-config",
                            "--allowedTools", "mcp__oraql", "--output-format", "stream-json", "--verbose"],
                           cwd=tmp, capture_output=True, text=True, timeout=3600)
    calls, answer = tool_calls(p.stdout)
    ok = p.returncode == 0 and in_order(sc["expect"], calls) and all(w in answer.lower() for w in sc["answer_mentions"])
    print(f"{'PASS' if ok else 'FAIL'} {name}: calls {calls}")
    if not ok:
        print(f"  expected in order {sc['expect']}, answer mentions {sc['answer_mentions']}; exit {p.returncode}")
        print(f"  answer: {answer[:600]}")
        print(f"  stderr: {p.stderr[-600:]}")
    return ok


def main(argv=None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or list(SCENARIOS)
    if not shutil.which("claude"):
        print("Claude Code (claude) is not on PATH")
        return 2
    return 0 if all([run(n) for n in names]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
