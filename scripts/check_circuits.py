# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Circuit checks: the small circuits of `oraql.lab.circuits` on every profile (docs/operations.md, "Circuits").

Run: python -m scripts.check_circuits [profile ...] [--parts fast,ppvm,sweep] [--shots N]
     (also: python -m scripts.full_dm circuits ...)

  fast   the ledger (coverage, sources, budget per class) and the exact runs: twirled, Lindblad, Lindblad with crosstalk
  ppvm   PPVM's GT runner against the exact twirled values (needs PPVM; 400,000 shots per circuit by default), with the x1.2
         control and the structural ones (`operations.perturb`) scored on the same draws
  sweep  each L1 flag toggled and every circuit compiled again: the program must change exactly where the circuit reads the
         flag (`circuits.flag_sweep`; compiles only, one record per flag)

Default: all profiles and all three parts. A part that is not run keeps its stored values; `--parts ""` reruns nothing and only
re-judges the stored values. Writes design/circuits/<profile>.json and
design/circuits.md (from design/templates/circuits.template.md); exits 1 if an expectation fails. Seeded; numbers stored to 4
significant digits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

from oraql.lab import circuits as C
from oraql.lab import operations as O
from oraql.native import compile as CP
from oraql.paths import DESIGN, TEMPLATES
from scripts.check_operations import SHORT, _cell

OUT = DESIGN / "circuits"
MD = DESIGN / "circuits.md"
TEMPLATE = TEMPLATES / "circuits.template.md"


PARTS = ("fast", "ppvm", "sweep")


def run_profile(profile: str, parts: list, shots: int, log) -> dict:
    path = OUT / f"{profile}.json"
    stored = json.loads(path.read_text()) if path.exists() else {}
    docs = stored.get("circuits", {})
    if "sweep" in parts:
        t = time.time()
        flags = C.flag_sweep(profile)
        log(f"  {profile} flag toggles {time.time() - t:6.1f} s")
    levels = [p for p in parts if p != "sweep"]
    for cid in C.CIRCUITS:
        t = time.time()
        if not parts:                            # re-judge the stored values (after a change to `judge`), nothing rerun
            docs[cid] = C.judge(docs[cid])
            continue
        new = O.rounded(C.report(cid, profile, levels, seed=O.seed_of(profile, cid), shots=shots)) if levels else \
            dict(circuit=cid, title=C.CIRCUITS[cid]["title"], profile=profile)
        if "sweep" in parts:
            new["flags"] = flags[cid]
        docs[cid] = C.judge(new if set(PARTS) <= set(parts) else O.merge(docs.get(cid), new))   # every part rerun: replace
        log(f"  {profile} {cid:<16} {'+'.join(parts):<10} {time.time() - t:6.1f} s")
    out = dict(profile=profile, circuits=docs)
    OUT.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def outside_envelope(ds: dict) -> dict:
    """{circuit id: [envelope codes]} of the circuits that compiled only because the harness allows an envelope diagnostic
    (`oraql.native.compile.ENVELOPE`, `oraql.lab.circuits.ALLOW`): their results are of a protocol the profile cannot run."""
    return {cid: codes for cid, d in ds.items() if (codes := [c for c in d.get("diagnostics", []) if c in CP.ENVELOPE])}


def _toggle(flag: str, fl: dict) -> str:
    """What toggling `flag` did to the circuits: the ones it changed, and the ones whose compile refuses it."""
    refused = [cid for cid in fl if fl[cid][flag].get("refused")]
    changed = [cid for cid in fl if fl[cid][flag]["changed"] and cid not in refused]
    parts = ([f"changes {', '.join(changed)}"] if changed else []) + ([f"is refused by {', '.join(refused)}"] if refused else [])
    return f"{flag} at {next(iter(fl.values()))[flag]['value']:g} " + (" and ".join(parts) or "changes no circuit")


def markdown(results: dict) -> str:
    summary = ["| Profile | Circuits | Outside the physical envelope | Expectations passed | Failed |", "|---|---|---|---|---|"]
    blocks = []
    for profile, r in results.items():
        ds = r["circuits"]
        exp = [e for d in ds.values() for e in d.get("expectations", [])]
        failed = [f"{d['circuit']}: {e['name']}" for d in ds.values() for e in d.get("expectations", []) if not e["passed"]]
        out = outside_envelope(ds)
        env = (f"{len(out)} of {len(ds)}: " + "; ".join(f"{cid} (`{'`, `'.join(codes)}`)" for cid, codes in out.items())) if out else "none"
        summary.append(f"| {SHORT.get(profile, profile)} | {len(ds)} | {env} | {len(exp) - len(failed)} of {len(exp)} | "
                       + ("; ".join(failed) if failed else "none") + " |")
        rows = [f"## {SHORT.get(profile, profile)}", "", "| Circuit | Atoms, duration | Atom paths | Ledger | Exact | Sampling | Diagnostics |",
                "|---|---|---|---|---|---|---|"]
        for cid in C.CIRCUITS:
            d = ds.get(cid)
            if not d:
                continue
            lg, v = d.get("ledger", {}), d.get("verdict", {})
            rows.append(f"| {d['title']} | {lg.get('atoms', '')} atoms, {lg.get('duration_us', 0):.4g} us | {_cell(v.get('trajectory'))} | "
                        f"{_cell(v.get('ledger'))} | "
                        f"{_cell(v.get('exact'))} | {_cell(v.get('sampling'))} | {', '.join(d.get('diagnostics', [])) or 'none'} |")
        rows += ["", "First-order budget per channel class (sum of the class's error probabilities over the program):", "",
                 "| Circuit | " + " | ".join(f"class {i + 1}" for i in range(4)) + " |", "|---|---|---|---|---|"]
        for cid in C.CIRCUITS:
            b = list(ds.get(cid, {}).get("ledger", {}).get("budget", {}).items())[:4]
            rows.append(f"| {cid} | " + " | ".join(f"`{k}` {v:.3g}" for k, v in b) + " |" * (4 - len(b) + 1))
        fl = {cid: d["flags"] for cid, d in ds.items() if d.get("flags")}
        if fl:
            rows += ["", "Flag toggles (each L1 flag toggled, every circuit compiled again): "
                     + "; ".join(_toggle(f, fl) for f in next(iter(fl.values()))) + "."]
        blocks.append("\n".join(rows))
    return TEMPLATE.read_text().replace("<<summary>>", "\n".join(summary)).replace("<<profiles>>", "\n\n".join(blocks))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profiles", nargs="*", default=list(O.PROFILES))
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--shots", type=int, default=C.PPVM_SHOTS)
    a = ap.parse_args(argv)
    parts = [p for p in a.parts.split(",") if p]
    if set(parts) - set(PARTS):
        ap.error(f"unknown parts {sorted(set(parts) - set(PARTS))}")
    warnings.simplefilter("ignore")
    log = lambda s: print(s, flush=True)
    for p in a.profiles:
        run_profile(p, parts, a.shots, log)
    results = {p: json.loads((OUT / f"{p}.json").read_text()) for p in O.PROFILES if (OUT / f"{p}.json").exists()}
    MD.write_text(markdown(results))
    failed = [(p, d["circuit"], e["name"]) for p in a.profiles for d in results[p]["circuits"].values()
              for e in d.get("expectations", []) if not e["passed"]]
    for f in failed:
        print("FAIL", *f)
    print(f"wrote {MD.relative_to(DESIGN.parent)}; {len(failed)} failed expectation(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
