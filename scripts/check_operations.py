# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Operation checks: every case of `oraql.lab.operations` on every profile, at four levels, stored for review (docs/operations.md).

Run: python -m scripts.check_operations [profile ...] [--parts fast,slow,sweep,ppvm] [--workers N] [--quick]

--quick (the slow tests' check tier): the slow part's independent CZ model at two of the cz_heated quanta and two cz_spread nodes
instead of four and five (on Cs, 41 instead of 60 minutes in the check tier, 2026-11-27); every other check is the same. The committed results are never quick.

  fast   levels 1 to 3: inputs, the L2 simulation against the independent QuTiP pulse and wait models, the channels the
         compiled op carries (about 2 minutes per profile, mostly building its records)
  slow   the independent QuTiP CZ, the CZ's honesty test and the honest channels, a convex fit whose last digits depend on
         the platform, so CI does not rebuild them (5 to 15 minutes per profile)
  sweep  inputs are honest: each L1 entry 10% up, a zero entry to 1% of its valid_hi, a flag toggled, one record per entry;
         every listed entry must change the case's channel and no other entry may (about 5 minutes per profile with 4 workers)
  ppvm   level 4: PPVM's GT Python runner and extended Stim text against dm_reference; the x1.2 control and the structural
         ones (`operations.perturb`) must fail (needs the patched PPVM build; about 10 minutes per profile)

Default: all profiles and all parts. A part that is not run keeps its stored values (`operations.merge`), so the fast part alone
refreshes levels 1 to 3. Writes design/operations/<profile>.json and design/operations.md (from design/templates/operations.template.md);
exits 1 if an expectation fails. Seeded: a clean rerun is byte-identical, and numbers are stored to 4 significant digits.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import warnings

from oraql.lab import operations as O
from oraql.paths import DESIGN, TEMPLATES
from oraql.physical import physical as ph

OUT = DESIGN / "operations"
MD = DESIGN / "operations.md"
TEMPLATE = TEMPLATES / "operations.template.md"
SHORT = {"rb87_evered2023": "Rb-87, Evered 2023", "rb87_bluvstein2024": "Rb-87, Bluvstein 2024", "cs133_radnaev2024": "Cs-133, Radnaev 2024"}


def _channels(profile: str, name: str | None, value: float | None):
    warnings.simplefilter("ignore")
    try:
        p = ph.load(profile)
        return O.channels_for(p if name is None else p.replace(**{name: value}))
    except Exception as e:                                           # noqa: BLE001  (an entry whose change the stack refuses)
        return f"{type(e).__name__}: {e}"[:200]


def sweep(profile: str, workers: int) -> tuple[dict, dict]:
    values = O.sweep_values(ph.load(profile))
    varied = [(n, v) for n, v, _ in values if v is not None]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        base = ex.submit(_channels, profile, None, None)
        futs = {n: ex.submit(_channels, profile, n, v) for n, v in varied}
        base = base.result()
        if isinstance(base, str) or any(isinstance(c, str) for c in base.values()):
            raise RuntimeError(f"{profile}: the unperturbed record fails: {base}")
        perturbed = {n: f.result() for n, f in futs.items()}
    params = ph.load(profile)
    res = O.sweep_result(base, perturbed, values, {cid: O.inactive(O.BY_ID[cid], params) for cid in O.SWEPT})
    info = dict(change=O.SWEEP, zero_change=O.SWEEP_ZERO, entries=len(values), varied=len(varied), not_varied={n: why for n, v, why in values if v is None},
                refused={n: c if isinstance(c, str) else {cid: e for cid, e in c.items() if isinstance(e, str)}
                         for n, c in perturbed.items() if isinstance(c, str) or any(isinstance(e, str) for e in c.values())})
    return res, info


def run_profile(profile: str, parts: list, workers: int, log) -> dict:
    path = OUT / f"{profile}.json"
    stored = json.loads(path.read_text()) if path.exists() else {}
    cases = stored.get("cases", {})
    params = ph.load(profile)
    case_parts = [p for p in parts if p in ("fast", "slow", "ppvm", "quick")]
    if set(case_parts) - {"quick"}:                        # "quick" alone (with only the sweep) runs no case
        t0 = time.time()
        O.context(params)
        log(f"{profile}: records built in {time.time() - t0:.0f} s")
        for c in O.CASES:
            t = time.time()
            new = O.rounded(O.report(c, params, case_parts, seed=O.seed_of(profile, c["id"])))
            old = cases.get(c["id"])
            if {"fast", "slow", "ppvm"} <= set(case_parts):     # every level rerun: the new document replaces the stored one,
                cases[c["id"]] = new                            # so nothing a level stopped producing survives; the sweep's
                if old and "sensitivity" in old:                # sensitivity is not a level and is kept
                    new["sensitivity"] = old["sensitivity"]
            else:
                cases[c["id"]] = O.merge(old, new)
            log(f"  {c['id']:<16} {'+'.join(case_parts):<14} {time.time() - t:6.1f} s")
    out = dict(profile=profile, cases=cases, sweep=stored.get("sweep"))
    if "sweep" in parts:
        t = time.time()
        res, info = sweep(profile, workers)
        out["sweep"] = O.rounded(info)
        for cid, r in res.items():
            cases[cid]["sensitivity"] = O.rounded(r)
        log(f"  input sweep {time.time() - t:6.0f} s: " + ", ".join(f"{k} {'ok' if v['ok'] else 'FAIL'}" for k, v in res.items()))
    out["cases"] = {c["id"]: O.judge(cases[c["id"]], c) for c in O.CASES if c["id"] in cases}
    OUT.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    return out


def _cell(v: dict | None) -> str:
    if not v:
        return "not run"
    s = f"**{v['word']}**"
    return s + (f": {v['note']}" if v.get("note") else "")


def _checks(d: dict) -> str:
    e = d.get("expectations", [])
    bad = [x["name"] for x in e if not x["passed"]]
    return f"{len(e) - len(bad)} of {len(e)} pass" + (" (fails: " + "; ".join(bad) + ")" if bad else "")


def measured_table(results: dict) -> str:
    """Model against measurement, one row per case with a `measured_reference` (oraql.lab.operations.measured_reference)."""
    rows = ["| Profile | Case | Measured (L1 entry, source) | Measured 1 - F | Model 1 - F_avg | Gap | Model 1 - F_avg_leak | Gap | "
            "Model / measured (leak) |", "|---|---|---|---|---|---|---|---|---|"]
    for profile, r in results.items():
        for c in O.CASES:
            m = r["cases"].get(c["id"], {}).get("measured_reference")
            if m:
                where = f"{m['citation']}, {m['locator']}" if m["locator"] else m["citation"]
                rows.append(f"| {SHORT.get(profile, profile)} | {c['title']} | `{m['entry']}` = {m['value']:g} ({where}) | "
                            f"{m['measured']:.3e} | {m['model']:.3e} | {m['model_gap']:+.3e} | {m['model_leak']:.3e} | "
                            f"{m['model_leak_gap']:+.3e} | {m['model_leak_over_measured']:.3f} |")
    return "\n".join(rows) if len(rows) > 2 else "No case carries a measured reference (rerun the fast part)."


def _refused(refused: dict) -> str:
    """The entries whose change the stack refuses, each with the cases that refuse it where not all do."""
    return ", ".join(n + (f" ({', '.join(sorted(r))})" if isinstance(r, dict) else "") for n, r in sorted(refused.items()))


def markdown(results: dict) -> str:
    summary = ["| Profile | Cases | Expectations passed | Failed |", "|---|---|---|---|"]
    blocks = []
    for profile, r in results.items():
        cs = r["cases"]
        exp = [e for d in cs.values() for e in d.get("expectations", [])]
        failed = [f"{d['case']}: {e['name']}" for d in cs.values() for e in d.get("expectations", []) if not e["passed"]]
        summary.append(f"| {SHORT.get(profile, profile)} | {len(cs)} | {len(exp) - len(failed)} of {len(exp)} | "
                       + ("; ".join(failed) if failed else "none") + " |")
        rows = [f"## {SHORT.get(profile, profile)}", "",
                "| Case | Inputs | Simulation | Channel | Sampling | Checks |", "|---|---|---|---|---|---|"]
        for c in O.CASES:
            d = cs.get(c["id"])
            if not d:
                continue
            v = d.get("verdict", {})
            rows.append(f"| {c['title']} | {_cell(v.get('inputs'))} | {_cell(v.get('simulation'))} | {_cell(v.get('channel'))} | "
                        f"{_cell(v.get('sampling'))} | {_checks(d)} |".replace("\n", " "))
        sw = r.get("sweep")
        if sw:
            how = f"by {sw['change']:.0%}" + (f", zero entries to {sw['zero_change']:.0%} of valid_hi and flags toggled," if "zero_change" in sw else "")
            rows += ["", f"Input sweep: {sw['varied']} of {sw['entries']} entries changed {how} one at a time"
                     + (f"; not varied: {', '.join(sorted(sw['not_varied']))}" if sw["not_varied"] else "")
                     + (f"; refused by the stack: {_refused(sw['refused'])}" if sw["refused"] else "") + "."]
        blocks.append("\n".join(rows))
    text = TEMPLATE.read_text()
    return (text.replace("<<summary>>", "\n".join(summary)).replace("<<measured>>", measured_table(results))
            .replace("<<profiles>>", "\n\n".join(blocks)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profiles", nargs="*", default=list(O.PROFILES))
    ap.add_argument("--parts", default="fast,slow,sweep,ppvm")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    parts = [p for p in a.parts.split(",") if p]
    unknown = set(parts) - {"fast", "slow", "sweep", "ppvm"}
    if unknown:
        ap.error(f"unknown parts {sorted(unknown)}")
    warnings.simplefilter("ignore")
    log = lambda s: print(s, flush=True)
    for p in a.profiles:
        run_profile(p, parts + ["quick"] * a.quick, a.workers, log)
    results = {p: json.loads((OUT / f"{p}.json").read_text()) for p in O.PROFILES if (OUT / f"{p}.json").exists()}
    MD.write_text(markdown(results))
    failed = [(p, d["case"], e["name"]) for p in a.profiles for d in results[p]["cases"].values()
              for e in d.get("expectations", []) if not e["passed"]]
    for f in failed:
        print("FAIL", *f)
    print(f"wrote {MD.relative_to(DESIGN.parent)} and {len(a.profiles)} profile file(s); {len(failed)} failed expectation(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
