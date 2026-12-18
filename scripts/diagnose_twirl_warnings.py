# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Bounded diagnostic of the NumPy matmul RuntimeWarnings once seen in oraql.pulse.twirl (round 5: NQ-07, ACT-39, G4-T13).

Run: python -m scripts.diagnose_twirl_warnings [--out PATH]      (about a minute; writes design/twirl_warning_diagnostic.json)

The round 4 excerpt (evidence/warning_excerpt.json) lists divide-by-zero, overflow and invalid warnings "in matmul" at
twirl.py lines 57, 398, 438, 471, 524 and 729 of the round 4 epoch. Five lines are unchanged since; 729 is now 733 (`lone_ptm`).
This drives every one of those matmuls through the code that builds the CalibrationRecord, for every L1 profile and the
record's variants (the pulse layer's caches emptied before each), and at each site:

  * counts the executions and the floating-point flags NumPy raises there, with `np.errstate(all="call")` (every flag, not
    only the first warning per line, which is all `warnings` shows); a second pass under `np.errstate(all="raise")` must
    then run through without a FloatingPointError;
  * on the first 20 executions of each site and one in 500 after that, captures the operands of the matmul on that line
    (evaluated in the frame, which has no side effects) and records their shape and dtype, largest and smallest nonzero
    magnitude, zero and subnormal entries, non-finite entries, and the largest difference between `@` (BLAS) and an
    `np.einsum` reference without BLAS.

Library code is not changed and no warning is silenced. The JSON has no time; it names the environment (BLAS, versions).
"""
from __future__ import annotations

import argparse
import collections
import pathlib
import sys
import time

import numpy as np

from oraql.lab import provenance, publish
from oraql.paths import DESIGN, ROOT
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from scripts import regenerate as RG

OUT = DESIGN / "twirl_warning_diagnostic.json"
TWIRL = pathlib.Path(T.__file__).resolve()
TOOL = 4                          # a sys.monitoring tool id outside the debugger (0), coverage (1) and profiler (2) ids

# line now -> (line in round 4, the matmul's two operands as expressions in the frame). The record of round 5
# (8b957a3) has the lines before the license header: each is 2 less than here.
SITES = {59: (57, "c.conj().T", "c"),
         400: (398, "(d[:, None] * cache[key] * np.conj(d)[None, :])", "S"),
         440: (438, "S", "vec(X0)"),
         473: (471, "S", "vec(rho)"),
         526: (524, "S_noiseless", "vec(rho)"),
         735: (729, "S2", "vec(np.kron(rho_a, embed_comp(U.conj().T @ Pj @ U, 1)))")}


def check_sites():
    """Each site's line still holds the matmul of its operands (the line numbers are this file's, at this commit)."""
    lines = TWIRL.read_text().splitlines()
    for ln, (_, a, b) in SITES.items():
        src = lines[ln - 1].replace(" ", "")
        assert f"{a}@{b}".replace(" ", "") in src, f"twirl.py:{ln} is not `{a} @ {b}`: {lines[ln - 1].strip()}"


def stats(x: np.ndarray) -> dict:
    a = np.abs(np.asarray(x))
    fin = np.isfinite(a)
    nz = a[fin & (a > 0)]
    tiny = np.finfo(np.float64).tiny
    parts = [np.asarray(x).real, np.asarray(x).imag] if np.iscomplexobj(x) else [np.asarray(x)]
    sub = sum(int(np.count_nonzero((np.abs(p) > 0) & (np.abs(p) < tiny))) for p in parts)
    return {"shape": list(np.shape(x)), "dtype": str(np.asarray(x).dtype), "max_abs": float(a[fin].max()) if fin.any() else None,
            "min_nonzero_abs": float(nz.min()) if nz.size else None, "zeros": int(np.count_nonzero(a == 0)),
            "subnormal_parts": sub, "non_finite": int(np.count_nonzero(~fin))}


class Probe:
    """Line events on twirl.py's code objects (sys.monitoring, Python 3.12) for the SITES lines, and the NumPy error callback."""

    def __init__(self, keep: int = 3, first: int = 20, every: int = 500):
        self.runs = collections.Counter()
        self.compared = collections.Counter()               # executions compared with einsum: the first, then one in `every`
        self.first, self.every = first, every
        self.flags = collections.Counter()
        self.samples: dict = collections.defaultdict(list)
        self.worst: dict = {}
        self.keep = keep

    def on_line(self, code, line):
        if line not in SITES:
            return sys.monitoring.DISABLE                   # this line never again: only the six sites cost anything
        self.runs[line] += 1
        n = self.runs[line]
        if n > self.first and n % self.every:
            return
        self.compared[line] += 1
        frame = sys._getframe(1)
        _, ea, eb = SITES[line]
        a, b = (np.asarray(eval(e, frame.f_globals, dict(frame.f_locals))) for e in (ea, eb))
        with np.errstate(all="ignore"):
            ref = np.einsum("ij,j...->i...", a, b) if b.ndim else a * b
            diff = float(np.max(np.abs(a @ b - ref))) if ref.size else 0.0
            scale = float(np.max(np.abs(ref))) if ref.size else 0.0
        w = self.worst.setdefault(line, {"max_abs_diff": 0.0, "max_rel_diff": 0.0})
        w["max_abs_diff"] = max(w["max_abs_diff"], diff)
        w["max_rel_diff"] = max(w["max_rel_diff"], diff / scale if scale else 0.0)
        if len(self.samples[line]) < self.keep:
            self.samples[line].append({"left": stats(a), "right": stats(b), "result": stats(a @ b), "max_abs_diff_vs_einsum": diff})

    def on_flag(self, kind, flag):
        f = sys._getframe(1)
        while f is not None and pathlib.Path(f.f_code.co_filename).resolve() != TWIRL:
            f = f.f_back
        self.flags[(f.f_lineno if f else None, kind)] += 1

    def __enter__(self):
        mon = sys.monitoring
        mon.use_tool_id(TOOL, "twirl-diagnostic")
        mon.register_callback(TOOL, mon.events.LINE, self.on_line)
        for obj in vars(T).values():
            code = getattr(obj, "__code__", None)
            if code is not None and pathlib.Path(code.co_filename).resolve() == TWIRL:
                for c in [code, *(k for k in code.co_consts if hasattr(k, "co_code"))]:
                    mon.set_local_events(TOOL, c, mon.events.LINE)
        self.old = np.seterrcall(self.on_flag)
        self.err = np.seterr(all="call")
        return self

    def __exit__(self, *exc):
        np.seterr(**self.err)
        np.seterrcall(self.old)
        sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(TOOL)


def clear_caches():
    """Empty the pulse layer's lru_caches, so each driver computes its channels afresh and runs through the sites (the
    errstate(raise) pass would otherwise read the first pass's results)."""
    from oraql.pulse import honest
    for mod in (T, honest):
        for obj in vars(mod).values():
            if hasattr(obj, "cache_clear"):
                obj.cache_clear()


def drivers():
    """(name, call) for every code path through the six sites: the record of each profile and its variants."""
    out = []
    for prof in sorted(ph.PROFILES):
        p = ph.load(prof)
        out += [(f"{prof}: build_record", lambda p=p: T.build_record(generated_at="diagnostic", params=p)),
                (f"{prof}: build_record state_dependent", lambda p=p: T.build_record(generated_at="diagnostic", params=p, state_dependent=True)),
                (f"{prof}: build_record honest", lambda p=p: T.build_record(generated_at="diagnostic", params=p, honest=True)),
                (f"{prof}: build_record recalibrate", lambda p=p: T.build_record(generated_at="diagnostic", params=p, recalibrate=True)),
                (f"{prof}: cz_spread_record", lambda p=p: T.cz_spread_record(params=p))]
        out += [(f"{prof}: cz_partner_channel({lv})", lambda p=p, lv=lv: T.cz_partner_channel(lv, params=p)) for lv in (2, 3)]
    return out


def run() -> dict:
    check_sites()
    runs, errors = [], []
    with Probe() as probe:
        for name, call in drivers():
            before, t0, ran = sum(probe.flags.values()), time.perf_counter(), sum(probe.runs.values())
            clear_caches()
            try:
                call()
            except Exception as e:                 # a driver that does not apply to a profile; recorded, not hidden
                errors.append({"driver": name, "error": f"{type(e).__name__}: {e}"})
                continue
            runs.append({"driver": name, "flags": sum(probe.flags.values()) - before, "site_executions": sum(probe.runs.values()) - ran})
            print(f"  {name}: {runs[-1]['flags']} flags ({time.perf_counter() - t0:.0f} s)", flush=True)   # printed, not stored
    raised = []
    for name, call in drivers():
        clear_caches()
        with np.errstate(all="raise"):
            try:
                call()
            except FloatingPointError as e:
                raised.append({"driver": name, "error": str(e)})
            except Exception:
                pass                                # already recorded above
    sites = {str(ln): {"round4_line": SITES[ln][0], "operands": SITES[ln][1:], "executions": probe.runs[ln], "compared_with_einsum": probe.compared[ln],
                       "flags": {k: n for (l, k), n in probe.flags.items() if l == ln}, **probe.worst.get(ln, {}),
                       "samples": probe.samples.get(ln, [])} for ln in SITES}
    other = {f"{l}:{k}": n for (l, k), n in probe.flags.items() if l not in SITES}
    total = sum(probe.flags.values())
    return {"description": __doc__.split("\n\n")[0], "source": "scripts/diagnose_twirl_warnings.py",
            "round4_excerpt": "oraql_feedback/round5 evidence/warning_excerpt.json: divide by zero, overflow, invalid in matmul",
            "provenance": {"git": RG.head(), "runtime": provenance.runtime(), "versions": provenance.versions()},
            "drivers": runs, "driver_errors": errors, "sites": sites, "flags_elsewhere": other,
            "errstate_raise": {"floating_point_errors": raised},
            "summary": {"executions": sum(probe.runs.values()), "flags": total, "raised_under_errstate_raise": len(raised),
                        "max_abs_diff_vs_einsum": max((w["max_abs_diff"] for w in probe.worst.values()), default=0.0),
                        "max_rel_diff_vs_einsum": max((w["max_rel_diff"] for w in probe.worst.values()), default=0.0)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args(argv)
    doc = run()
    publish.write_atomic(a.out, doc)
    s = doc["summary"]
    print(f"{s['executions']} executions of the six matmuls, {s['flags']} floating-point flags, "
          f"{s['raised_under_errstate_raise']} FloatingPointError under errstate(raise); "
          f"@ vs einsum: max abs diff {s['max_abs_diff_vs_einsum']:.3g}, max rel diff {s['max_rel_diff_vs_einsum']:.3g}")
    for ln, site in doc["sites"].items():
        print(f"  twirl.py:{ln} (round 4: {site['round4_line']}): {site['executions']} runs, flags {site['flags'] or 'none'}")
    if doc["driver_errors"]:
        print(f"  {len(doc['driver_errors'])} driver(s) failed: " + "; ".join(e["driver"] for e in doc["driver_errors"]))
    try:
        shown = a.out.resolve().relative_to(ROOT)
    except ValueError:
        shown = a.out
    print(f"wrote {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
