# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Memory experiment of a registered code, end to end through L2 -> L5 and PPVM (oraql.testing.studies).

Run: python -m scripts.memory <study> [shots] [--cache DIR] [--workers N] [--max-shots N]      (needs PPVM; default 200000 shots)
Studies: css_4_2_2 (08, writes design/memory_422.json and design/examples/memory_422_noisy.stim), bacon_shor (09,
writes design/memory_bs.json), five_qubit (10, design/memory_513.json), five_qubit_flags (C3, design/memory_513_flags.json:
adaptive points, `shots` is the first batch and --max-shots overrides the study's cap, for a pilot). Results carry no timings, so a rerun with the same shots is byte-identical.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time

from oraql.backend.ppvm_env import require_ppvm
from oraql.paths import DESIGN, EXAMPLES
from oraql.native import record as RC
from oraql.testing import provenance as PV
from oraql.testing.analysis import untimed
from oraql.testing.studies import STUDIES
from oraql.testing.sweep import with_cap
from scripts.sweep import run_all


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=sorted(STUDIES))
    ap.add_argument("shots", nargs="?", type=int, default=200_000)
    ap.add_argument("--cache", default=None, help="directory of per-point results; reruns skip cached points")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-shots", type=int, default=None, help="cap of the adaptive points (a pilot of an adaptive study)")
    ap.add_argument("--resummarize", action="store_true",
                    help="no sampling: summarize the rows already in design/<out> again (after a change to the summary code)")
    a = ap.parse_args(argv)
    st = STUDIES[a.study]
    t0 = time.time()
    if a.resummarize:
        old = json.loads((DESIGN / st.out).read_text())
        rows, a.shots = old["rows"], old["shots"]
    else:
        require_ppvm()
        with tempfile.TemporaryDirectory() as tmp:
            points = st.points(a.shots)
            if a.max_shots:
                points = [with_cap(p, a.max_shots) for p in points]
            rows = run_all(points, a.cache or tmp, a.workers or st.workers)
    summary = st.summarize(rows, a.shots)
    if not a.resummarize:            # each row carries its own options, scale and program_ref; the block names the rest
        summary["provenance"] = PV.block(record=RC.load(), options={"per_row": ["options", "scale", "keep", "program_ref"]},
                                         seeds=PV.SEEDS_FROM_POINT, ppvm=True)
    elif "provenance" in old:        # the rows are the stored ones, so their provenance stays
        summary["provenance"] = old["provenance"]
    for name, text in st.extra(summary).items():
        (EXAMPLES / name).write_text(text)
    (DESIGN / st.out).write_text(json.dumps(untimed(summary), indent=1))
    for line in st.report(summary):
        print(line)
    ok = st.ok(summary)
    print("ALL OK" if ok else "FAILURES", f"({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
