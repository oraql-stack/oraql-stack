# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Paired 2 x 2 counts of the erasure-aware and the loss-unaware decoder on the same shots (review round 2, I:STAT-02).

The memory studies score both decoders on every shot of a row with loss (`decoders.Correcting.decode`), but the committed
tables (#79) store only the two marginal error counts. This replays each such row of design/memory_bs.json and
design/memory_513.json with its stored Point (so its seeds), checks that both marginals equal the committed ones exactly, and
writes the paired counts, the paired difference with its standard error and the exact McNemar p-value
(`decoders.paired_difference`) to design/paired_loss_unaware.json. The committed tables are not touched.

Run: python -m scripts.paired_loss_unaware [--workers N]      (needs PPVM)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from oraql.backend.ppvm_env import require_ppvm
from oraql.logical import decoders as DEC
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.testing import provenance as PV
from oraql.testing import studies as ST
from oraql.testing import sweep as SW

STUDIES = ("memory_bs.json", "memory_513.json")
SAMPLER = "ppvm_gt_api"              # the sampler of the rows with loss
SHOTS = (200_000, 100_000, 400_000, 50_000)   # main shot counts to try (the committed studies ran 200,000)


def points_by_key(study: str) -> dict:
    """{Point.key(): Point} of a study's points at the shot counts it may have run with (a stored row holds the Point's fields but
    its `samplers` field is overwritten by the results, so the Point is rebuilt from the study and matched by key)."""
    st = next(s for s in ST.STUDIES.values() if s.out == study)
    return {pt.key(): pt for shots in SHOTS for pt in st.points(shots)}


def replay(job) -> dict:
    study, row, pt = job
    require_ppvm()
    _, e, prog = SW.build(pt)
    if SW.program_ref(prog) != row["program_ref"]:
        raise RuntimeError(f"{study} {row['key']}: program_ref {SW.program_ref(prog)} is not the stored {row['program_ref']}")
    m = SW.sample(pt, prog, e["circuit"], SW.spec_of(pt))[SAMPLER]
    old = row["samplers"][SAMPLER]
    unaware = round(old["logical_error_loss_unaware"] * old["shots"])
    c = m["paired_loss_unaware_counts"]
    got = (m["shots"], m["logical_errors"], c["unaware_only_err"] + c["both_err"])
    if got != (old["shots"], old["logical_errors"], unaware):
        raise RuntimeError(f"{study} {row['key']}: replay gives shots, aware, unaware errors {got}, stored "
                           f"{(old['shots'], old['logical_errors'], unaware)}")
    return dict(study=study, key=row["key"], program_ref=row["program_ref"], experiment=pt.experiment, rounds=pt.rounds,
                basis=pt.basis, options={k: v for k, v in pt.options if k != "code"},
                aware_errors=m["logical_errors"], unaware_errors=unaware, paired_loss_unaware_counts=c, **DEC.paired_difference(c))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    a = ap.parse_args(argv)
    jobs = []
    for study in STUDIES:
        pts = points_by_key(study)
        for row in json.loads((DESIGN / study).read_text())["rows"]:
            if row.get("loss") and SAMPLER in row["samplers"] and "logical_error_loss_unaware" in row["samplers"][SAMPLER]:
                if row["key"] not in pts:
                    raise RuntimeError(f"{study} {row['key']}: no point of the study has this key")
                jobs.append((study, row, pts[row["key"]]))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(replay, jobs))
    for r in rows:
        print(f"{r['study']:<16} r={r['rounds']} {r['basis']}: aware {r['aware_errors']}, unaware {r['unaware_errors']} of {r['shots']}; "
              f"discordant {r['paired_loss_unaware_counts']['aware_only_err']}/{r['paired_loss_unaware_counts']['unaware_only_err']}, "
              f"difference {r['difference']:.4e} +- {r['difference_se']:.1e}, McNemar p {r['mcnemar_exact_p']:.2e}", flush=True)
    out = dict(rows=rows, provenance=PV.block(record=RC.load(), options={"sampler": SAMPLER, "studies": list(STUDIES)},
                                               seeds=PV.SEEDS_FROM_POINT, ppvm=True))
    (DESIGN / "paired_loss_unaware.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
