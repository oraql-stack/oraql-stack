# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Process pool and on-disk cache for memory-experiment points (`oraql.testing.sweep`).

The points, their documents, sampling and decoding are in oraql.testing.sweep; the fits in oraql.testing.analysis. Both
are re-exported here for the scripts that import them from scripts.sweep.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from oraql.backend.ppvm_env import require_ppvm
from oraql.testing.analysis import main_sampler, z_score  # noqa: F401  (re-exported)
from oraql.testing.sweep import (CLASSES, DEFAULTS, Point, build, by_slot, channel_class,  # noqa: F401  (re-exported)
                                keep_classes, make_record, program_ref, run_point, sample, scale_classes)


def cache_path(cache_dir, pt: Point, ref: str | None = None):
    """A point's file in `cache_dir`: its key and the `program_ref` of the program it compiles to now, so a cached row
    computed before a change of the physics (or the compiler) is never read for the changed program."""
    return os.path.join(cache_dir, f"{pt.experiment}_{pt.key()}_{ref or program_ref(build(pt)[2])}.json")


def _run(pt: Point) -> dict:
    require_ppvm()
    return run_point(pt)


def run_all(points: list[Point], cache_dir: str, workers: int = 6, log=print) -> list[dict]:
    """Run every point not yet in `cache_dir`, in a process pool; return rows in the order of `points`."""
    os.makedirs(cache_dir, exist_ok=True)
    paths = [cache_path(cache_dir, p) for p in points]
    path = dict(zip(map(id, points), paths))
    todo = [p for p, f in zip(points, paths) if not os.path.exists(f)]
    t0 = time.time()
    log(f"{len(points) - len(todo)} cached, {len(todo)} to run, {workers} workers")
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run, p): p for p in todo}
            for k, f in enumerate(as_completed(futs), 1):
                p = futs[f]
                row = f.result()
                tmp = path[id(p)] + ".tmp"
                with open(tmp, "w") as fh:
                    json.dump(row, fh)
                os.replace(tmp, path[id(p)])
                m = next(iter(row["samplers"].values()))
                log(f"[{k}/{len(todo)} {time.time() - t0:.0f}s] {p.experiment} r={p.rounds} {p.basis} v={p.verify} loss={p.loss} "
                    f"x{p.scale:g} {row['classes']} {dict(p.options) or ''}: acc={m.get('acceptance', m.get('postselect_acceptance', float('nan'))):.4f} pL={m['logical_error']:.3e}")
    rows = []
    for f in paths:
        with open(f) as fh:
            row = json.load(fh)
        if row.get("program_ref") != os.path.basename(f)[:-5].rsplit("_", 1)[1]:
            raise ValueError(f"{f}: the row was computed from program {row.get('program_ref')}, not the one its name keys")
        rows.append(row)
    return rows
