# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Does reusing the bits that fill LOST outcomes bias the logical error? (design/lost_fill.json)

A correcting decoder replaces LOST bits by random bits. It used to restart its generator on every call, so every batch had
the same fill at each (row, column); now one generator lives on the decoder. Both behaviours are decoded here on the same
lossy shots of a PPVM run, so the physical sampling cancels: a rate differs between two fills only through the fill.
  reused   the generator restarts at `seed` for each batch (the old behaviour)
  kept     one generator over all batches (the behaviour now)
Each is repeated for several seeds. The spread of the rate over seeds is the fill's effect on the same shots; `reference` is
the mean of the kept rates. A reused fill with no bias would spread as little as a kept one. `m` is the number of lossy rows
per decode call: sinter decodes the lossy rows of a batch apart, so a small batch has few, and they reuse the first rows.

    python scripts/check_lost_fill.py [shots]
"""
from __future__ import annotations

import json
import math
import multiprocessing
import sys

import numpy as np

from oraql.backend.ppvm_env import require_ppvm
from oraql.lab import sinter_ppvm as S
from oraql.lab.programs import by_slot
from oraql.logical import decoders as DEC
from oraql.paths import DESIGN

CASES = (("repetition", "matching"), ("bacon_shor", "matching"), ("five_qubit", "bposd"), ("css_4_2_2", "bposd"), ("css_4_2_2", "matching"))
ROWS_PER_CALL = (1, 10, 100, 1000)
SEEDS = 8
MAX_ROWS = {1: 4000, 10: 12000}         # a decode call per row is slow; the fewer rows still spread far more than the kept fill


def _decoder(code, name, meta, b, seed=0):
    """The task's decoder. [[4,2,2]] with matching is built past its refusal: its fill is what this measures."""
    spec = S.code_spec(code, meta["code_options"])
    cls = DEC.Matching if name == "matching" else DEC.BpOsd
    kw = {"allow_uncarried": True} if name == "matching" else {}
    return cls(b["experiment"]["circuit"], b["models"]["postselect"], spec.code.n, seed=seed, data_rule=spec.erase_data, **kw)


def _meta(code, scale):
    return S.task(code=code, rounds=1, basis="z", loss=True, scale=scale, decoders=["postselect"]).json_metadata


def _sample(code, shots, scale, batch=20_000):
    b = S.build(_meta(code, scale))
    parts = [by_slot(b["run"](b["low"], min(batch, shots - i), 1 + i), b["low"]) for i in range(0, shots, batch)]
    raw = np.concatenate(parts)
    return raw[(raw == 2).any(axis=1)], len(raw)


def _rates(job):
    """(erasure-aware failures, loss-unaware failures) of the rows with one fill behaviour."""
    code, name, scale, rows, m, mode, seed = job
    meta = _meta(code, scale)
    dec = _decoder(code, name, meta, S.build(meta), seed)
    fail = unaware = 0
    for i in range(0, len(rows), m):
        if mode == "reused":
            dec.rng = np.random.default_rng(seed)
        r = dec.decode(rows[i:i + m])
        fail += r["logical_errors"]
        unaware += round(r["logical_error_loss_unaware"] * r["shots"])
    return dict(code=code, decoder=name, m=m, mode=mode, seed=seed, fail=fail, unaware=unaware)


def _summary(rates, n, p_loss):
    out = {}
    for key in ("fail", "unaware"):
        reused = np.array([r[key] for r in rates if r["mode"] == "reused"]) / n
        kept = np.array([r[key] for r in rates if r["mode"] == "kept"]) / n
        ref = float(kept.mean())
        sd_kept, sd_reused = float(kept.std(ddof=1)), float(reused.std(ddof=1))
        out[key] = dict(reference=ref, sd_kept=sd_kept, sd_reused=sd_reused,
                        reused_seed0_minus_reference=float(reused[0] - ref), kept_seed0_minus_reference=float(kept[0] - ref),
                        worst_reused_minus_reference=float(reused[np.argmax(abs(reused - ref))] - ref),
                        worst_kept_minus_reference=float(kept[np.argmax(abs(kept - ref))] - ref),
                        worst_on_p_l=float(abs(reused - ref).max() * p_loss), sampling_se=math.sqrt(ref * (1 - ref) / n),
                        reused=reused.tolist(), kept=kept.tolist())
    return out


def main(shots: int = 200_000, scale: float = 5.0, workers: int = 8) -> dict:
    require_ppvm()
    report = dict(shots=shots, scale=scale, rounds=1, basis="z", seeds=SEEDS, cases=[])
    samples = {code: _sample(code, shots, scale) for code in {c for c, _ in CASES}}
    jobs = []
    for code, name in CASES:
        lossy = samples[code][0]
        for m in ROWS_PER_CALL:
            rows = lossy[:MAX_ROWS.get(m, len(lossy))]
            jobs += [(code, name, scale, rows, m, mode, seed + (1000 if mode == "kept" else 0))
                     for mode in ("reused", "kept") for seed in range(SEEDS)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        rates = pool.map(_rates, jobs, chunksize=1)
    for code, name in CASES:
        lossy, total = samples[code]
        p_loss = len(lossy) / total
        for m in ROWS_PER_CALL:
            n = min(MAX_ROWS.get(m, len(lossy)), len(lossy))
            s = _summary([r for r in rates if (r["code"], r["decoder"], r["m"]) == (code, name, m)], n, p_loss)
            report["cases"].append(dict(code=code, decoder=name, rows_per_call=m, rows=n, p_loss=p_loss, **s))
            f, u = s["fail"], s["unaware"]
            print(f"{code:12s} {name:8s} m={m:<5d} n={n:<6d} P(fail|loss)={f['reference']:.4f}  sd kept {f['sd_kept']:.1e} reused {f['sd_reused']:.1e}"
                  f"  seed0 {f['reused_seed0_minus_reference']:+.1e} -> {f['kept_seed0_minus_reference']:+.1e}"
                  f"  | unaware {u['reference']:.4f} sd {u['sd_kept']:.1e} {u['sd_reused']:.1e}", flush=True)
    return report


if __name__ == "__main__":
    result = main(int(sys.argv[1]) if len(sys.argv) > 1 else 200_000)
    (DESIGN / "lost_fill.json").write_text(json.dumps(result, indent=1) + "\n")
