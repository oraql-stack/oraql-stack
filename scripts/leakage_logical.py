# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Logical error rates with and without the leakage changes to PPVM (docs/ppvm_leakage_report.md, section 7).

For a memory experiment (code, rounds, basis, noise scale) five model variants of the same compiled program are sampled
and decoded with the code's own decoder:

  as_loss    leakage counted as loss: the atom is lost for good, the decoder sees an erasure   (the stack's old default)
  tracked    leakage tracked: dark until a reset, repumped by it, joint CZ table                (the reference)
  no_repump  tracked, but a reset leaves a leaked atom leaked                                   (Stim-text R)
  no_joint   tracked, but independent leak and loss per atom after a CZ
  neither    no repump and no joint table

Two paths sample them: the Python runner (`run_gt_presampled`, the reference semantics) and the fast Rust path
(`stim_extended`: `native_tags` for the variants with the joint table, which needs the patched PPVM, and the fresh-qubit
repump otherwise). The logical error rate is errors per accepted shot; error bars are binomial.

Run: python -m scripts.leakage_logical <code> <rounds> <scale> <path> <shots> [basis [variant,variant,...]]
     codes: repetition, css_4_2_2, bacon_shor, five_qubit; path: fast | python
The runs of the report (docs/ppvm_leakage_report.md, section 6):
     repetition 3 1 fast 20000000 | repetition 3 5 fast 2000000 | repetition 3 5 python 200000
     css_4_2_2 2 2 fast 2000000 | css_4_2_2 2 2 python 600000 | bacon_shor 2 1 fast 400000 | bacon_shor 2 1 python 60000
Writes design/leakage_logical.json (one entry per run, merged).
"""
from __future__ import annotations

import json
import math
import sys
import time


from oraql.backend import ppvm_lowering as L
from oraql.lab import sinter_ppvm as S
from oraql.lab.programs import by_slot
from oraql.paths import DESIGN
from oraql.testing.analysis import untimed
from oraql.contracts.estimands import P_FAIL_ANY

OUT = DESIGN / "leakage_logical.json"
OPTIONS = {"repetition": {"n": 3}, "bacon_shor": {"L": 4}}
VARIANTS = {                        # compile options, repump, joint table
    # lone_atom=False except in the two lone-atom variants: the others isolate the leakage semantics (section 6), and the
    # Stim-text fast path cannot carry a lone atom's Pauli error (PPVM-STIM-NO-LONE-PAULI)
    "as_loss": dict(compile=dict(leakage="as_loss", lone_atom=False), repump=True, joint=True),
    "tracked": dict(compile=dict(leakage="track", lone_atom=False), repump=True, joint=True),
    "no_repump": dict(compile=dict(leakage="track", lone_atom=False), repump=False, joint=True),
    "no_joint": dict(compile=dict(leakage="track", corr_loss=False, lone_atom=False), repump=True, joint=False),
    "neither": dict(compile=dict(leakage="track", corr_loss=False, lone_atom=False), repump=False, joint=False),
    # departures that depend on the qubit state (the record's p_depart_shape); the Python runner only
    "tracked_sd": dict(compile=dict(leakage="track", state_dependent=True, lone_atom=False), repump=True, joint=True),
    # the live atom of a CZ whose partner is gone keeps its Pauli error (the model's, 1.8e-3), or the whole single-atom phase of the pulse;
    # the Python runner only
    "tracked_lone": dict(compile=dict(leakage="track", lone_atom=True), repump=True, joint=True),
    "tracked_lone_uncorrected": dict(compile=dict(leakage="track", lone_phase="uncorrected"), repump=True, joint=True),
}
DEFAULT_VARIANTS = ("as_loss", "tracked", "no_repump", "no_joint", "neither")


def prepare(code, rounds, scale, basis, variant, path):
    """Lowered program, runner and decoder of one variant on one path."""
    v = VARIANTS[variant]
    meta = S.task(code=code, code_options=OPTIONS.get(code), rounds=rounds, basis=basis, loss=True, scale=scale,
                  compile=v["compile"]).json_metadata
    b = S.build(meta)
    prog = b["experiment"]["native_program"]
    if path == "python":
        cfg = L.Config(emit_mode="python_api", repump=v["repump"])
        run = L.run_gt_presampled
    else:
        cfg = L.Config(emit_mode="stim_extended", native_tags=v["joint"] and variant != "as_loss", repump=v["repump"])
        run = L.run_gt_stim
    low = S.lower(prog, "GT", cfg)
    dec = next(iter(b["decoders"].values()))
    return low, run, dec


def run_variant(code, rounds, scale, basis, variant, path, shots, batch):
    low, run, dec = prepare(code, rounds, scale, basis, variant, path)
    errors = accepted = total = 0
    t = time.time()
    seed = 1
    while total < shots:
        n = min(batch, shots - total)
        r = dec.decode(by_slot(run(low, n, seed), low))
        errors += int(r["logical_errors"])
        accepted += int(r.get("accepted", n))
        total += n
        seed += 1
    p = errors / accepted if accepted else float("nan")
    return dict(variant=variant, path=path, shots=total, accepted=accepted, errors=errors, **{P_FAIL_ANY: p},
                se=math.sqrt(p * (1 - p) / accepted) if accepted else float("nan"), seconds=time.time() - t,
                atoms=low.n)


def main(argv):
    code, rounds, scale, path, shots = argv[0], int(argv[1]), float(argv[2]), argv[3], int(argv[4])
    basis = argv[5] if len(argv) > 5 else "z"
    batch = 200_000 if path == "fast" else 20_000
    variants = argv[6].split(",") if len(argv) > 6 else DEFAULT_VARIANTS
    rows = [run_variant(code, rounds, scale, basis, v, path, shots, batch) for v in variants]
    ref = next(r for r in rows if r["variant"] == "tracked")
    for r in rows:
        d = r[P_FAIL_ANY] - ref[P_FAIL_ANY]
        r["minus_tracked"], r["z_vs_tracked"] = d, d / math.hypot(r["se"], ref["se"]) if r["se"] or ref["se"] else 0.0
        print(f"{code} r{rounds} x{scale:g} {basis} {path:<6} {r['variant']:<10} P_fail = {r[P_FAIL_ANY]:.3e} +- {r['se']:.1e}  "
              f"({r['errors']}/{r['accepted']})  vs tracked {d:+.2e} (z = {r['z_vs_tracked']:+.1f})  {r['shots'] / r['seconds']:.2g} shots/s", flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[f"{code}|r{rounds}|x{scale:g}|{basis}|{path}" + ("|" + argv[6] if len(argv) > 6 else "")] = rows
    OUT.write_text(json.dumps(untimed(res), indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
