# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Freeze the outputs of the per-code L5 modules as test references for the oraql.testing refactor (plan step 1-4).

Run: python -m scripts.freeze_reference      (run once at ddb301a, before the refactor; the files are committed.
Rerunning it now regenerates them from the generic code, which makes the reference tests trivial.)
Writes tests/reference/: Stim circuits of every [[4,2,2]] variant (verify on/off, every B4 cat variant) and of the
Bacon-Shor memory, their LogicalLowering documents, decoder results on fixed noisy outcomes with injected loss, and
sha256 prefixes of the compiled NativePrograms. tests/test_reference.py checks the generic code against them.
"""
import json

import numpy as np
import stim

from oraql.circuit import stim_doc
from oraql.logical import bacon_shor as B
from oraql.logical import memory_422 as M
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.paths import REFERENCE
from oraql.lab import pipeline as P
from scripts.overnight_b import cat_variants
from tests.test_reference import FROZEN_CALIBRATION_REF, rounded   # the test hashes floats at 9 digits


def outcomes(c: stim.Circuit, shots: int, seed: int) -> np.ndarray:
    """Noisy outcomes (uniform test noise) with LOST (2) injected: per shot, with probability 0.3, one random
    measurement and everything after it on the same atom stays lost (data losses show only at the end)."""
    rng = np.random.default_rng(seed)
    out = M.uniform_noise(c, 5e-3).compile_sampler(seed=seed).sample(shots).astype(np.int8)
    atoms = [t.value for ins in c.flattened() if ins.name in ("M", "MX") for t in ins.targets_copy()]
    for i in np.nonzero(rng.random(shots) < 0.3)[0]:
        m = int(rng.integers(len(atoms)))
        out[i, [k for k in range(m, len(atoms)) if atoms[k] == atoms[m]]] = 2
    return out


def main():
    REFERENCE.mkdir(parents=True, exist_ok=True)
    circ, lowering = {}, {}
    for r in (1, 2, 3, 4):
        for b in "zx":
            for v in (True, False):
                circ[f"422_r{r}_{b}_v{int(v)}"] = M.memory_circuit(r, b, v)
            circ[f"bs_r{r}_{b}"] = B.memory_circuit(r, b)
    for k, cat in enumerate(cat_variants()):
        circ[f"422cat{k}_r2_z"] = M.memory_circuit(2, "z", True, cat)
    for name, c in circ.items():
        if "cat" in name:
            continue
        r = int(name.split("_r")[1][0])
        doc = stim_doc.to_document(c)
        lowering[name] = (M if name.startswith("422") else B).logical_lowering(c, r, doc)
    (REFERENCE / "circuits.json").write_text(json.dumps({k: str(v) for k, v in circ.items()}, indent=0))
    (REFERENCE / "cats.json").write_text(json.dumps(cat_variants()))
    (REFERENCE / "logical_lowering.json").write_text(json.dumps(lowering, indent=0))

    dec, arrays = {}, {}
    gauge_of = {frozenset(i for i, p in enumerate(g) if p != "I"): k for k, g in enumerate(B.GAUGES)}
    for name in ("422_r2_z_v1", "422_r2_x_v1", "422_r1_z_v0"):
        c = circ[name]
        out = outcomes(c, 4000, 11)
        arrays[name] = out
        dec[name] = {"plain": M.decode(out, c), "erasure": M.decode(out, c, erasure=True)}
        parts = [M.decode(out[:1500], c), M.decode(out[1500:], c)]
        dec[name]["pool"] = M.pool(parts)
    for name in ("bs_r2_z", "bs_r3_x"):
        c = circ[name]
        text = str(M.uniform_noise(c, 1e-3))
        out = outcomes(c, 3000, 12)
        arrays[name] = out
        dec[name] = {"erasure": B.decode(out, c, text, list(range(c.num_measurements)), seed=5),
                     "plain": B.decode(out, c, text, list(range(c.num_measurements)), erasure=False, seed=5)}
        clean = out.copy()
        clean[clean == 2] = 0
        dec[name]["pool"] = B.pool([B.decode(clean[:1000], c, text, [], seed=1), B.decode(clean[1000:], c, text, [], seed=2)])
        # roles as frozen: an ancilla's gauge index, not its data support (tests/test_reference.py maps it back)
        dec[name]["roles"] = [[k, a, None if s is None else gauge_of[s]] for k, a, s in B.measurement_roles(c)]
    np.savez_compressed(REFERENCE / "outcomes.npz", **arrays)
    (REFERENCE / "decode.json").write_text(json.dumps(dec, indent=0))

    rec = RC.load()
    progs = {"422_r2_z_v1": P.memory_422(2, "z", True, rec)["native_program"],
             "422_r1_x_v0": P.memory_422(1, "x", False, rec)["native_program"],
             "bs_r1_z": P.bacon_shor(1, "z", rec)["native_program"],
             "bs_r2_x": P.bacon_shor(2, "x", rec)["native_program"],
             "bare_z": P.bare_memory(1234.5, "z", rec)[1], "bare_x": P.bare_memory(1234.5, "x", rec)[1]}
    # hashed as the test hashes them, with calibration_ref pinned to the record the hashes were frozen with
    (REFERENCE / "native.json").write_text(json.dumps({k: CP.sha(rounded({**v, "calibration_ref": FROZEN_CALIBRATION_REF}))
                                                       for k, v in progs.items()}, indent=0))
    print(f"wrote {len(circ)} circuits, {len(lowering)} lowerings, {len(dec)} decoder cases, {len(progs)} programs to {REFERENCE}")


if __name__ == "__main__":
    main()
