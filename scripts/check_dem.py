# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Detector-error-model consistency of the decoder-ready [[4,2,2]] circuit (overnight A5; Stim only, no PPVM).

Run: python -m scripts.check_dem [shots]      (default 2000000)
1. The DEM built with approximate_disjoint_errors (PAULI_CHANNEL_2 split into disjoint terms) is sampled against the
   noisy circuit itself: acceptance and logical error within 3 combined SE (2 rounds, Z, verifier on, noise x1).
2. Leading order: an accepted logical error needs two DEM terms with the same detector signature and different
   observable flips, so P_L ~ sum over such pairs of p_i p_j. The prediction is compared with Stim samples of the
   noisy circuit at noise x0.1, x0.3 and x1 (5e8 shots at x0.1; agreement within 10% + 3 SE expected there).
Writes design/check_dem.json.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict

import numpy as np

from oraql.backend import ppvm_lowering as L
from oraql.paths import DESIGN
from oraql.testing.sweep import decoder_ready
from scripts.sweep import CLASSES, Point, build, keep_classes


def noisy_circuit(scale):
    _, e, prog = build(Point("A5", 2, "z", True, False, scale=scale))
    low = L.lower(keep_classes(prog, set(CLASSES) - {"loss"}), "GT")
    return decoder_ready(low, e["circuit"])


def rates(dets, obs):
    acc = ~dets.any(axis=1)
    k = int(acc.sum()); n = len(acc)
    pl = float(obs[acc].any(axis=1).mean())
    return dict(shots=n, acceptance=k / n, acceptance_se=math.sqrt(k / n * (1 - k / n) / n), logical_error=pl,
                logical_error_se=math.sqrt(pl * (1 - pl) / k), logical_errors=int(obs[acc].any(axis=1).sum()))


def sample_circuit(c, shots, seed, chunk=5_000_000):
    s = c.compile_detector_sampler(seed=seed)
    parts = [s.sample(min(chunk, shots - i), separate_observables=True) for i in range(0, shots, chunk)]
    return rates(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def leading_order(dem):
    groups = defaultdict(list)
    single = 0.0
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        d = frozenset(t.val for t in ins.targets_copy() if t.is_relative_detector_id())
        o = frozenset(t.val for t in ins.targets_copy() if t.is_logical_observable_id())
        if not d and o:
            single += p
        groups[d].append((p, o))
    pairs = sum(p1 * p2 for terms in groups.values() for (p1, o1), (p2, o2) in itertools.combinations(terms, 2) if o1 != o2)
    # a term alone with empty detectors and no observable is harmless; with an observable it is a weight-1 logical
    return single + pairs, single


def main(shots=2_000_000):
    out, fails = {}, []
    c = noisy_circuit(1.0)
    dem = c.detector_error_model(approximate_disjoint_errors=True)
    circ = sample_circuit(c, shots, 1)
    d_dets, d_obs, _ = dem.compile_sampler(seed=2).sample(shots)
    demr = rates(d_dets, d_obs)
    z = {k: (circ[k] - demr[k]) / math.hypot(circ[k + "_se"], demr[k + "_se"]) for k in ("acceptance", "logical_error")}
    out["dem_vs_circuit"] = dict(circuit=circ, dem=demr, z=z)
    ok = all(abs(v) < 3 for v in z.values())
    print(("PASS " if ok else "FAIL ") + f"DEM sampling against the circuit, x1: acceptance z {z['acceptance']:+.2f}, logical error z {z['logical_error']:+.2f}")
    fails += [] if ok else ["dem_vs_circuit"]
    lo = []
    for s in (0.1, 0.3, 1.0):
        cs = noisy_circuit(s)
        pred, single = leading_order(cs.detector_error_model(approximate_disjoint_errors=True))
        meas = sample_circuit(cs, {0.1: 250, 0.3: 50}.get(s, 1) * shots, 3)   # about 800 events at x0.1
        ratio = meas["logical_error"] / pred
        lo.append(dict(scale=s, predicted=pred, weight1=single, measured=meas, ratio=ratio))
        print(f"   x{s:g}: leading-order P_L {pred:.3e} (weight-1 part {single:.1e}), sampled {meas['logical_error']:.3e} ± "
              f"{meas['logical_error_se']:.1e} ({meas['logical_errors']} events), ratio {ratio:.2f}")
    out["leading_order"] = lo
    r01 = lo[0]
    ok = abs(r01["ratio"] - 1) < 0.1 + 3 * r01["measured"]["logical_error_se"] / r01["predicted"]
    print(("PASS " if ok else "FAIL ") + f"leading-order prediction at x0.1 within 10% (+3 SE): ratio {r01['ratio']:.3f}")
    fails += [] if ok else ["leading_order"]
    (DESIGN / "check_dem.json").write_text(json.dumps(dict(shots=shots, failures=fails, **out), indent=1))
    print("ALL OK" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000))
