# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Repeat-until-success cat preparation for the [[4,2,2]] memory (overnight B8; needs PPVM).

Run: python -m scripts.rus [shots]      (default 100000)
The memory is compiled with feedforward_wait=True, so each coupling waits for its verifier result. Shots run on PPVM's
GeneralizedTableau op by op. When a verifier reads 1 (bad cat state), the stabilizer's cat block is run again at the
verifier's end time, up to k attempts in all: the ops of the cat ancillas and the verifier from the block's reset to
the verifier readout (the block's own ops, plus moves and idles of those atoms from the block's first gate on, idles
clipped to the block), while every other atom idles for the attempt's duration (first gate to verifier end, plus one
reset). The last verifier outcome is decoded; a shot whose last attempt still fails is rejected as before.
k = 1 is the plain postselected memory and must reproduce PPVM's own run_gt_api on the same program (checked).
Writes design/overnight/B8.json.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from oraql.backend import ppvm_lowering as L
from oraql.backend.ppvm_env import require_ppvm
from oraql.logical import memory_422 as M
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.lab import pipeline as P
from oraql.testing.analysis import untimed as _untimed
from scripts.sweep import Point, by_slot, z_score

BLOCK_ATOMS = set(M.CAT) | {M.VERIFIER}


def lower_op(op: dict, n: int) -> list:
    return L.lower({"schema_version": "0.1.0", "n_atoms": n, "calibration_ref": "-", "ops": [op],
                    "total_duration_us": op["start_us"] + op["duration_us"]}, "GT", L.Config(emit_mode="python_api")).steps


def cat_blocks(e: dict, idle_noise: bool = True) -> list[dict]:
    """Per stabilizer measurement: the verifier's measure op id and slot, the block window, and the retry steps. The retry's
    idles take the record's idle channels, or none with `idle_noise=False` (a noiseless check)."""
    st = e["program_document"]["statements"]
    prog = e["native_program"]
    rec = RC.load()
    n = prog["n_atoms"]
    ops = sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    out = []
    i = 0
    while i < len(st):
        if st[i]["kind"] == "reset" and set(M.CAT) <= set(st[i]["targets"]):
            j = next(k for k in range(i, len(st)) if st[k]["kind"] == "measure" and st[k]["targets"] == [M.VERIFIER])
            vop = next(o for o in ops if o["name"] == "measure" and o["source_op"] == j)
            mine = [o for o in ops if i <= o["source_op"] <= j]                          # the block's own statements
            t_first = min(o["start_us"] for o in mine if o["name"] != "reset")            # its first gate after the reset
            t1 = vop["start_us"] + vop["duration_us"]
            t_reset = max(o["duration_us"] for o in mine if o["name"] == "reset")
            retry = []
            for o in ops:
                own = i <= o["source_op"] <= j
                transport = o["source_op"] == -1 and set(o["targets"]) <= BLOCK_ATOMS and t_first <= o["start_us"] < t1
                if not (own or transport):
                    continue                                       # not the earlier block's coupling, readout or waiting
                if o["name"] == "idle" and o["start_us"] + o["duration_us"] > t1:              # clip to the block
                    d = t1 - o["start_us"]
                    o = dict(o, duration_us=d, noise=NZ.idle_channels(o["targets"][0], d, rec) if idle_noise else [])
                retry += lower_op(o, n)
            span = t1 - t_first + t_reset
            for a in range(n):                                                    # everyone else waits one attempt
                if a not in BLOCK_ATOMS:
                    retry += lower_op(dict(op_id=0, name="idle", targets=[a], start_us=0.0, duration_us=span, source_op=-1,
                                           noise=NZ.idle_channels(a, span, rec) if idle_noise else []), n)
            out.append(dict(verifier_op=vop["op_id"], slot=vop["measure_slot"], t_end=t1, duration_us=span, retry=retry,
                            measures_in_retry=sum(st_[0] == "measure" for st_ in retry)))
            i = j
        i += 1
    return out


def run(e: dict, k: int, shots: int, seed: int, force_first_fail: bool = False) -> tuple[np.ndarray, list]:
    """`force_first_fail` is a test hook: every block's first verifier outcome is taken as 1, so a retry always runs."""
    """Outcomes in measure-slot order (0 ZERO, 1 ONE, 2 LOST) and the number of retries per shot."""
    require_ppvm()
    from ppvm import GeneralizedTableau
    prog = e["native_program"]
    n = prog["n_atoms"]
    ops = sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    static = [(o, lower_op(o, n)) for o in ops]
    blocks = {b["verifier_op"]: b for b in cat_blocks(e)}
    nslots = sum(o["name"] == "measure" for o in ops)
    out = np.zeros((shots, nslots), dtype=np.int8)
    retries = []

    def apply(t, steps, row, slot=None):
        for m, q, kw in steps:
            if m == "measure":
                row[slot] = int(t.measure(*q))
            else:
                getattr(t, m)(*q, **kw)

    for s, ss in enumerate(L.shot_seeds(seed, shots)):
        t = GeneralizedTableau(n, min_abs_coeff=1e-10, seed=int(ss))
        row = out[s]
        pending, used = [], 0
        for o, steps in static:
            while pending and o["start_us"] >= pending[0]["t_end"] - 1e-9:
                b = pending.pop(0)
                tries = 1
                while row[b["slot"]] == 1 and tries < k:
                    apply(t, b["retry"], row, b["slot"])
                    tries += 1
                    used += 1
            apply(t, steps, row, o.get("measure_slot"))
            if o["op_id"] in blocks:
                if force_first_fail:                       # test hook: pretend the first attempt failed
                    row[blocks[o["op_id"]]["slot"]] = 1
                pending.append(blocks[o["op_id"]])
        for b in pending:
            tries = 1
            while row[b["slot"]] == 1 and tries < k:
                apply(t, b["retry"], row, b["slot"])
                tries += 1
                used += 1
        retries.append(used)
    return out, retries


def point(args):
    rounds, k, shots, loss = args
    e = P.memory_422(rounds, "z", True, RC.load(), feedforward_wait=True)
    if not loss:
        for o in e["native_program"]["ops"]:
            o["noise"] = [c for c in o["noise"] if "loss" not in c["kind"]]
    seed = Point("B8", rounds, "z", True, loss, shots, options=(("k", k),)).seed()
    t0 = time.time()
    out, retries = run(e, k, shots, seed)
    d = M.decode(out, e["circuit"])
    d.update(rounds=rounds, k=k, loss=loss, mean_retries=float(np.mean(retries)), seconds=time.time() - t0,
             round_us=None, verifier_blocks=len(cat_blocks(e)))
    return d


def check_k1(shots: int) -> dict:
    """k = 1 must reproduce run_gt_api on the same compiled program (independent seeds)."""
    e = P.memory_422(2, "z", True, RC.load(), feedforward_wait=True)
    out, _ = run(e, 1, shots, 11)
    mine = M.decode(out, e["circuit"])
    low = L.lower(e["native_program"], "GT", L.Config(emit_mode="python_api"))
    ref = M.decode(by_slot(L.run_gt_api(low, shots, 5_000_000), low), e["circuit"])
    return dict(runner=mine, run_gt_api=ref, z={k: z_score(mine, ref, k) for k in ("acceptance", "logical_error")})


def check_hook_retry() -> dict:
    """Deterministic: a noiseless memory with one certain X on cat ancilla a1 at its first reset (the hook). Without a
    retry the verifier fires in every shot; with one retry (built from the fault-free program) no detector fires and
    no observable flips."""
    import copy
    out = {}
    for basis in "zx":
        e = P.memory_422(1, basis, True, RC.load(), feedforward_wait=True)
        for o in e["native_program"]["ops"]:
            o["noise"] = []
        clean = copy.deepcopy(e)
        first = min((o for o in e["native_program"]["ops"] if o["name"] == "reset" and o["targets"] == [M.CAT[1]]), key=lambda o: o["start_us"])
        first["noise"] = [dict(kind="pauli1", targets=[M.CAT[1]], p=[1.0, 0.0, 0.0])]
        global cat_blocks
        orig = cat_blocks
        cat_blocks = lambda _e: orig(clean, idle_noise=False)       # the retry noiseless too, as the program
        try:
            for k in (1, 2):
                res, _ = run(e, k, 20, 3)
                d, ob = e["circuit"].compile_m2d_converter().convert(measurements=(res == 1), separate_observables=True)
                out[f"{basis}_k{k}"] = dict(detector_events=int(d.sum()), verifier_fired=int(d[:, 0].sum()), logical_flips=int(ob.any(axis=1).sum()))
        finally:
            cat_blocks = orig
    out["ok"] = all(out[f"{b}_k1"]["verifier_fired"] == 20 and out[f"{b}_k2"]["detector_events"] == 0 and out[f"{b}_k2"]["logical_flips"] == 0
                    for b in "zx")
    return out


def main(shots=100_000):
    require_ppvm()
    t0 = time.time()
    hook = check_hook_retry()
    print(("PASS " if hook["ok"] else "FAIL ") + "a certain hook fault is caught, and one retry removes it (both bases)", flush=True)
    k1 = check_k1(shots)
    ok = hook["ok"] and all(abs(v) < 3 for v in k1["z"].values())
    print(("PASS " if all(abs(v) < 3 for v in k1["z"].values()) else "FAIL ") + f"k=1 runner against run_gt_api: z acceptance {k1['z']['acceptance']:+.2f}, P_L {k1['z']['logical_error']:+.2f}", flush=True)
    jobs = [(r, k, shots, loss) for loss in (False, True) for r in (1, 2, 3, 4) for k in (1, 2, 3)]
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(point, jobs))
    for r in rows:
        print(f"r={r['rounds']} k={r['k']} loss={r['loss']!s:5}: acceptance {r['acceptance']:.4f} P_L {r['logical_error']:.2e} ± {r['logical_error_se']:.0e}"
              f"  mean retries {r['mean_retries']:.3f}", flush=True)
    rt = {}
    for k in (1,):
        e1 = P.memory_422(1, "z", True, RC.load(), feedforward_wait=True)
        e4 = P.memory_422(4, "z", True, RC.load(), feedforward_wait=True)
        rt["feedforward_wait"] = (e4["native_program"]["total_duration_us"] - e1["native_program"]["total_duration_us"]) / 3
        rt["block_us"] = cat_blocks(e1)[0]["duration_us"]
    (DESIGN / "overnight" / "B8.json").write_text(json.dumps(_untimed(dict(shots=shots, hook_check=hook, k1_check=k1, round_time_us=rt,
                                                                            rows=rows)), indent=1))   # reruns are byte-identical
    print("ALL OK" if ok else "FAILURES", f"({time.time() - t0:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000))
