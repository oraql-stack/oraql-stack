# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""What the static ground-state detuning costs a compiled program once echoes are balanced and waits add coherently
(`compile._echo_spots`, `compile._detuning_noise`; docs/gaps.md).

A static detuning acts over a stretch of an atom, between gates that do not commute with Z, for the signed time B, so its coherence
is exp(-(B / T2*)^2). An echo of a wait W leaves |W - 2 (t2 - t1)| of it, t1 and t2 the pulses' centres. Before 2026-11-25 the compiler
put each pulse as near 1/4 and 3/4 of the wait as the moves allowed and charged an echoed wait T2 alone and an unechoed one T2* op by
op, B^2 -> sum(t^2). It now puts the pulses half the wait apart where the moves allow, leaves out an echo that would not pay, moves
the pulses of a stretch to balance the stretch as a whole (`compile._balance_stretch`), and charges each stretch B^2. Four cases:

  before            pinned pulses, charged op by op: the old compiler
  before, charged   the old pulses, charged what they really leave
  waits balanced    each wait's pulses half of it apart, each stretch charged whole
  now               the stretches balanced as a whole, each charged whole, and (since 2026-12-04) the echoed waits of each
                    stretch chosen by its whole charge (`compile._choose_echoes`); the other cases choose them wait by wait

Run: python -m scripts.echo_balance [--shots 1000000]      Writes design/echo_balance.json (several minutes).

1. `programs`: per profile and code (two rounds, X), the echoed waits, how many are off by more than 1 us and by 10%, the worst, and the Z
   probability charged by `detuning:static`.
2. `logical_error`: the default profile's loss-free programs sampled with Stim, the same seed in every case.
3. `exact`: [[5,1,3]] without flags, 1 and 2 rounds, in `full_dm` (Lindblad, postselected): the program's own charge against one ground detuning
   per atom shared by the whole shot (`--draws` draws, the same in every case), which the charge stands for.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import warnings

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.contracts import idle as IDLE
from oraql.lab import full_dm as F
from oraql.lab import pipeline as P
from oraql.lab.programs import CLASSES, by_slot, decoder_ready_text, keep_classes
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV

SEED = 11
CODES = {"surface d3": lambda: R.rotated_surface(3), "unrotated surface d3": lambda: R.unrotated_surface(3),
         "[[4,2,2]]": lambda: R.css_4_2_2(True), "[[5,1,3]]": R.five_qubit, "Bacon-Shor": R.bacon_shor}
SAMPLED = (("surface d3", "x"), ("surface d3", "z"), ("[[4,2,2]]", "x"), ("[[4,2,2]]", "z"))
CASES = ("before", "before, charged", "waits balanced", "now")


def pinned_spots(free: list, wait: tuple, dur: float) -> tuple | None:
    """The placement before 2026-11-25: each pulse in turn as near 1/4 and 3/4 of the wait as the free intervals allow."""
    s, e = wait
    starts, after = [], s
    for target in (s + (e - s) / 4, s + 3 * (e - s) / 4):
        spots = [min(max(target - dur / 2, max(f0, after)), f1 - dur) for f0, f1 in free if f1 - max(f0, after) >= dur]
        if not spots:
            return None
        starts.append(min(spots, key=lambda x: abs(x + dur / 2 - target)))
        after = starts[-1] + dur
    return tuple(starts)


@contextlib.contextmanager
def compiler(case: str):
    """The compiler of `case`, with its functions swapped for the block."""
    spots, pays, balance, charge, choose = CP._echo_spots, IDLE.refocuses, CP._balance_stretch, CP._detuning_noise, CP._choose_echoes
    if case.startswith("before"):
        CP._echo_spots, IDLE.refocuses = pinned_spots, lambda w, b, m: w >= m
    if case != "now":
        CP._balance_stretch = lambda waits, dur: False
        CP._choose_echoes = lambda waits, ctx: None       # the waits chosen one by one at the crossover, as before 2026-12-04
    if case == "before":
        CP._detuning_noise = lambda *a: None
    try:
        yield
    finally:
        CP._echo_spots, IDLE.refocuses, CP._balance_stretch, CP._detuning_noise, CP._choose_echoes = spots, pays, balance, charge, choose


def compiled(make, basis: str, record: dict, params: ph.Params, case: str) -> dict:
    with compiler(case):
        return P.memory_experiment(make(), 2, basis, record, corr_loss=True, aod_split=True, imaging_dephasing=True,
                                   physical=ph.to_document(params=params), allow={"global_readout"})  # a check harness: Cs mid-circuit readout is outside the envelope (L3-GLOBAL-READOUT)


def waits(prog: dict) -> list:
    """(wait, unrefocused part) in us of every echoed wait, from the program's ops."""
    out = []
    echo = lambda o: o["name"] == "rx" and o["source_op"] == -1
    for a in range(prog["n_atoms"]):
        mine = sorted((o for o in prog["ops"] if a in o["targets"]), key=lambda o: (o["start_us"], o["op_id"]))
        anchors = [o for o in mine if o["name"] not in ("idle", "move") and not echo(o)]
        for p, q in zip(anchors, anchors[1:]):
            s, e = p["start_us"] + p["duration_us"], q["start_us"]
            t = [o["start_us"] for o in mine if echo(o) and s - 1e-9 <= o["start_us"] < e]
            if t:
                out.append((e - s, IDLE.unrefocused_us(e - s, t[1] - t[0])))
    return out


def program_row(prog: dict, true: dict) -> dict:
    """`true`: the same program with each stretch charged whole; the missing Z is what `prog` does not carry of it."""
    static = lambda p: [c["p"][2] for o in p["ops"] for c in o["noise"] if c.get("origin") == NZ.DETUNING]
    ws, carried, total = waits(prog), static(prog), static(true)
    worst = max(ws, key=lambda w: w[1])
    return dict(echoed_waits=len(ws), off_by_1us=sum(b > 1 for _, b in ws), off_by_10pct=sum(b > 0.1 * w for w, b in ws),
                worst=dict(wait_us=worst[0], unrefocused_us=worst[1]), static_z_charged=sum(carried), stretches_charged=len(carried),
                static_z_missing=sum(total) - sum(carried),
                pauli_total=sum(sum(c["p"]) for o in prog["ops"] for c in o["noise"] if c["kind"] in ("pauli1", "pauli2")))


def sampled(spec, circuit, prog: dict, shots: int) -> dict:
    low = L.lower(keep_classes(prog, set(CLASSES) - {"loss"}), "GT")
    raw = by_slot(stim.Circuit(low.stim_text).compile_sampler(seed=SEED).sample(shots).astype(np.int8), low)
    if spec.decoder_name in ("matching", "bposd"):
        r = DEC.Matching(circuit, decoder_ready_text(low, circuit), spec.code.n, seed=1, data_rule=spec.erase_data).decode(raw)
        return dict(logical_error=r["logical_error"], se=r["logical_error_se"])
    r = DEC.Postselect(circuit, MM.detector_roles(spec, circuit), spec.code.n).decode(raw)
    return dict(logical_error=r["logical_error"], se=r["logical_error_se"], acceptance=r["acceptance"])


def exact(record: dict, params: ph.Params, draws: int) -> list:
    out = []
    for rounds in (1, 2):
        for case in CASES:
            with compiler(case):
                e = P.memory_experiment(R.five_qubit(False), rounds, "z", record, physical=ph.to_document(params=params),
                                        allow={"global_readout"})  # a check harness: Cs mid-circuit readout is outside the envelope (L3-GLOBAL-READOUT)
            kw = dict(noise="lindblad", record=record, params=params)
            charged = F.simulate(e["native_program"], e["circuit"], **kw)
            drawn = F.simulate(e["native_program"], e["circuit"], shot_correlated={"ground_detuning": 1.0}, draws=draws, seed=SEED, **kw)
            out.append(dict(rounds=rounds, case=case, charged_acceptance=charged["acceptance"], shared_acceptance=drawn["acceptance"],
                            shared_acceptance_se=drawn["acceptance_se"], gap=charged["acceptance"] - drawn["acceptance"],
                            charged_logical_error=charged["logical_error"], shared_logical_error=drawn["logical_error"],
                            shared_logical_error_se=drawn["logical_error_se"]))
            print(out[-1], flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--draws", type=int, default=256)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    programs, rec = {}, RC.load()
    for name in sorted(ph.PROFILES):
        params = ph.load(name)
        record = rec if name == ph.DEFAULT else T.build_record(params=params, generated_at="echo_balance")[0]
        programs[name] = {}
        for code, make in CODES.items():
            progs = {case: compiled(make, "x", record, params, case)["native_program"] for case in CASES}
            programs[name][code] = {c: program_row(progs[c], progs[t]) for c, t in (("before", "before, charged"), ("waits balanced", "waits balanced"), ("now", "now"))}
            for case, r in programs[name][code].items():
                print(f"{name} {code} {case}: {r}", flush=True)
    rows, params = [], ph.load(ph.DEFAULT)
    for code, basis in SAMPLED:
        for case in CASES:
            e = compiled(CODES[code], basis, rec, params, case)
            rows.append(dict(code=code, basis=basis, case=case, **sampled(CODES[code](), e["circuit"], e["native_program"], a.shots)))
            print(rows[-1], flush=True)
    out = dict(note="scripts/echo_balance.py: the static ground-state detuning charged op by op with pinned echoes (before 2026-11-25) and "
                    "per stretch with balanced ones", rounds=2, programs=programs,
               logical_error=dict(shots=a.shots, seed=SEED, note="loss removed; same seed in every case", rows=rows),
               exact=dict(draws=a.draws, seed=SEED, rows=exact(rec, params, a.draws)),
               provenance=PV.block(record=rec, seeds=f"fixed seed {SEED} (Stim sampler, full_dm draws)"))
    (DESIGN / "echo_balance.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
