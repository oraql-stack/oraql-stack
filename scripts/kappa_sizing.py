# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Is L1's `move_heating_kappa` a sound assumption? The numbers behind removing it (2026-11-25).

Kappa (2e-3, assumed, the same on every profile) charges each transfer kappa * move_heating_quanta of Z error, whatever the wait
after it. This script compares it with what known physics gives for the same added quanta, and asks whether results depend on it.

Run: python -m scripts.kappa_sizing [--shots 1000000] [--draws 1000]      Writes design/kappa_sizing.json (a few minutes).

1. `mechanisms`: the differential trap light shift per profile. A tweezer red of the D lines shifts the clock transition by eta U, eta
   the hyperfine splitting times sum(g / D^2) / sum(g / D) over the D lines (g = 1, 2 for D1, D2; D the detuning). In a harmonic trap
   the mean potential energy is half the energy, so each radial quantum shifts the qubit by s = eta w / 2. N added quanta shared by
   the two radial axes of an atom at n0 = k_B T / (h f) - 1/2 add s^2 ((2 n0 + 1) N + N^2 / 2) to the detuning's variance (thermal
   added energy; a displacement gives the first term alone), checked against the exact thermal sum. The cold part is in T2*.
2. `programs`: per compiled program, sums over ops of the Z probability of kappa; of that light shift on the unechoed waits and moves
   (the quanta the atom's earlier transfers added); of the part of a heat step that an echo does not refocus, when a transfer ends
   inside an echoed wait; of a moving tweezer twice as deep as the static one (Bluvstein's ramp) on the cold spread, which is not
   heat; and of the echoes' imbalance (3). The echoed sums treat windows one by one and steps as independent.
3. `imbalance`: an echoed wait is charged T2 as if its two pi pulses refocused a static detuning. `compile._echo_pulses` puts each
   pulse as near 1/4 and 3/4 of the wait as the atom's free time allows, so a moving atom's pulses can be far from there; the
   detuning's phase is then not delta * 0 but delta * b, b = (time before the first) - (between) + (after the second).
   `full_dm_check` compares the closed form (coherence exp(-(b / T2*)^2)) with full_dm's shot-correlated ground detuning, which
   applies the draw and the program's own pulses at their times, on single windows cut out of the compiled programs.
4. `logical_error`: the loss-free compiled programs sampled with Stim, with kappa scaled and with the derived channels added.

The trap wavelengths and D lines are literals here, with their sources: this is a sizing script, and L1 has no trap wavelength.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import warnings
from collections import defaultdict

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.lab import full_dm as F
from oraql.lab import pipeline as P
from oraql.lab.programs import CLASSES, by_slot, decoder_ready_text, keep_classes
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV

KB, H, C = 1.380649e-23, 6.62607015e-34, 2.99792458e8
HBAR = H / (2 * math.pi)
# D1, D2 (nm): Steck. Trap wavelength (nm): Evered p.9 (850), Bluvstein Methods (852, SLM), Radnaev p.3 (1064)
TRAP = {"rb87_evered2023": (794.979, 780.241, 850.0), "rb87_bluvstein2024": (794.979, 780.241, 852.0),
        "cs133_radnaev2024": (894.593, 852.347, 1064.0)}
QUANTA = (0.1, 1.0, 5.0)
DEPTH_RATIO = 2.0              # moving tweezer over static one (Bluvstein Methods: about 2x the SLM depth)
KAPPA_FACTORS = (0, 1, 2, 5)
EXAMPLES = ("ghz", "memory_422", "rotated_surface", "unrotated_surface", "five_qubit", "bacon_shor")
SEED = 11


# ------------------------------------------------------------------ 1. the light shift
def light_shift(params: ph.Params) -> dict:
    g = params.get
    d1, d2, lam = TRAP[params.profile_id]
    det = [(C / (d * 1e-9) - C / (lam * 1e-9), w) for d, w in ((d1, 1), (d2, 2))]
    eta = g("hyperfine_splitting_mhz") * 1e6 * sum(w / x ** 2 for x, w in det) / sum(w / x for x, w in det)
    f = g("trap_freq_radial_khz") * 1e3
    kt = KB * g("atom_temperature_uk") * 1e-6
    return dict(trap_wavelength_nm=lam, eta=eta, n0=kt / (H * f) - 0.5, s_rad_s=eta * math.pi * f,
                thermal_t2star_us=1.94 * HBAR / (eta * kt) * 1e6)      # Kuhr et al. PRA 72, 023406: 0.97 x 2 hbar / (eta k_B T)


def extra_variance(ls: dict, n: float, thermal: bool = True) -> float:
    return ls["s_rad_s"] ** 2 * ((2 * ls["n0"] + 1) * n + (n * n / 2 if thermal else 0.0))


def z_of(x: float) -> float:
    """Z probability of a Gaussian phase of variance 2 x: (1 - exp(-x)) / 2."""
    return -math.expm1(-x) / 2


def exact_thermal(ls: dict, n: float, t_us: float) -> float:
    """Z probability of N added quanta from the coherence of the thermal sums, |Z(n0 + N/2) / Z(n0)|^2 (two radial axes)."""
    coh = lambda m: abs(1 / (m + 1) / (1 - m / (m + 1) * np.exp(1j * ls["s_rad_s"] * t_us * 1e-6)))
    return (1 - (coh(ls["n0"] + n / 2) / coh(ls["n0"])) ** 2) / 2


def mechanisms(name: str) -> dict:
    pr = ph.load(name)
    g, ls = pr.get, light_shift(pr)
    rec = RC.load() if name == ph.DEFAULT else T.build_record(params=pr, generated_at="kappa_sizing")[0]
    cross = rec["idle"]["echo"]["crossover_us"]
    move, dn, kappa = g("move_duration_us"), g("move_heating_quanta"), g("move_heating_kappa")
    lin = ls["s_rad_s"] ** 2 * (2 * ls["n0"] + 1) / 4
    pz = lambda n, t: z_of(extra_variance(ls, n) * (t * 1e-6) ** 2 / 2)
    return dict(ls, kappa=kappa, quanta_per_transfer=dn, kappa_per_transfer=kappa * dn, crossover_us=cross,
                t2star_ground_us=g("t2star_ground_us"), move_us=move, in_move_pz=pz(dn, move), crossover_wait_pz=pz(dn, cross),
                equivalent_wait_us=math.sqrt(kappa / lin) * 1e6,
                closed_form_vs_exact=[dict(quanta=n, wait_us=t, closed=pz(n, t), exact=exact_thermal(ls, n, t))
                                      for n in QUANTA for t in (move, cross)])


# ------------------------------------------------------------------ 2. and 3. compiled programs
def is_echo(o: dict) -> bool:
    return o["name"] == "rx" and any(str(c.get("origin", "")).startswith("echo:") for c in o["noise"])


def by_atom(prog: dict) -> dict:
    out = defaultdict(list)
    for o in sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"])):
        for a in o["targets"]:
            out[a].append(o)
    return out


def is_last_leg(o: dict) -> bool:
    return not (o.get("segment") and o["segment"][0] < o["segment"][1])


def windows(prog: dict) -> list:
    """Every echoed wait: atom, start and end (us), its two pulses and the ops inside it."""
    out = []
    for a, ops in by_atom(prog).items():
        anchors = [o for o in ops if o["name"] not in ("idle", "move") and not is_echo(o)]
        for p, n in zip(anchors, anchors[1:]):
            s, e = p["start_us"] + p["duration_us"], n["start_us"]
            inside = [o for o in ops if s - 1e-6 <= o["start_us"] and o["start_us"] + o["duration_us"] <= e + 1e-6
                      and o is not p and o is not n]
            pulses = [o for o in inside if is_echo(o)]
            if len(pulses) == 2:
                out.append(dict(atom=a, start=s, end=e, pulses=pulses, ops=inside))
    return out


def sign_integral(w: dict, x: float, y: float) -> float:
    """Integral of the echo's sign function from x to y (us): +1, -1 between the pulses, +1 (pulse centres)."""
    t1, t2 = (o["start_us"] + o["duration_us"] / 2 for o in w["pulses"])
    f = lambda t: (min(t, t1) - w["start"]) - (min(max(t, t1), t2) - t1) + (max(t, t2) - t2)
    return f(y) - f(x)


def unechoed_light_shift(prog: dict, ls: dict, t2star_us: float, dn: float, recool: bool, add=None) -> float:
    """Sum of the extra Z probability of the unechoed waits and moves; `add(op, pz)` also charges each."""
    n, tot = defaultdict(float), 0.0
    for o in sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"])):
        if o["name"] in ("idle", "move") and o.get("echoed") is False:
            t = o["duration_us"]
            q = math.exp(-(t / t2star_us) ** 2) * z_of(extra_variance(ls, n[o["targets"][0]]) * (t * 1e-6) ** 2 / 2)
            tot += q
            if add:
                add(o, z_of(extra_variance(ls, n[o["targets"][0]]) * (t * 1e-6) ** 2 / 2))
        if o["name"] == "reset" and recool:
            for a in o["targets"]:
                n[a] = 0.0
        elif o["name"] == "move" and is_last_leg(o):
            n[o["targets"][0]] += dn
    return tot


def window_terms(w: dict, ls: dict, t2star_us: float, dn: float) -> dict:
    """Z probabilities of one echoed wait: heat steps of `dn` quanta at the end of each transfer inside it (`steps`), the cold
    spread in a tweezer `DEPTH_RATIO` as deep during moves (`depth`), the unrefocused static detuning (`imbalance`)."""
    s2 = ls["s_rad_s"] ** 2
    steps, moving, transfers = 0.0, 0.0, 0
    for o in w["ops"]:
        if o["name"] != "move":
            continue
        end = o["start_us"] + o["duration_us"]
        moving += sign_integral(w, o["start_us"], end)
        if is_last_leg(o):
            transfers += 1
            steps += s2 * (2 * ls["n0"] + 1) * dn * (sign_integral(w, end, w["end"]) * 1e-6) ** 2 / 2
    depth = (math.sqrt(DEPTH_RATIO) - 1) ** 2 * s2 * 2 * ls["n0"] * (ls["n0"] + 1) * (moving * 1e-6) ** 2 / 2
    b = sign_integral(w, w["start"], w["end"])
    return dict(transfers=transfers, steps=z_of(steps), depth=z_of(depth), imbalance_us=b, imbalance=z_of((b / t2star_us) ** 2))


def program_row(prog: dict, ls: dict, params: ph.Params) -> dict:
    g = params.get
    dn, kz = g("move_heating_quanta"), g("move_heating_quanta") * g("move_heating_kappa")
    t2s = g("t2star_ground_us")
    moves = [o for o in prog["ops"] if o["name"] == "move"]
    transfers = sum(map(is_last_leg, moves))
    total = sum(sum(c["p"]) for o in prog["ops"] for c in o["noise"] if c["kind"] in ("pauli1", "pauli2"))
    ws = windows(prog)
    terms = [window_terms(w, ls, t2s, dn) for w in ws]
    worst = max(range(len(ws)), key=lambda k: abs(terms[k]["imbalance_us"])) if ws else None
    echoed = sum(t["transfers"] for t in terms)
    return dict(atoms=prog["n_atoms"], transfers=transfers, echoed_transfers=echoed, kappa=transfers * kz, kappa_share=transfers * kz / total,
                pauli_total=total, kappa_on_echoed=echoed * kz,
                unechoed_light_shift=unechoed_light_shift(prog, ls, t2s, dn, g("reset_recools_motion") == 1),
                echo_residual_steps=sum(t["steps"] for t in terms), deeper_tweezer_cold=sum(t["depth"] for t in terms),
                imbalance=sum(t["imbalance"] for t in terms), windows=len(ws),
                windows_off_by_10pct=sum(abs(t["imbalance_us"]) > 0.1 * (w["end"] - w["start"]) for w, t in zip(ws, terms)),
                worst=None if worst is None else dict(wait_us=ws[worst]["end"] - ws[worst]["start"], unrefocused_us=abs(terms[worst]["imbalance_us"]),
                                                      pulses_at=[(o["start_us"] + o["duration_us"] / 2 - ws[worst]["start"])
                                                                 / (ws[worst]["end"] - ws[worst]["start"]) for o in ws[worst]["pulses"]]))


# ------------------------------------------------------------------ 3. the imbalance against full_dm
RAMSEY = "RX 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"


def ramsey_program(w: dict) -> dict:
    """One echoed wait as a Ramsey sequence: reset, ry(pi/2), the wait's own ops at their times, ry(-pi/2), measure. The gates
    are instantaneous and noiseless, so only the wait acts."""
    op = lambda name, t, params=None, **kw: dict(dict(name=name, targets=[0], start_us=t, duration_us=0.0, noise=[], source_op=-1), **kw,
                                                 **({"params": params} if params else {}))
    inner = [dict(o, targets=[0], start_us=o["start_us"] - w["start"], noise=[]) for o in w["ops"]]
    end = w["end"] - w["start"]
    ops = [op("reset", 0.0), op("ry", 0.0, [math.pi / 2]), *inner, op("ry", end, [-math.pi / 2]), op("measure", end, measure_slot=0)]
    for k, o in enumerate(ops):
        o["op_id"] = k
    return dict(n_atoms=1, ops=ops, total_duration_us=end, diagnostics=[])


def ramsey_flip(prog: dict, delta: float) -> float:
    """Probability that the Ramsey sequence flips at a detuning of `delta` rad/us, through full_dm's own runner: its static detuning
    over every op's duration, and the ideal gates. The gate and wait noise is off."""
    regs, obs, ref = F.registers(stim.Circuit(RAMSEY))
    st = F._run(prog, regs, 0, ref, "twirled", None, None, np.array([delta]), {})
    return F._summary({k: F.trace(r, 1) for k, r in st.b.items()}, len(obs), 0)["logical_error"]


def full_dm_check(progs: dict, t2star_us: float, draws: int) -> list:
    """Per program, the most imbalanced window and the median one: the flip averaged over `draws` detunings
    N(0, 2 / T2*^2), against (1 - exp(-(b / T2*)^2)) / 2 of the window's imbalance b."""
    out = []
    rng = np.random.default_rng(SEED)
    for name, prog in progs.items():
        ws = sorted(windows(prog), key=lambda w: abs(sign_integral(w, w["start"], w["end"])))
        for which, w in (("median", ws[len(ws) // 2]), ("worst", ws[-1])):
            b = sign_integral(w, w["start"], w["end"])
            rp = ramsey_program(w)
            flips = np.array([ramsey_flip(rp, d) for d in rng.normal(0, math.sqrt(2) / t2star_us, draws)])
            want = z_of((b / t2star_us) ** 2)
            se = float(flips.std(ddof=1) / math.sqrt(draws))
            out.append(dict(program=name, window=which, wait_us=w["end"] - w["start"], imbalance_us=b, closed_form=want,
                            full_dm=float(flips.mean()), full_dm_se=se, z=(float(flips.mean()) - want) / se if se > 0 else 0.0,
                            charged_by_compiler="T2 of the whole wait (echoed): the imbalance is not charged"))
    return out


# ------------------------------------------------------------------ 4. logical error
def scaled_kappa(record: dict, f: float) -> dict:
    rec = copy.deepcopy(record)
    m = next(p for p in rec["primitives"] if p["primitive"] == "move")
    h = m["heating_pauli1"]["pz"]
    m["heating_pauli1"]["pz"] = h * f
    m["pauli1"]["pz"] += h * (f - 1)
    m["transport"]["heating_kappa"] *= f
    return rec


def add_z(o: dict, q: float):
    """Compose a Z error of probability q with the op's first pauli1 channel (X.Z = Y, so px and py mix)."""
    c = next(c for c in o["noise"] if c["kind"] == "pauli1")
    px, py, pz = c["p"]
    i = 1 - px - py - pz
    c["p"] = [px * (1 - q) + py * q, py * (1 - q) + px * q, pz * (1 - q) + i * q]


def case_program(prog: dict, ls: dict, params: ph.Params, light: bool, steps: bool, imbalance: bool) -> dict:
    prog = copy.deepcopy(prog)
    g = params.get
    dn, t2s = g("move_heating_quanta"), g("t2star_ground_us")
    if light:
        unechoed_light_shift(prog, ls, t2s, dn, g("reset_recools_motion") == 1, add=add_z)
    if steps or imbalance:
        for w in windows(prog):
            t = window_terms(w, ls, t2s, dn)
            if steps:
                add_z(w["pulses"][1], t["steps"])
            if imbalance:
                add_z(w["pulses"][1], t["imbalance"])
    return prog


CASES = (("kappa 0", 0, False, False, False), ("kappa", 1, False, False, False), ("light shift", 0, True, False, False),
         ("light shift + echo residual", 0, True, True, False), ("kappa + light shift", 1, True, False, False),
         ("kappa + imbalance", 1, False, False, True), ("light shift + echo residual + imbalance", 0, True, True, True))
CODES = {"surface d3 r2 x": (lambda: R.rotated_surface(3), 2, "x"), "surface d3 r2 z": (lambda: R.rotated_surface(3), 2, "z"),
         "[[4,2,2]] r2 x": (lambda: R.css_4_2_2(True), 2, "x"), "[[4,2,2]] r2 z": (lambda: R.css_4_2_2(True), 2, "z")}


def experiment(spec, rounds, basis, record, params):
    return P.memory_experiment(spec, rounds, basis, record, corr_loss=True, aod_split=True, imaging_dephasing=True,
                               physical=ph.to_document(params=params), allow={"global_readout"})  # a check harness: Cs mid-circuit readout is outside the envelope (L3-GLOBAL-READOUT)


def sampled(spec, circuit, prog: dict, shots: int) -> dict:
    low = L.lower(keep_classes(prog, set(CLASSES) - {"loss"}), "GT")
    raw = by_slot(stim.Circuit(low.stim_text).compile_sampler(seed=SEED).sample(shots).astype(np.int8), low)
    if spec.decoder_name in ("matching", "bposd"):
        r = DEC.Matching(circuit, decoder_ready_text(low, circuit), spec.code.n, seed=1, data_rule=spec.erase_data).decode(raw)
        return dict(logical_error=r["logical_error"], se=r["logical_error_se"])
    r = DEC.Postselect(circuit, MM.detector_roles(spec, circuit), spec.code.n).decode(raw)
    return dict(logical_error=r["logical_error"], se=r["logical_error_se"], acceptance=r["acceptance"])


def logical_error(record: dict, ls: dict, params: ph.Params, shots: int) -> dict:
    cases, sweep = [], []
    for code, (make, rounds, basis) in CODES.items():
        spec = make()
        for f in KAPPA_FACTORS:
            e = experiment(spec, rounds, basis, scaled_kappa(record, f), params)
            sweep.append(dict(code=code, kappa_factor=f, **sampled(spec, e["circuit"], e["native_program"], shots)))
        for label, f, light, steps, imb in CASES:
            e = experiment(spec, rounds, basis, scaled_kappa(record, f), params)
            prog = case_program(e["native_program"], ls, params, light, steps, imb)
            cases.append(dict(code=code, case=label, **sampled(spec, e["circuit"], prog, shots)))
    return dict(shots=shots, seed=SEED, note="loss removed; same seed in every case", cases=cases, kappa_sweep=sweep)


# ------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--draws", type=int, default=1000)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    params, record = ph.load(ph.DEFAULT), RC.load()
    ls = light_shift(params)
    examples = {n: json.loads((DESIGN / "examples" / f"{n}_native_program.json").read_text()) for n in EXAMPLES}
    cs = ph.load("cs133_radnaev2024")
    cs_rec = T.build_record(params=cs, generated_at="kappa_sizing")[0]
    cs_rows = {}
    for code in ("surface d3 r2 x", "[[4,2,2]] r2 x"):
        make, rounds, basis = CODES[code]
        cs_rows[code] = program_row(experiment(make(), rounds, basis, cs_rec, cs)["native_program"], light_shift(cs), cs)
    out = dict(note="scripts/kappa_sizing.py: move_heating_kappa against the derived dephasing of the same quanta (docstring)",
               mechanisms={n: mechanisms(n) for n in TRAP},
               programs={n: program_row(p, ls, params) for n, p in examples.items()}, programs_cs=cs_rows,
               full_dm_check=dict(draws=a.draws, seed=SEED, t2star_ground_us=params.get("t2star_ground_us"),
                                  rows=full_dm_check(examples, params.get("t2star_ground_us"), a.draws)),
               logical_error=logical_error(record, ls, params, a.shots),
               provenance=PV.block(record=record, seeds=f"fixed seed {SEED} (Stim sampler, full_dm draws)"))
    (DESIGN / "kappa_sizing.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, m in out["mechanisms"].items():
        print(f"{n}: eta {m['eta']:.3e}, s {m['s_rad_s']:.1f} rad/s, thermal T2* {m['thermal_t2star_us']:.0f} us (L1 {m['t2star_ground_us']:.0f}); "
              f"0.1 quanta: move {m['in_move_pz']:.1e}, crossover wait {m['crossover_wait_pz']:.1e}, kappa {m['kappa_per_transfer']:.1e}; "
              f"one quantum costs kappa after {m['equivalent_wait_us']:.0f} us")
        for x in m["closed_form_vs_exact"]:
            print(f"    N={x['quanta']:g} t={x['wait_us']:.0f}: closed {x['closed']:.3e} exact {x['exact']:.3e} ({x['closed'] / x['exact'] - 1:+.1%})")
    for title, rows in (("Rb", out["programs"]), ("Cs", out["programs_cs"])):
        for n, r in rows.items():
            print(f"{title} {n}: kappa {r['kappa']:.2e} ({r['kappa_share']:.1%}), unechoed {r['unechoed_light_shift']:.2e}, echoed {r['echoed_transfers']}/{r['transfers']}, "
                  f"residual {r['echo_residual_steps']:.2e} (kappa there {r['kappa_on_echoed']:.2e}), deeper tweezer {r['deeper_tweezer_cold']:.2e}, "
                  f"imbalance {r['imbalance']:.2e}, off by 10% {r['windows_off_by_10pct']}/{r['windows']}, worst {r['worst']}")
    for r in out["full_dm_check"]["rows"]:
        print(f"full_dm {r['program']} {r['window']}: wait {r['wait_us']:.0f} b {r['imbalance_us']:.0f} closed {r['closed_form']:.4e} full_dm {r['full_dm']:.4e}({r['full_dm_se']:.1e}) z {r['z']:+.2f}")
    for r in out["logical_error"]["kappa_sweep"] + out["logical_error"]["cases"]:
        print("  ", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
