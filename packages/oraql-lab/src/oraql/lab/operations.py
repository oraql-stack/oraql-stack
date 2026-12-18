# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Operation checks: physics unit tests of single operations at four levels (docs/operations.md).

Each case is a fixed request the stack must answer the same way every time: one operation on one profile, reported at
  1. inputs: the L1 entries the operation reads, with value, unit, source and reference;
  2. simulation: what L2 computes for it, against an independent model where there is one (`oraql.lab.independent`);
  3. channel: the twirled and honest channels as the compiled op carries them, with `origin`, and how far the twirled one
     overclaims;
  4. sampling: PPVM (GT, Python runner and extended Stim text) against the exact density matrix (`oraql.backend.dm_reference`),
     with a control 20% off that must fail.
Each result carries the approximations in force and a verdict per level in the audit's words (right, approximate with its
size, missing, wrong; for a simulation the stack does not need, measured or assumed: the operation's error is L1's value), and `expectations`, the asserts. `scripts/check_operations.py` runs them and stores the documents.

The levels are computed in parts so a quick check need not wait for the slow ones: "fast" (levels 1 to 3), "slow" (the
independent CZ model, the CZ's honesty test and the input sweep), "ppvm" (level 4). `merge` joins the parts of one case and
`judge` derives the verdicts and expectations from whatever is present. Numbers are rounded to 4 significant digits
(`rounded`), so a rebuild changes a stored document only when the physics changes. No I/O, no clock.
"""
from __future__ import annotations

import copy
import functools
import itertools
import math
import zlib

import numpy as np
import stim

from oraql.circuit import stim_doc
from oraql.contracts import transport as TP
from oraql.contracts import idle as IDLE
from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

PROFILES = tuple(ph.PROFILES)
PARTS = ("fast", "slow", "ppvm")
Z_FAIL = 4.5                  # a sampled check fails above this many standard errors
CONTROL = 1.2                 # the negative control: the channel's probabilities 20% higher
TARGET_ERROR = 0.1            # sampled channels are scaled up to about this total error, so a 20% change is seen
SHOTS = {"api": 100_000, "stim": 1_000_000}
CZ_SHOTS = {"api": 400_000, "stim": 1_000_000}   # a small Pauli share of the CZ's error (Cs) needs more Python-runner shots; the two pairs too
SIG = 4                       # significant digits stored
REL_PULSE = 1e-4              # level 2 against the independent model: of the error, one-qubit pulses
REL_WAIT = 1e-6               # of the error, waits (echoed and free)
REL_TRANSPORT = 1e-4          # the motional quanta of a move against the independent forced oscillator, relative
REL_CZ = 1e-9                 # of the error, the CZ: the agreement is at floating-point level, stored as at most AGREE
REL_HEAT = 1e-2               # the record's linear heating against the pulse simulated at the quanta, of what the heat adds
HEAT_QUANTA = [(1.0, 0.0), (0.0, 2.0), (2.0, 2.0), (5.0, 5.0)]   # the cz_heated case: quanta (first, second atom), the last at range
HEAT_CHANNEL_QUANTA = (2.0, 2.0)                              # the cz_heated case's channel (the one the sweep holds to its inputs)
HEAT_SAMPLE_QUANTA = (5.0, 0.0)  # the cz_heated case's level 4: the record's range on the first atom only, a Pauli the partner swap changes
SPREAD_QUANTA = [(0.0, 0.0), (1.0, 0.0), (5.0, 5.0)]         # the cz_spread case: cold, a quantum on one atom, the record's range on both
SPREAD_CHECK_NODES = 5        # the cz_spread case's own Gauss-Hermite rule over the pair distance (the record's has three)
# "quick" in a case's parts (scripts/check_operations.py --quick, the slow tests' check tier) shrinks only the independent QuTiP
# model of the two costly CZ cases, about 200 s per pulse on Cs: these quanta and nodes instead of all of them
QUICK_HEAT_QUANTA = [(1.0, 0.0), (5.0, 5.0)]
QUICK_SPREAD_NODES = 2        # the two distances off the gate spacing
REL_SPREAD = 5e-2             # the record's averaged CZ (three nodes, linear in the quanta) against five nodes, of what the spread adds;
                              # Rb's flatter error in the distance misses by 3% at 5 + 5 quanta (4e-7, 2e-4 of its CZ error)
AGREE, AGREE_ABS = 1e-9, 1e-12  # agreements at floating-point level (1e-16 to 1e-12) are stored as these bounds: the noise itself
                                # differs between macOS and Linux, and a stored file must change only when the physics does
ZERO = 1e-12                  # `rounded` stores a number this small as 0 (cancellation noise, e.g. a coherent part of 1e-14)
SWEEP = 0.1                   # the input sweep changes each entry by 10%,
SWEEP_ZERO = 0.01             # a zero entry to 1% of its valid_hi (round 4, C12), and toggles each flag

PI = math.pi
Q = ("px", "py", "pz")


def _case(id_, goal, kind, title, **kw):
    return dict(id=id_, goal=goal, kind=kind, title=title, **kw)


CASES = [
    _case("rx_pi2", 1, "rotation", "rx(pi/2), local beam", prim="rx", theta=PI / 2),
    _case("rx_pi", 1, "rotation", "rx(pi), local beam", prim="rx", theta=PI),
    _case("rx_mpi2", 1, "rotation", "rx(-pi/2), local beam", prim="rx", theta=-PI / 2),
    _case("ry_pi2", 1, "rotation", "ry(pi/2), local beam", prim="ry", theta=PI / 2),
    _case("global_pi2", 1, "rotation", "R(pi/2), global beam", prim="global_r", theta=PI / 2),
    _case("rz_pi2", 1, "rz", "rz(pi/2)", theta=PI / 2),
    *[_case(f"wait_{t}us_{'echo' if e else 'free'}", 1, "wait", f"wait {t} us, {'echoed (T2)' if e else 'free decay (T2*)'}", t_us=float(t), echoed=e)
      for t in (1, 100, 1000) for e in (True, False)],
    _case("reset", 1, "reset", "reset (optical pumping to |0>)"),
    _case("measure", 1, "measure", "measure (fluorescence readout)"),
    _case("move_fixed", 1, "move", "move to a CZ partner, fixed duration", timing="fixed"),
    _case("move_distance", 1, "move", "move to a CZ partner, timed by distance", timing="distance"),
    _case("cz_per_atom", 2, "cz", "CZ, Doppler shift per atom (default)", doppler="per_atom"),
    _case("cz_common", 2, "cz", "CZ, one detuning for both atoms", doppler="common"),
    _case("cz_heated", 2, "cz_heated", "CZ after moves heated its atoms (added quanta 1 and 0, 0 and 2, 2 and 2, 5 and 5)"),
    _case("cz_spread", 2, "cz_spread", "CZ averaged over the pair distance: the atoms' position spread, cold and after 1 and 5 added quanta"),
    _case("spectator_pitch", 2, "spectator", "CZ with a spectator, SLM atoms at the site pitch", where="site"),
    _case("spectator_close", 2, "spectator", "CZ with a spectator, SLM atoms at r_min (spectator inside it)", where="r_min"),
    _case("pairs_pitch", 2, "pairs", "two CZ pairs side by side at the site pitch", where="site"),
    _case("pairs_min", 2, "pairs", "two CZ pairs at the smallest allowed pitch", where="min"),
    _case("parallel_move", 2, "parallel_move", "four atoms re-paired between two CZ layers (0-1 and 2-3, then 1-2 and 0-3)"),
]
BY_ID = {c["id"]: c for c in CASES}

CZ_INPUTS = ["c6_ghz_um6", "gate_spacing_um", "rabi_two_photon_mhz", "rabi_lower_mhz", "rabi_upper_mhz", "intermediate_detuning_ghz",
             "intermediate_lifetime_ns", "rydberg_lifetime_us", "t2star_rydberg_us", "t2_ground_us", "rabi_rel_sigma", "laser_linewidth_khz",
             "rydberg_branch_loss", "rydberg_branch_to_1", "rydberg_branch_to_0", "rydberg_branch_bbr_fraction", "rydberg_ejection_us",
             "intermediate_branch_loss", "intermediate_branch_to_1", "intermediate_branch_to_0", "leak_trapped_fraction", "leak_reads_one",
             "rprime_blockade_factor", "atom_temperature_uk", "atom_mass_amu", "rydberg_lower_wavelength_nm", "rydberg_upper_wavelength_nm",
             "rydberg_beam_angle_deg", "position_sigma_um"]
DOPPLER_INPUTS = ("atom_temperature_uk", "atom_mass_amu", "rydberg_lower_wavelength_nm", "rydberg_upper_wavelength_nm", "rydberg_beam_angle_deg")
MOVE_INPUTS = ["move_loss_prob", "t1_ground_us", "t2star_ground_us"]    # the moves are unechoed; the quanta they add act later (record 0.8)


def inputs_of(case: dict) -> list[str]:
    """The L1 entries the case's channel reads (the list the input sweep holds it to)."""
    k = case["kind"]
    if k == "rotation":
        beam = "global_pulse_duration_us" if case["prim"] == "global_r" else "local_pulse_duration_us"
        out = [beam, "single_qubit_depol_error", "raman_scattering_error", "raman_loss_fraction", "raman_dephasing_fraction",
               "t1_ground_us", "t2_ground_us", "leak_trapped_fraction", "leak_reads_one"]
        return out + (["local_rz_error"] if case["prim"] in T.LOCAL_PULSES else [])
    if k == "rz":
        return ["local_rz_duration_us", "local_rz_error"]
    if k == "wait":
        return ["t1_ground_us", "t2_ground_us" if case["echoed"] else "t2star_ground_us", "trap_lifetime_s"]
    if k == "reset":
        return ["reset_error", "reset_duration_us", "reset_loss_prob"]
    if k == "measure":
        return ["readout_flip_0to1", "readout_flip_1to0", "readout_loss_prob", "readout_duration_us"]
    if k == "move":
        if case["timing"] == "fixed":  # every pass lasts move_duration_us; the distance's quanta act later, not on this channel
            return MOVE_INPUTS + ["move_duration_us"]
        # the distance, which sets the time: from storage to the case's CZ, which runs in zone E2 (zone_e1_y_um, zero and so
        # never varied, was listed here until the sweep varied zero entries: round 4, C12)
        where = ["gate_spacing_um", "zone_storage_y_um", "zone_e2_y_um"]
        return MOVE_INPUTS + where + ["move_max_accel_um_us2"]
    if k in ("cz", "cz_spread"):   # the cold CZ, averaged over the pair distance (position_sigma_um)
        return list(CZ_INPUTS)
    if k == "cz_heated":           # a hotter atom's Doppler width and position spread: the trap's quantum and its shares along k_eff and the pair
        return list(CZ_INPUTS) + ["move_k_share", "trap_freq_radial_khz", "move_pair_share"]
    if k == "spectator":           # the lone atom's channel: no partner, so no interaction, no |R'> blockade and no pair distance
        return [n for n in CZ_INPUTS if n not in ("c6_ghz_um6", "gate_spacing_um", "rprime_blockade_factor", "position_sigma_um")]
    if k == "pairs":
        return ["c6_ghz_um6", "gate_spacing_um", "rabi_two_photon_mhz", "site_pitch_um"]
    return ["site_pitch_um", "gate_spacing_um", "r_move_min_um", "move_partner_dip_frac", "move_max_accel_um_us2", "move_min_duration_us",
            "move_duration_us"]


def inactive(case: dict, params: ph.Params) -> dict:
    """{entry: reason} for listed entries this profile's channel cannot read (the sweep does not hold the case to them)."""
    g, k, out = params.get, case["kind"], {}
    if k == "rotation" and g("raman_scattering_error") == 0:
        for n in ("raman_loss_fraction", "raman_dephasing_fraction", "leak_trapped_fraction", "leak_reads_one"):
            out[n] = "raman_scattering_error is 0 (a microwave pulse): no Raman scattering to split or leak"
    if k == "wait" and not case["echoed"]:
        t = case["t_us"]
        if (1 - math.exp(-(t / g("t2star_ground_us")) ** 2)) / 2 <= (1 - math.exp(-t / g("t1_ground_us"))) / 4:
            out["t2star_ground_us"] = "at this wait the free decay is below T1's share, so the twirl clamps the Z part at 0 (oraql.contracts.idle)"
    if (k in ("spectator", "cz_heated", "cz_spread") or (k == "cz" and case["doppler"] == "per_atom")) and ph.detuning_noise(params)["excess"] > 0:
        out["t2star_rydberg_us"] = "the Doppler width alone exceeds the measured Rydberg T2*: the common part is 0 and T2* is not read"
    if k == "spectator" and ph.detuning_noise(params)["excess"] == 0:
        for n in DOPPLER_INPUTS:
            out[n] = ("a lone atom feels the whole measured Rydberg T2*, of which the Doppler width is a part: the split moves its "
                      "channel only by quadrature rounding (2e-10 relative at Rb's 5 uK, below the sweep's 1e-9)")
    return out


# ------------------------------------------------------------------ rounding
def _sig(x: float, n: int = SIG) -> float:
    if not math.isfinite(x) or x == 0:
        return x
    if abs(x) < ZERO:
        return 0.0
    return float(f"{x:.{n - 1}e}")


def agree(x: float, floor: float = AGREE) -> float:
    """A difference between two implementations stored as an upper bound: at least `floor` (floating-point agreement)."""
    return max(float(x), floor)


def rounded(obj, n: int = SIG):
    """`obj` with every float rounded to `n` significant digits, and stored as 0 below `ZERO` (numpy scalars and arrays converted)."""
    if isinstance(obj, dict):
        return {k: rounded(v, n) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, n) for v in obj]
    if isinstance(obj, np.ndarray):
        return rounded(obj.tolist(), n)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _sig(float(obj), n)
    return obj


# ------------------------------------------------------------------ the profile's context: records and compiled programs
@functools.lru_cache(maxsize=8)
def context(params: ph.Params, protocol: T.CZProtocol | None = None) -> dict:
    """Records and documents a profile's cases share: the default record (lone atom, Doppler per atom), the one with a common
    detuning, the PhysicalParameters document and r_min. `protocol`: the CZ pulse (default: the profile's). The honest record is
    `honest_record` (the slow part)."""
    protocol = protocol or T.PROTOCOLS[T.default_protocol(params)]
    kw = dict(params=params, generated_at="operations", protocol_name=protocol)
    rec = T.build_record(**kw)[0]
    rec_common = T.build_record(**kw, doppler="common")[0]
    doc = ph.to_document(params=params)
    return dict(record=rec, record_common=rec_common, doc=doc, r_min_um=CP.r_min_um(doc),
                min_pitch_um=CP.min_pitch_um(doc), protocol=protocol)


@functools.lru_cache(maxsize=8)
def honest_record(params: ph.Params, protocol: T.CZProtocol | None = None) -> dict:
    """The honest record (`oraql.pulse.honest`): a convex fit whose last digits depend on the solver's platform, so its channels
    belong to the slow part, which CI does not rebuild (as scripts/check_honest.py)."""
    protocol = protocol or T.PROTOCOLS[T.default_protocol(params)]
    return T.build_record(params=params, generated_at="operations", protocol_name=protocol, honest=True)[0]


def compile_text(text: str, n: int, slm: list, record: dict, doc: dict, **kw) -> dict:
    return CP.compile_program(stim_doc.to_document(stim.Circuit(text)), record, CP.Layout(n, slm=slm, physical=doc, **kw.pop("layout", {})),
                              physical=doc, **kw)


ZOO = "R 0 1\nTICK\nX 0\nTICK\nH 1\nTICK\nS 1\nTICK\nH 0\nTICK\nM 0 1"       # one-qubit gates of the Stim rules, with idles
CZ_TEXT = "R 0 1\nTICK\nH 1\nTICK\nCZ 0 1\nTICK\nH 1\nTICK\nM 0 1"


def expected_noise(op: dict, record: dict, leakage: str) -> list:
    """The channels a compiled op must carry, recomputed from the record: `noise_for` at the op's params for a pulse, reset, CZ
    or measurement; the record's idle at the op's duration (echoed or not) for an idle; the idle plus the heating, the motion of
    its own distance and duration (`noise.move_motion`) and the loss for a move, or the idle and the motion for a leg of a routed
    transfer before its last (`segment`).
    A CZ's spectators get `spectator_channels`; L3's own additions (imaging dephasing) are not recomputed."""
    n = op["name"]
    if n == "idle":
        return NZ.idle_channels(op["targets"][0], op["duration_us"], record, op.get("echoed"))
    if n == "move":
        echoed = op.get("echoed", True)
        seg = op.get("segment")
        motion = NZ.move_motion(math.hypot(*op["params"][:2]), op["duration_us"], record)
        if seg and seg[0] < seg[1]:                  # a leg of a routed transfer before its last: the wait over its duration and its motion
            p = NZ.idle_pauli1(op["duration_us"], record, echoed)
            return [dict(kind="pauli1", targets=list(op["targets"]), p=[p[0], p[1], p[2] + motion])]
        loss = NZ.primitives(record)["move"]["p_loss"][0]
        p = NZ.move_pauli1(op["duration_us"], record, echoed)
        return [dict(kind="pauli1", targets=list(op["targets"]), p=[p[0], p[1], p[2] + motion]),
                dict(kind="loss", targets=list(op["targets"]), p=[loss])]
    out = NZ.noise_for(n, op["targets"], record, leakage=leakage, params=op.get("params"))
    if n == "cz" and op.get("added_quanta"):        # the heat its atoms carry in (NativeProgram 1.2), the record's slope
        out = heated(out, op["added_quanta"], record)
    for s in op.get("spectators", []):
        out += NZ.spectator_channels(s, record, leakage=leakage)
    return out


def heated(noise: list, quanta, record: dict) -> list:
    """A CZ's channels with the record's heating for `quanta` (first, second target) added to its pauli2 channel."""
    add = NZ.cz_heating(list(quanta), record)
    return [dict(c, p=[p + d for p, d in zip(c["p"], add)]) if c["kind"] == "pauli2" else c for c in noise]


def recount_quanta(program: dict, params: ph.Params) -> dict:
    """{op_id: [quanta per target]} of every CZ, counted again from the program's moves and resets and L1 (not with
    `feasibility.walk_quanta`): an atom gains move_heating_quanta per transfer (the last leg of a routed one) and the quanta
    of each move's own motion, and loses them all at a reset when reset_recools_motion is 1."""
    g = params.get
    n, out = {}, {}
    for o in sorted(program["ops"], key=lambda o: (o["start_us"], o["op_id"])):
        if o["name"] == "cz":
            out[o["op_id"]] = [n.get(a, 0.0) for a in o["targets"]]
        elif o["name"] == "reset" and g("reset_recools_motion") == 1:
            n.update({a: 0.0 for a in o["targets"]})
        elif o["name"] == "move":
            seg = o.get("segment") or [1, 1]
            q = TP.added_quanta(math.hypot(*o["params"][:2]), o["duration_us"], g("trap_freq_radial_khz"), g("atom_mass_amu"))
            for a in o["targets"]:
                n[a] = n.get(a, 0.0) + q + (g("move_heating_quanta") if seg[0] == seg[1] else 0.0)
    return out


def _same(a: list, b: list, tol: float = 1e-12) -> bool:
    key = lambda c: (c["kind"], tuple(c["targets"]))
    if sorted(map(key, a)) != sorted(map(key, b)):
        return False
    bb = {key(c): c for c in b}
    return all(len(c["p"]) == len(bb[key(c)]["p"]) and np.allclose(c["p"], bb[key(c)]["p"], rtol=tol, atol=1e-15) for c in a)


def compiled_check(program: dict, record: dict, leakage: str, names: tuple) -> dict:
    """Every op of `program` named in `names` against `expected_noise` (channels L3 adds on its own, imaging dephasing and the
    detuning of a stretch, static and from heat, are skipped: only the record's channels are compared)."""
    ops = [o for o in program["ops"] if o["name"] in names]
    bad = []
    for o in ops:
        own = [c for c in o["noise"] if not str(c.get("origin", "")).startswith(("imaging", NZ.DETUNING, NZ.HEAT))]
        if not _same(own, expected_noise(o, record, leakage)):
            bad.append(o["op_id"])
    return dict(ops=len(ops), equal=len(ops) - len(bad), differ_op_ids=bad)


def _channel_summary(noise: list) -> list:
    return [dict(kind=c["kind"], targets=list(c["targets"]), p=list(c["p"]), origin=c.get("origin", "")) for c in noise]


# ------------------------------------------------------------------ level 1: inputs
def inputs(case: dict, params: ph.Params) -> dict:
    rows = []
    for n in inputs_of(case):
        e = params.entry(n)
        ref = e.citation + (f" ({e.locator})" if e.locator else "") if e.source == "citation" else (e.method or e.note or "")
        rows.append(dict(name=n, value=e.value, unit=e.unit, source=e.source, reference=ref[:200]))
    assumed = [r["name"] for r in rows if r["source"] == "assumed"]
    return dict(entries=rows, assumed=assumed, counts={s: sum(r["source"] == s for r in rows) for s in ph.SOURCES})


# ------------------------------------------------------------------ the case's channel from a record (level 3; the sweep)
def channel(case: dict, record: dict, doc: dict) -> list | None:
    """The channel the compiled op of `case` carries, from `record` and the PhysicalParameters document `doc` (moves read their
    timing from it). None for cases whose result is not one op's channel (two pairs, the parallel move)."""
    k = case["kind"]
    if k == "rotation":            # leakage tracked (the lab's default), so the channel carries the leaked share
        params = [case["theta"]] if case["prim"] in ("rx", "ry") else [case["theta"], 0.0]
        return NZ.noise_for(case["prim"], [0], record, leakage="track", params=params)
    if k == "rz":
        out = NZ.noise_for("rz", [0], record, params=[case["theta"]])
        return [dict(out[0], duration_us=NZ.primitives(record)["rz"]["duration_us"])] + out[1:]
    if k == "wait":
        return NZ.idle_channels(0, case["t_us"], record, case["echoed"])
    if k in ("reset", "measure"):
        t = NZ.primitives(record)["reset"]["duration_us"] if k == "reset" else record["readout"]["duration_us"]
        out = NZ.noise_for(k, [0], record)
        return [dict(out[0], duration_us=t)] + out[1:]
    if k == "move":
        prog = compile_text(CZ_TEXT, 2, [0], record, doc, move_timing=case["timing"])["native_program"]
        mv = next(o for o in sorted(prog["ops"], key=lambda o: o["start_us"]) if o["name"] == "move")
        return [dict(c, duration_us=mv["duration_us"]) for c in mv["noise"]]
    if k in ("cz", "cz_spread"):
        return NZ.noise_for("cz", [0, 1], record, leakage="track")
    if k == "cz_heated":
        return heated(NZ.noise_for("cz", [0, 1], record, leakage="track"), HEAT_CHANNEL_QUANTA, record)
    if k == "spectator":
        return NZ.spectator_channels(2, record, leakage="track")
    return None


def channel_vector(chs: list | None) -> list:
    if chs is None:
        return []
    return [x for c in chs for x in list(c["p"]) + ([c["duration_us"]] if "duration_us" in c else [])]


# ------------------------------------------------------------------ level 2 and 3 per kind
def _err(p: dict) -> float:
    return sum(p[q] for q in Q)


def _rotation(case, params, ctx, parts) -> dict:
    from oraql.lab import independent as I
    from oraql.pulse import honest as H
    st, ex = T.single_record(case["prim"], theta=case["theta"], params=params)
    q = I.pulse(case["prim"], case["theta"], params)
    err = _err(st["pauli1"])
    diff = max(abs(st["pauli1"][k] - q["pauli"][k]) for k in Q) / err if err else 0.0
    sim = dict(model="oraql.pulse.twirl.single_record: Lindblad map of the pulse (Raman scattering, ground T1 and T2) plus the "
                     "depolarizing errors of L1, twirled", duration_us=st["duration_us"], pauli=st["pauli1"], error=err,
               p_loss=st["p_loss"][0], p_leak=st["p_leak"][0], coherent_part=st["twirl_residual"],
               independent=dict(model="oraql.lab.independent.pulse (QuTiP)", pauli=q["pauli"], p_loss=q["p_loss"],
                                coherent_part=q["coherent_part"], max_rel_diff=agree(diff),
                                loss_abs_diff=agree(abs(st["p_loss"][0] - q["p_loss"]), AGREE_ABS)))
    rec = ctx["record"]
    tw = channel(case, rec, ctx["doc"])
    p = np.array([1 - err, *[st["pauli1"][k] for k in Q]])
    ch = H.single_channel(case["prim"], ex["S"], ex["U"], ex["eps"], st, params)
    a = H.assess(ch, p, 1.0, n_test=400)
    compiled = compile_text(ZOO, 2, [0, 1], rec, ctx["doc"])["native_program"]
    params_op = [abs(case["theta"])]
    same_kind = [o for o in compiled["ops"] if o["name"] == case["prim"] and o.get("params", [None])[:1] == params_op]
    chan = dict(twirled=_channel_summary(tw),
                compiled=compiled_check(dict(ops=same_kind), rec, "as_loss", (case["prim"],)) if same_kind else
                dict(ops=0, note=f"no Stim gate compiles to {case['title']}; the channel is the record's entry at its angle "
                                 "(oraql.contracts.rotation), as for every compiled pulse"),
                overclaim=dict(dishonest=a["dishonest"], inputs=a["inputs"], worst_ratio=a["worst_ratio"],
                               note="pure inputs for which the twirled record claims a higher fidelity than the Lindblad pulse"))
    approx = ["the Pauli twirl drops the pulse's coherent part (simulation.coherent_part)",
              "the rotation is the pi/2 entry scaled by the angle (first order in the error, oraql.contracts.rotation)",
              "the Raman split into loss and dephasing is L1's (raman_loss_fraction, raman_dephasing_fraction, assumed)"]
    return dict(simulation=sim, channel=chan, approximations=approx)


def _rz(case, params, ctx, parts) -> dict:
    g = params.get
    virtual = g("local_rz_error") == 0 and g("local_rz_duration_us") == 0
    rec = ctx["record"]
    tw = channel(case, rec, ctx["doc"])
    compiled = compile_text(ZOO, 2, [0, 1], rec, ctx["doc"])["native_program"]
    sim = dict(model="none: " + ("a virtual frame change, free and exact" if virtual else
                                 "L1's measured error of the light-shift rotation (local_rz_error), depolarizing, for every angle"),
               virtual=virtual, error=g("local_rz_error"), duration_us=g("local_rz_duration_us"))
    chan = dict(twirled=_channel_summary(tw),
                compiled=compiled_check(compiled, rec, "as_loss", ("rz",)),
                overclaim=dict(note="a depolarizing channel is its own twirl: nothing to overclaim" if not virtual else "exact"))
    approx = [] if virtual else ["the light-shift rotation's error is depolarizing and the same for every angle (L1 local_rz_error)"]
    return dict(simulation=sim, channel=chan, approximations=approx)


def _wait(case, params, ctx, parts) -> dict:
    from oraql.lab import independent as I
    rec = ctx["record"]
    t, echoed = case["t_us"], case["echoed"]
    p = dict(zip(Q, IDLE.idle_pauli1(t, rec["idle"], echoed=echoed)))
    q = I.wait(t, params, echoed)
    err = _err(p)
    diff = max(abs(p[k] - q["pauli"][k]) for k in Q)
    sim = dict(model="oraql.contracts.idle: the twirl of T1 (amplitude damping to |0>) and " +
                     ("the echoed coherence exp(-t/T2)" if echoed else "the free decay exp(-(t/T2*)^2) of a quasi-static detuning"),
               pauli=p, error=err, p_loss=IDLE.idle_loss(t, rec["idle"]),
               independent=dict(model="oraql.lab.independent.wait (QuTiP): amplitude damping, then the dephasing that brings the "
                                      "coherence to the measured decay (T1's share inside it)",
                                pauli=q["pauli"], max_abs_diff=agree(diff, AGREE_ABS),
                                max_rel_diff=agree(diff / err) if err and diff >= AGREE_ABS else AGREE))
    crossover = rec["idle"]["echo"]["crossover_us"]
    compiled = compile_text(ZOO, 2, [0, 1], rec, ctx["doc"])["native_program"]
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(compiled, rec, "as_loss", ("idle",)), echo_crossover_us=crossover,
                compiler_echoes_this_wait=t >= crossover,
                overclaim=dict(note="the twirl of amplitude damping keeps the Pauli part and drops the non-unital part; for an input of "
                                    "Bloch z it misses gamma z (z + 1) / 2, negative for -1 < z < 0 (oraql.contracts.idle), so the twirled "
                                    "wait overclaims on half of the Bloch sphere by at most gamma / 8",
                               gamma=1 - math.exp(-t / params.get("t1_ground_us"))))
    approx = ["the waits of one shot are charged independently, though a quasi-static detuning is common to them (oraql.contracts.idle)"]
    return dict(simulation=sim, channel=chan, approximations=approx)


def _reset(case, params, ctx, parts) -> dict:
    g = params.get
    rec = ctx["record"]
    compiled = compile_text(ZOO, 2, [0, 1], rec, ctx["doc"])["native_program"]
    sim = dict(model="none: optical pumping that leaves a fraction reset_error in |1> is exactly an ideal reset followed by an X flip "
                     "with that probability, the record's channel; loss and duration from L1", error=g("reset_error"),
               p_loss=g("reset_loss_prob"), duration_us=g("reset_duration_us"))
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(compiled, rec, "as_loss", ("reset",)),
                overclaim=dict(note="exact for the pumping model: nothing to overclaim"))
    return dict(simulation=sim, channel=chan, approximations=["the pumping is not simulated: reset_error is L1's measured or assumed value"])


def _measure(case, params, ctx, parts) -> dict:
    g = params.get
    rec = ctx["record"]
    compiled = compile_text(ZOO, 2, [0, 1], rec, ctx["doc"])["native_program"]
    sim = dict(model="none: L1's measured readout, a flip in each direction before the Z measurement and imaging loss",
               p_flip_0to1=g("readout_flip_0to1"), p_flip_1to0=g("readout_flip_1to0"), p_loss=g("readout_loss_prob"),
               duration_us=g("readout_duration_us"), readout_scope_local=bool(g("readout_scope_local")),
               leak_reads_one=g("leak_reads_one"))
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(compiled, rec, "as_loss", ("measure",)),
                stim_text="the extended Stim text and the Python runner take both directions; plain Stim text takes their mean "
                          "(PPVM-STIM-SYMMETRIC-READOUT)", overclaim=dict(note="exact: both flip directions are carried"))
    approx = ["the readout is not simulated: the flips and loss are L1's values"]
    if not g("readout_scope_local"):
        approx.append("the readout images the whole array (readout_scope_local 0): a mid-circuit readout of some atoms is outside "
                      "the physical envelope, which the compiler refuses (L3-GLOBAL-READOUT) unless a study or check allows it")
    return dict(simulation=sim, channel=chan, approximations=approx)


def _move(case, params, ctx, parts) -> dict:
    g = params.get
    rec = ctx["record"]
    out = compile_text(CZ_TEXT, 2, [0], rec, ctx["doc"], move_timing=case["timing"])
    prog = out["native_program"]
    from oraql.lab import independent as I
    moves = [o for o in prog["ops"] if o["name"] == "move"]
    f, m = g("trap_freq_radial_khz"), g("atom_mass_amu")
    each = []
    for o in moves:
        d, t = math.hypot(*o["params"][:2]), o["duration_us"]
        ours, ind = TP.added_quanta(d, t, f, m), I.transport(d, t, f, m)
        each.append(dict(displacement_um=d, duration_us=t, quanta=ours, independent_quanta=ind["quanta"],
                         rel_diff=agree(abs(ours - ind["quanta"]) / ind["quanta"] if ind["quanta"] else abs(ours))))
    sim = dict(model="oraql.contracts.transport: a harmonic trap of trap_freq_radial_khz carried with L3's sine-acceleration profile, "
                     "the closed-form forced oscillator, against an independent QuTiP integration (oraql.lab.independent.transport); "
                     "on top, move_heating_quanta per transfer (pick-up and drop-off, assumed), and L1's loss; the quanta dephase the atom "
                     "later, over its stretch (the record's idle.thermal), and a CZ takes them forward",
               moves=len(moves), durations_us=sorted({o["duration_us"] for o in moves}),
               displacements_um=sorted({math.hypot(*o["params"][:2]) for o in moves}), trap_freq_khz=f,
               motion=each, motion_quanta_max=max(e["quanta"] for e in each), max_rel_diff=max(e["rel_diff"] for e in each),
               transfer_quanta=g("move_heating_quanta"), shift_rad_us_per_quantum=rec["idle"]["thermal"]["shift_rad_us_per_quantum"],
               p_loss=g("move_loss_prob"), transport_available=bool(g("transport_available")))
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(prog, rec, "as_loss", ("move",)),
                overclaim=dict(note="the waiting part is the idle's twirl (see the waits)"))
    approx = ["the motional quanta act later: on the stretch (the light shift of the trap) and on the next CZs (its heating slopes)",
              "a harmonic trap, moved along one axis, with the moving tweezer as stiff as the static one (trap_freq_radial_khz)",
              "pick-up and drop-off heat by an assumed move_heating_quanta per transfer; the motion's own quanta are derived",
              "the move's path is not checked against other atoms (the parallel move case)"]
    if case["timing"] == "fixed":
        approx.append("every move takes move_duration_us, whatever its distance")
    if any(params.entry(n).source == "assumed" for n in ("move_loss_prob", "move_heating_quanta")):
        approx.append("the move's loss and heating are assumed values (inputs)")
    return dict(simulation=sim, channel=chan, approximations=approx)


def _segments(params: ph.Params, protocol: T.CZProtocol) -> list:
    return protocol.segments(2 * PI * params.get("rabi_two_photon_mhz"))


def _cz(case, params, ctx, parts) -> dict:
    dop = case["doppler"]
    rec_key = "record" if dop == "per_atom" else "record_common"
    proto = ctx["protocol"]
    st, ex = T.cz_record(proto, params=params, doppler=dop)
    meas = 1 - params.get("cz_fidelity_measured")
    p15 = st["pauli2"]["p"]
    sim = dict(model=f"oraql.pulse.twirl.cz_record: Lindblad map of the pulse on two five-level atoms, Doppler {dop}, twirled",
               protocol=proto.name, duration_us=st["duration_us"], pauli_sum=sum(p15),
               one_minus_F_avg=1 - ex["F_avg"], one_minus_F_avg_leak=1 - ex["F_avg_leak"], one_minus_F_measured=meas,
               model_over_measured=(1 - ex["F_avg"]) / meas, leak_model_over_measured=(1 - ex["F_avg_leak"]) / meas,
               noiseless_infidelity=T.noiseless_infidelity(proto, params),
               single_atom_phase_rad=ex["theta"], p_loss=st["p_loss"][0], p_leak=st["p_leak"][0], coherent_part=st["twirl_residual"],
               lone_pauli=st.get("p_lone_pauli"))
    if "slow" in parts:
        from oraql.lab import independent as I
        q = I.cz(params, _segments(params, proto), dop)
        big = np.array(p15) > 1e-9
        d15 = np.abs(np.array(q["pauli15"]) - np.array(p15))
        sim["independent"] = dict(model="oraql.lab.independent.cz (QuTiP)", pauli_sum=sum(q["pauli15"]),
                                  max_rel_diff=agree(d15.max() / sum(p15)), max_rel_diff_entry=agree((d15[big] / np.array(p15)[big]).max()),
                                  F_avg_rel_diff=agree(abs(q["one_minus_F_avg"] - (1 - ex["F_avg"])) / (1 - ex["F_avg"])),
                                  joint_max_abs_diff=agree(max(abs(a - b) for a, b in zip(q["p_out_joint"], st["p_out_joint"])), AGREE_ABS),
                                  alone_max_abs_diff=agree(max(abs(a - b) for a, b in zip(q["p_out_alone"], st["p_out_alone"])), AGREE_ABS),
                                  lone_pauli_max_abs_diff=agree(max(abs(a - b) for a, b in zip(q["lone_pauli"], st["p_lone_pauli"])), AGREE_ABS),
                                  theta_abs_diff=agree(abs(q["single_atom_phase_rad"] - ex["theta"]), AGREE_ABS))
    rec = ctx[rec_key]
    prog = compile_text(CZ_TEXT, 2, [0], rec, ctx["doc"], leakage="track")["native_program"]
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(prog, rec, "track", ("cz",)))
    if "slow" in parts:
        chan["overclaim"] = _cz_overclaim(params, st, dop, proto)
    approx = ["the Pauli twirl drops the coherent part (simulation.coherent_part) and the non-unital part of the decays",
              "the model gives model_over_measured of the measured CZ error: laser noise beyond the profile's linewidth and intensity "
              "entries is not modelled (stated, not fitted)",
              "a leaked atom is dark to later gates until a reset and reads 1 with leak_reads_one; an atom left in the Rydberg manifold "
              "follows rydberg_fate and blockades nothing later"]
    if dop == "common":
        approx.append("both atoms share one quasi-static detuning: the Doppler shifts are not independent (the default record has them per atom)")
    return dict(simulation=sim, channel=chan, approximations=approx)


def _cz_overclaim(params: ph.Params, st: dict, doppler: str, protocol: T.CZProtocol) -> dict:
    """How many pure inputs the twirled CZ overclaims for (`honest.assess` of the plain record against the pulse)."""
    from oraql.pulse import honest as H
    segs = list(_segments(params, protocol))
    om, V = T.rates_omega_v(params)
    S = T.seg_superop(segs, 2, V, params=params, doppler=doppler)
    S1 = T.seg_superop(segs, 1, 0.0, params=params, doppler=doppler)
    th = T.ideal_cz_phase(T.seg_superop(segs, 2, V, noise=False, params=params))[0]
    M = H.frame(th) @ H.status_superop(S, S1, params)
    J = T.departures(T.survival_marginals(S, 2)["pops"], params.get("leak_trapped_fraction"), T.rydberg_fate(params))
    ch = H.cz_pair_channel(M, [J[a, b] for a, b in T.JOINT], None, st["pauli2"]["p"])
    a = H.assess(ch, np.r_[1 - sum(st["pauli2"]["p"]), st["pauli2"]["p"]], 1.0, n_test=400)
    return dict(dishonest=a["dishonest"], inputs=a["inputs"], worst_ratio=a["worst_ratio"], haar_mean_ratio=a["haar_mean_ratio"],
                note="pure two-atom inputs for which the twirled record claims a higher fidelity than the pulse")


def _cz_heated(case, params, ctx, parts) -> dict:
    """The CZ for atoms that moves heated: the record's linear heating (cold channel plus the slope times each atom's quanta)
    against the pulse simulated at those quanta (`twirl.cz_record(added_quanta=...)`), and in the slow part the independent
    QuTiP CZ at them; and L3's quanta per CZ in a compiled program in which every atom moves (four atoms re-paired between two
    CZ layers) against a recount from its moves."""
    proto, rec = ctx["protocol"], ctx["record"]
    cold = np.array(T.cz_record(proto, params=params)[0]["pauli2"]["p"])
    heat = NZ.primitives(rec)["cz"]["heating"]
    rows, ind_rows = [], []
    ind_quanta = QUICK_HEAT_QUANTA if "quick" in parts else HEAT_QUANTA
    for q in HEAT_QUANTA:
        direct = np.array(T.cz_record(proto, params=params, added_quanta=q)[0]["pauli2"]["p"])
        linear = cold + np.array(NZ.cz_heating(list(q), rec, parts=("pauli2_per_quantum",)))   # the Doppler slope (the spread: cz_spread)
        added = (direct - cold).sum()
        row = dict(quanta=list(q), pauli_sum=float(direct.sum()), added=float(added), linear_added=float((linear - cold).sum()),
                   rel_diff=agree(float(np.abs(direct - linear).sum() / added)), z_on_first=float(direct[11] - cold[11]))
        if "slow" in parts and q in ind_quanta:
            from oraql.lab import independent as I
            ind = np.array(I.cz(params, _segments(params, proto), "per_atom", added=q)["pauli15"])
            ind_rows.append(dict(quanta=list(q), rel_diff=agree(float(np.abs(ind - direct).max() / direct.sum()))))
        rows.append(row)
    sim = dict(model="oraql.pulse.twirl.cz_record(added_quanta): the CZ pulse with each atom's Doppler width widened by the quanta its "
                     "moves added (move_k_share of h f_trap per quantum along k_eff), twirled",
               cold_pauli_sum=float(cold.sum()), slope_per_quantum=float(sum(heat["pauli2_per_quantum"])), range_quanta=heat["range_quanta"],
               uk_per_quantum=params.get("move_k_share") * 6.62607015e-34 * params.get("trap_freq_radial_khz") * 1e3 / 1.380649e-23 * 1e6,
               rows=rows, max_rel_diff=max(r["rel_diff"] for r in rows))
    if "slow" in parts:
        sim["independent"] = dict(model="oraql.lab.independent.cz (QuTiP), added quanta per atom"
                                  + (" (quick: two of the quanta)" if "quick" in parts else ""), rows=ind_rows,
                                  max_rel_diff=max(r["rel_diff"] for r in ind_rows))
    prog = compile_text(FOUR_MOBILE, 4, [], rec, ctx["doc"], leakage="track")["native_program"]
    want = recount_quanta(prog, params)
    got = {o["op_id"]: o.get("added_quanta", [0.0, 0.0]) for o in prog["ops"] if o["name"] == "cz"}
    off = max(abs(a - b) for k in want for a, b in zip(want[k], got[k]))
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(prog, rec, "track", ("cz",)),
                quanta=dict(per_cz=[got[k] for k in sorted(got)], recount_max_abs_diff=agree(off, AGREE_ABS)))
    approx = ["a hotter atom's error is charged through its wider Doppler shift on the Rydberg transition, linear in its quanta, and "
              "through its wider spread along the pair (the cz_spread case checks that slope; the channel here carries both); the beam "
              "intensity over the spread and the trap light shift of a hotter atom are not modelled",
              "the quanta are means: each atom's Doppler width is that of a thermal state with the added energy, along k_eff with the "
              "share move_k_share (assumed), whatever the oscillation's phase when the gate starts",
              "an atom recools only at a reset, and only when reset_recools_motion is 1"]
    return dict(simulation=sim, channel=chan, approximations=approx)


def _cz_spread(case, params, ctx, parts) -> dict:
    """The CZ averaged over the pair distance (the record's cz `position_spread` and its heating's `position_pauli2_per_quantum`):
    per row of quanta, the pulse simulated at the distances of a five-node Gauss-Hermite rule over the spread
    (`physical.pair_distance_sigma_um`) against the record's three-node entry plus the position slope times the quanta. The
    Doppler width stays cold here (the cz_heated case checks its slope). In the slow part the independent QuTiP CZ at the five
    nodes of the cold spread (`independent.cz_spread`)."""
    proto, rec = ctx["protocol"], ctx["record"]
    cz = NZ.primitives(rec)["cz"]
    r0 = params.get("gate_spacing_um")
    at = lambda r: np.array(T.cz_record(proto, params=params, spacing_um=r)[0]["pauli2"]["p"])
    still = at(r0)
    x, w = np.polynomial.hermite_e.hermegauss(SPREAD_CHECK_NODES)
    w = w / w.sum()
    rows = []
    for q in SPREAD_QUANTA:
        sig = ph.pair_distance_sigma_um(params, q)
        direct = sum(wi * at(r0 + sig * xi) for xi, wi in zip(x, w))
        linear = np.array(cz["pauli2"]["p"]) + np.array(NZ.cz_heating(list(q), rec, parts=("position_pauli2_per_quantum",)))
        adds = float((direct - still).sum())
        rows.append(dict(quanta=list(q), pair_sigma_um=sig, pauli_sum=float(direct.sum()), spread_adds=adds,
                         record_adds=float((linear - still).sum()), rel_diff=agree(float(np.abs(direct - linear).sum() / adds))))
    slope = sum(cz["heating"]["position_pauli2_per_quantum"])
    sim = dict(model=f"oraql.pulse.twirl.cz_record(spacing_um): the pulse at the distances of a {SPREAD_CHECK_NODES}-node Gauss-Hermite rule "
                     "over the pair distance, each atom's position along the pair spread by position_sigma_um and 2 x0^2 move_pair_share "
                     "more variance per added quantum, averaged, twirled",
               pauli_sum_at_gate_spacing=float(still.sum()), pair_sigma_um=rows[0]["pair_sigma_um"], cold_adds=rows[0]["spread_adds"],
               cold_share=rows[0]["spread_adds"] / float(still.sum()), slope_per_quantum=slope,
               slope_over_doppler=slope / sum(cz["heating"]["pauli2_per_quantum"]), rows=rows,
               max_rel_diff=max(r["rel_diff"] for r in rows))
    if "slow" in parts:
        from oraql.lab import independent as I
        n = QUICK_SPREAD_NODES if "quick" in parts else SPREAD_CHECK_NODES
        xq, wq = np.polynomial.hermite_e.hermegauss(n)
        ind = np.array(I.cz_spread(params, _segments(params, proto), rows[0]["pair_sigma_um"], n_nodes=n)["pauli15"])
        cold = sum(wi * at(r0 + rows[0]["pair_sigma_um"] * xi) for xi, wi in zip(xq, wq / wq.sum()))
        sim["independent"] = dict(model=f"oraql.lab.independent.cz_spread (QuTiP), the cold spread, {n} nodes"
                                  + (" (quick)" if "quick" in parts else ""),
                                  max_rel_diff=agree(float(np.abs(ind - cold).max() / cold.sum())))
    prog = compile_text(CZ_TEXT, 2, [0], rec, ctx["doc"], leakage="track")["native_program"]
    chan = dict(twirled=_channel_summary(channel(case, rec, ctx["doc"])),
                compiled=compiled_check(prog, rec, "track", ("cz",)),
                position_spread=dict(cz["position_spread"]))
    approx = ["each atom's position along the pair is normal and quasi-static over the gate (a trap period is tens of us): thermal "
              "spread position_sigma_um, and for added quanta the variance of a thermal state with them (a displacement at an unknown "
              "phase gives the same), move_pair_share (assumed) of it along the pair",
              "offsets across the pair change the distance only at second order and are left out, as is the Rydberg beams' intensity over the spread",
              "the record averages over three distances (exact for a channel quadratic in the distance) and is linear in the quanta"]
    if params.entry("move_pair_share").source == "assumed":
        approx.append("move_pair_share is an assumed value (the cz_heated case's input)")
    return dict(simulation=sim, channel=chan, approximations=approx)


SPECTATOR_GRAPH = ("R 0 1 2\nTICK\nH 0 1 2\nTICK\nCZ 1 2\nTICK\nCZ 0 2\nTICK\nH 0 1\nTICK\nM 0 1 2\n"
                   "OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-3] rec[-1]")   # X1 Z2 and X0 Z2 (scripts/full_dm.py)
TWO_PAIRS = ("R 0 1 2 3\nTICK\nH 0 1 2 3\nTICK\nCZ 0 2 1 3\nTICK\nH 2 3\nTICK\nM 0 1 2 3\n"
             "OBSERVABLE_INCLUDE(0) rec[-4] rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-3] rec[-1]")
FOUR_MOBILE = "R 0 1 2 3\nTICK\nCZ 0 1 2 3\nTICK\nCZ 1 2 0 3\nTICK\nM 0 1 2 3"


def _pitch(case, params, ctx) -> float:
    w = case["where"]
    if w == "site":
        return params.get("site_pitch_um")
    return ctx["r_min_um"] if w == "r_min" else ctx["min_pitch_um"]


def without_spectators(prog: dict) -> dict:
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        sp = set(o.pop("spectators", []))
        o["noise"] = [c for c in o["noise"] if not set(c["targets"]) & sp]
    return p


def _replay(prog: dict, positions: list) -> list:
    pos = {int(a): tuple(p) for a, p in positions[0]["pos"].items()}
    at = []
    for o in sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"])):
        if o["name"] == "move":
            a = o["targets"][0]
            pos[a] = (pos[a][0] + o["params"][0], pos[a][1] + o["params"][1])
        elif o["name"] == "cz":
            at.append((o, dict(pos)))
    return at


def _spectator(case, params, ctx, parts) -> dict:
    from oraql.lab import full_dm as F
    rec, doc = ctx["record"], ctx["doc"]
    pitch = _pitch(case, params, ctx)
    circ = stim.Circuit(SPECTATOR_GRAPH)
    illegal = case["where"] == "r_min"
    refused = None
    if illegal:                                    # the compiler must refuse it; compiled here on purpose, to size what rule 3 prevents
        try:
            compile_text(SPECTATOR_GRAPH, 3, [0, 1], rec, doc, layout=dict(pitch=pitch))
            refused = False
        except ValueError as e:
            refused = "L3-BLOCKADE-VIOLATION" in str(e)
    out = compile_text(SPECTATOR_GRAPH, 3, [0, 1], rec, doc, layout=dict(pitch=pitch), allow_blockade_violation=illegal)
    prog = out["native_program"]
    om, _ = T.rates_omega_v(params)
    geo = [dict(cz=o["targets"], spectator=c, distance_um=min(math.dist(pos[c], pos[a]) for a in o["targets"]))
           for o, pos in _replay(prog, out["positions"]) for c in o.get("spectators", [])]
    for g_ in geo:
        g_["V_over_omega"] = 2 * PI * ph.interaction_mhz(g_["distance_um"], params=params) / om
    sim_ = lambda p, **kw: F.simulate(p, circ, record=rec, params=params, **kw)["logical_error_per_observable"]
    tw, bare = sim_(prog), sim_(without_spectators(prog))
    lb = sim_(prog, noise="lindblad")
    xt = sim_(prog, noise="lindblad", positions=out["positions"], crosstalk=True)
    sim = dict(model="oraql.lab.full_dm: the spectator_graph circuit, exact density matrix; twirled channels, the Lindblad maps "
                     "(the spectator gets the CZ pulse's one-atom map), and those plus the blockade with the pair (crosstalk)",
               pitch_um=pitch, r_min_um=ctx["r_min_um"], blockade_radius_um=ph.blockade_radius_um(params=params), geometry=geo,
               compiler_refuses_layout=refused,
               diagnostics=sorted({d["code"] for d in out["diagnostics"]}),
               logical_error=dict(twirled=tw, twirled_no_spectator_channel=bare, lindblad=lb, lindblad_crosstalk=xt),
               spectator_channel_effect=max(abs(a - b) for a, b in zip(tw, bare)),
               blockade_effect=max(abs(a - b) for a, b in zip(xt, lb)), lindblad_minus_twirled=max(abs(a - b) for a, b in zip(lb, tw)))
    sim["blockade_over_channel"] = sim["blockade_effect"] / sim["spectator_channel_effect"] if sim["spectator_channel_effect"] else math.inf
    chan = dict(twirled=_channel_summary(channel(case, rec, doc)),
                compiled=compiled_check(prog, rec, "as_loss", ("cz",)),
                note="the spectator's channel is the live atom's of a CZ whose partner is gone, the same at every distance; "
                     "the blockade with the pair is in no channel")
    approx = ["the spectator gets the lone atom's channel whatever its distance; its blockade with the pair (simulation.blockade_effect) "
              "is not in the channel", "crosstalk is evaluated at zero detuning after each pair's own map (oraql.lab.full_dm)"]
    return dict(simulation=sim, channel=chan, approximations=approx, program=prog, circuit=circ)


def _pairs(case, params, ctx, parts) -> dict:
    from oraql.lab import full_dm as F
    rec, doc = ctx["record"], ctx["doc"]
    pitch = _pitch(case, params, ctx)
    s = params.get("gate_spacing_um")
    pos = ((0.0, 0.0), (s, 0.0), (pitch, 0.0), (pitch + s, 0.0))
    xt_inf = F.infidelity(F.crosstalk_error(pos, params, F.cz_segments(ctx["protocol"], params)))
    circ = stim.Circuit(TWO_PAIRS)
    out = compile_text(TWO_PAIRS, 4, [0, 1], rec, doc, layout=dict(pitch=pitch))
    prog = out["native_program"]
    sim_ = lambda **kw: F.simulate(prog, circ, record=rec, params=params, **kw)["logical_error_per_observable"]
    tw, lb = sim_(), sim_(noise="lindblad")
    xt = sim_(noise="lindblad", positions=out["positions"], crosstalk=True)
    sim = dict(model="oraql.lab.full_dm.crosstalk_error: the noiseless Rydberg evolution of four atoms with every C6/r^6 coupling against "
                     "each pair alone; and the compiled two-pair Bell circuit, exact", pitch_um=pitch, nearest_um=pitch - s,
               crosstalk_infidelity=xt_inf, cz_layers=len({o.get("parallel_group") for o in prog["ops"] if o["name"] == "cz"}),
               diagnostics=sorted({d["code"] for d in out["diagnostics"]}),
               logical_error=dict(twirled=tw, lindblad=lb, lindblad_crosstalk=xt),
               crosstalk_effect=max(abs(a - b) for a, b in zip(xt, lb)), lindblad_minus_twirled=max(abs(a - b) for a, b in zip(lb, tw)))
    chan = dict(note="no channel carries the crosstalk: the lowering drops it (PPVM-UNSUPPORTED-COHERENT-CROSSTALK); each pair gets "
                     "the CZ's own channel", compiled=compiled_check(prog, rec, "as_loss", ("cz",)))
    return dict(simulation=sim, channel=chan, approximations=["pair-pair crosstalk is in no channel (simulation.crosstalk_effect)"],
                program=prog)


def trajectory(out: dict, params: ph.Params) -> dict:
    """Every move pass of a compiled program (`positions`, straight lines between snapshots, as the AOD moves) against the AOD
    rules and rule (c): no two atoms closer than r_move_min_um on the way, nor closer than they start or end (CZ partners, less
    L1's move_partner_dip_frac as they meet or part).
    `closest_um`: the closest two atoms come on the way, among pairs that start and end more than r_move_min_um apart (not CZ
    partners meeting or parting)."""
    from oraql.native import feasibility as FE
    r = params.get("r_move_min_um")
    tol = params.get("move_partner_dip_frac")
    rep = FE.aod_report(out["positions"], r, tol)
    best = math.inf
    for a_snap, b_snap in zip(out["positions"], out["positions"][1:]):
        A = {int(k): tuple(v) for k, v in a_snap["pos"].items()}
        B = {int(k): tuple(v) for k, v in b_snap["pos"].items()}
        for x, y in itertools.combinations(sorted(A), 2):
            if (A[x] == B[x] and A[y] == B[y]) or min(math.dist(A[x], A[y]), math.dist(B[x], B[y])) <= r + 1e-9:
                continue
            best = min(best, FE.closest_approach(A, B, x, y)[0])
    return dict(motion=out["native_program"].get("motion"), passes=len(rep),
                moves=sum(o["name"] == "move" for o in out["native_program"]["ops"]), r_move_min_um=r, partner_dip_frac=tol,
                closest_um=None if best == math.inf else best,
                violations=[f"{x['label']}: {v}" for x in rep for v in x["violations"]])


def trajectory_expectation(tr: dict) -> dict:
    return dict(name="atoms never pass closer than r_move_min_um (or than they start or end, less move_partner_dip_frac for partners) on the way, "
                     "and the AOD rules hold",
                passed=not tr["violations"], value=len(tr["violations"]))


def _parallel_move(case, params, ctx, parts) -> dict:
    rec, doc = ctx["record"], ctx["doc"]
    out = compile_text(FOUR_MOBILE, 4, [], rec, doc)
    prog = out["native_program"]
    moves = [o for o in prog["ops"] if o["name"] == "move"]
    sim = dict(model="none: the motion compiler plans the paths (oraql.native.motion); this case checks them", moves=len(moves),
               trajectory=trajectory(out, params), r_min_um=ctx["r_min_um"], diagnostics=sorted({d["code"] for d in out["diagnostics"]}))
    chan = dict(note="each transfer gets the move channel once, on its last leg (see the move cases); an atom passing another at "
                     "r_move_min_um or more gets nothing from it", compiled=compiled_check(prog, rec, "as_loss", ("move",)))
    return dict(simulation=sim, channel=chan,
                approximations=["an atom passing another at r_move_min_um or more gets no error from the other's tweezer (its light "
                                "shift is not modelled)", "the AOD moves its atoms in straight lines between the snapshots"])


KIND = dict(rotation=_rotation, rz=_rz, wait=_wait, reset=_reset, measure=_measure, move=_move, cz=_cz, cz_heated=_cz_heated, cz_spread=_cz_spread, spectator=_spectator,
            pairs=_pairs, parallel_move=_parallel_move)


# ------------------------------------------------------------------ level 4: sampling
def amplified(noise: list, f: float) -> list:
    """Every probability of a channel list times f (a leak's p_one, the shape and lone-atom entries of a correlated_leak_loss untouched)."""
    out = []
    for c in noise:
        p = list(c["p"])
        if c["kind"] == "leak":
            p = [p[0] * f, p[1]]
        elif c["kind"] == "correlated_leak_loss":
            p = [x * f for x in p[:10]] + p[10:]
        else:
            p = [x * f for x in p]
        out.append(dict(c, p=p))
    return out


# The structural negative controls of level 4 (round 4, C13): a wrong channel of the right size, which a x1.2 rescale cannot stand
# for. Each must be caught at |z| > Z_FAIL wherever it changes what the check observes.
STRUCTURAL = {
    "zi_iz_swap": "the two-qubit Pauli with its atoms exchanged (IZ for ZI, IX for XI, XZ for ZX, ...: the wrong side of the mirrored order)",
    "kl_independent": "the joint table of the CZ's departures (stays, leaks, lost per atom) replaced by the product of its marginals",
    "xz_swap": "X and Z exchanged in every single-qubit Pauli (the wrong axis)",
}
CHANGE_ZERO = 1e-12            # an exact shift at most this large is no shift: the perturbation is invisible to the check
RESOLVE = 2 * Z_FAIL          # a structural control must be caught where its expected |z| (exact against exact, at the check's
                              # shots) is at least this: a miss by chance is then below 1e-5
SYMMETRIC = {"zi_iz_swap": "the CZ's Pauli is the same with its atoms exchanged",
             "kl_independent": "the joint departures are already the product of their marginals",
             "xz_swap": "its single-qubit Paulis have px = pz"}


def _independent(cells: list) -> list:
    """The 8 joint cells qk ql kq kk kl lq lk ll (q stays, k leaks, l lost; first letter the first atom) of a
    `correlated_leak_loss`, replaced by the product of the two atoms' marginals."""
    qk, ql, kq, kk, kl, lq, lk, ll = cells
    a = dict(k=kq + kk + kl, l=lq + lk + ll)
    b = dict(k=qk + kk + lk, l=ql + kl + ll)
    a["q"], b["q"] = 1 - a["k"] - a["l"], 1 - b["k"] - b["l"]
    return [a[x] * b[y] for x, y in ("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll")]


def perturb(noise: list, kind: str) -> list:
    """A structural negative control (`STRUCTURAL`) of a channel list, the noise of one op as compiled and sampled (as `amplified` is
    the x1.2 one), every probability's size kept:
      zi_iz_swap      each `pauli2` mirrored, entry k taken from `transport.MIRROR[k]` (the 01 section 4 order with its atoms exchanged);
      kl_independent  a `correlated_loss` [both lost, each alone, partner gone] with its pair cells from the per-atom marginal m
                      (m^2, m(1 - m)); a `correlated_leak_loss` with its 8 joint cells the product of the two atoms' marginals; the
                      lone-atom cells, p_one and any shape or lone-atom Pauli untouched;
      xz_swap         px and pz exchanged in each `pauli1` and in a `correlated_leak_loss`'s lone-atom Pauli (its last 3 entries,
                      14 or 20 of them).
    Channels of other kinds are returned unchanged. A channel the perturbation leaves equal (a CZ symmetric in its atoms, a pulse with
    px = pz, a joint table that is already a product) gives a control the check cannot see: the judges say so."""
    if kind not in STRUCTURAL:
        raise ValueError(f"unknown structural control {kind!r}; one of {', '.join(STRUCTURAL)}")
    out = []
    for c in noise:
        p, k = list(c["p"]), c["kind"]
        if kind == "zi_iz_swap" and k == "pauli2":
            p = [p[TP.MIRROR[i]] for i in range(15)]
        elif kind == "kl_independent" and k == "correlated_loss":
            m = p[0] + p[1]
            p = [m * m, m * (1 - m), p[2]]
        elif kind == "kl_independent" and k == "correlated_leak_loss":
            p = _independent(p[:8]) + p[8:]
        elif kind == "xz_swap" and k == "pauli1":
            p = [p[2], p[1], p[0]]
        elif kind == "xz_swap" and k == "correlated_leak_loss" and len(p) in (14, 20):
            p = p[:-3] + [p[-1], p[-2], p[-3]]
        out.append(dict(c, p=p))
    return out


def channel_change(noise: list, kind: str) -> float:
    """Largest change of a probability that `perturb(noise, kind)` makes (0: the channels are symmetric under it)."""
    return max((abs(a - b) for c, d in zip(noise, perturb(noise, kind)) for a, b in zip(c["p"], d["p"])), default=0.0)


def total_error(noise: list) -> float:
    tot = 0.0
    for c in noise:
        if c["kind"] in ("leak",):
            tot += c["p"][0]
        elif c["kind"] == "correlated_leak_loss":
            tot += sum(c["p"][:8]) + sum(c["p"][8:10])
        else:
            tot += sum(c["p"])
    return tot


def _op(i, name, tg, params=None, noise=(), **kw):
    d = dict(op_id=i, name=name, targets=list(tg), start_us=float(i), duration_us=1.0, source_op=i, noise=list(noise), **kw)
    if params is not None:
        d["params"] = list(params)
    return d


PREP = {"Z": [], "X": [("ry", [PI / 2])], "Y": [("rx", [-PI / 2])]}


def probe(name: str, params, noise: list, basis: str, inverse=None) -> tuple[dict, int]:
    """One atom: prepare a Pauli eigenstate (noiseless), the op with `noise`, undo the op and the preparation (noiseless),
    measure in Z. Every flip is the channel's doing. Returns the program and the index of the noisy op."""
    ops = []
    for g, pa in PREP[basis]:
        ops.append(_op(len(ops), g, [0], pa))
    k = len(ops)
    ops.append(_op(len(ops), name, [0], params, noise))
    if inverse:
        ops.append(_op(len(ops), inverse[0], [0], inverse[1]))
    for g, pa in reversed(PREP[basis]):
        ops.append(_op(len(ops), g, [0], [-pa[0]]))
    ops.append(_op(len(ops), "measure", [0], measure_slot=0))
    return dict(n_atoms=1, ops=ops), k


def _with_noise(prog: dict, idx: int, noise: list) -> dict:
    p = copy.deepcopy(prog)
    p["ops"][idx]["noise"] = noise
    return p


def _dist(rows: np.ndarray) -> dict:
    keys, counts = np.unique(rows, axis=0, return_counts=True)
    return {tuple(int(x) for x in k): int(c) for k, c in zip(keys, counts)}


def zmax(counts: dict, probs: dict, shots: int) -> float:
    """Largest |sampled - exact| over the outcome records, in binomial standard errors of the exact probability."""
    out = 0.0
    for k in set(counts) | set(probs):
        p, q = probs.get(k, 0.0), counts.get(k, 0) / shots
        out = max(out, abs(q - p) / math.sqrt(max(p * (1 - p), 1.0 / shots) / shots))
    return float(out)


def sample_check(prog: dict, control: dict, seed: int, shots: dict | None = None, control_repump: bool = True,
                 need_control: bool = True, stim_reference: dict | None = None, structural: dict | None = None) -> dict:
    """`prog` sampled by PPVM's GT Python runner and its extended Stim text (patched tags), each against the exact distribution
    of `dm_reference.run_branching`; `control` (a wrong program) sampled the same way against the same distribution must be
    seen (`need_control`; False when the caller judges the controls of several probes together). Outcome records in time
    order (both the samplers and run_branching use it). `stim_reference`: the program the extended Stim text is held to when its
    lowering states an approximation (the symmetric readout); its |z| against `prog` itself is kept as `z_true`.
    `structural`: {control kind: a wrong program} (`perturb`): each sampler's draws of `prog` are scored against that program's
    exact distribution too (`structural_z`, no more shots), with the score exact draws would get (`structural_expected_z`), and
    `structural_shift` is how far its exact distribution is from `prog`'s (0 where the perturbation is invisible to this check)."""
    from oraql.backend import dm_reference as DR
    from oraql.backend import ppvm_lowering as L
    from oraql.backend.ppvm_env import require_ppvm
    require_ppvm()
    shots = shots or SHOTS
    exact = DR.run_branching(prog)
    wrong = {k: DR.run_branching(p) for k, p in (structural or {}).items()}
    out = {}
    for r, mode in (("api", "python_api"), ("stim", "stim_extended")):
        n = shots[r]
        ref = DR.run_branching(stim_reference) if (r == "stim" and stim_reference is not None) else exact
        res = {}
        for name, p, rp in (("z", prog, True), ("control_z", control, control_repump)):
            cfg = L.Config(emit_mode=mode, native_tags=(mode == "stim_extended"), repump=rp, policy="ignore")
            low = L.lower(p, "GT", cfg)
            raw = L.run_gt_api(low, n, seed=seed) if mode == "python_api" else L.run_gt_stim(low, n, seed=seed)
            res[name] = zmax(_dist(raw), ref, n)
            if name == "z" and ref is not exact:
                res["z_true"] = zmax(_dist(raw), exact, n)
            if name == "z" and wrong:
                res["structural_z"] = {k: zmax(_dist(raw), w, n) for k, w in wrong.items()}
                res["structural_expected_z"] = {k: zmax({o: q * n for o, q in exact.items()}, w, n) for k, w in wrong.items()}
            seed += 1
        out[r] = dict(shots=n, **res, ok=res["z"] < Z_FAIL and (res["control_z"] > Z_FAIL or not need_control))
    if wrong:
        out["structural_shift"] = {k: max(abs(w.get(o, 0.0) - exact.get(o, 0.0)) for o in set(w) | set(exact)) for k, w in wrong.items()}
    out["ok"] = all(out[r]["ok"] for r in ("api", "stim"))
    return out


def structural(prog: dict, noisy: dict) -> dict:
    """{control kind: `prog` with `perturb` applied to the noise of each op index in `noisy`} for the kinds that change some channel
    there (`sample_check`'s `structural`)."""
    out = {}
    for kind in STRUCTURAL:
        if any(channel_change(prog["ops"][i]["noise"], kind) > 0 for i in noisy):
            p = copy.deepcopy(prog)
            for i in noisy:
                p["ops"][i]["noise"] = perturb(p["ops"][i]["noise"], kind)
            out[kind] = p
    return out


def structural_summary(noise: list) -> dict:
    """{control kind: the largest probability change `perturb` makes to `noise`, or None where it has no channel the kind acts on}."""
    acts = dict(zi_iz_swap=("pauli2",), kl_independent=("correlated_loss", "correlated_leak_loss"),
                xz_swap=("pauli1",) + (("correlated_leak_loss",) if any(len(c["p"]) in (14, 20) for c in noise if c["kind"] == "correlated_leak_loss") else ()))
    return {k: (channel_change(noise, k) if any(c["kind"] in acts[k] for c in noise) else None) for k in STRUCTURAL}


def _scale_to_target(noise: list) -> tuple[list, float]:
    tot = total_error(noise)
    f = max(1.0, TARGET_ERROR / tot) if tot > 0 else 1.0
    return amplified(noise, f), f


def _cz_sampling(recd: dict, ctx: dict, seed: int, quanta: tuple | None = None) -> dict:
    """Level 4 of a CZ: a Bell pair read in Z and in X with the CZ's channel alone, scaled up, and its controls: the Pauli part and
    (cold) the departures 20% higher, and the structural ones. `quanta` (first, second atom): the CZ's Pauli channel heated by them
    (`heated`) alone, in place of what the compiler attached, and only the Pauli control, as heat moves only the Pauli part."""
    out = dict()
    for basis in ("z", "x"):
        text = "R 0 1\nTICK\nH 0 1\nTICK\nCZ 0 1\nTICK\nH 1\nTICK\n" + ("H 0 1\nTICK\n" if basis == "x" else "") + "M 0 1"
        prog = compile_text(text, 2, [0], recd, ctx["doc"], leakage="track")["native_program"]
        for o in prog["ops"]:                    # the CZ's channel alone, scaled up: the control is not drowned by other noise
            if o["name"] != "cz":
                o["noise"] = []
        cz = next(i for i, o in enumerate(prog["ops"]) if o["name"] == "cz")
        if quanta is not None:                   # heat moves only the Pauli part: sampled alone, the swap's share of it is not diluted
            prog["ops"][cz]["noise"] = [c for c in heated(NZ.noise_for("cz", prog["ops"][cz]["targets"], recd, leakage="track"), quanta, recd)
                                        if c["kind"] == "pauli2"]
        amp, f = _scale_to_target(prog["ops"][cz]["noise"])
        prog = _with_noise(prog, cz, amp)
        ctl_pauli = _with_noise(prog, cz, [dict(c, p=[x * CONTROL for x in c["p"]]) if c["kind"] == "pauli2" else c for c in amp])
        r1 = sample_check(prog, ctl_pauli, seed, shots=CZ_SHOTS, structural=structural(prog, [cz]))
        if quanta is None:
            ctl_dep = _with_noise(prog, cz, [dict(c, p=[x * CONTROL for x in c["p"][:10]] + list(c["p"][10:]))
                                             if c["kind"] == "correlated_leak_loss" else c for c in amp])
            r2 = sample_check(prog, ctl_dep, seed + 100, shots=CZ_SHOTS)
            out[basis] = dict(scale_up=f, pauli_control=r1, departure_control=r2, ok=r1["ok"] and r2["ok"])
        else:
            out[basis] = dict(scale_up=f, pauli_control=r1, ok=r1["ok"])
        out["structural"] = structural_summary(amp)
        seed += 1000
    out["ok"] = all(out[b]["ok"] for b in ("z", "x"))
    return out


def sampling(case: dict, params: ph.Params, ctx: dict, seed: int, extra: dict | None = None) -> dict:
    """Level 4 of `case` (None where PPVM has nothing to sample or cannot carry the effect)."""
    k = case["kind"]
    rec = ctx["record"]
    if k in ("rotation", "rz", "wait", "move"):
        ch = [dict({kk: v for kk, v in c.items() if kk != "duration_us"}, targets=[0]) for c in channel(case, rec, ctx["doc"])]
        if total_error(ch) == 0:
            return dict(note="the channel is zero: nothing to sample", ok=None)
        amp, f = _scale_to_target(ch)
        if k == "rotation":
            pa = [case["theta"]] if case["prim"] in ("rx", "ry") else [case["theta"], 0.0]
            name, inv, bases = case["prim"], (case["prim"], [-case["theta"]] + pa[1:]), ("Z", "X", "Y")
        elif k == "rz":
            name, pa, inv, bases = "rz", [case["theta"]], ("rz", [-case["theta"]]), ("Z", "X")
        else:
            name, pa, inv, bases = ("idle" if k == "wait" else "move"), (None if k == "wait" else [0.0, 0.0]), None, ("Z", "X")
        out = dict(scale_up=f, structural=structural_summary(amp))
        for b in bases:                          # a basis sees only the errors that flip it: the control must be caught in one of them
            prog, i = probe(name, pa, amp, b, inv)
            out[b] = sample_check(prog, _with_noise(prog, i, amplified(amp, CONTROL)), seed, need_control=False,
                                  structural=structural(prog, [i]))
            seed += 10
        out["control_caught_in"] = {r: [b for b in bases if out[b][r]["control_z"] > Z_FAIL] for r in ("api", "stim")}
        out["ok"] = all(out[b]["ok"] for b in bases) and all(out["control_caught_in"].values())
        return out
    if k == "reset":
        rn, f = _scale_to_target(NZ.noise_for("reset", [0], rec))
        p_one = rec["readout"]["p_leak_reads_one"]
        flip = _op(0, "rx", [0], [PI])
        leak = _op(0, "rx", [0], [PI], [dict(kind="leak", targets=[0], p=[1.0, p_one])])
        lost = _op(0, "rx", [0], [PI], [dict(kind="loss", targets=[0], p=[1.0])])
        meas = _op(2, "measure", [0], measure_slot=0)
        out = dict(scale_up=f, structural=structural_summary(rn))
        for label, first in (("from |1>", flip), ("leaked atom", leak), ("lost atom", lost)):
            prog = dict(n_atoms=1, ops=[first, _op(1, "reset", [0], None, rn), meas])
            st = structural(prog, [1])
            if label == "leaked atom":           # control: a reset that does not repump (plain Stim R)
                out[label] = sample_check(prog, prog, seed, control_repump=False, structural=st)
            elif label == "lost atom":           # control: the atom comes back
                out[label] = sample_check(prog, dict(n_atoms=1, ops=[flip, _op(1, "reset", [0], None, rn), meas]), seed, structural=st)
            else:
                out[label] = sample_check(prog, _with_noise(prog, 1, amplified(rn, CONTROL)), seed, structural=st)
            seed += 10
        out["ok"] = all(out[x]["ok"] for x in ("from |1>", "leaked atom", "lost atom"))
        return out
    if k == "measure":
        mn, f = _scale_to_target(NZ.noise_for("measure", [0], rec))
        p_one = rec["readout"]["p_leak_reads_one"]
        ro = rec["readout"]
        # what the extended Stim text loses, at the record's own scale: it writes one symmetric flip, the mean of the two
        out = dict(scale_up=f, structural=structural_summary(mn), stim_readout=dict(p_flip_0to1=ro["p_flip_0to1"], p_flip_1to0=ro["p_flip_1to0"],
                                                 stim_flip=(ro["p_flip_0to1"] + ro["p_flip_1to0"]) / 2,
                                                 per_readout_difference=abs(ro["p_flip_1to0"] - ro["p_flip_0to1"]) / 2))
        for label, first in (("|0>", _op(0, "rz", [0], [0.0])), ("|1>", _op(0, "rx", [0], [PI])),
                             ("leaked", _op(0, "rx", [0], [PI], [dict(kind="leak", targets=[0], p=[1.0, p_one])]))):
            prog = dict(n_atoms=1, ops=[first, _op(1, "measure", [0], None, mn, measure_slot=0)])
            ctl = (_with_noise(prog, 0, [dict(kind="leak", targets=[0], p=[1.0, CONTROL * p_one])]) if label == "leaked"
                   else _with_noise(prog, 1, amplified(mn, CONTROL)))
            mean = [dict(c, p=[sum(c["p"]) / 2] * 2) if c["kind"] == "readout_flip" else c for c in mn]   # what Stim text carries
            out[label] = sample_check(prog, ctl, seed, stim_reference=_with_noise(prog, 1, mean) if label != "leaked" else None)
            seed += 10
        out["ok"] = all(out[x]["ok"] for x in ("|0>", "|1>", "leaked"))
        return out
    if k == "cz_spread":
        return dict(note="the same channel kind as the CZ's, with other probabilities: the CZ case samples its lowering", ok=None)
    if k == "cz_heated":                         # the one CZ whose Pauli is not symmetric in its atoms: the partner swap shows here
        return dict(quanta=list(HEAT_SAMPLE_QUANTA), **_cz_sampling(rec, ctx, seed, HEAT_SAMPLE_QUANTA))
    if k == "cz":
        return _cz_sampling(ctx["record" if case["doppler"] == "per_atom" else "record_common"], ctx, seed)
    if k == "spectator":
        prog = copy.deepcopy(extra["program"]) if extra else _spectator(case, params, ctx, ())["program"]
        spect = sorted({c for o in prog["ops"] if o["name"] == "cz" for c in o.get("spectators", [])})
        if not spect:
            return dict(note="no spectator in the compiled program", ok=None)
        for o in prog["ops"]:                    # the spectators' channels alone
            o["noise"] = [c for c in o["noise"] if o["name"] == "cz" and set(c["targets"]) <= set(spect)]
        idx = [i for i, o in enumerate(prog["ops"]) if o["noise"]]
        tot = sum(total_error(prog["ops"][i]["noise"]) for i in idx)
        f = max(1.0, TARGET_ERROR / tot) if tot else 1.0
        for i in idx:
            prog["ops"][i]["noise"] = amplified(prog["ops"][i]["noise"], f)
        ctl = copy.deepcopy(prog)
        for i in idx:
            ctl["ops"][i]["noise"] = amplified(ctl["ops"][i]["noise"], CONTROL)
        return dict(scale_up=f, structural=structural_summary([c for i in idx for c in prog["ops"][i]["noise"]]),
                    **sample_check(prog, ctl, seed, structural=structural(prog, idx)))
    if k == "pairs":                             # both pairs' CZ channels in one layer, scaled up together; the crosstalk is in no channel
        prog = copy.deepcopy(extra["program"]) if extra else _pairs(case, params, ctx, ())["program"]
        for o in prog["ops"]:
            if o["name"] != "cz":
                o["noise"] = []
        idx = [i for i, o in enumerate(prog["ops"]) if o["noise"]]
        tot = sum(total_error(prog["ops"][i]["noise"]) for i in idx)
        f = max(1.0, TARGET_ERROR / tot) if tot else 1.0
        for i in idx:
            prog["ops"][i]["noise"] = amplified(prog["ops"][i]["noise"], f)
        ctl = copy.deepcopy(prog)
        for i in idx:
            ctl["ops"][i]["noise"] = amplified(ctl["ops"][i]["noise"], CONTROL)
        return dict(scale_up=f, cz_ops=len(idx), structural=structural_summary([c for i in idx for c in prog["ops"][i]["noise"]]),
                    note="the two pairs' CZ channels, fired together; PPVM cannot carry the pair-pair crosstalk "
                         "(PPVM-UNSUPPORTED-COHERENT-CROSSTALK), which no channel has (see the channel verdict)",
                    **sample_check(prog, ctl, seed, shots=CZ_SHOTS, structural=structural(prog, idx)))   # the CZ's shots: at 100k the Python runner's control is barely seen
    return dict(note="no channel for passing atoms: nothing to sample", ok=None)


# ------------------------------------------------------------------ one case
def seed_of(*key) -> int:
    """The seed of one check, from its key (profile id, case or circuit id): the committed results in design/operations and
    design/circuits use it, so the tools check_operations and check_circuits reproduce them."""
    return zlib.crc32("|".join(map(str, key)).encode()) % (2 ** 31)


MEASURED = {"cz": "cz_fidelity_measured"}
"""Primitive -> the L1 entry (group `benchmark`) that holds its measured fidelity: a validation target, never a model input."""


def measured_reference(case: dict, params: ph.Params, simulation: dict) -> dict | None:
    """The cited measured fidelity of the case's primitive and the model's against it (round 4 review C15): the L1 entry, its
    value, citation and locator, and the measured 1 - F next to the model's 1 - F_avg (the twirled channel's, trace-preserving
    part) and 1 - F_avg_leak (population left outside the qubit counted as error, as a measured fidelity counts it), each
    as a difference (model minus measured) and a ratio. None for a case whose primitive has no measured benchmark in L1, or
    whose simulation gives no F_avg."""
    name = MEASURED.get("cz" if case["kind"] == "cz" else case.get("prim", case["kind"]))
    if name is None or name not in {e.name for e in params.entries} or "one_minus_F_avg" not in simulation:
        return None
    e = params.entry(name)
    meas = 1 - e.value
    out = dict(entry=name, value=e.value, source=e.source, citation=e.citation, locator=e.locator, note=e.note, measured=meas)
    for key, field in (("model", "one_minus_F_avg"), ("model_leak", "one_minus_F_avg_leak")):
        if field in simulation:
            m = simulation[field]
            out.update({key: m, f"{key}_gap": m - meas, f"{key}_over_measured": m / meas})
    return out


def report(case: dict | str, params: ph.Params | str | None = None, parts=("fast",), seed: int = 0,
           protocol: T.CZProtocol | None = None) -> dict:
    """The document of one case on one profile, for the levels in `parts` ("fast": levels 1 to 3; "slow": the independent CZ
    model and the CZ's honesty test; "ppvm": level 4) and the CZ pulse `protocol` (default: the profile's). The input sweep is
    `sweep`. Not rounded; `judge` adds the verdicts."""
    case = BY_ID[case] if isinstance(case, str) else case
    params = ph.resolve(params)
    ctx = context(params, protocol)
    doc = dict(case=case["id"], goal=case["goal"], title=case["title"], profile=params.profile_id)
    body = {}
    if "fast" in parts or "slow" in parts:
        body = KIND[case["kind"]](case, params, ctx, parts)
        doc["inputs"] = inputs(case, params)
        doc.update({k: v for k, v in body.items() if k in ("simulation", "channel", "approximations")})
        if "fast" in parts and (ref := measured_reference(case, params, body.get("simulation", {}))) is not None:
            doc["measured_reference"] = ref
        if "slow" in parts and (case["kind"] != "cz" or case["doppler"] == "per_atom"):
            ho = channel(case, honest_record(params, protocol), ctx["doc"])
            if ho is not None:
                doc.setdefault("channel", {})["honest"] = _channel_summary(ho)
        if "fast" not in parts:                       # slow alone: keep only what the slow part adds
            doc = dict(case=doc["case"], goal=doc["goal"], title=doc["title"], profile=doc["profile"],
                       simulation={k: v for k, v in doc.get("simulation", {}).items() if k == "independent"},
                       channel={k: v for k, v in doc.get("channel", {}).items() if k == "honest" or (k == "overclaim" and case["kind"] == "cz")})
    if "ppvm" in parts:
        extra = body if case["kind"] in ("spectator", "pairs") and body else None
        doc["sampling"] = sampling(case, params, ctx, seed, extra)
    return doc


def merge(old: dict | None, new: dict, depth: int = 2) -> dict:
    """`new` over `old`: a part that was not rerun keeps its stored values. The levels share a document's sections
    (`simulation`, `channel`) but each writes its own entries within them (`simulation.independent` is the slow level's),
    so the merge recurses into sections and replaces each entry whole: an entry a rerun no longer produces (a channel
    class the program lost, say) does not survive inside a rerun entry."""
    if not old or depth <= 0:
        return copy.deepcopy(new)
    out = copy.deepcopy(old)
    for k, v in new.items():
        out[k] = merge(out.get(k), v, depth - 1) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


# ------------------------------------------------------------------ the input sweep
def sweep_values(params: ph.Params) -> list[tuple[str, float | None, str]]:
    """(entry, new value, note) per L1 entry: 10% up; a flag (`physical.FLAGS`) toggled; a zero entry raised additively to
    `SWEEP_ZERO` of its `valid_hi` (lowered to that share of `valid_lo` where valid_hi is not above 0), inside [valid_lo,
    valid_hi]. An entry none of these can change (a zero without a valid range) is not changed (None, with the reason)."""
    out = []
    for e in params.entries:
        if e.name in ph.FLAGS:
            out.append((e.name, 1.0 - e.value, f"a flag, toggled from {e.value:g}"))
        elif e.value != 0:
            out.append((e.name, e.value * (1 + SWEEP), ""))
        elif e.valid_hi is not None and e.valid_hi > 0:
            out.append((e.name, SWEEP_ZERO * e.valid_hi, f"zero: raised to {SWEEP_ZERO:.0%} of valid_hi"))
        elif e.valid_lo is not None and e.valid_lo < 0:
            out.append((e.name, SWEEP_ZERO * e.valid_lo, f"zero: lowered to {SWEEP_ZERO:.0%} of valid_lo"))
        else:
            out.append((e.name, None, "zero, with no valid range to move it in"))
    return out


SWEPT = tuple(c["id"] for c in CASES if c["kind"] not in ("pairs", "parallel_move") and c["id"] != "cz_common")


def channels_for(params: ph.Params) -> dict:
    """{case id: channel vector, or the error of a case whose channel the stack refuses} of the swept cases on `params` (one
    record build): a flag the compiler refuses (transport_available 0 refuses every move) fails only the cases that compile."""
    rec = T.build_record(params=params, generated_at="operations")[0]
    doc = ph.to_document(params=params)
    out = {}
    for cid in SWEPT:
        try:
            out[cid] = channel_vector(channel(BY_ID[cid], rec, doc))
        except Exception as e:                                  # noqa: BLE001  (a change the stack refuses for this case)
            out[cid] = f"{type(e).__name__}: {e}"[:200]
    return out


def changed(a: list, b: list, tol: float = 1e-9) -> bool:
    if len(a) != len(b):
        return True
    return any(abs(x - y) > tol * max(abs(x), abs(y), 1e-300) for x, y in zip(a, b))


# entries a channel may read without listing them: they set where the compiler puts atoms, so moves read them (through the
# distance: its time when timed by distance, and its motion's quanta either way), or they are the measured CZ fidelity, which no
# channel reads
_LAYOUT = {"zone_readout_y_um", "zone_half_width_um", "storage_offset_um", "c6_ghz_um6", "rabi_two_photon_mhz", "move_min_duration_us",
           "site_pitch_um", "storage_pitch_um"}
SWEEP_ALLOW = {"move_distance": _LAYOUT, "move_fixed": _LAYOUT}


def sweep_result(base: dict, perturbed: dict, values: list, inactive_by_case: dict | None = None) -> dict:
    """Per swept case: the listed entries that did not change its channel and the unlisted ones that did (both must be empty,
    apart from `SWEEP_ALLOW`), from the baseline channels and those of every perturbed entry ({entry: channels or an error},
    a case's channels an error where the stack refuses the change for it)."""
    out = {}
    skipped = {n: why for n, v, why in values if v is None}
    for cid in SWEPT:
        listed = set(inputs_of(BY_ID[cid]))
        moved, errors = set(), {}
        for n, ch in perturbed.items():
            if isinstance(ch, str) or isinstance(ch[cid], str):
                errors[n] = ch if isinstance(ch, str) else ch[cid]
            elif changed(base[cid], ch[cid]):
                moved.add(n)
        idle = (inactive_by_case or {}).get(cid, {})
        silent = sorted(n for n in listed - moved if n not in skipped and n not in errors and n not in idle)
        unlisted = sorted(moved - listed - SWEEP_ALLOW.get(cid, set()))
        out[cid] = dict(listed=len(listed), listed_and_read=len(listed & moved), listed_not_read=silent,
                        listed_not_varied=sorted(n for n in listed if n in skipped), read_not_listed=unlisted,
                        allowed=sorted(moved & SWEEP_ALLOW.get(cid, set())), inactive=idle, errors=errors,
                        ok=not silent and not unlisted)
    return out


# ------------------------------------------------------------------ verdicts and expectations
def _v(word: str, note: str = "", size=None) -> dict:
    d = dict(word=word, note=note)
    if size is not None:
        d["size"] = size
    return d


def _agrees(x: float) -> str:
    return ("an independent QuTiP model gives the same error to floating-point precision (within 1e-9 of it)" if x <= AGREE
            else f"an independent QuTiP model agrees to {x:.1e} of the error")


def sampling_ok(smp: dict) -> bool:
    """Whether a `sampling` part passes, from its scores alone (round 3, I:STAT-03; the stored `ok` flags are not read): every
    `sample_check` in it has |z| < Z_FAIL and its control's |z| > Z_FAIL on both samplers, except where the checks of several
    bases share one control (the part has `control_caught_in`): there each sampler must catch it in at least one basis."""
    cs = _sample_checks(smp)
    if not cs:
        return False
    caught = {r: [c[r]["control_z"] > Z_FAIL for c in cs] for r in ("api", "stim")}
    need = any if "control_caught_in" in smp else all
    return all(c[r]["z"] < Z_FAIL for c in cs for r in ("api", "stim")) and all(need(v) for v in caught.values())


def structural_expectation(kind: str, change: float | None, shift: float | None, expected: dict, observed: dict, caught) -> dict | None:
    """The expectation of one structural control (`STRUCTURAL`), shared by both judges, from its largest channel change, its exact
    shift of what the check observes, and per sampler the expected and the observed |z| (`caught(z)` the module's pass rule). None
    where the check has no channel the control acts on. Where it changes nothing the check sees, by symmetry of the channel
    (`SYMMETRIC`) or of the observable, the expectation says so; where its expected |z| is below `RESOLVE` on every sampler, it says
    it is not resolved at these shots; otherwise it must be caught on each sampler where it is resolvable."""
    if change is None:
        return None
    pre = f"level 4, the {kind} control ({STRUCTURAL[kind]})"
    if change <= CHANGE_ZERO:
        return dict(name=f"{pre}: unchanged by symmetry, {SYMMETRIC[kind]}", passed=True, value=change)
    if shift is None or shift <= CHANGE_ZERO:
        return dict(name=f"{pre}: unchanged by symmetry of the observable, what it changes does not reach the outcomes checked",
                    passed=True, value=shift or 0.0)
    resolved = [r for r in expected if expected[r] >= RESOLVE]
    zs = {r: observed[r] for r in observed}
    if not resolved:
        return dict(name=f"{pre}: below what the shots resolve (expected |z| below {RESOLVE:g} on every sampler), not asserted",
                    passed=True, value=dict(shift=shift, expected_z=expected, z=zs))
    return dict(name=f"{pre}: caught, |z| >= {Z_FAIL:g} where its expected |z| is at least {RESOLVE:g}",
                passed=all(caught(observed[r]) for r in resolved), value=dict(shift=shift, expected_z=expected, z=zs))


def structural_note(exps: list) -> str:
    """One line on the structural controls' expectations (for a verdict's note)."""
    def one(e):
        kind = e["name"].split("the ", 1)[1].split(" control", 1)[0]
        if "unchanged by symmetry" in e["name"]:
            return f"{kind} unchanged by symmetry"
        z = e["value"]["z"]
        zs = ", ".join(f"{r} {v:.1f}" for r, v in z.items())
        if "not asserted" in e["name"]:
            return f"{kind} below what the shots resolve (|z| {zs})"
        return f"{kind} {'caught' if e['passed'] else 'NOT caught'} (|z| {zs})"
    return "; ".join(one(e) for e in exps)


def _sample_checks(smp: dict) -> list:
    """Every `sample_check` result inside a `sampling` part."""
    if not isinstance(smp, dict):
        return []
    if isinstance(smp.get("api"), dict) and "control_z" in smp["api"]:
        return [smp]
    return [c for v in smp.values() for c in _sample_checks(v)]


def structural_expectations(smp: dict) -> list:
    """The expectations of the structural controls of an operation's `sampling` part (none for a part stored before them): per
    kind, the largest shift and, per sampler, the largest expected and observed |z| over the part's checks, as `sampling_ok` lets
    a control be caught in any one basis."""
    out = []
    for kind, change in smp.get("structural", {}).items():
        cs = [c for c in _sample_checks(smp) if kind in c.get("structural_shift", {})]
        shift = max((c["structural_shift"][kind] for c in cs), default=None)
        best = lambda key, r: max(c[r][key][kind] for c in cs)
        e = structural_expectation(kind, change, shift, {r: best("structural_expected_z", r) for r in ("api", "stim")} if cs else {},
                                   {r: best("structural_z", r) for r in ("api", "stim")} if cs else {}, lambda z: z > Z_FAIL)
        if e:
            out.append(e)
    return out


def judge(doc: dict, case: dict | None = None) -> dict:
    """`doc` with `verdict` (per level, in the audit's words) and `expectations` (the asserts, each with `passed`) derived from
    what it holds. A level not computed is "not run"."""
    case = case or BY_ID[doc["case"]]
    k = case["kind"]
    d = copy.deepcopy(doc)
    ver, exp = {}, []
    ins = d.get("inputs")
    if ins:
        a = ins["assumed"]
        ver["inputs"] = _v("right", "every input cited, computed or calibrated") if not a else \
            _v("approximate", f"{len(a)} of {len(ins['entries'])} inputs assumed: {', '.join(a)}")
    sim = d.get("simulation", {})
    ind = sim.get("independent")
    if k == "rotation" and ind:
        ok = ind["max_rel_diff"] < REL_PULSE
        exp.append(dict(name="level 2 equals the independent QuTiP pulse to 1e-4 of its error", passed=ok, value=ind["max_rel_diff"]))
        ver["simulation"] = _v("right" if ok else "wrong", _agrees(ind["max_rel_diff"]))
    elif k == "wait" and ind:
        ok = ind["max_rel_diff"] < REL_WAIT
        exp.append(dict(name=f"the {'echoed' if case['echoed'] else 'free'} wait equals the independent QuTiP wait to 1e-6 of its error",
                        passed=ok, value=ind["max_rel_diff"]))
        ver["simulation"] = _v("right" if ok else "wrong", _agrees(ind["max_rel_diff"]))
    elif k == "cz":
        note = (f"the modelled CZ error is {sim['model_over_measured']:.2f} of the measured one ({sim['leak_model_over_measured']:.2f} "
                "counting leaked atoms); the rest is laser noise and other effects the model leaves out")
        if ind:
            ok = ind["max_rel_diff"] <= REL_CZ and ind["F_avg_rel_diff"] <= REL_CZ
            exp.append(dict(name="level 2 equals the independent QuTiP CZ to floating-point precision (at most 1e-9 of its Pauli error)",
                            passed=ok, value=ind["max_rel_diff"]))
            note += "; " + _agrees(ind["max_rel_diff"])
            ver["simulation"] = _v("approximate" if ok else "wrong", note, size=1 - sim["model_over_measured"])
        else:
            ver["simulation"] = _v("approximate", note + "; independent model not run", size=1 - sim["model_over_measured"])
    elif k == "cz_heated" and "rows" in sim:                  # a slow part alone, before any fast one, has only the independent model
        ok = sim["max_rel_diff"] <= REL_HEAT
        exp.append(dict(name="the record's linear heating equals the pulse simulated at the quanta to 1e-2 of what the heat adds, "
                             "up to the record's range", passed=ok, value=sim["max_rel_diff"]))
        top = sim["rows"][-1]
        note = (f"each added quantum widens an atom's Doppler shift as {sim['uk_per_quantum']:.2g} uK more along k_eff, and adds "
                f"{sim['slope_per_quantum']:.1e} to the CZ's error ({sim['slope_per_quantum'] / sim['cold_pauli_sum']:.1%} of it), mostly "
                f"as Z on the heated atom; the record's linear form matches the pulse simulated at the quanta within "
                f"{sim['max_rel_diff']:.1e} of the added error up to {top['quanta'][0]:g} quanta on each atom")
        if ind:
            okc = ind["max_rel_diff"] <= REL_CZ
            exp.append(dict(name="the heated pulse equals the independent QuTiP CZ at the same quanta (at most 1e-9 of its Pauli error)",
                            passed=okc, value=ind["max_rel_diff"]))
            ok = ok and okc
            note += "; " + _agrees(ind["max_rel_diff"])
        ver["simulation"] = _v("right" if ok else "wrong", note)
    elif k == "cz_spread" and "rows" in sim:
        ok = sim["max_rel_diff"] <= REL_SPREAD
        exp.append(dict(name=f"the record's CZ averaged over the pair distance (three nodes, linear in the quanta) equals the pulse averaged over "
                             f"{SPREAD_CHECK_NODES} nodes to {REL_SPREAD:.0e} of what the spread adds, cold and up to the record's range",
                        passed=ok, value=sim["max_rel_diff"]))
        note = (f"the pair distance spreads by {sim['pair_sigma_um']:.3g} um rms, which adds {sim['cold_adds']:.1e} to the CZ's error "
                f"({sim['cold_share']:.1%} of it at the gate spacing); each added quantum on one atom adds {sim['slope_per_quantum']:.1e} "
                f"({sim['slope_over_doppler']:.2g} times its Doppler slope); the record matches {SPREAD_CHECK_NODES} nodes within "
                f"{sim['max_rel_diff']:.1e} of what the spread adds")
        if ind:
            okc = ind["max_rel_diff"] <= REL_CZ
            exp.append(dict(name="the pulse over the cold spread equals the independent QuTiP CZ at the same distances (at most 1e-9 of its Pauli error)",
                            passed=okc, value=ind["max_rel_diff"]))
            ok = ok and okc
            note += "; " + _agrees(ind["max_rel_diff"])
        ver["simulation"] = _v("right" if ok else "wrong", note)
    elif k == "rz" and sim:
        ver["simulation"] = _v("right", "a frame change, exact") if sim["virtual"] else _v("missing", sim["model"])
    elif k in ("spectator", "pairs"):
        ver["simulation"] = _v("right", "exact density matrix with the Rydberg couplings (oraql.lab.full_dm)") if sim else _v("not run")
    elif k in ("reset", "measure") and sim:
        errs = ("reset_error",) if k == "reset" else ("readout_flip_0to1", "readout_flip_1to0")
        assumed = [n for n in errs if n in (ins or {}).get("assumed", [])]
        what = "the pumping" if k == "reset" else "the imaging"
        ver["simulation"] = _v("assumed" if assumed else "measured",
                               f"no model of {what} is needed: the error is L1's value, "
                               + (f"assumed ({', '.join(assumed)})" if assumed else "measured and cited")
                               + "; a model would derive it from more assumed values")
    elif k == "move" and sim and "max_rel_diff" in sim:
        ok = sim["max_rel_diff"] < REL_TRANSPORT
        exp.append(dict(name="the motional quanta of each move equal the independent QuTiP forced oscillator to 1e-4 of them",
                        passed=ok, value=sim["max_rel_diff"]))
        ver["simulation"] = _v("right" if ok else "wrong",
                               f"on this case's moves, each move's own motion adds at most {sim['motion_quanta_max']:.1e} quanta in a {sim['trap_freq_khz']:g} kHz trap "
                               "(a move near the trap period adds far more: L3-MOVE-RESONANT); "
                               + ("an independent QuTiP forced oscillator gives the same quanta to floating-point precision (within "
                                  "1e-9 of them)" if sim["max_rel_diff"] <= AGREE else
                                  f"an independent QuTiP forced oscillator agrees to {sim['max_rel_diff']:.1e} of them")
                               + f". Pick-up and drop-off add an assumed {sim['transfer_quanta']:g} quanta per transfer, and the loss is L1's")
    elif k == "move" and sim:
        ver["simulation"] = _v("missing", "no transport model: a move is charged as the wait over its duration plus L1's heating and "
                                          "loss per transfer, which are assumed and do not depend on the move's distance or speed")
    elif sim:
        ver["simulation"] = _v("missing", sim.get("model", ""))
    ch = d.get("channel", {})
    comp = ch.get("compiled")
    if comp and comp.get("ops"):
        ok = comp["equal"] == comp["ops"]
        exp.append(dict(name="level 3 equals what compile_program attaches to the op", passed=ok, value=f"{comp['equal']} of {comp['ops']}"))
    if k == "rotation" and sim:
        oc = ch.get("overclaim", {})
        ver["channel"] = _v("approximate", f"the sampled channel turns the pulse's small systematic error ({sim['coherent_part']:.1e}) into "
                                           f"random errors of the same average size; for {oc.get('dishonest')} of {oc.get('inputs')} test "
                                           "states it predicts a slightly better result than the exact pulse; a corrected ('honest') "
                                           "channel that never does exists", size=sim["coherent_part"])
    elif k == "rz" and sim:
        ver["channel"] = _v("right", "exact" if sim["virtual"] else "L1's measured error, depolarizing")
    elif k == "wait" and sim:
        g8 = ch.get("overclaim", {}).get("gamma", 0) / 8
        ver["channel"] = _v("approximate", "the sampled channel replaces relaxation to |0> (which only moves states toward |0>) by random "
                                           "flips both ways with the same average error; for states nearer |1> than the equator it is too "
                                           f"optimistic by at most {g8:.1e}", size=g8)
    elif k in ("reset", "measure") and sim:
        ver["channel"] = _v("right", "the record's channel is exact for its stated model")
    elif k == "move" and sim:
        ver["channel"] = _v("approximate", f"the wait over the move's duration and the loss; the {sim['transfer_quanta']:g} quanta per transfer (assumed "
                                           "pick-up and drop-off) and those of the move's own motion act later, on the atom's dephasing over its stretch "
                                           "(the record's idle.thermal) and on its CZs until a reset (the cz_heated case)")
    elif k == "cz" and sim:
        oc = ch.get("overclaim")
        note = f"the sampled channel turns the gate's small systematic error ({sim['coherent_part']:.1e}) into random errors of the same average size"
        if oc:
            note += (f"; for {oc['dishonest']} of {oc['inputs']} test states it predicts a better result than the exact gate (at worst "
                     f"{oc['worst_ratio']:.2f} of the true error)")
        ver["channel"] = _v("approximate", note + "; a corrected ('honest') channel that never does exists", size=sim["coherent_part"])
    elif k == "cz_heated" and "rows" in sim:                  # a slow part alone, before any fast one, has only the independent model
        qt = ch.get("quanta", {})
        okq = qt.get("recount_max_abs_diff", 1.0) <= AGREE_ABS
        exp.append(dict(name="every CZ carries the quanta a recount of its atoms' moves since their last reset gives", passed=okq,
                        value=qt.get("recount_max_abs_diff")))
        worst = max((max(q) for q in qt.get("per_cz", [[0.0]])), default=0.0)
        ver["channel"] = _v("approximate" if okq else "wrong",
                            f"the compiler counts each atom's quanta from its moves and charges every CZ the record's slope for them "
                            f"(at most {worst:.2g} quanta in the four-atom program); the Doppler shift and the position spread (the cz_spread "
                            "case) are fed forward, not a hot atom's trap light shift", size=worst * sim["slope_per_quantum"])
    elif k == "cz_spread" and "rows" in sim:
        worst = max(abs(r["record_adds"] - r["spread_adds"]) for r in sim["rows"])
        ver["channel"] = _v("approximate", "the compiled CZ carries the record's entry averaged over the pair distance, and the "
                                           "position slope for its atoms' quanta (the cz_heated case's channel); three distances "
                                           "and a linear form, against five", size=worst)
    elif k == "spectator" and sim and sim.get("compiler_refuses_layout") is not None:
        exp.append(dict(name="the compiler refuses a spectator inside r_min (L3-BLOCKADE-VIOLATION)", passed=bool(sim["compiler_refuses_layout"])))
        ver["channel"] = _v("refused", f"an illegal layout, compiled on purpose to size what the compiler's rule prevents: the spectator's "
                                       f"blockade with the pair moves an observable by {sim['blockade_effect']:.1e}, "
                                       f"{sim['blockade_over_channel']:.2g} times its own channel's effect, and no channel carries it",
                            size=sim["blockade_effect"])
    elif k == "spectator" and sim:
        r = sim["blockade_over_channel"]
        ver["channel"] = _v("missing" if r > 1 else "approximate", "the spectator's Rydberg interaction with the pair during the pulse is "
                                                                   f"in no channel; it moves an observable by {sim['blockade_effect']:.1e}, "
                                                                   f"{r:.2g} times what the spectator's own channel does",
                            size=sim["blockade_effect"])
    elif k == "pairs" and sim:
        ver["channel"] = _v("missing" if sim["crosstalk_effect"] > 1e-3 else "approximate",
                            "the Rydberg interaction between the two pairs during the pulse is in no channel; it moves an "
                            f"observable by {sim['crosstalk_effect']:.1e}",
                            size=sim["crosstalk_effect"])
    elif k == "parallel_move" and sim:
        tr = sim["trajectory"]
        exp.append(trajectory_expectation(tr))
        if tr["violations"]:
            ver["simulation"] = _v("wrong", f"atoms pass too close on the way: {tr['violations'][0]}")
        else:
            ver["simulation"] = _v("right", f"the {tr['motion']} motion compiler keeps every two atoms at least "
                                            f"{tr['r_move_min_um']:g} um apart on the way ({tr['passes']} passes, {tr['moves']} moves); "
                                            f"atoms that are not partners come no closer than {tr['closest_um']:.3g} um")
        ver["channel"] = _v("approximate", "each transfer is charged once; an atom passing another gets nothing from the other's "
                                           f"tweezer, at {tr['closest_um']:.3g} um or more", size=0.0)
    sw = d.get("sensitivity")
    if sw:
        exp.append(dict(name="inputs are honest: every listed entry changes the channel and no other entry does", passed=sw["ok"],
                        value=dict(listed_not_read=sw["listed_not_read"], read_not_listed=sw["read_not_listed"])))
    smp = d.get("sampling")
    if smp is not None:
        if smp.get("ok") is None:
            ver["sampling"] = _v("right", smp.get("note", ""))
        else:
            ok = sampling_ok(smp)
            exp.append(dict(name="level 4: |z| < 4.5 on both samplers and the x1.2 control's |z| > 4.5", passed=ok))
            if bool(smp["ok"]) != ok:
                exp.append(dict(name="the stored ok agrees with the scores", passed=False, value=smp["ok"]))
            st = structural_expectations(smp)
            exp += st
            st_ok = all(e["passed"] for e in st)
            ver["sampling"] = _v("right" if ok and st_ok else "wrong",
                                 ("PPVM against the exact density matrix, the control caught" if ok
                                  else "a sampler disagrees with the exact distribution, or the control was not caught")
                                 + (f"; structural controls: {structural_note(st)}" if st else ""))
            if k == "pairs" and ok:
                ver["sampling"]["note"] += "; both pairs' CZ channels fired together, the crosstalk between them in no channel and so not sampled"
            zt = [v["stim"].get("z_true", 0) for v in smp.values() if isinstance(v, dict) and isinstance(v.get("stim"), dict)]
            sr = smp.get("stim_readout")
            if ok and zt and max(zt) > Z_FAIL and sr:
                ver["sampling"] = _v("approximate", "bookkeeping, not physics: the record and PPVM's Python runner carry both readout flips "
                                                    f"({sr['p_flip_0to1']:.3g} for |0>, {sr['p_flip_1to0']:.3g} for |1>); the extended Stim "
                                                    f"text can write only one, so it uses their mean {sr['stim_flip']:.3g} for both, "
                                                    f"{sr['per_readout_difference']:.2g} off per readout (PPVM-STIM-SYMMETRIC-READOUT). "
                                                    "Use the Python runner where the asymmetry matters",
                                     size=sr["per_readout_difference"])
    d["verdict"] = ver
    d["expectations"] = exp
    d["passed"] = all(e["passed"] for e in exp)
    return d
