# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""How much does the Pauli twirl change the answer? The untwirled Lindblad CZ against the twirled model, in the exact density matrix.

The stack compiles a CZ into a plain CZ plus a Pauli channel and a leak/loss channel (the twirl of the pulse's Lindblad map),
and PPVM runs that. Here the CZ is instead the Lindblad map itself, kept as a superoperator on the pair, with
  * the qubit coherences of the atoms that stay kept (coherent errors included);
  * an atom that leaves the qubit space turned into a status: leaked (K) from the ground level outside the qubit, lost (L)
    otherwise, and from the Rydberg manifold by `twirl.rydberg_fate` (default lost at once), its coherences dropped;
  * every initial status pair covered: both in the qubit, one leaked (dark, level 3 of the model) or lost (absent: the
    one-atom map), both gone;
  * the calibrated single-atom Z rotation Rz(-theta) applied to each atom afterwards, as in the twirled model.
Everything else in the circuit (single-atom gates, moves, idle, readout) is identical in both models, so the difference is
the twirl alone. Three twirled variants differ in the Pauli error of a live atom whose partner is gone: `marginal` (the
pair's share, the stack's runners), `skip` (PPVM) and `dark` (the Lindblad channel twirled).

Checks first: with the noise switched off the superoperator must give the ideal CZ, and it must preserve the trace.

Run: python -m scripts.leakage_twirl      (writes design/leakage_twirl.json)
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np

from oraql.backend.dm_reference import run_branching, run_program
from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from scripts.leakage_validation import rep_code
from scripts.repump_importance import program as reuse_program

from oraql.pulse.honest import D4, MODEL_LEVEL, NL, SECTOR, build_superop, level_weights, to_dm_pair, to_dm_single  # noqa: E402,F401  (moved to the library)


def model_maps(noise=True):
    pr = ph.load()
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = T.PROTOCOLS[T.default_protocol(pr)].segments(om)
    theta = T.ideal_cz_phase(T.seg_superop(segs, 2, V, noise=False, params=pr))[0]
    S2 = T.seg_superop(segs, 2, V, noise=noise, params=pr)
    S1 = T.seg_superop(segs, 1, 0.0, noise=noise, params=pr)
    return pr, theta, build_superop(S2, S1, pr)


# ------------------------------------------------------------------------------------------------- programs
def untwirled(prog, M, theta):
    """The same program with every CZ (and its noise) replaced by the superoperator and the calibrated Z correction."""
    ops = []
    for o in prog["ops"]:
        if o["name"] != "cz":
            ops.append(o)
            continue
        base = dict(o, noise=[])
        ops.append(dict(base, name="superop", superop=M))
        for k, a in enumerate(o["targets"]):
            ops.append(dict(base, op_id=o["op_id"] + 0.01 * (k + 1), name="rz", targets=[a], params=[-theta], start_us=o["start_us"] + 0.01 * (k + 1)))
    return dict(prog, ops=ops)


def cx(c, t):
    return [("ry", [t], -math.pi / 2), ("cz", [c, t], None), ("ry", [t], math.pi / 2)]


def ghz_program(n, rec):
    seq = [("ry", [0], math.pi / 2)] + [g for i in range(n - 1) for g in cx(i, i + 1)] + [("measure", [a], None) for a in range(n)]
    ops = []
    for name, tg, th in seq:
        op = dict(op_id=len(ops), name=name, targets=tg, start_us=float(len(ops)), duration_us=1.0, source_op=len(ops),
                  noise=NZ.noise_for(name, tg, rec, leakage="track"))
        if th is not None:
            op["params"] = [th]
        if name == "measure":
            op["measure_slot"] = tg[0]
        ops.append(op)
    return dict(n_atoms=n, ops=ops)


def memory_program(rounds, rec):
    seq = [("ry", [a], math.pi / 2) for a in range(3)]
    for k in range(rounds):
        seq += cx(1, 0) + cx(1, 2) + ([("reset", [1], None), ("ry", [1], math.pi / 2)] if k < rounds - 1 else [])
    seq += [("ry", [a], math.pi / 2) for a in range(3)] + [("measure", [a], None) for a in range(3)]
    ops = []
    for name, tg, th in seq:
        op = dict(op_id=len(ops), name=name, targets=tg, start_us=float(len(ops)), duration_us=1.0, source_op=len(ops),
                  noise=NZ.noise_for(name, tg, rec, leakage="track"))
        if th is not None:
            op["params"] = [th]
        if name == "measure":
            op["measure_slot"] = tg[0]
        ops.append(op)
    return dict(n_atoms=3, ops=ops)


def zproducts(dm, n):
    return {"".join(map(str, S)) or "survival": dm.expectation(list(S)) for r in range(n + 1) for S in itertools.combinations(range(n), r)}


def normalised(vals: dict) -> dict:
    """Each product divided by the survival (the probability that no atom is lost), so that the bookkeeping of loss drops out."""
    return {k: v / vals["survival"] for k, v in vals.items() if k != "survival"}


# ------------------------------------------------------------------------------------------------- checks and study
def checks(pr, theta):
    pr0 = ph.load()
    om = 2 * math.pi * pr0.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr0.get("gate_spacing_um"), params=pr0)
    segs = T.PROTOCOLS[T.default_protocol(pr0)].segments(om)
    M0 = build_superop(T.seg_superop(segs, 2, V, noise=False, params=pr0), T.seg_superop(segs, 1, 0.0, noise=False, params=pr0), pr0)
    prog = dict(n_atoms=2, ops=[
        dict(op_id=0, name="ry", targets=[0], start_us=0, params=[math.pi / 2], noise=[dict(kind="leak", targets=[0], p=[0.0, 0.5])]),
        dict(op_id=1, name="ry", targets=[1], start_us=0.1, params=[math.pi / 2], noise=[]),
        dict(op_id=2, name="superop", targets=[0, 1], start_us=1, superop=M0, noise=[]),
        dict(op_id=3, name="rz", targets=[0], start_us=1.01, params=[-theta], noise=[]),
        dict(op_id=4, name="rz", targets=[1], start_us=1.02, params=[-theta], noise=[])])
    dm = run_program(prog)
    bell = np.array([1, 1, 1, -1]) / 2.0
    fid = dm.fidelity_to_pure(bell)
    trace = float(np.real(np.trace(dm.rho.reshape(16, 16))))
    return dict(noiseless_fidelity_to_ideal_cz=fid, trace=trace, theta_rad=theta)


def departures_by_input() -> dict:
    """Probability that an atom of the CZ ends outside the qubit space, by computational input of the pair (full model)."""
    pr = ph.load()
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = T.PROTOCOLS[T.default_protocol(pr)].segments(om)
    S2, S1 = T.seg_superop(segs, 2, V, params=pr), T.seg_superop(segs, 1, 0.0, params=pr)
    out = {}
    for name, i in (("00", 0), ("01", 1), ("10", NL), ("11", NL + 1)):
        rho = np.zeros((NL * NL, NL * NL), complex)
        rho[i, i] = 1
        pop = np.real(np.diag(T.unvec(S2 @ T.vec(rho), NL * NL))).reshape(NL, NL)
        out[name] = dict(atom_a=float(pop[2:, :].sum()), atom_b=float(pop[:, 2:].sum()))
    for lv in (0, 1):
        rho = np.zeros((NL, NL), complex)
        rho[lv, lv] = 1
        out[f"lone_{lv}"] = float(np.real(np.diag(T.unvec(S1 @ T.vec(rho), NL)))[2:].sum())
    out["record_average_per_atom"] = float(sum(out[k]["atom_a"] + out[k]["atom_b"] for k in ("00", "01", "10", "11")) / 8)
    return out


def study():
    rec = T.build_record(generated_at="t", lone_atom=False)[0]     # "marginal", "skip" and "dark" set the lone atom's Pauli; the record carries none
    pr, theta, M = model_maps(noise=True)
    dark = T.cz_partner_channel(3)["pauli"]
    out = dict(checks=checks(pr, theta), departures_by_input=departures_by_input(), circuits={})
    print("checks:", out["checks"])

    def compare(name, prog, n, observables):
        tw = {"marginal": run_program(prog), "skip": run_program(prog, pauli2_gone="skip"), "dark": run_program(prog, pauli2_gone="dark", dark_pauli=dark)}
        un = run_program(untwirled(prog, M, theta))
        vals = {k: observables(v) for k, v in tw.items()}
        vals["untwirled"] = observables(un)
        keys = list(vals["untwirled"])
        diff = {k: {o: vals["untwirled"][o] - vals[k][o] for o in keys} for k in tw}
        nv = {k: normalised(v) for k, v in vals.items()}
        ndiff = {k: {o: nv["untwirled"][o] - nv[k][o] for o in nv["untwirled"]} for k in tw}
        parity = lambda o: len(o.replace("X", "")) % 2 == 0
        worst = max(diff["marginal"].items(), key=lambda kv: abs(kv[1]))
        worst_n = max(ndiff["marginal"].items(), key=lambda kv: abs(kv[1]))
        even = max((abs(v), o) for o, v in ndiff["marginal"].items() if o and parity(o))
        odd = max((abs(v), o) for o, v in ndiff["marginal"].items() if o and not parity(o)) if any(o and not parity(o) for o in ndiff["marginal"]) else (0.0, "-")
        out["circuits"][name] = dict(values=vals, untwirled_minus=diff, normalised_untwirled_minus=ndiff,
                                     survival=dict(twirled=vals["marginal"]["survival"], untwirled=vals["untwirled"]["survival"]),
                                     largest_raw=dict(observable=worst[0], value=worst[1]), largest_normalised=dict(observable=worst_n[0], value=worst_n[1]),
                                     largest_even_weight_normalised=dict(observable=even[1], value=even[0]), largest_odd_weight_normalised=dict(observable=odd[1], value=odd[0]))
        print(f"{name:<34} survival {vals['marginal']['survival']:.5f} -> {vals['untwirled']['survival']:.5f}; largest raw diff {worst[1]:+.1e} ({worst[0]}); "
              f"normalised: largest {worst_n[1]:+.1e} ({worst_n[0]}), even weight {even[0]:.1e} ({even[1]}), odd weight {odd[0]:.1e} ({odd[1]})")

    for n in (3, 4, 6):
        compare(f"GHZ-{n} chain", ghz_program(n, rec), n, lambda dm, n=n: zproducts(dm, n)) if n <= 4 else None
    compare("GHZ-3 with a reset and reuse", reuse_program(1, rec, 1, True), 3, lambda dm: zproducts(dm, 3))
    compare("ancilla-reuse X memory, 2 rounds", memory_program(2, rec), 3, lambda dm: {"X0X2": dm.expectation([0, 2]), "X1": dm.expectation([1]), "survival": dm.expectation([])})
    compare("ancilla-reuse X memory, 4 rounds", memory_program(4, rec), 3, lambda dm: {"X0X2": dm.expectation([0, 2]), "X1": dm.expectation([1]), "survival": dm.expectation([])})

    # the whole readout record of the repetition code of B2
    prog = rep_code(3, 1, True, record=rec)
    tw = {"marginal": run_branching(prog), "skip": run_branching(prog, pauli2_gone="skip"), "dark": run_branching(prog, pauli2_gone="dark", dark_pauli=dark)}
    un = run_branching(untwirled(prog, M, theta))
    tv = lambda a, b: 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
    out["circuits"]["repetition code record, 3 rounds, 1x"] = dict(tv_untwirled_vs={k: tv(un, v) for k, v in tw.items()},
                                                                     p_all_zero=dict(untwirled=un.get((0,) * 5, 0), **{k: v.get((0,) * 5, 0) for k, v in tw.items()}))
    print("repetition-code record (5 readouts): total variation, untwirled against", {k: f"{tv(un, v):.2e}" for k, v in tw.items()})
    (DESIGN / "leakage_twirl.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    study()
