# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The single-atom phase of a CZ and what a lone atom does with it (docs/ppvm_leakage_report.md, section 4.2). No PPVM needed.

A Rydberg CZ pulse is U = Rz(theta)^2 CZ up to a global phase: besides the CZ phase each atom gets a single-atom phase
theta, the phase of |01> (the partner does not couple, so a partner that is lost or dark gives the same phase). The
stack's CZ is the calibrated gate, with theta removed by a Z rotation on each atom. Two questions:

  1. How large is theta, and how sensitive is it to a Rabi-frequency error? (A composite pulse that compensated the lone
     atom to first order would have d theta / d ln(Omega) = 0.)
  2. If the Z rotation were NOT applied to a lone atom (the correction conditional on the partner), the live atom would
     take a Z error with probability sin^2(theta / 2) at every CZ whose partner is gone. What would that do to the
     ancilla-reuse memory of section 6, in the exact density matrix, against the model's own lone-atom channel?

Run: python -m scripts.leakage_lone_atom_phase    (writes design/leakage_lone_atom_phase.json)
"""
from __future__ import annotations

import json
import math

from oraql.backend.dm_reference import run_program
from oraql.lab.programs import scale_classes
from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.contracts.estimands import P_FAIL_ANY

PROTOCOLS = ("time_optimal_two_pulse", "smooth_phase_sinusoid")


def phase_scan() -> dict:
    pr = ph.load()
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    out = {}
    for name in PROTOCOLS:
        def theta(s):
            segs = [(d, a * s, p, det) for d, a, p, det in T.PROTOCOLS[name].segments(om)]     # (duration, Omega, phase, detuning)
            return T.ideal_cz_phase(T.seg_superop(segs, 2, V, noise=False, params=pr))[0]
        th = theta(1.0)
        slope = (theta(1.01) - theta(0.99)) / 0.02
        out[name] = dict(theta_rad=th, theta_over_pi=th / math.pi, dtheta_per_relative_rabi_error=slope,
                         phase_error_for_1pct_rabi_error=abs(slope) * 0.01, z_flip_prob_per_1pct=(abs(slope) * 0.01 / 2) ** 2,
                         z_flip_prob_if_uncorrected=math.sin(th / 2) ** 2)
    return out


def uncorrected_memory(rounds=(2, 4), scales=(1, 30)) -> list:
    rec = T.build_record(generated_at="t", lone_atom=False)[0]     # the lone atom's Pauli comes from `dark_pauli` below, not the record
    truth = T.cz_partner_channel(3)["pauli"]
    p_z = math.sin(phase_scan()[PROTOCOLS[0]]["theta_rad"] / 2) ** 2
    cx = lambda c, t: [("ry", [t], -math.pi / 2), ("cz", [c, t], None), ("ry", [t], math.pi / 2)]

    def build(r, scale):
        seq = [("ry", [a], math.pi / 2) for a in range(3)]
        for k in range(r):
            seq += cx(1, 0) + cx(1, 2) + ([("reset", [1], None), ("ry", [1], math.pi / 2)] if k < r - 1 else [])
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
        prog = dict(n_atoms=3, ops=ops)
        return scale_classes(prog, {"loss": scale}) if scale != 1 else prog

    rows = []
    for scale in scales:
        for r in rounds:
            prog = build(r, scale)
            for obs, S in (("data parity X0X2", [0, 2]), ("ancilla X1", [1])):
                a = run_program(prog, pauli2_gone="dark", dark_pauli=truth).expectation(S)
                b = run_program(prog, pauli2_gone="dark", dark_pauli=[0, 0, p_z]).expectation(S)
                s = run_program(prog, pauli2_gone="skip").expectation(S)
                rows.append(dict(observable=obs, scale=scale, rounds=r, model=a, uncorrected=b, shift=b - a, skip_minus_model=s - a))
    return rows


def settings_study(rounds=3) -> dict:
    """The three settings of the lone atom's error on the exact density matrix: `none` (a live atom whose partner is gone is left
    untouched: base PPVM, and a record built with `lone_atom=False`, the default before 2026-11-08), `model` (the Lindblad model's own Pauli error, 1.8e-3,
    `build_record(lone_atom=True)`) and `uncorrected` (the whole single-atom phase is left on it, `with_lone_phase_residual(rec,
    "uncorrected")`). Postselected logical error rate of the two-data-atom parity check of B2 (no atom lost, every ancilla
    readout 0, data parity 1) for the data in |00> and in |11>, and the ancilla-reuse readouts of `leakage_twirl`."""
    from oraql.backend.dm_reference import run_branching
    from oraql.pulse import calibration as CAL
    from scripts.leakage_state_dependent import postselected
    from scripts.leakage_validation import rep_code
    base, _ = T.build_record(generated_at="t", lone_atom=False)
    lone, _ = T.build_record(generated_at="t", lone_atom=True)
    recs = {"none": base, "model": lone, "uncorrected": CAL.with_lone_phase_residual(lone, "uncorrected")}
    rows = {}
    for scale in (1, 5):
        for name, rec in recs.items():
            r = {}
            for ones, lab in ((False, "|00>"), (True, "|11>")):
                acc, pl = postselected(run_branching(rep_code(rounds, scale, True, record=rec, ones=ones)), rounds)
                r[lab] = {"acceptance": acc, P_FAIL_ANY: pl}
            rows[f"{scale}x {name}"] = r
    return rows


def main():
    res = dict(phase=phase_scan(), uncorrected=uncorrected_memory(), settings=settings_study())
    (DESIGN / "leakage_lone_atom_phase.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k, v in res["phase"].items():
        print(f"{k:<24} theta = {v['theta_over_pi']:+.3f} pi; d theta / d(rel. Rabi error) = {v['dtheta_per_relative_rabi_error']:+.2f} rad; "
              f"1% Rabi error -> phase {v['phase_error_for_1pct_rabi_error']:.1e} rad, Z flip {v['z_flip_prob_per_1pct']:.1e}; "
              f"Z flip if uncorrected {v['z_flip_prob_if_uncorrected']:.2f}")
    for k, v in res["settings"].items():
        print(f"{k:<22} P_fail |00> {v['|00>'][P_FAIL_ANY]:.3e}   |11> {v['|11>'][P_FAIL_ANY]:.3e}   acceptance {v['|00>']['acceptance']:.4f}")
    for r in res["uncorrected"]:
        print(f"{r['observable']:<18} x{r['scale']:<3} {r['rounds']} rounds  model {r['model']:+.6f}  uncorrected {r['uncorrected']:+.6f}  shift {r['shift']:+.2e}")


if __name__ == "__main__":
    main()
