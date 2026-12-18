# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Circuit-level and process-level diagnostics of the default CZ records against the untwirled pulse map (no honesty definition here).

Honesty and accuracy are defined per gate, input by input, as in Setiawan et al. (arXiv 2311.09305, Eqs. 13 and 14): see
`oraql.pulse.honest` and `scripts.honest_records`. This script measures what the per-gate picture does not: how the three records the stack
can build (`averaged`, `state_dependent`, `sd_lone`, and the averaged one with PPVM's `skip` semantics) differ from the exact
pulse map (`oraql.pulse.honest.status_superop`, every atom in the qubit, leaked or lost) in circuits and in diamond distance.

  * One CZ: errors of the 15 two-qubit Paulis on 36 product stabilizer inputs and 4 Bell inputs, unnormalised (loss counts) and conditioned
    on survival; half the diamond distance to the ideal CZ (a lower bound, maximisation over pure inputs with an ancilla).
  * Circuits: the Z products at the end of the GHZ chains and the reuse circuit, the X products of the ancilla-reuse memory, conditioned
    on survival, and the survival; the postselected logical error of the repetition code. The error of an observable is its value minus its
    value with an ideal CZ and everything else unchanged; a model "underestimates" where its error is smaller in magnitude.
  * `CZ^n` on |++>, the circuit sensitive to coherent errors: the ideal gate is the identity there, and a coherent conditional-phase
    error adds in amplitude where the twirled one adds in probability.

Run: python -m scripts.honest_twirl      (about 4 minutes, writes design/honest_twirl.json)
"""
from __future__ import annotations

import functools
import itertools
import json
import math

import numpy as np

from oraql.backend.dm_reference import DM, _ideal, _noise, run_branching, run_program
from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import honest as H
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV
from scripts.leakage_state_dependent import postselected
from scripts.leakage_twirl import build_superop, ghz_program, memory_program, normalised, untwirled, zproducts
from scripts.leakage_validation import rep_code
from scripts.repump_importance import program as reuse_program

D4 = 4
P1 = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)]
P2 = [np.kron(a, b) for a in P1 for b in P1]
LABELS = ["".join(p) for p in itertools.product("IXYZ", repeat=2)]
CZ = np.diag([1, 1, 1, -1]).astype(complex)
FLOOR = 1e-4                                   # an error below this is not counted (ratios of noise are meaningless)


# ------------------------------------------------------------------------------------------------- the maps
def exact_map(protocol=None, params=None, flags=None, theta="noiseless"):
    """(raw superoperator of the pulse on a pair of 4-level atoms, calibrated single-atom phase theta, params). `flags` switches noise
    sources off as in `twirl.cz_record` (`scatter`, `decay`, `dephase`, `phase`, `intensity` = False; `noise=False` switches all off).
    `theta`: the Z correction from the noiseless pulse (the default record's) or from the noisy one (an honest record's)."""
    f = {**dict(scatter=True, decay=True, dephase=True, phase=True, intensity=True, noise=True), **(flags or {})}
    pr = ph.resolve(params)
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = (T.PROTOCOLS[T.default_protocol(pr)] if protocol is None else protocol).segments(om)
    kw = dict(cops_fn=functools.partial(T.cops_atom, scatter=f["scatter"], decay=f["decay"], phase=f["phase"]),
              quasi_static=f["dephase"], intensity=f["intensity"], noise=f["noise"], params=pr)
    S2 = T.seg_superop(segs, 2, V, **kw)
    th = T.ideal_cz_phase(T.seg_superop(segs, 2, V, noise=False, params=pr) if theta == "noiseless" else S2)[0]
    return build_superop(S2, T.seg_superop(segs, 1, 0.0, **kw), pr), th, pr


def records(protocol=None, params=None, flags=None) -> dict:
    """The records of the stack: the three twirled ones and, without `flags`, the honest one (with and without its lone Pauli, the
    latter as PPVM runs it); `flags` as in `exact_map` (the CZ entry of the three is rebuilt with those sources off)."""
    pr, kw = ph.resolve(params), dict(protocol_name=protocol, params=params, generated_at="t")
    out = {"averaged": T.build_record(lone_atom=False, **kw)[0], "state_dependent": T.build_record(state_dependent=True, lone_atom=False, **kw)[0],
           "sd_lone": T.build_record(state_dependent=True, lone_atom=True, **kw)[0]}
    if not flags:                                # the record build_record(honest=True) makes; PPVM skips the lone Pauli without it
        out["honest"] = T.build_record(honest=True, **kw)[0]
        out["honest (PPVM: skip)"] = (T.build_record(honest=True, lone_atom=False, **kw)[0], "skip")
    if flags:
        proto = T.PROTOCOLS[T.default_protocol(pr)] if protocol is None else protocol
        for name, sd, lone in (("averaged", False, False), ("state_dependent", True, False), ("sd_lone", True, True)):
            cz = T.cz_record(proto, params=params, state_dependent=sd, lone_atom=lone, **flags)[0]
            if lone and not (np.isfinite(cz["p_lone_pauli"]).all() and min(cz["p_lone_pauli"]) >= 0 and sum(cz["p_lone_pauli"]) <= 1):    # no departure left to condition on
                cz["p_lone_pauli"] = [0.0, 0.0, 0.0]
            out[name]["primitives"] = [cz if p["primitive"] == "cz" else p for p in out[name]["primitives"]]
    return out


def calibrated(M, theta):
    """The pulse map followed by Rz(-theta) on each atom, the form in which it replaces `CZ + noise`."""
    return H.frame(theta) @ M


cz_superop = H.cz_status


def twirled_map(rec: dict, mode: str = "marginal") -> np.ndarray:
    """The record's CZ (ideal CZ, then its channels) as a (256, 256) superoperator, from the density-matrix reference. `mode` is the
    reference's `pauli2_gone`: "marginal" (the stack's runners) or "skip" (PPVM: no Pauli error on a live atom whose partner is gone)."""
    ch = NZ.noise_for("cz", [0, 1], rec, leakage="track")
    M = np.zeros((D4 ** 4, D4 ** 4), complex)
    for ia, ib, ja, jb in itertools.product(range(D4), repeat=4):
        dm = DM(2, leakage=True, pauli2_gone=mode)
        dm.rho[:] = 0
        dm.rho[ia, ib, ja, jb] = 1
        _ideal(dm, dict(name="cz", targets=[0, 1]), True)
        for c in ch:
            _noise(dm, c)
        M[:, ((ia * D4 + ib) * D4 + ja) * D4 + jb] = dm.rho.reshape(-1)
    return M


def act(M, rho):
    return (M @ rho.reshape(-1)).reshape(D4, D4, D4, D4)


def embed(op4):
    r = np.zeros((D4,) * 4, complex)
    r[:2, :2, :2, :2] = op4.reshape(2, 2, 2, 2)
    return r


def qblock(rho):
    return rho[:2, :2, :2, :2].reshape(4, 4)


def qubit_ptm(M) -> np.ndarray:
    """(16, 16) PTM of the error channel N, E = N o CZ, on the qubit block (both atoms kept): R_ij = Tr[P_i E(CZ^+ P_j CZ)] / 4."""
    R = np.zeros((16, 16))
    for j, Pj in enumerate(P2):
        out = qblock(act(M, embed(CZ.conj().T @ Pj @ CZ)))
        for i, Pi in enumerate(P2):
            R[i, j] = np.real(np.trace(Pi @ out)) / 4
    return R


# ------------------------------------------------------------------------------------------------- one CZ
def stabilizer_inputs():
    """36 product stabilizer states and the 4 Bell states of two qubits, as 4x4 density matrices with names."""
    single = []
    for k, name in ((1, "X"), (2, "Y"), (3, "Z")):
        for s in (+1, -1):
            single.append(((np.eye(2) + s * P1[k]) / 2, f"{'+' if s > 0 else '-'}{name}"))
    states = [(np.kron(a, b), f"{na}{nb}") for (a, na), (b, nb) in itertools.product(single, repeat=2)]
    for name, v in (("phi+", [1, 0, 0, 1]), ("phi-", [1, 0, 0, -1]), ("psi+", [0, 1, 1, 0]), ("psi-", [0, 1, -1, 0])):
        v = np.array(v, complex) / math.sqrt(2)
        states.append((np.outer(v, v.conj()), name))
    return states


def gate_errors(M, states):
    """Per state and Pauli (15 non-identity and the survival): unnormalised error, error conditioned on survival, ideal value."""
    err_u, err_c, ideal = [], [], []
    for rho, _ in states:
        out = qblock(act(M, embed(rho)))
        surv = np.real(np.trace(out))
        rid = CZ @ rho @ CZ.conj().T
        eu, ec, idv = [], [], []
        for P in P2[1:]:
            v, w = np.real(np.trace(P @ out)), np.real(np.trace(P @ rid))
            eu.append(v - w)
            ec.append(v / surv - w)
            idv.append(w)
        eu.append(surv - 1)
        ec.append(0.0)
        idv.append(1.0)
        err_u.append(eu), err_c.append(ec), ideal.append(idv)
    return np.array(err_u), np.array(err_c), np.array(ideal)


def honesty_stats(ef, em, mask=None):
    """H_obs of arrays of errors of the exact map (`ef`) and of the model (`em`) over the same observables."""
    ef, em = np.abs(np.asarray(ef, float)), np.abs(np.asarray(em, float))
    m = ef > FLOOR if mask is None else (ef > FLOOR) & mask
    if not m.any():
        return dict(n=0, n_under=0, n_under_10pct=0, worst_ratio=None, max_deficit=0.0, max_error_exact=0.0, max_error_model=0.0, median_ratio=None)
    r = em[m] / ef[m]
    return dict(n=int(m.sum()), n_under=int((r < 1 - 1e-9).sum()), n_under_10pct=int((r < 0.9).sum()), worst_ratio=float(r.min()), median_ratio=float(np.median(r)),
                max_deficit=float(np.max(np.clip(ef[m] - em[m], 0, None))), max_error_exact=float(ef[m].max()), max_error_model=float(em[m].max()))


diamond_lb = H.diamond_lb


def strip_cz(prog):
    return dict(prog, ops=[dict(o, noise=[]) if o["name"] == "cz" else o for o in prog["ops"]])


def sequence_program(seq, n, rec):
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


def cz_power_program(n_cz, rec):
    """|++>, n CZ gates (n even: the identity), back to the Z basis and measured."""
    seq = [("ry", [a], math.pi / 2) for a in (0, 1)] + [("cz", [0, 1], None)] * n_cz + [("ry", [a], -math.pi / 2) for a in (0, 1)] + [("measure", [a], None) for a in (0, 1)]
    return sequence_program(seq, 2, rec)


def _xobs(dm):
    return {"X0X2": dm.expectation([0, 2]), "X1": dm.expectation([1]), "survival": dm.expectation([])}


def circuit_set():
    return {
        "GHZ-3 chain": (lambda r: ghz_program(3, r), lambda dm: zproducts(dm, 3)),
        "GHZ-4 chain": (lambda r: ghz_program(4, r), lambda dm: zproducts(dm, 4)),
        "GHZ-3 with a reset and reuse": (lambda r: reuse_program(1, r, 1, True), lambda dm: zproducts(dm, 3)),
        "ancilla-reuse X memory, 2 rounds": (lambda r: memory_program(2, r), _xobs),
        "ancilla-reuse X memory, 4 rounds": (lambda r: memory_program(4, r), _xobs),
        **{f"CZ^{n} on |++>": ((lambda r, n=n: cz_power_program(n, r)), (lambda dm: zproducts(dm, 2))) for n in (2, 8, 32)},
    }


def circuit_errors(build, obs, rec, M, theta, mode="marginal"):
    """Errors (normalised by survival, plus the survival itself) of the exact map and of the twirled `rec` against an ideal CZ."""
    ref = obs(run_program(strip_cz(build(rec))))
    nref = normalised(ref)
    out = {}
    for label, vals in (("exact", obs(run_program(untwirled(build(rec), M, theta)))), ("model", obs(run_program(build(rec), pauli2_gone=mode)))):
        nv = normalised(vals)
        out[label] = {**{k: nv[k] - nref[k] for k in nv}, "survival": vals["survival"] - ref["survival"]}
    return out


def logical(rec, M, theta, ones, mode="marginal"):
    ref = postselected(run_branching(strip_cz(rep_code(3, 1, True, record=rec, ones=ones))), 3)[1]
    un = postselected(run_branching(untwirled(rep_code(3, 1, True, record=rec, ones=ones), M, theta)), 3)[1]
    tw = postselected(run_branching(rep_code(3, 1, True, record=rec, ones=ones), pauli2_gone=mode), 3)[1]
    return dict(ideal_cz=ref, exact=un, model=tw, model_over_exact=tw / un, excess_ratio=(tw - ref) / (un - ref) if un != ref else None)


def evaluate(models: dict, M, theta, circuits=None, with_diamond=True, verbose=True) -> dict:
    """Honesty of the records `models` (name -> record) against the exact map `M` (raw pulse map, calibrated phase `theta`)."""
    Mfull = calibrated(M, theta)
    states = stabilizer_inputs()
    fu, fc, fid = gate_errors(Mfull, states)
    preserved = np.abs(fid) > 1 - 1e-9
    out = dict(gate={}, circuits={}, logical={})
    if with_diamond:
        out["gate"]["exact"] = dict(epsilon_diamond_lb=diamond_lb(Mfull, cz_superop()))
    split = {n: (m if isinstance(m, tuple) else (m, "marginal")) for n, m in models.items()}     # name -> (record, pauli2_gone)
    for name, (rec, mode) in split.items():
        Mm = twirled_map(rec, mode)
        mu, mc, _ = gate_errors(Mm, states)
        g = dict(unnormalised=honesty_stats(fu, mu), conditional=honesty_stats(fc, mc),
                 unnormalised_preserved=honesty_stats(fu, mu, preserved), unnormalised_unpreserved=honesty_stats(fu, mu, ~preserved),
                 conditional_preserved=honesty_stats(fc, mc, preserved), conditional_unpreserved=honesty_stats(fc, mc, ~preserved))
        if with_diamond:
            g["epsilon_diamond_lb"] = diamond_lb(Mm, cz_superop())
            g["distance_to_exact_diamond_lb"] = diamond_lb(Mm, Mfull)
        out["gate"][name] = g
        if verbose:
            print(f"gate {name:<16} H_obs unnormalised: {g['unnormalised']['n_under']}/{g['unnormalised']['n']} under; conditional {g['conditional']['n_under']}/{g['conditional']['n']}; "
                  + (f"eps_diamond {g['epsilon_diamond_lb']:.2e} (exact {out['gate']['exact']['epsilon_diamond_lb']:.2e})" if with_diamond else ""), flush=True)
    for cname, (build, obs) in (circuits or circuit_set()).items():
        row = {}
        for name, (rec, mode) in split.items():
            e = circuit_errors(build, obs, rec, M, theta, mode)
            keys = [k for k in e["exact"]]
            ef = [e["exact"][k] for k in keys]
            em = [e["model"][k] for k in keys]
            row[name] = dict(honesty=honesty_stats(ef, em), observables=keys, error_exact=ef, error_model=em)
        out["circuits"][cname] = row
        if verbose:
            print(f"{cname:<34}" + "  ".join(f"{n}: {r['honesty']['n_under']}/{r['honesty']['n']} under, worst x{r['honesty']['worst_ratio'] or 0:.2f}" for n, r in row.items()), flush=True)
    for ones, lab in ((False, "|00>"), (True, "|11>")):
        out["logical"][lab] = {name: logical(rec, M, theta, ones, mode) for name, (rec, mode) in split.items()}
        if verbose:
            print(f"P_fail data {lab}: " + "; ".join(f"{n} {v['model']:.2e} vs exact {v['exact']:.2e} ({v['model_over_exact'] - 1:+.0%})" for n, v in out["logical"][lab].items()), flush=True)
    return out


def study():
    M, theta, _ = exact_map()
    recs = records()
    recs["averaged (PPVM: skip)"] = (recs["averaged"], "skip")
    out = dict(protocol=T.default_protocol(), theta_rad=float(theta), floor=FLOOR, results=evaluate(recs, M, theta),
               diamond_restarts_check={str(r): diamond_lb(calibrated(M, theta), cz_superop(), restarts=r, seed=3) for r in (1, 5, 30)})
    out["provenance"] = PV.block(record=recs["averaged"], options={"records": sorted(recs), "protocol": out["protocol"]},
                                 seeds="none: exact density-matrix evaluation; diamond_lb restarts seed 3")
    (DESIGN / "honest_twirl.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    study()
