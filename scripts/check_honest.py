# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Are honest records honest for every physics? `build_record(honest=True)` over profiles and perturbed parameters (Setiawan et al., Eq. 13).

The honest record is fitted to the actual channels of whatever profile, protocol and parameters are in use (`oraql.pulse.honest`), so its
honesty must hold for all of them. For each configuration (every L1 profile, and the default profile with T2*, atom spacing and Rabi
frequency changed), for the averaged record (PPVM's fast path) and the state-dependent one with the lone-atom channel:
  * checked: every fitted channel (the four single-qubit pulses, the CZ pair, the CZ's live atom whose partner is gone) is honest on the
    stabilizer, Bell and Haar test states and at the local search's worst input (`oraql.pulse.honest.assess`, D' >= D within TOL), and the
    honest record lowers to the same channel kinds and lengths as the plain one;
  * reported: the circuit-level picture in the density matrix (`scripts.honest_twirl.evaluate` against the exact pulse map): the benchmark
    circuits' observables, split into decays of preserved observables (ideal value +-1, and survival) and biases of observables with ideal
    value 0, and the logical error of the repetition code. Per-gate honesty does not imply honesty in a circuit when coherent errors add up
    over gates; this shows where it holds. The default profile is also run with the CZ recalibrated on the noisy pulse.

Run: python -m scripts.check_honest [--quick]    (about 40 minutes, writes design/check_honest.json; exits 1 if a gate-level check fails)
--quick checks the default profile alone (the slow tests' check tier, docs/plan_slow_suite.md step 4).
"""
from __future__ import annotations

import json
import math
import sys

from oraql.backend.dm_reference import run_program
from oraql.native import record as RC
from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import honest as H
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV
from scripts.honest_twirl import circuit_set, evaluate, exact_map
from scripts.leakage_twirl import normalised

PROFILES = ("rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024")
PERTURBED = {"T2* = 1.5 us": dict(t2star_rydberg_us=1.5), "T2* = 6 us": dict(t2star_rydberg_us=6.0),
             "spacing 2.5 um": dict(gate_spacing_um=2.5), "Rabi 3.5 MHz": dict(rabi_two_photon_mhz=3.5)}
TOL = 1e-9


def structure(rec):
    return [(c["kind"], len(c["p"])) for c in NZ.noise_for("cz", [0, 1], rec, leakage="track")]


def configurations(quick: bool = False):
    if quick:
        return {(ph.DEFAULT, False): ph.load()}
    out = {(p, False): ph.load(p) for p in PROFILES}
    base = ph.load()
    for name, kw in PERTURBED.items():
        out[(f"{base.profile_id}, {name}", False)] = base.replace(**kw)
    out[(f"{base.profile_id}, recalibrated", True)] = base
    return out


def ideal_values(rec) -> dict:
    out = {}
    for cname, (build, obs) in circuit_set().items():
        prog = build(rec)
        vals = obs(run_program(dict(prog, ops=[dict(o, noise=[]) for o in prog["ops"]])))
        out[cname] = {**normalised(vals), "survival": vals["survival"]}
    return out


def gate_checks(pr, proto, kw, rec, ex):
    """Eq. 13 on the test states for every fitted channel of one honest record."""
    out = {}
    for prim in ("rx", "ry", "r", "global_r"):
        r0, e0 = T.single_record(prim, params=pr)
        fs = T.single_record(prim, params=pr, honest=True)[1]["honest"]
        out[prim] = H.assess(H.single_channel(prim, e0["S"], e0["U"], e0["eps"], r0, pr), fs["p"], fs["lam"], n_test=500)
    plain, pex = T.cz_record(proto, params=pr, **kw)
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    p = T.Miscalibrated(proto, **{pex["calibration"]["knob"]: pex["calibration"]["offset"]}) if kw.get("recalibrate") else proto
    segs = p.segments(om)
    M = H.frame(pex["theta"]) @ H.status_superop(T.seg_superop(segs, 2, V, params=pr), T.seg_superop(segs, 1, 0.0, params=pr), pr)
    shape = plain.get("p_depart_shape")
    fp, fl = ex["honest"]["pair"], ex["honest"]["lone"]
    out["cz pair"] = H.assess(H.cz_pair_channel(M, plain["p_out_joint"], shape, plain["pauli2"]["p"]), fp["p"], fp["lam"], n_test=500)
    out["cz lone"] = H.assess(H.cz_lone_channel(M, plain["p_out_alone"], shape, plain.get("p_lone_pauli")), fl["p"], fl["lam"], n_test=500)
    return out


def check(name, pr, recal) -> dict:
    proto = T.PROTOCOLS[T.default_protocol(pr)]
    out = {}
    for rn, kw in (("averaged", {}), ("sd_lone", dict(state_dependent=True, lone_atom=True))):
        kw = dict(kw, recalibrate=recal)
        rec, ex = T.build_record(proto, params=pr, generated_at="t", honest=True, **kw)
        plain = T.build_record(proto, params=pr, generated_at="t", **kw)[0]
        cz_rec, cz_ex = T.cz_record(proto, params=pr, honest=True, **kw)
        gates = gate_checks(pr, proto, kw, rec, cz_ex)
        ok_gates = all(g["dishonest"] == 0 and g["max_violation"] <= TOL for g in gates.values())
        ok_structure = structure(rec) == structure(plain)
        if recal:
            cal = cz_ex["calibration"]
            M, theta, _ = exact_map(protocol=T.Miscalibrated(proto, **{cal["knob"]: cal["offset"]}), params=pr, theta="noisy")
        else:
            M, theta, _ = exact_map(protocol=proto, params=pr)
        mode = "skip" if rn == "averaged" else "marginal"
        res = evaluate({"honest": (rec, mode), "plain": (plain, mode)}, M, theta, verbose=False, with_diamond=False)
        ideal = ideal_values(rec)
        circ = {}
        for m in ("honest", "plain"):
            under = {"preserved": 0, "bias": 0}
            for cname, row in res["circuits"].items():
                for o, ef, em in zip(row[m]["observables"], row[m]["error_exact"], row[m]["error_model"]):
                    if abs(ef) > 1e-4 and abs(em) < abs(ef) - 1e-12:
                        under["preserved" if abs(ideal[cname][o]) > 0.5 else "bias"] += 1
            circ[m] = dict(under=under, n=sum(r[m]["honesty"]["n"] for r in res["circuits"].values()),
                           logical={lab: res["logical"][lab][m]["model_over_exact"] for lab in res["logical"]})
        out[rn] = dict(ok=ok_gates and ok_structure, gates=gates, structure_unchanged=ok_structure, circuits=circ,
                       pair_lam=cz_ex["honest"]["pair"]["lam"], lone_lam=cz_ex["honest"]["lone"]["lam"])
        worst = min(g["worst_ratio"] for g in gates.values())
        h, p = circ["honest"], circ["plain"]
        print(f"{name:<36} {rn:<9} {'ok' if out[rn]['ok'] else 'FAIL'}: gates dishonest {sum(g['dishonest'] for g in gates.values())}, worst D'/D {worst:.3f}; "
              f"circuits preserved under {h['under']['preserved']} (plain {p['under']['preserved']}), bias {h['under']['bias']} (plain {p['under']['bias']}); "
              + "; ".join(f"P_L {lab} {v - 1:+.0%} (plain {p['logical'][lab] - 1:+.0%})" for lab, v in h["logical"].items()), flush=True)
    return out


def main(argv=None) -> int:
    quick = "--quick" in (sys.argv[1:] if argv is None else argv)
    out = {name: check(name, pr, recal) for (name, recal), pr in configurations(quick).items()}
    ok = all(r["ok"] for c in out.values() for r in c.values())
    out["provenance"] = PV.block(record=RC.load(), options={"assess_haar_inputs": 500, **({"quick": True} if quick else {})},
                                 seeds="fixed in oraql.pulse.honest (fit: seeds 0 and 1; assess: 7)")
    (DESIGN / "check_honest.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("all gates honest" if ok else "honesty check FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
