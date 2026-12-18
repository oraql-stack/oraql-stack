# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Honesty and accuracy of every channel of the record, in the sense of Setiawan et al. (arXiv 2311.09305, Eqs. 13 and 14).

For each one- and two-qubit channel of the default profile, three records against the actual channel (the Lindblad map as the record
builder computes it; the CZ as calibrated, with recalibration off and on, and with and without state-dependent departures):
  * `twirl`: the default record (the Pauli twirl and the averaged departures);
  * `gain`: the paper's family, the twirl's error probabilities times the smallest gain g that is honest (departures unchanged);
  * `honest`: `oraql.pulse.honest.fit`, what `build_record(honest=True)` stores.
Columns (`oraql.pulse.honest.assess`): inputs on which the record is dishonest (D' < D) out of the stabilizer, Bell and Haar states; the
largest violation of honesty the local search finds; the worst and the Haar-mean ratio D'/D; the paper's accuracy ratio
<D(ideal, actual) / D(actual, record)> and the ratio of the means; the mean infidelity of record to actual output; half diamond distances.
The idle and the transport use the closed form `honest_idle` in the record; here it is compared with the fit as well. The reset has no
physical model beyond its record entry, and the readout is a classical flip (honest: the larger of the two flips), so neither is fitted.

Run: python -m scripts.honest_records      (about 15 minutes, writes design/honest_records.json)
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import honest as H
from oraql.pulse import twirl as T
from oraql.testing import provenance as PV

LAMBDAS = [round(0.80 + 0.05 * k, 2) for k in range(15)]     # 0.80 ... 1.50, the scan of Paper 2 Fig. 14


def rows(ch, fitted=None):
    """twirl, gain and honest rows of one channel; `fitted` = (p, lam) when the record's own fit is given."""
    out = dict(twirl=H.assess(ch, ch.p0, 1.0))
    g = H.gain_baseline(ch)
    out["gain"] = dict(g=g["g"], **(H.assess(ch, g["p"], 1.0) if g["p"] is not None else {}))
    if fitted is None:
        f = H.fit(ch)
        fitted = (f["p"], f["lam"])
    out["honest"] = dict(lam=float(fitted[1]), p=[float(x) for x in fitted[0]], **H.assess(ch, *fitted))
    return out


def line(name, r):
    def cell(k):
        x = r[k]
        return f"{x['dishonest']}/{x['inputs']} worst {x['worst_ratio']:.3f} mean {x['haar_mean_ratio']:.3f} infid {x['mean_infidelity_to_actual']:.2e}"
    print(f"{name:<34} twirl: {cell('twirl')} | gain {('g=%.3g: ' % r['gain']['g'] + cell('gain')) if r['gain']['g'] else 'none honest'} | honest lam={r['honest']['lam']:.3f}: {cell('honest')}", flush=True)


def cz_channels(pr, state_dependent, recalibrate):
    proto = T.PROTOCOLS[T.default_protocol(pr)]
    rec, ex = T.cz_record(proto, params=pr, state_dependent=state_dependent, lone_atom=True, recalibrate=recalibrate)
    hrec, hex_ = T.cz_record(proto, params=pr, state_dependent=state_dependent, lone_atom=True, recalibrate=recalibrate, honest=True)
    if recalibrate:
        proto = T.Miscalibrated(proto, **{ex["calibration"]["knob"]: ex["calibration"]["offset"]})
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = proto.segments(om)
    S2, S1 = T.seg_superop(segs, 2, V, params=pr), T.seg_superop(segs, 1, 0.0, params=pr)
    M = H.frame(ex["theta"]) @ H.status_superop(S2, S1, pr)
    shape = rec.get("p_depart_shape")
    fp, fl = hex_["honest"]["pair"], hex_["honest"]["lone"]
    return {"pair": (H.cz_pair_channel(M, rec["p_out_joint"], shape, rec["pauli2"]["p"]), (fp["p"], fp["lam"])),
            "lone, no lone Pauli (PPVM)": (H.cz_lone_channel(M, rec["p_out_alone"], shape, None), None),
            "lone, p_lone_pauli": (H.cz_lone_channel(M, rec["p_out_alone"], shape, rec["p_lone_pauli"]), (fl["p"], fl["lam"]))}, dict(
        epsilon_diamond_actual=float(hrec["epsilon_diamond"]), conditional_phase_error_rad=float(H.conditional_phase_error(S2)))


def worst_ratio(ch, p, lam, n_test=2000, seed=7) -> float:
    """`assess`'s worst D'/D over the stabilizer, Bell and Haar inputs (D > 1e-8), without its other diagnostics."""
    states = list(H.stabilizer_states(ch.n)) + list(H.haar(ch.n, n_test, seed))
    best = math.inf
    for psi in states:
        d = 1 - min(ch.f_actual(psi))
        if d > 1e-8:
            best = min(best, (1 - p @ ch.a_record(psi, lam)) / d)
    return float(best)


def lambda_scan(ch) -> dict:
    """worst D'/D against the departure factor lam: (a) the twirl's Pauli probabilities with the departures times lam; (b) the closest
    honest Pauli probabilities at that lam (`fit_at`, refined, with `fit`'s samples and screen). Shows that the departure factor alone
    does not make the twirl honest: the Pauli probabilities have to move as well."""
    samples, cuts0, screen = H.haar(ch.n, 192, 0), H.stabilizer_states(ch.n), list(H.haar(ch.n, 1024, 1))
    rows_ = []
    for lam in LAMBDAS:
        _, p, _, v = H.fit_at(ch, lam, samples, cuts0, screen=screen, refine=True)
        rows_.append(dict(lam=lam, worst_ratio_twirl=worst_ratio(ch, ch.p0, lam), worst_ratio_honest=worst_ratio(ch, p, lam),
                          honest_violation=float(v), honest_found=bool(v <= H.FIT_TOL)))
    return dict(lambdas=LAMBDAS, rows=rows_)


def spread_pair_channel(pr):
    """The CZ with both atoms in the qubit, averaged over the pair distance as the record is (`cz_spread_record`, default flags):
    the actual map is the weighted mean of the status superoperators at the three distances, each in the frame of the phase
    calibrated at the gate spacing (the lab calibrates once); the twirled record is the mixed entry. Also returns the mixed entry
    of the honest record, which `build_record(honest=True)` stores (each node fitted, then mixed)."""
    proto = T.PROTOCOLS[T.default_protocol(pr)]
    rec, ex = T.cz_spread_record(proto, params=pr, lone_atom=True)
    hrec, _ = T.cz_spread_record(proto, params=pr, lone_atom=True, honest=True)
    _, ex0 = T.cz_record(proto, params=pr, lone_atom=True)
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    segs = proto.segments(om)
    S1 = T.seg_superop(segs, 1, 0.0, params=pr)
    sp = rec["position_spread"]
    M = sum(w * H.frame(ex0["theta"]) @ H.status_superop(T.seg_superop(segs, 2, 2 * math.pi * ph.interaction_mhz(r, params=pr), params=pr), S1, pr)
            for r, w in zip(sp["spacing_um"], sp["weights"]))
    twirl = H.cz_pair_channel(M, rec["p_out_joint"], rec.get("p_depart_shape"), rec["pauli2"]["p"])
    stored = H.cz_pair_channel(M, hrec["p_out_joint"], hrec.get("p_depart_shape"), hrec["pauli2"]["p"])
    return twirl, stored, dict(position_spread=sp, theta_rad=float(ex0["theta"]))


def study():
    pr = ph.load()
    out = dict(profile=pr.profile_id, tol=H.TOL, channels={})
    for prim in ("rx", "ry", "r", "global_r"):
        rec, ex = T.single_record(prim, params=pr)
        hrec, hex_ = T.single_record(prim, params=pr, honest=True)
        r = rows(H.single_channel(prim, ex["S"], ex["U"], ex["eps"], rec, pr), (hex_["honest"]["p"], hex_["honest"]["lam"]))
        out["channels"][prim] = r
        line(prim, r)
    t1, t2 = pr.get("t1_ground_us"), pr.get("t2_ground_us")
    for name, t in (("idle 1 ms", 1e3), ("idle 100 ms", 1e5), (f"move ({pr.get('move_duration_us'):g} us, without heating)", pr.get("move_duration_us"))):
        ch = H.idle_channel(t, t1, t2)
        h = H.honest_idle(t, t1, t2)
        r = rows(ch, (np.array([1 - h["px"] - h["py"] - h["pz"], h["px"], h["py"], h["pz"]]), 1.0))
        f = H.fit(ch)
        r["fit"] = dict(p=[float(x) for x in f["p"]], **H.assess(ch, f["p"], 1.0))
        out["channels"][name] = r
        line(name, r)
        print(f"{'':<34} closed form against the fit: mean infidelity {r['honest']['mean_infidelity_to_actual']:.3e} vs {r['fit']['mean_infidelity_to_actual']:.3e}", flush=True)
    for sd in (False, True):
        for recal in (False, True):
            t0 = time.time()
            chans, info = cz_channels(pr, sd, recal)
            for cname, (ch, fitted) in chans.items():
                name = f"CZ {cname}{', state-dependent' if sd else ''}{', recalibrated' if recal else ''}"
                r = rows(ch, fitted)
                r.update(info)
                out["channels"][name] = r
                line(name, r)
            print(f"   ({time.time() - t0:.0f} s)", flush=True)
    t0 = time.time()
    ch, stored, info = spread_pair_channel(pr)
    r = rows(ch)                                 # twirl, gain and the honest fit on the averaged channel itself
    r["stored_honest"] = H.assess(stored, stored.p0, 1.0)      # the record build_record(honest=True) stores, as stored
    r.update(info)
    out["channels"]["CZ pair, position-averaged"] = r
    line("CZ pair, position-averaged", r)
    x = r["stored_honest"]
    print(f"{'':<34} stored honest record: {x['dishonest']}/{x['inputs']} worst {x['worst_ratio']:.4f}, search max violation "
          f"{x['max_violation']:.2e}, Sym2 certified {x['sym2_certificate']['certified']} ({time.time() - t0:.0f} s)", flush=True)
    nominal = cz_channels(pr, False, False)[0]["pair"][0]
    out["lambda_scan"] = {"CZ pair": lambda_scan(nominal), "CZ pair, position-averaged": lambda_scan(ch)}
    for k, v in out["lambda_scan"].items():
        print(f"lambda scan {k}: " + "; ".join(f"{r_['lam']:.2f} {r_['worst_ratio_twirl']:.4f}/{r_['worst_ratio_honest']:.4f}" for r_ in v["rows"]), flush=True)
    ro = pr.get
    out["readout"] = dict(p_flip_0to1=ro("readout_flip_0to1"), p_flip_1to0=ro("readout_flip_1to0"))     # the channel itself in every record
    out["provenance"] = PV.block(record=RC.load(), options={"profile": pr.profile_id, "haar_inputs": "assess: 2000 (two qubits) or 1000, seed 7",
                                                            "lambda_scan": "worst_ratio over stabilizer, Bell and 2000 Haar states, seed 7"},
                                 seeds="fixed in oraql.pulse.honest (fit: seeds 0 and 1; assess: 7)")
    (DESIGN / "honest_records.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    study()
