# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Run the twirl on every L1 profile and compare with the measured CZ fidelity and with Bloqade's default channels.

`python -m scripts.check_profiles` writes design/profile_checks.json and prints design/profile_checks.log.
The Bloqade column (bloqade-circuit, `bloqade.qasm2.dialects.noise.model.MoveNoiseModelABC` defaults) is a
comparison only: those defaults are channel-level numbers for Gemini-type hardware, not physical inputs.
"""
from __future__ import annotations
import json, dataclasses
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.paths import DESIGN

OUT = f"{DESIGN}/profile_checks.json"
TOL_CZ = 0.005   # |model - measured| CZ infidelity accepted, absolute; the twirl model is not fitted to any profile
TOL_BLOCKADE = 1e-3   # noiseless CZ error above this means the L2 protocol does not suit the profile's V/Omega
PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()      # the 15-entry order of 01 section 4


def bloqade_defaults() -> dict:
    try:
        import importlib.metadata as md
        from bloqade.qasm2.dialects.noise import model as m
    except ImportError:
        return {}
    f = {x.name: x.default for x in dataclasses.fields(m.MoveNoiseModelABC) if isinstance(x.default, float)}
    s = lambda k: f[f"{k}_px"] + f[f"{k}_py"] + f[f"{k}_pz"]
    return {"version": md.version("bloqade-circuit"),
            "global_r": s("global"), "rx": s("local"), "cz": s("cz_paired_gate"), "move": s("mover"),
            "cz_loss": f["cz_gate_loss_prob"], "move_loss": f["move_loss_prob"]}


def doppler_split(pr, cz1, ex1) -> dict:
    """The CZ with the Doppler part of T2* independent per atom (the default, `cz1`) against twirl option doppler='common',
    where both atoms share the whole T2*: the share of the T2* variance that is Doppler, and what changes."""
    cz, ex = T.cz_record(params=pr, doppler="common")
    dn = ph.detuning_noise(pr)
    pauli = {f"p_{k}_{m}": r["pauli2"]["p"][PAULI2.index(k)] for k in ("IZ", "ZI", "ZZ") for m, r in (("common", cz), ("per_atom", cz1))}
    return {"sigma_per_atom_rad_us": dn["per_atom"], "sigma_total_rad_us": dn["total"], "share": dn["per_atom"] ** 2 / dn["total"] ** 2,
            "F_avg_common": ex["F_avg"], "F_avg_per_atom": ex1["F_avg"], **pauli,
            "p_loss_common": cz["p_loss"][0], "p_loss_per_atom": cz1["p_loss"][0]}


def profile_channels(pid: str) -> dict:
    pr = ph.load(pid)
    rec, _ = T.build_record(params=pr, generated_at="check_profiles")
    cz, ex = T.cz_spread_record(params=pr)          # the record's CZ: averaged over the pair distance (CalibrationRecord 0.7)
    _, ex0 = T.cz_record(noise=False, params=pr)
    out = {"title": ph.PROFILES[pid].TITLE, "counts": ph.counts(pid),
           "cz": {"protocol": T.default_protocol(pr), "F_avg_model": ex["F_avg"], "F_avg_leak": ex["F_avg_leak"],
                  "F_measured": pr.get("cz_fidelity_measured"),
                  "pauli_sum": sum(cz["pauli2"]["p"]), "p_loss_mean": sum(cz["p_loss"]) / 2, "duration_us": cz["duration_us"],
                  "V_over_omega": ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr) / pr.get("rabi_two_photon_mhz"),
                  "blockade_error": 1 - ex0["F_avg"]}}
    out["doppler"] = doppler_split(pr, *T.cz_record(params=pr))   # both Doppler modes at the gate spacing
    for p in rec["primitives"]:
        if p["primitive"] in ("rx", "global_r", "move"):
            q = p["pauli1"]
            out[p["primitive"]] = {"pauli_sum": q["px"] + q["py"] + q["pz"], "p_loss": p["p_loss"][0], "duration_us": p["duration_us"]}
    out["idle_loss_per_ms"] = 1e3 * rec["idle"]["loss_rate_per_us"]
    return out


if __name__ == "__main__":
    res = {"profiles": {pid: profile_channels(pid) for pid in ph.PROFILES}, "bloqade": bloqade_defaults(), "tol_cz": TOL_CZ}
    ok = True
    notes = []
    for pid, r in res["profiles"].items():
        c = r["cz"]
        d = (1 - c["F_avg_model"]) - (1 - c["F_measured"])
        if c["blockade_error"] > TOL_BLOCKADE:
            flag = "L2-CZ-FINITE-BLOCKADE"     # a protocol limit, reported, not a parameter failure
            notes.append(f"`{pid}`: protocol `{c['protocol']}` has {100 * c['blockade_error']:.2f}% error with noise switched off at "
                         f"$V/\\Omega$ = {c['V_over_omega']:.1f}. Diagnostic `L2-CZ-FINITE-BLOCKADE`: run `python -m oraql.pulse.cz_optimize` for this "
                         f"blockade, register it and add it to `twirl.DEFAULT_ORDER`.")
        else:
            flag = "PASS" if abs(d) <= TOL_CZ else "FAIL"
        ok &= flag != "FAIL"
        print(f"{flag} {pid}: CZ [{c['protocol']}] model 1-F = {100 * (1 - c['F_avg_model']):.3f}% (leak-aware {100 * (1 - c['F_avg_leak']):.3f}%, "
              f"noiseless {100 * c['blockade_error']:.1e}%), measured {100 * (1 - c['F_measured']):.3f}%, "
              f"V/Omega = {c['V_over_omega']:.1f}, loss/atom {c['p_loss_mean']:.2e}, T = {c['duration_us']:.4f} us")
        print(f"     rx {r['rx']['pauli_sum']:.2e} (+loss {r['rx']['p_loss']:.1e}), global_r {r['global_r']['pauli_sum']:.2e}, "
              f"move {r['move']['pauli_sum']:.2e} (+loss {r['move']['p_loss']:.1e}), idle loss {r['idle_loss_per_ms']:.2e}/ms, counts {r['counts']}")
    if res["bloqade"]:
        b = res["bloqade"]
        print(f"bloqade-circuit {b['version']} defaults: rx {b['rx']:.2e}, global_r {b['global_r']:.2e}, cz {b['cz']:.2e}, move {b['move']:.2e}")
    rb = [pid for pid, r in res["profiles"].items() if r["cz"]["blockade_error"] <= TOL_BLOCKADE]
    ratio = {pid: (1 - r["cz"]["F_avg_model"]) / (1 - r["cz"]["F_measured"]) for pid, r in res["profiles"].items() if pid in rb}
    res["finding"] = (f"Every profile whose protocol is exact without noise ({', '.join(f'`{p}`' for p in rb)}) gives a model CZ error of "
                      f"{min(ratio.values()):.2f} to {max(ratio.values()):.2f} of the measured one, with laser noise at its assumed values (1% Rabi, 1 kHz; "
                      "section 9.2). The missing part is common to the profiles: other Rydberg Zeeman states, calibration error and laser "
                      "noise above the assumed level. The Cs gate (`sinusoid_v3p43`, from `oraql.pulse.cz_optimize`) is a pure sinusoidal phase profile "
                      "re-optimised for $V/\\Omega$ = 3.4; its length, 7.90/$\\Omega$, agrees with the 7.85/$\\Omega$ sinusoidal-phase pulse "
                      "of the experiment. The `F_avg` of the twirl assumes trace preservation and so misses leakage/5; the leak-aware value is "
                      "in profile_checks.json. " + " ".join(notes))
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print("ALL OK" if ok else "FAILURES")
    raise SystemExit(0 if ok else 1)
