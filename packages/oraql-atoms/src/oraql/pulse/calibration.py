# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Parameter update from calibration fits (design/03_pulse_calibration.md, section 8). Updates return new objects
(`Params`, records); nothing is changed in place."""
from __future__ import annotations
import copy
import math
from scipy.optimize import brentq
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

DEFAULT_REL_PRIOR = 0.5   # prior sigma = 50% of value for entries without `uncertainty` (assumed values)


def blend(entry: ph.P, fit_value: float, fit_stderr: float, prior_sigma: float | None = None) -> dict:
    """Inverse-variance blend of the old value (prior) and the fit. Returns a ParameterUpdate dict."""
    sp = prior_sigma if prior_sigma is not None else DEFAULT_REL_PRIOR * abs(entry.value)
    w_old = fit_stderr ** 2 / (fit_stderr ** 2 + sp ** 2)           # weight of the prior
    new = w_old * entry.value + (1 - w_old) * fit_value
    if entry.valid_lo is not None and not (entry.valid_lo <= new <= entry.valid_hi):
        raise ValueError(f"update of {entry.name} to {new:g} leaves [{entry.valid_lo:g},{entry.valid_hi:g}]")
    return {"name": entry.name, "old_value": entry.value, "new_value": new, "unit": entry.unit, "prior_weight": w_old}


def apply_updates(updates: list[dict], params: ph.Params | None = None) -> ph.Params:
    """`params` with each ParameterUpdate applied and marked "calibrated"."""
    return ph.resolve(params).replace(source="calibrated", **{u["name"]: u["new_value"] for u in updates})


def cz_error(params: ph.Params | None = None) -> float:
    return 1 - T.cz_record(params=params)[1]["F_avg"]


def infer_from_cz_benchmark(name: str, f_measured: float, lo: float, hi: float, params: ph.Params | None = None) -> float:
    """Value of one parameter that makes the simulated CZ average fidelity equal the measured one (others fixed).
    Under-determined in general: one number cannot separate T2*, lifetime and scattering."""
    pr = ph.resolve(params)

    def g(v):
        return T.cz_record(params=pr.replace(**{name: v}))[1]["F_avg"] - f_measured
    return brentq(g, lo, hi, xtol=1e-6)


def with_lone_phase_residual(record: dict, residual_rad) -> dict:
    """Copy of a record whose CZ leaves a residual Z rotation of `residual_rad` on a live atom whose partner is gone: the calibrated Z
    rotation removes the single-atom phase of the pair gate by `single_atom_phase_rad`, but the lone atom is left with
    `residual_rad` of it (0: removed exactly, the default of the model; `single_atom_phase_rad`: not removed at all; in
    between: a calibration error). Stabilizer simulation twirls the rotation into a Z error with probability sin^2(residual / 2), composed
    with the record's `p_lone_pauli` (created as zero if absent). `residual_rad="uncorrected"` takes the record's whole
    `single_atom_phase_rad`. No non-Clifford operation is introduced."""
    rec = copy.deepcopy(record)
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    if residual_rad == "uncorrected":
        residual_rad = abs(cz["single_atom_phase_rad"])
    px, py, pz = cz.get("p_lone_pauli", [0.0, 0.0, 0.0])
    q, pi_ = math.sin(residual_rad / 2) ** 2, 1.0 - px - py - pz
    # a Z error with probability q after the Pauli channel: X.Z = Y, Y.Z = X, Z.Z = I, I.Z = Z
    cz["p_lone_pauli"] = [px * (1 - q) + py * q, py * (1 - q) + px * q, pz * (1 - q) + pi_ * q]
    rec["approximations"].append({"kind": "other", "note": f"a live atom whose CZ partner is gone is left with a residual Z rotation of {residual_rad:.4g} rad (twirled)"})
    return rec


def scale_record(record: dict, s: float, *, scale_conditional_lone: bool = False) -> dict:
    """Copy of a CalibrationRecord with every error scaled by `s`, for noise sweeps. Phenomenological: it moves along
    one direction (all errors in proportion), which no physical parameter does; gate errors depend on L1 parameters in
    different ways (Rabi noise as its variance, decay through the gate time). Change L1 values for a physical sweep.

    Pauli, loss and readout probabilities are multiplied by s, and so are the CZ's `heating` slopes per
    motional quantum (the quanta themselves are motion, not error); the trap light shift per quantum (`idle.thermal`) scales by sqrt(s),
    as the dephasing it causes goes as its square. Idle rates scale by s (t1 and t2 divided by s), so
    short idles scale linearly too, and leakage scales with loss. The free decay is Gaussian, so t2star is divided by
    sqrt(s) to make the error of a short unechoed wait scale by s as well. Every side of the echo trade-off then scales
    by s, so `idle.echo` and its crossover are kept (the crossover moves by under 1% for s from 0.125 to 5).
    `p_loss_corr` p2 and `p_out_alone` are conditional probabilities and are kept, unless `scale_conditional_lone`
    (a sensitivity check of that choice, review round 2): then they scale by s too. Raises if a scaled channel is no
    longer a distribution. The scale is recorded in `approximations`.

    Imaging dephasing is not scaled: the compiler takes it from the PhysicalParameters document, not from this record."""
    if not s > 0:
        raise ValueError("scale must be positive (idle times t1, t2 are divided by it)")
    rec = copy.deepcopy(record)

    def sc(v):
        return v * s

    for p in rec["primitives"]:
        if "pauli1" in p:
            p["pauli1"] = {k: sc(v) for k, v in p["pauli1"].items()}
            tot = sum(p["pauli1"].values())
        else:
            p["pauli2"]["p"] = [sc(v) for v in p["pauli2"]["p"]]
            tot = sum(p["pauli2"]["p"])
        p["p_loss"] = [sc(v) for v in p["p_loss"]]
        if "p_loss_corr" in p:
            p0, p1, p2 = p["p_loss_corr"]
            p["p_loss_corr"] = [sc(p0), sc(p1), sc(p2) if scale_conditional_lone else p2]
            if sc(p0) + 2 * sc(p1) > 1:
                raise ValueError(f"scale {s:g}: correlated loss of {p['primitive']} is not a distribution")
            if p["p_loss_corr"][2] > 1:
                raise ValueError(f"scale {s:g}: conditional lone loss of {p['primitive']} exceeds 1")
        if "p_leak" in p:
            p["p_leak"] = [sc(v) for v in p["p_leak"]]
        if "p_out_joint" in p:                      # p_out_alone is conditional, like p2, and is kept (unless asked)
            p["p_out_joint"] = [sc(v) for v in p["p_out_joint"]]
            if sum(p["p_out_joint"]) > 1:
                raise ValueError(f"scale {s:g}: joint leak and loss of {p['primitive']} is not a distribution")
        if scale_conditional_lone and "p_out_alone" in p:
            p["p_out_alone"] = [sc(v) for v in p["p_out_alone"]]
            if sum(p["p_out_alone"]) > 1:
                raise ValueError(f"scale {s:g}: lone-atom fates of {p['primitive']} are not a distribution")
        if "p_lone_pauli" in p:
            p["p_lone_pauli"] = [sc(v) for v in p["p_lone_pauli"]]
        if "heating_pauli1" in p:
            p["heating_pauli1"] = {k: sc(v) for k, v in p["heating_pauli1"].items()}
        if "heating_kappa" in p.get("transport", {}):     # Z error per quantum a move's own motion adds (a record before schema 0.8)
            p["transport"]["heating_kappa"] = sc(p["transport"]["heating_kappa"])
        if "heating" in p:                          # the CZ's error slopes per added quantum (schema 0.6, 0.7)
            for part in ("pauli2_per_quantum", "position_pauli2_per_quantum"):
                if part in p["heating"]:
                    p["heating"][part] = [sc(v) for v in p["heating"][part]]
        if tot > 1 or max(p["p_loss"]) > 1:
            raise ValueError(f"scale {s:g}: channel of {p['primitive']} is not a distribution")
    idle = rec["idle"]
    idle["t1_us"] /= s
    idle["t2_us"] /= s
    idle["loss_rate_per_us"] = sc(idle["loss_rate_per_us"])
    if "t2star_us" in idle:
        idle["t2star_us"] /= math.sqrt(s)
    if "thermal" in idle:
        idle["thermal"]["shift_rad_us_per_quantum"] *= math.sqrt(s)
    ro = rec["readout"]
    for k in ("p_flip_0to1", "p_flip_1to0", "p_loss_readout"):
        ro[k] = sc(ro[k])
        if ro[k] > 1:
            raise ValueError(f"scale {s:g}: readout {k} > 1")
    lone = "; the conditional lone-atom departures (p_loss_corr p2, p_out_alone) scaled too" if scale_conditional_lone else ""
    rec["approximations"].append({"kind": "other", "note": f"all error probabilities and idle rates scaled by {s:g} (noise sweep){lone}"})
    return rec
