# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Is the per-gate twirl good enough for this experiment? (docs/mcp.md, step 5; workflows.md, workflow 8.)

`validate_model(config)` runs one configuration (an experiment base, oraql.lab.experiment) of at most 11 atoms on the
exact density matrix of `oraql.lab.full_dm` twice: with the twirled channels that PPVM samples, and with the untwirled
Lindblad maps of L2 (coherent CZ residual, state-dependent loss, amplitude damping, asymmetric readout). Both are exact,
with no shot noise, under the postselection decoder (a shot is kept when no detector fires and no atom is lost). The
ratio of the two logical errors gives the verdict. Optionally PPVM samples the same program, and its logical error is
compared with the exact twirled value (a check of the sampler, with a z-score).

Needs the extra oraql-lab[validate] (Cirq, QuTiP). Leakage is counted as loss here (full_dm rejects a leaked atom as it
does a lost one), so the check is of the twirl, not of the leakage model (docs/leakage.md).
"""
from __future__ import annotations

import copy
import math

ADEQUATE, MARGINAL = 0.10, 0.30          # |P_L(lindblad) / P_L(twirled) - 1| below: adequate, marginal; above: inadequate


def verdict(rel: float) -> str:
    return "adequate" if abs(rel) < ADEQUATE else "marginal" if abs(rel) < MARGINAL else "inadequate"


def validate_model(config: dict, ppvm_shots: int = 0, seed: int = 1, crosstalk: bool = False,
                   shot_correlated: dict | None = None) -> dict:
    """Exact twirled against exact Lindblad logical error of one configuration, a verdict, and optionally a PPVM check.
    `crosstalk` and `shot_correlated` are the Lindblad options of `full_dm.simulate` (both off by default).
    Returns atoms, twirled and lindblad {acceptance, logical_error}, relative_difference (lindblad / twirled - 1, also
    for acceptance and for the rejected shots), verdict (adequate below 10%, marginal below 30%, otherwise inadequate; on the
    rejected shots when the logical error is 0 on both sides), explanation, notes, and with
    ppvm_shots > 0 a "ppvm" entry {shots, acceptance, logical_error, logical_error_se, z_vs_twirled}."""
    from oraql.lab import full_dm as F
    from oraql.lab import experiment as X
    from oraql.lab import pulses
    from oraql.lab.sinter_ppvm import build, params_of
    cfg = copy.deepcopy(config)
    cfg["compile"] = {**cfg.get("compile", {}), "leakage": "as_loss"}
    cfg["loss"] = True
    cfg.pop("level", None)
    meta = X.tasks_for({"base": cfg, "decoders": ["postselect"]})[0].json_metadata
    b = build(meta)
    e, rec, pr = b["experiment"], b["record"], params_of(meta)
    n = e["native_program"]["n_atoms"]
    if n > F.MAX_ATOMS:
        raise ValueError(f"{n} atoms: the exact check handles at most {F.MAX_ATOMS} atoms; validate a smaller code or fewer rounds")
    proto = pulses.protocol(meta["pulse"], **meta["pulse_params"])     # the pulse the record was built from
    tw = F.simulate_experiment(e, record=rec, noise="twirled", params=pr)
    lb = F.simulate_experiment(e, record=rec, noise="lindblad", params=pr, protocol=proto, crosstalk=crosstalk,
                               shot_correlated=shot_correlated, seed=seed)
    pick = lambda r: {k: r[k] for k in ("acceptance", "logical_error")}
    ratio = lambda x, y: x / y - 1 if y > 0 else (0.0 if x == 0 else float("inf"))
    rel = ratio(lb["logical_error"], tw["logical_error"])
    rel_acc = ratio(lb["acceptance"], tw["acceptance"])
    rel_rej = ratio(1 - lb["acceptance"], 1 - tw["acceptance"])
    detected = tw["logical_error"] == 0 and lb["logical_error"] == 0        # every logical flip is detected: only rejection tests the model
    v = verdict(rel_rej if detected else rel)
    what = (f"rejected shots {100 * rel_rej:+.1f}% (the logical error is 0 on both sides: every logical flip is detected, so the "
            "verdict is on the rejected shots)" if detected else
            f"a logical error {100 * rel:+.1f}% (acceptance {100 * rel_acc:+.2f}%)")
    out = dict(code=meta["code"], rounds=meta["rounds"], basis=meta["basis"], label=meta["label"], atoms=n,
               twirled=pick(tw), lindblad=pick(lb), relative_difference=dict(logical_error=rel, acceptance=rel_acc, rejected=rel_rej),
               verdict=v,
               explanation=(f"The untwirled Lindblad maps give {what} from the twirled channels "
                            f"PPVM samples. Within {100 * ADEQUATE:.0f}% the twirl is "
                            f"adequate for this experiment; above {100 * MARGINAL:.0f}% coherent or non-Pauli errors that "
                            "the twirl drops matter, and PPVM results for it should not be trusted at that level."),
               notes=["Exact density matrix, no shot noise, postselection decoder (no detector fired, no atom lost).",
                      "Leakage is counted as loss in both modes; the leakage model is not what this checks.",
                      f"Lindblad side: crosstalk {'on' if crosstalk else 'off'}, shot-to-shot correlated noise "
                      f"{shot_correlated or 'off'} (options of this check; the twirled side never has them)."])
    if crosstalk:
        out["crosstalk_layers"] = lb["crosstalk_layers"]
    if ppvm_shots:
        from oraql.lab.programs import by_slot
        raw = by_slot(b["run"](b["low"], int(ppvm_shots), seed), b["low"])
        r = b["decoders"]["postselect"].decode(raw)
        kept = int(r.get("accepted", ppvm_shots))
        pl = r["logical_errors"] / kept if kept else float("nan")
        se = math.sqrt(max(pl * (1 - pl), 1 / kept) / kept) if kept else float("nan")
        out["ppvm"] = dict(shots=int(ppvm_shots), acceptance=kept / ppvm_shots, logical_error=pl, logical_error_se=se,
                           z_vs_twirled=(pl - tw["logical_error"]) / se if se else float("nan"))
    return out
