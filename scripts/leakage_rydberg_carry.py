# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Can an atom left in the Rydberg manifold still matter at its next CZ? A schedule bound, with no simulation.

The model resolves an atom left in the Rydberg manifold ($|r\\rangle$ or $|R'\\rangle$) at the end of its own CZ (default: the
tweezer ejects it at once). If instead it stayed until its next CZ, that gate's partner would take the error of
`twirl.cz_partner_channel(2)` (Z error 0.19 and 27% loss). The manifold clears at rate 1 / ejection time plus the measured
Rydberg decay rate 1 / `rydberg_lifetime_us`, so it survives a gap of dt with probability exp(-dt (1/t_eject + 1/t_life)).
The expected extra faults per shot are bounded by

    sum over CZs and atoms:  P(atom left in the manifold) * P(survives to its next CZ) * (extra error of that CZ)

with the extra error taken as the Pauli error plus the loss of the partner channel (an upper bound: the gate would have
applied the alone rule anyway). The gap is that to the atom's own next CZ in the compiled program; `--dense GAP` replaces
every gap by GAP us, a design without the 200 us moves between layers.

Run: python -m scripts.leakage_rydberg_carry [--dense GAP_US]
"""
from __future__ import annotations

import json
import math
import sys

from oraql.lab import sinter_ppvm as S
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

CLEARING_US = {"instant": 0.0, "4 us": 4.0, "15 us": 15.0, "never": math.inf}
CODES = (("repetition", 3), ("css_4_2_2", 2), ("bacon_shor", 2), ("five_qubit", 2))


def left_in_manifold(params=None) -> float:
    """Probability that an atom of a CZ is left in the Rydberg manifold at the end of the gate (averaged over the
    computational inputs, marginal over the partner)."""
    pr = ph.resolve(params)
    omega = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = T.PROTOCOLS[T.default_protocol(pr)].segments(omega)
    S2 = T.seg_superop(segs, 2, V, params=pr)
    P = T.survival_marginals(S2, 2)["pops"]                     # NL x NL
    return float(P[[2, T.RP], :].sum())


def gaps(prog: dict) -> list[float]:
    """Time from the end of each CZ to the next CZ of the same atom, per (CZ, atom) that has one."""
    ops = sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    out = []
    for i, o in enumerate(ops):
        if o["name"] != "cz":
            continue
        end = o["start_us"] + o["duration_us"]
        for a in o["targets"]:
            nxt = next((p["start_us"] for p in ops[i + 1:] if p["name"] == "cz" and a in p["targets"] and p["start_us"] >= end - 1e-9), None)
            if nxt is not None:
                out.append(nxt - end)
    return out


def main(argv):
    dense = float(argv[argv.index("--dense") + 1]) if "--dense" in argv else None
    pr = ph.load()
    p_left = left_in_manifold(pr)
    cp = T.cz_partner_channel(2)
    extra = sum(cp["pauli"]) + cp["departures"][1]                 # Pauli error plus loss of the partner, upper bound
    life = pr.get("rydberg_lifetime_us")
    cz_pauli = sum(next(p for p in RC.load()["primitives"] if p["primitive"] == "cz")["pauli2"]["p"])
    res = dict(p_left_in_manifold=p_left, extra_error_if_present=extra, rydberg_lifetime_us=life, cz_pauli_error=cz_pauli, dense_gap_us=dense, codes={})
    print(f"P(atom left in the manifold) per CZ = {p_left:.3e}; extra error if present = {extra:.3f}; Rydberg lifetime {life:g} us; "
          f"CZ Pauli error {cz_pauli:.2e}" + (f"; all gaps set to {dense:g} us" if dense else ""))
    print(f"{'code':<11} {'CZs':>4} {'min gap':>8}   " + "  ".join(f"{k:>9}" for k in CLEARING_US) + "    (expected extra faults per shot / expected CZ Pauli faults per shot)")
    for code, rounds in CODES:
        options = {"repetition": {"n": 3}, "bacon_shor": {"L": 4}}.get(code)
        meta = S.task(code=code, code_options=options, rounds=rounds, basis="z", loss=True).json_metadata
        prog = S.build(meta)["experiment"]["native_program"]
        gs = [dense] * len(gaps(prog)) if dense is not None else gaps(prog)
        n_cz = sum(o["name"] == "cz" for o in prog["ops"])
        row = {}
        for name, t_e in CLEARING_US.items():
            rate = (1 / life) + (math.inf if t_e == 0 else (0.0 if math.isinf(t_e) else 1 / t_e))
            surv = [0.0 if math.isinf(rate) else math.exp(-g * rate) for g in gs]
            extra_faults = p_left * extra * sum(surv)
            row[name] = dict(extra_faults_per_shot=extra_faults, relative=extra_faults / (n_cz * cz_pauli) if n_cz else 0.0)
        res["codes"][code] = dict(rounds=rounds, cz=n_cz, min_gap_us=min(gs) if gs else None, **row)
        print(f"{code:<11} {n_cz:>4} {min(gs) if gs else float('nan'):>8.1f}   " + "  ".join(f"{row[k]['relative']:>9.1e}" for k in CLEARING_US))
    out = DESIGN / ("leakage_rydberg_carry_dense.json" if dense else "leakage_rydberg_carry.json")
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
