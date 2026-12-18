# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Gate by gate: the physical model, base PPVM and the patched PPVM (docs/ppvm_leakage_report.md, section 4). No PPVM needed.

The physical model is the stack's Lindblad record (`oraql.pulse.twirl`) for the default profile. "Base PPVM" is what PPVM at
864fd47 can express: independent `leakage` and `loss` per atom, `correlated_loss` (loss only), a plain `R`, a two-qubit
Pauli channel that is skipped when either atom is gone. "Patch" is base plus `I_ERROR[leak_loss_joint]` and
`I_ERROR[reset_leakage]`.

Run: python -m scripts.leakage_gate_comparison    (writes design/leakage_gate_comparison.json)
"""
from __future__ import annotations

import itertools
import json

from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.pulse import twirl as T

CELLS = ("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll")


def prim(rec, name):
    return next(p for p in rec["primitives"] if p["primitive"] == name)


def main():
    rec = RC.load()
    cz = prim(rec, "cz")
    leak, lose = cz["p_leak"][0], cz["p_loss"][0] - cz["p_leak"][0]          # per-atom marginals of the joint table
    joint = dict(zip(CELLS, cz["p_out_joint"]))
    marg = {"q": 1 - leak - lose, "k": leak, "l": lose}
    base = {c: marg[c[0]] * marg[c[1]] for c in CELLS}                        # independent channels with the same marginals
    stay_truth, stay_base = 1 - sum(joint.values()), marg["q"] ** 2
    out = {"cz_both_in_qubit": {c: dict(physical=joint[c], base=base[c], ratio=base[c] / joint[c]) for c in CELLS}}
    out["cz_both_in_qubit"]["qq"] = dict(physical=stay_truth, base=stay_base, ratio=stay_base / stay_truth)
    tv = 0.5 * (abs(stay_truth - stay_base) + sum(abs(joint[c] - base[c]) for c in CELLS))
    out["cz_tv_distance_both_in_qubit"] = tv
    out["cz_marginals"] = dict(leak=leak, lose=lose)

    alone = dict(zip(("leak", "lose"), cz["p_out_alone"]))
    out["cz_one_atom_gone"] = {k: dict(physical=alone[k], base=marg["k" if k == "leak" else "l"],
                                       ratio=marg["k" if k == "leak" else "l"] / alone[k]) for k in alone}

    dark, ryd = T.cz_partner_channel(3), T.cz_partner_channel(2)
    keys = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
    p15 = cz["pauli2"]["p"]
    marginal = [sum(p for k, p in zip(keys, p15) if k[1] == c) for c in "XYZ"]
    out["pauli_live_atom_with_partner_gone"] = dict(
        physical_dark_partner=dark["pauli"], physical_partner_in_r=ryd["pauli"], stack_runner_marginal=marginal,
        base_ppvm=[0.0, 0.0, 0.0], patch=[0.0, 0.0, 0.0], both_in_qubit_total=sum(p15),
        departures_partner_in_r=ryd["departures"])

    one = {n: dict(p_leak=prim(rec, n).get("p_leak", [0.0])[0], p_loss=prim(rec, n)["p_loss"][0]) for n in ("rx", "ry", "reset", "move")}
    out["single_atom_primitives"] = one
    out["readout"] = dict(p_leak_reads_one=rec["readout"]["p_leak_reads_one"], p_loss_readout=rec["readout"]["p_loss_readout"])

    # all nine input pairs: total variation distance between the physical kernel and the independent-channel kernel
    def kernel(sa, sb, truth):
        d = {}
        add = lambda k, p: d.__setitem__(k, d.get(k, 0) + p)
        if sa == "q" and sb == "q":
            add(("q", "q"), stay_truth if truth else stay_base)
            for c in CELLS:
                add((c[0], c[1]), joint[c] if truth else base[c])
        elif "q" in (sa, sb):
            a_leak, a_lose = (alone["leak"], alone["lose"]) if truth else (leak, lose)
            live_first = sa == "q"
            for o, p in (("q", 1 - a_leak - a_lose), ("k", a_leak), ("l", a_lose)):
                add((o, sb) if live_first else (sa, o), p)
        else:
            add((sa, sb), 1.0)
        return d

    out["tv_by_input"] = {}
    for sa, sb in itertools.product("qkl", repeat=2):
        t, b = kernel(sa, sb, True), kernel(sa, sb, False)
        out["tv_by_input"][sa + sb] = 0.5 * sum(abs(t.get(k, 0) - b.get(k, 0)) for k in set(t) | set(b))
    (DESIGN / "leakage_gate_comparison.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "cz_both_in_qubit"}, indent=1, default=float))
    for c, v in out["cz_both_in_qubit"].items():
        print(f"{c}  physical {v['physical']:.3e}  base {v['base']:.3e}  base/physical {v['ratio']:.3g}")


if __name__ == "__main__":
    main()
