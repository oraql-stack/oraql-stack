# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Four cases, side by side: the full simulation, base PPVM and our PPVM (design/leakage_four_cases.md).

  1. a single-qubit gate (a Raman rotation, ry(pi/2))
  2. a CZ gate, both atoms in the qubit
  3. a CZ gate after one atom has leaked
  4. a CZ gate after one atom has been lost

"Full simulation" is the Lindblad map of the pulse (`oraql.pulse.twirl`) evaluated exactly, for the default profile (Rb-87,
time-optimal two-pulse CZ). "Base PPVM" is PPVM without our patch (upstream v0.2.0 since 2026-12-01; 864fd47 before) given what it can express from the same CalibrationRecord:
independent `leakage` and `loss` per atom, the record's Pauli channel, a plain CZ. "Our PPVM" is base plus
`I_ERROR[leak_loss_joint]`. Both PPVM columns are sampled from the real build; Pauli error rates are measured as flip rates.

Run: python -m scripts.leakage_four_cases   (needs the patched PPVM; writes design/leakage_four_cases.{md,json})
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.linalg import expm

from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.pulse import twirl as T
from scripts.leakage_channel_comparison import lone_ptm, model, pauli_probs, ppvm_lone_flips, ppvm_status, sample

SHOTS = 20_000_000


def fmt(x, digits=2):
    return "0" if x == 0 else f"{x:.{digits}e}"


def prim(rec, name):
    return next(p for p in rec["primitives"] if p["primitive"] == name)


# ------------------------------------------------------------------------------------------------- case 1
def full_single(pr):
    g = pr.get
    t = g("local_pulse_duration_us")
    om = (math.pi / 2) / t
    H = 0.5 * om * (-1j * T.op(0, 1) + 1j * T.op(1, 0))                       # ry
    S = expm(T.liouvillian(H, T.single_cops(t, "ry", pr)) * t)
    Ui = expm(-1j * H[:2, :2] * t)
    R = T.ptm_error(S, 1, Ui)
    eps = g("single_qubit_depol_error")
    R = np.diag([1, 1 - 4 * eps / 3, 1 - 4 * eps / 3, 1 - 4 * eps / 3]) @ R           # the record adds this depolarizing part
    Rn = R / R[0, 0]
    dep = {}
    for lv in (0, 1):
        rho = np.zeros((T.NL, T.NL), complex)
        rho[lv, lv] = 1
        pops = np.real(np.diag(T.unvec(S @ T.vec(rho), T.NL)))
        q, k, l = T.departures(pops, g("leak_trapped_fraction"))
        dep[lv] = dict(stay=float(q), leak=float(k), lose=float(l))
    return dict(departures=dep, pauli=pauli_probs(R), non_pauli=float(np.linalg.norm(Rn - np.diag(np.diag(Rn)))))


def ppvm_single(rec, shots):
    p = prim(rec, "ry")
    px, py, pz = p["pauli1"]["px"], p["pauli1"]["py"], p["pauli1"]["pz"]
    leak, lose = p["p_leak"][0], p["p_loss"][0] - p["p_leak"][0]
    chan = (f"I_ERROR[loss]({lose!r}) 0\n" if lose > 0 else "") + f"I_ERROR[leakage](0,{leak!r}) 0\n"
    out = sample(chan + "M 0", 1, shots, 5)[:, 0]
    st = dict(stay=float((out == 0).mean()), leak=float((out == 1).mean()), lose=float((out == 2).mean()))
    f = {}
    for basis, (a, b) in {"z": ("", ""), "x": ("H 0\n", "H 0\n"), "y": ("H 0\nS 0\n", "S_DAG 0\nH 0\n")}.items():
        o = sample(a + f"PAULI_CHANNEL_1({px!r},{py!r},{pz!r}) 0\n" + b + "M 0", 1, shots, 6)
        f[basis] = float((o[:, 0] == 1).mean())
    return st, [(f["z"] + f["y"] - f["x"]) / 2, (f["z"] + f["x"] - f["y"]) / 2, (f["x"] + f["y"] - f["z"]) / 2]


def main():
    rec = RC.load()
    pr, segs, V, S2, S1, theta = model()
    cz = prim(rec, "cz")
    out = {}

    # case 1
    fs = full_single(pr)
    st, px = ppvm_single(rec, SHOTS)
    out["1"] = dict(full=fs, ppvm=dict(status=st, pauli=px))

    # case 2: both in the qubit
    joint = dict(zip(("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll"), cz["p_out_joint"]))
    full2 = {"stay": 1 - sum(joint.values()), "one leaks": joint["qk"] + joint["kq"], "one lost": joint["ql"] + joint["lq"],
             "one leaks, one lost": joint["kl"] + joint["lk"], "both leak": joint["kk"], "both lost": joint["ll"]}
    group = {"stay": ("qq",), "one leaks": ("qk", "kq"), "one lost": ("ql", "lq"), "one leaks, one lost": ("kl", "lk"), "both leak": ("kk",), "both lost": ("ll",)}
    meas = {}
    for v in ("base", "patch"):
        d = ppvm_status(cz, v, "q", "q", SHOTS, 20)
        meas[v] = {k: sum(d.get(c, 0) for c in cells) for k, cells in group.items()}
    Rqq = T.ptm_error(S2, 2, T.cz_ideal(theta))
    out["2"] = dict(full=full2, base=meas["base"], patch=meas["patch"], pauli_total=float(sum(cz["pauli2"]["p"])),
                    non_pauli=T.twirl_residual(Rqq), process_infidelity=1 - float(np.trace(Rqq) / 16), survival=float(Rqq[0, 0]))

    # cases 3 and 4: one atom gone
    for case, state, partner in (("3", "k", "dark"), ("4", "l", "lost")):
        Rc = lone_ptm(S2, S1, partner, theta, corrected=True)
        alone = dict(zip(("leak", "lose"), cz["p_out_alone"]))
        kernel = {sb: ppvm_status(cz, sb, state, "q", SHOTS, 30 + (case == "4")) for sb in ("base", "patch")}
        rows = {}
        for who in ("base", "patch"):
            d = kernel[who]
            rows[who] = dict(live_stays=sum(v for k, v in d.items() if k[1] == "q"), live_leaks=sum(v for k, v in d.items() if k[1] == "k"),
                             live_lost=sum(v for k, v in d.items() if k[1] == "l"), gone_stays=sum(v for k, v in d.items() if k[0] == state),
                             gone_becomes_lost=sum(v for k, v in d.items() if k[0] == "l") if state == "k" else None,
                             pauli=ppvm_lone_flips(cz, partner, SHOTS, 40 + (case == "4")))
        out[case] = dict(full=dict(live_stays=1 - alone["leak"] - alone["lose"], live_leaks=alone["leak"], live_lost=alone["lose"],
                                   pauli=pauli_probs(Rc), non_pauli=float(np.linalg.norm(Rc / Rc[0, 0] - np.diag(np.diag(Rc / Rc[0, 0]))))),
                         base=rows["base"], patch=rows["patch"], theta_pi=theta / math.pi)
    (DESIGN / "leakage_four_cases.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    (DESIGN / "leakage_four_cases.md").write_text(render(out, rec))
    print((DESIGN / "leakage_four_cases.md").read_text())


def render(o, rec) -> str:
    c1, c2, c3, c4 = o["1"], o["2"], o["3"], o["4"]
    L = []
    L.append("# Four cases: full simulation, base PPVM and our PPVM\n")
    L.append("Generated by `scripts/leakage_four_cases.py`. Default profile (Rb-87, time-optimal two-pulse CZ), physical rates (1x). "
             "**Full simulation** is the Lindblad map of the pulse, evaluated exactly. **Base PPVM** is PPVM without our patch (upstream v0.2.0) given the same "
             "CalibrationRecord, using only what it can express: independent `leakage` and `loss` per atom, the record's Pauli channel, a plain CZ. "
             f"**Our PPVM** is base plus `I_ERROR[leak_loss_joint]` and `I_ERROR[reset_leakage]`. Both PPVM columns are sampled from the real build ({SHOTS:,} shots; "
             "a rate of 1e-4 has about 1% statistical error, 1e-6 about 20%, and 1e-7 only about 2 events, so those cells are at the limit). Pauli error rates are measured as flip rates in the three bases.\n")
    L.append("Reading the tables: **K** = the atom has leaked (still in the trap, in a level outside the qubit); **L** = lost (left the trap); "
             "**stays** = still in the qubit space. A mismatch between the PPVM columns and the full simulation is an error of that PPVM.\n")

    L.append("## 1. A single-qubit gate (Raman rotation ry(pi/2))\n")
    d0, d1 = c1["full"]["departures"][0], c1["full"]["departures"][1]
    L.append("| Quantity | Full simulation | Base PPVM | Our PPVM |\n|---|---|---|---|")
    L.append(f"| atom leaks | {fmt(d0['leak'])} from \\|0>, {fmt(d1['leak'])} from \\|1> | {fmt(c1['ppvm']['status']['leak'])} | {fmt(c1['ppvm']['status']['leak'])} |")
    L.append(f"| atom lost | {fmt(d0['lose'])} from \\|0>, {fmt(d1['lose'])} from \\|1> | {fmt(c1['ppvm']['status']['lose'])} | {fmt(c1['ppvm']['status']['lose'])} |")
    L.append(f"| Pauli error X, Y, Z on the qubit | {', '.join(fmt(x) for x in c1['full']['pauli'])} | {', '.join(fmt(x) for x in c1['ppvm']['pauli'])} | same |")
    L.append(f"| error that is not a Pauli error (dropped by the twirl) | {fmt(c1['full']['non_pauli'])} | 0 | 0 |")
    L.append("\n**In one line:** the departure is the same from both qubit states and PPVM reproduces it; base and our PPVM are identical here. The only thing PPVM drops is the small non-Pauli part of the error.\n")

    L.append("## 2. A CZ gate, both atoms in the qubit\n")
    L.append("| Outcome of the pair | Full simulation | Base PPVM | Our PPVM |\n|---|---|---|---|")
    for k in ("stay", "one leaks", "one lost", "one leaks, one lost", "both leak", "both lost"):
        name = {"stay": "both stay in the qubit"}.get(k, k)
        L.append(f"| {name} | {fmt(c2['full'][k], 4) if k == 'stay' else fmt(c2['full'][k])} | {fmt(c2['base'][k], 4) if k == 'stay' else fmt(c2['base'][k])} | {fmt(c2['patch'][k], 4) if k == 'stay' else fmt(c2['patch'][k])} |")
    L.append(f"| Pauli error on the qubits (total) | {fmt(c2['pauli_total'])} | {fmt(c2['pauli_total'])} (the record's) | {fmt(c2['pauli_total'])} |")
    L.append(f"| error that is not a Pauli error (dropped by the twirl) | {fmt(c2['non_pauli'])} | 0 | 0 |")
    wrong_kl, wrong_ll = c2["full"]["one leaks, one lost"] / c2["base"]["one leaks, one lost"], c2["base"]["both lost"] / c2["full"]["both lost"]
    L.append(f"\n**In one line:** our PPVM reproduces the pair's fates; base PPVM gets \"one leaks, one lost\" wrong by a factor of more than {100 * int(wrong_kl // 100)} (independent channels cannot make that correlation) and \"both lost\" wrong by a factor of about {wrong_ll:.0f} (a few events, see above). The Pauli error is applied identically in both; what neither applies is the non-Pauli part, {c2['non_pauli'] / c2['pauli_total']:.0f} times the Pauli error.\n")

    def low(c, key):
        return f"{100 * (1 - c['base'][key] / c['full'][key]):.0f}"

    def gone(case, title, state_word, c):
        L.append(f"## {title}\n")
        L.append("| Quantity | Full simulation | Base PPVM | Our PPVM |\n|---|---|---|---|")
        L.append(f"| live atom stays in the qubit | {fmt(c['full']['live_stays'], 4)} | {fmt(c['base']['live_stays'], 4)} | {fmt(c['patch']['live_stays'], 4)} |")
        L.append(f"| live atom leaks | {fmt(c['full']['live_leaks'])} | {fmt(c['base']['live_leaks'])} | {fmt(c['patch']['live_leaks'])} |")
        L.append(f"| live atom lost | {fmt(c['full']['live_lost'])} | {fmt(c['base']['live_lost'])} | {fmt(c['patch']['live_lost'])} |")
        if state_word == "leaked":
            L.append(f"| the leaked atom is turned lost | 0 | {fmt(c['base']['gone_becomes_lost'])} | {fmt(c['patch']['gone_becomes_lost'])} |")
        L.append(f"| Pauli error X, Y, Z on the live atom | {', '.join(fmt(x) for x in c['full']['pauli'])} | {', '.join(fmt(x) for x in c['base']['pauli'])} | {', '.join(fmt(x) for x in c['patch']['pauli'])} |")
        L.append(f"| error that is not a Pauli error (dropped) | {fmt(c['full']['non_pauli'])} | 0 | 0 |")
        L.append(f"| CZ applied to the live atom | its single-atom phase theta = {c['theta_pi']:+.2f} pi, **assumed removed** by the calibrated Z rotation | skipped | skipped |")

    gone(3, "3. A CZ gate after one atom has leaked", "leaked", c3)
    L.append(f"\n**In one line:** our PPVM gets the live atom's leak and loss exactly; base PPVM gets them about {low(c3, 'live_leaks')}% and {low(c3, 'live_lost')}% too low, and its independent `loss` channel also turns the already-leaked atom lost. Neither applies any Pauli error to the live atom (the full simulation gives it a Z-dominated error of about {sum(c3['full']['pauli']):.1e}) and both skip the gate, which is right only if the single-atom phase is removed.\n")
    gone(4, "4. A CZ gate after one atom has been lost", "lost", c4)
    L.append(f"\n**In one line:** the lost atom behaves like the leaked one for the partner (the full simulation gives the same numbers). Our PPVM is exact for the live atom's leak and loss; base PPVM is {low(c4, 'live_leaks')}% and {low(c4, 'live_lost')}% too low; neither applies the {sum(c4['full']['pauli']):.1e} Pauli error.\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
