# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The CZ error channel: the full model against base PPVM and the patched PPVM, for every initial state of the pair.

The full model is the untwirled Lindblad map of the pulse on five levels per atom (|0>, |1>, |r>, a ground level outside the
qubit, |R'>; `oraql.pulse.twirl`). For each initial state of the pair it gives (a) where the atoms end up and (b) the channel
on the qubit state of the atoms that stay. PPVM gets the same CalibrationRecord: a plain CZ, a two-qubit Pauli channel, and
either independent leak and loss per atom (base) or `I_ERROR[leak_loss_joint]` (patch). Both are run in the patched PPVM
build; the patch only adds instructions.

Initial states: both atoms in the qubit (qq), one atom dark (a leaked atom: k), lost (l: absent), or left in |r>, with
qubit inputs covering the whole state space (the channel is returned as a Pauli transfer matrix).

Part 1: where the atoms end up, nine initial status pairs: model, base, patch (exact) and PPVM sampled.
Part 2: the channel on the live qubits. For a live atom with a gone partner the model channel is compared with what PPVM
applies (nothing: the gate and its Pauli channel are skipped), in the frame where the calibrated Z rotation has removed the
single-atom phase theta, and in the uncorrected frame.

Run: python -m scripts.leakage_channel_comparison    (needs PPVM with the patch; writes design/leakage_channel_comparison.json)
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np

from oraql.backend.ppvm_env import require_ppvm
from oraql.native import record as RC
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

SHOTS_STATUS, SHOTS_PAULI = 4_000_000, 20_000_000
CELLS = ("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll")
P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


# ------------------------------------------------------------------------------------------------- the full model
def model():
    pr = ph.load()
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = T.PROTOCOLS[T.default_protocol(pr)].segments(om)
    S0 = T.seg_superop(segs, 2, V, noise=False, params=pr)
    theta = T.ideal_cz_phase(S0)[0]
    return pr, segs, V, T.seg_superop(segs, 2, V, params=pr), T.seg_superop(segs, 1, 0.0, params=pr), theta


def lone_ptm(S2, S1, partner, theta, corrected):
    """PTM (4x4, normalised by the survival R00) of the live atom b when its partner starts in `partner`: 'dark' (level 3), 'r'
    (level 2) or 'lost' (absent: the one-atom map). Relative to Rz(theta) if `corrected` is False... see below."""
    D = T.NL * T.NL
    U = np.diag([1, np.exp(1j * theta)]) if corrected else np.eye(2)
    R = np.zeros((4, 4))
    for j, Pj in enumerate(P):
        X0 = T.embed_comp(U.conj().T @ Pj @ U, 1)
        if partner == "lost":
            Y = T.unvec(S1 @ T.vec(X0), T.NL)
        else:
            rho_a = np.zeros((T.NL, T.NL), complex)
            lvl = 3 if partner == "dark" else 2
            rho_a[lvl, lvl] = 1
            out = T.unvec(S2 @ T.vec(np.kron(rho_a, X0)), D).reshape(T.NL, T.NL, T.NL, T.NL)
            Y = np.einsum("aiaj->ij", out)
        Yc = T.comp_block(Y, 1)
        for i, Pi in enumerate(P):
            R[i, j] = np.real(np.trace(Pi @ Yc)) / 2
    return R


def pauli_probs(R):
    """Pauli error probabilities of the twirl of a one-atom PTM, given survival."""
    r = np.diag(R) / R[0, 0]
    return [float((1 + r[1] - r[2] - r[3]) / 4), float((1 - r[1] + r[2] - r[3]) / 4), float((1 - r[1] - r[2] + r[3]) / 4)]


def status_kernels(rec):
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    joint, alone = dict(zip(CELLS, cz["p_out_joint"])), dict(zip(("leak", "lose"), cz["p_out_alone"]))
    leak, lose = cz["p_leak"][0], cz["p_loss"][0] - cz["p_leak"][0]
    marg = {"q": 1 - leak - lose, "k": leak, "l": lose}
    out = {}
    for sa, sb in itertools.product("qkl", repeat=2):
        for who in ("model", "base"):
            d = {}
            add = lambda k, p: d.__setitem__(k, d.get(k, 0) + p)
            if sa == "q" and sb == "q":
                add("qq", (1 - sum(joint.values())) if who == "model" else marg["q"] ** 2)
                for c in CELLS:
                    add(c, joint[c] if who == "model" else marg[c[0]] * marg[c[1]])
            elif "q" in (sa, sb):
                lk, ls = (alone["leak"], alone["lose"]) if who == "model" else (leak, lose)
                for o, p in (("q", 1 - lk - ls), ("k", lk), ("l", ls)):
                    add((o + sb) if sa == "q" else (sa + o), p)
            else:
                add(sa + sb, 1.0)
            out[(sa + sb, who)] = d
    return out, cz


# ------------------------------------------------------------------------------------------------- PPVM
def sample(text, n_qubits, shots, seed):
    from ppvm import StimProgram, sample_stim
    return np.asarray(sample_stim(StimProgram.parse(text), n_qubits=n_qubits, num_shots=shots, seed=seed, as_numpy=True)).astype(int)


def ppvm_status(cz, variant, sa, sb, shots, seed):
    """Output status pair distribution of PPVM for the CZ's leak and loss channels, from initial statuses sa, sb. A leaked atom
    is pinned to 1 and the qubit atoms start in |0>, so the readout 0, 1, 2 is q, k, l."""
    pre = {"q": "", "k": "I_ERROR[leakage](0,1) {}\n", "l": "I_ERROR[loss](1) {}\n"}
    cells, alone = cz["p_out_joint"], cz["p_out_alone"]
    leak, lose = cz["p_leak"][0], cz["p_loss"][0] - cz["p_leak"][0]
    if variant == "patch":
        chan = f"I_ERROR[leak_loss_joint]({','.join(map(repr, [*cells, *alone, *alone, 1.0]))}) 0 1"
    else:
        chan = f"I_ERROR[loss]({lose!r}) 0 1\nI_ERROR[leakage](0,{leak!r}) 0 1"
    out = sample(pre[sa].format(0) + pre[sb].format(1) + chan + "\nM 0 1", 2, shots, seed)
    names = {0: "q", 1: "k", 2: "l"}
    d = {}
    for r in out:
        k = names[r[0]] + names[r[1]]
        d[k] = d.get(k, 0) + 1
    return {k: v / shots for k, v in d.items()}


def ppvm_lone_flips(cz, partner, shots, seed, both_live=False):
    """Pauli error probabilities (X, Y, Z) that PPVM applies to the live atom 1 with the pair Pauli channel of the record, measured
    in the Z, X and Y bases. Atom 0 is `partner` ('dark', 'lost') or, for the control, live and in |0>."""
    p15 = ",".join(map(repr, cz["pauli2"]["p"]))
    pre = {"dark": "I_ERROR[leakage](0,1) 0\n", "lost": "I_ERROR[loss](1) 0\n", "live": ""}["live" if both_live else partner]
    body = f"CZ 0 1\nPAULI_CHANNEL_2({p15}) 0 1\n"
    f = {}
    for basis, (a, b) in {"z": ("", ""), "x": ("H 1\n", "H 1\n"), "y": ("H 1\nS 1\n", "S_DAG 1\nH 1\n")}.items():
        out = sample(pre + a + body + b + "M 1", 2, shots, seed)
        f[basis] = float((out[:, 0] == 1).mean())
    return [(f["z"] + f["y"] - f["x"]) / 2, (f["z"] + f["x"] - f["y"]) / 2, (f["x"] + f["y"] - f["z"]) / 2]


# ------------------------------------------------------------------------------------------------- main
def main():
    require_ppvm()
    rec = RC.load()
    pr, segs, V, S2, S1, theta = model()
    kernels, cz = status_kernels(rec)
    res = dict(theta_rad=theta, status={}, lone={}, qq={})

    # part 1: where the atoms end up
    print("Part 1. Output statuses for each initial status pair (total variation distance to the model)")
    print("start   base (exact)   patch (exact)   PPVM base (sampled)   PPVM patch (sampled)")
    for k, (sa, sb) in enumerate(itertools.product("qkl", repeat=2)):
        key = sa + sb
        m, b = kernels[(key, "model")], kernels[(key, "base")]
        tv = lambda x, y: 0.5 * sum(abs(x.get(c, 0) - y.get(c, 0)) for c in set(x) | set(y))
        shots = SHOTS_STATUS * (3 if key == "qq" else 1)
        sb_, sp_ = (ppvm_status(cz, v, sa, sb, shots, 10 + k) for v in ("base", "patch"))
        se = math.sqrt(0.25 / shots)
        res["status"][key] = dict(base_exact=tv(m, b), patch_exact=0.0, ppvm_base=tv(m, sb_), ppvm_patch=tv(m, sp_), sampling_noise=se)
        print(f"{key}     {tv(m, b):.2e}       0               {tv(m, sb_):.2e}              {tv(m, sp_):.2e}   (noise ~{se:.0e})")

    # part 2: the channel on the live qubits
    print("\nPart 2. Live atom with a gone partner: Pauli error (X, Y, Z) per CZ, and process infidelity to what PPVM applies")
    for partner in ("dark", "lost", "r"):
        Rc = lone_ptm(S2, S1, partner, theta, corrected=True)
        Ru = lone_ptm(S2, S1, partner, theta, corrected=False)
        pc = pauli_probs(Rc)
        offdiag = float(np.linalg.norm(Rc / Rc[0, 0] - np.diag(np.diag(Rc / Rc[0, 0]))))
        inf_corr = 1 - float(np.trace(Rc) / 4 / Rc[0, 0])           # model against identity (PPVM skip), corrected frame
        inf_unc = 1 - float(np.trace(Ru) / 4 / Ru[0, 0])            # against identity, uncorrected frame
        res["lone"][partner] = dict(pauli_xyz_model=pc, pauli_total_model=sum(pc), non_pauli_part=offdiag, infidelity_vs_skip_corrected=inf_corr,
                                    infidelity_vs_skip_uncorrected=inf_unc, survival=float(Rc[0, 0]))
    for partner in ("dark", "lost"):
        base = ppvm_lone_flips(cz, partner, SHOTS_PAULI, 40)
        res["lone"][partner]["ppvm_pauli_xyz"] = base
    res["lone"]["control_both_live"] = ppvm_lone_flips(cz, "dark", SHOTS_PAULI, 41, both_live=True)
    keys = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
    res["lone"]["pair_marginal_xyz"] = [sum(p for k, p in zip(keys, cz["pauli2"]["p"]) if k[1] == c) for c in "XYZ"]
    for partner in ("dark", "lost", "r"):
        v = res["lone"][partner]
        ppvm = v.get("ppvm_pauli_xyz")
        print(f"partner {partner:<5} model XYZ = {[f'{x:.2e}' for x in v['pauli_xyz_model']]} (total {v['pauli_total_model']:.2e}, non-Pauli part {v['non_pauli_part']:.1e}); "
              f"PPVM measured XYZ = {[f'{x:.1e}' for x in ppvm] if ppvm else 'n/a (no status for |r>)'}; "
              f"infidelity of PPVM's identity: {v['infidelity_vs_skip_corrected']:.2e} (phase removed), {v['infidelity_vs_skip_uncorrected']:.2f} (not removed)")
    print("control, both atoms live, atom 1 measured: PPVM XYZ =", [f"{x:.2e}" for x in res["lone"]["control_both_live"]],
          " pair marginal on atom 1 =", [f"{x:.2e}" for x in res["lone"]["pair_marginal_xyz"]])

    # qq: the twirl
    Rqq = T.ptm_error(S2, 2, T.cz_ideal(theta))
    res["qq"] = dict(survival=float(Rqq[0, 0]), process_infidelity=1 - float(np.trace(Rqq) / 16), twirl_residual=T.twirl_residual(Rqq),
                     pauli_total=float(sum(cz["pauli2"]["p"])))
    print(f"\nPart 3. Both atoms in the qubit: survival {res['qq']['survival']:.6f}, process infidelity of the full model {res['qq']['process_infidelity']:.2e}, "
          f"twirled Pauli total {res['qq']['pauli_total']:.2e}, non-Pauli part of the PTM (twirl residual) {res['qq']['twirl_residual']:.1e}")
    (DESIGN / "leakage_channel_comparison.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
