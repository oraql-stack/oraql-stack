# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Where does the twirl residual live? The CZ pulse's Lindbladian by correlation order and by noise source (arXiv 2311.09305).

`scripts.honest_twirl` shows the twirled records differ from the untwirled map by 2e-3 to 5e-3 on single observables, and the
state-dependent departures (`sd_lone`) do not close it. Four cuts of that residual, each against the exact map in the density-matrix reference:

  1. Coherent part. The pulse's conditional phase is 0.02 rad off pi even with the noise off (finite blockade), and the twirl turns
     a rotation by phi into a Pauli probability ~phi^2/16. The benchmark circuits are insensitive to it (first order vanishes); `CZ^n` is not.
  2. By block of the pair superoperator. The twirled map with blocks of the exact map put back, by input and output status
     (both kept, one departs, both depart, partner already gone): which blocks hold the residual.
  3. By correlation order. The error map N = E o CZ^-1 on the pair as a product of single-atom marginal channels
     N_a (partner maximally mixed, traced) and N_b plus a connected pair part: the marginals of the twirl against the exact,
     the connected parts, and the circuits run with the product of the exact marginals (what a record of single-atom channels can hold).
  4. By noise source of the Lindbladian (each is a single-atom collapse operator, dressed into a pair term by the blockade):
     every source switched off in the exact map and in the record, and every source alone.

Run: python -m scripts.honest_twirl_clusters      (about 6 minutes, writes design/honest_twirl_clusters.json)
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np

from oraql.backend.dm_reference import run_branching, run_program
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.contracts.estimands import P_FAIL_ANY
from scripts.honest_twirl import LABELS, calibrated, circuit_set, cz_superop, D4, diamond_lb, exact_map, qubit_ptm, records, twirled_map
from scripts.leakage_state_dependent import postselected
from scripts.leakage_twirl import normalised
from scripts.leakage_validation import rep_code

SEC = lambda x: "Q" if x < 2 else ("L" if x == 2 else "K")
ENTRIES = list(itertools.product(range(D4), repeat=4))                       # (xa, xb, ya, yb), the row-major order of a pair operator
ROW_SECTOR = np.array(["".join((SEC(x), SEC(y))) for x, y, _, _ in ENTRIES])  # status of (a, b) of the output entry
COL_SECTOR = ROW_SECTOR
BLOCKS = ("QQ->QQ", "QQ->one gone", "QQ->both gone", "one gone->any", "both gone->any")


def block_of(inp: str, out: str) -> str:
    if inp == "QQ":
        return "QQ->QQ" if out == "QQ" else ("QQ->one gone" if out.count("Q") == 1 else "QQ->both gone")
    return "one gone->any" if inp.count("Q") == 1 else "both gone->any"


def with_blocks(Mtw, Mex, blocks):
    """The twirled map with the blocks `blocks` (names of `BLOCKS`) taken from the exact map."""
    H = Mtw.copy()
    for col in range(D4 ** 4):
        for out in set(ROW_SECTOR):
            if block_of(COL_SECTOR[col], out) in blocks:
                rows = np.where(ROW_SECTOR == out)[0]
                H[rows, col] = Mex[rows, col]
    return H


# ------------------------------------------------------------------------------------------------- correlation order
QQ_COLS = [((a * D4 + b) * D4 + a2) * D4 + b2 for a, b, a2, b2 in itertools.product(range(2), repeat=4)]


def marginals(M):
    """Single-atom marginal channels of the error map N = M o CZ^-1 on QQ inputs: (16, 4) matrices, input |i><j| of one atom (2x2 vec)
    to the 4x4 output with the partner (input I/2) traced out, for atom a and for atom b."""
    N = M @ cz_superop()
    Na, Nb = np.zeros((16, 4), complex), np.zeros((16, 4), complex)
    for i, j in itertools.product(range(2), repeat=2):
        ra, rb = np.zeros((D4,) * 4, complex), np.zeros((D4,) * 4, complex)
        for k in range(2):
            ra[i, k, j, k] = 0.5
            rb[k, i, k, j] = 0.5
        Na[:, i * 2 + j] = np.einsum("abcb->ac", (N @ ra.reshape(-1)).reshape(D4, D4, D4, D4)).reshape(-1)
        Nb[:, i * 2 + j] = np.einsum("abac->bc", (N @ rb.reshape(-1)).reshape(D4, D4, D4, D4)).reshape(-1)
    return Na, Nb


def product_columns(Na, Nb):
    """(256, 16) columns of N_a x N_b on QQ inputs, in the superoperator layout."""
    out = np.zeros((D4 ** 4, 16), complex)
    for c, (a, b, a2, b2) in enumerate(itertools.product(range(2), repeat=4)):
        out[:, c] = np.einsum("xy,zw->xzyw", Na[:, a * 2 + a2].reshape(D4, D4), Nb[:, b * 2 + b2].reshape(D4, D4)).reshape(-1)
    return out


def with_product(Mtw, Na, Nb):
    """The twirled map with the QQ inputs replaced by (N_a x N_b) o CZ."""
    H = Mtw.copy()
    H[:, QQ_COLS] = product_columns(Na, Nb) @ cz_superop()[np.ix_(QQ_COLS, QQ_COLS)]
    return H


def cluster_norms(Mex, Mtw):
    """Largest entries (matrix-unit basis, the identity channel has entries 1) of the marginals and of the connected pair part of N."""
    Naf, Nbf = marginals(Mex)
    Nat, Nbt = marginals(Mtw)
    Nf, Nt = (Mex @ cz_superop())[:, QQ_COLS], (Mtw @ cz_superop())[:, QQ_COLS]
    Cf, Ct = Nf - product_columns(Naf, Nbf), Nt - product_columns(Nat, Nbt)
    mx = lambda A: float(np.abs(A).max())
    return dict(marginal_a_exact_minus_twirl=mx(Naf - Nat), marginal_b_exact_minus_twirl=mx(Nbf - Nbt), connected_exact=mx(Cf), connected_twirl=mx(Ct),
                connected_exact_minus_twirl=mx(Cf - Ct), total_exact_minus_twirl=mx(Nf - Nt))


# ------------------------------------------------------------------------------------------------- circuits with a given CZ map
def _post(records):
    try:
        return postselected(records, 3)
    except ZeroDivisionError:                     # nothing accepted: no loss left to postselect on
        return 0.0, 0.0


def swap_cz(prog, M):
    return dict(prog, ops=[dict(o, noise=[], name="superop", superop=M) if o["name"] == "cz" else o for o in prog["ops"]])


def residuals(Mex, models, rec, circuits=None, logical=True):
    """Largest |normalised exact - normalised model| per circuit, and the postselected logical error of the memory, for each
    model (name -> CZ superoperator on the pair)."""
    out = {"circuits": {}, "logical": {}}
    for cname, (build, obs) in (circuits or circuit_set()).items():
        ex = normalised(obs(run_program(swap_cz(build(rec), Mex))))
        row = {}
        for mn, M in models.items():
            md = normalised(obs(run_program(swap_cz(build(rec), M))))
            d = {k: ex[k] - md[k] for k in ex}
            w = max(d.items(), key=lambda kv: abs(kv[1]))
            row[mn] = dict(largest=w[1], observable=w[0])
        out["circuits"][cname] = row
    if logical:
        for ones, lab in ((False, "|00>"), (True, "|11>")):
            def pl(M):
                acc, p = _post(run_branching(swap_cz(rep_code(3, 1, True, record=rec, ones=ones), M)))
                return p
            ex = pl(Mex)
            out["logical"][lab] = dict(exact=ex, **{mn: {P_FAIL_ANY: pl(M), "relative_to_exact": (pl(M) / ex - 1) if ex else None} for mn, M in models.items()})
    return out


def line(res, models):
    cs = res["circuits"]
    return "; ".join(f"{mn}: " + " ".join(f"{cs[c][mn]['largest']:+.0e}" for c in cs) for mn in models)


# ------------------------------------------------------------------------------------------------- the study
def coherent_part():
    M, theta, _ = exact_map()
    Mn, _, _ = exact_map(flags=dict(noise=False))

    def phases(Mc):
        c = []
        for a, b in itertools.product(range(2), repeat=2):
            rho = np.zeros((D4,) * 4, complex)
            rho[a, b, 0, 0] = 1
            c.append((Mc @ rho.reshape(-1)).reshape(D4, D4, D4, D4)[a, b, 0, 0])
        cond = float(np.angle(c[3] / (c[1] * c[2])) - math.pi)
        return dict(single_atom_phase_rad=float(np.angle(c[1])), conditional_phase_error_rad=float((cond + math.pi) % (2 * math.pi) - math.pi),
                    amplitudes=[float(abs(x)) for x in c])
    Mf, Mfn = calibrated(M, theta), calibrated(Mn, theta)
    return dict(noisy=phases(Mf), noise_off=phases(Mfn), noise_off_process_infidelity=float(1 - np.trace(qubit_ptm(Mfn)) / 16),
                noise_off_epsilon_diamond_lb=diamond_lb(Mfn, cz_superop()), noisy_epsilon_diamond_lb=diamond_lb(Mf, cz_superop()))


def source_study(base_rec_flags):
    """Each noise source switched off, then each alone: residual of the twirled `sd_lone` record against the exact map."""
    names = {n: kw for n, kw in T.BUDGET_SOURCES}
    allkeys = {k for kw in names.values() for k in kw}
    variants = {"all sources": {}, **{f"without {n}": kw for n, kw in names.items()},
                **{f"only {n}": {k: False for k in allkeys if k not in kw} for n, kw in names.items()}}
    out = {}
    for vn, flags in variants.items():
        M, theta, _ = exact_map(flags=flags)
        rec = records(flags=flags)["sd_lone"]
        Mex = calibrated(M, theta)
        res = residuals(Mex, {"sd_lone": twirled_map(rec)}, rec)
        res["diamond"] = dict(exact=diamond_lb(Mex, cz_superop()), sd_lone=diamond_lb(twirled_map(rec), cz_superop()))
        out[vn] = res
        print(f"{vn:<34} " + line(res, ["sd_lone"]) + f"  eps_diamond exact {res['diamond']['exact']:.1e} twirl {res['diamond']['sd_lone']:.1e}; P_fail exact |00> {res['logical']['|00>']['exact']:.1e}, |11> {res['logical']['|11>']['exact']:.1e}", flush=True)
    return out


def frame_corrected(Mc):
    """`Mc` (calibrated exact map) followed by the diagonal phases that make its coherences with |00> those of the ideal CZ: the
    single-atom phase left by the noise and the conditional-phase error are removed, nothing else."""
    c = []
    for a, b in itertools.product(range(2), repeat=2):
        rho = np.zeros((D4,) * 4, complex)
        rho[a, b, 0, 0] = 1
        c.append((Mc @ rho.reshape(-1)).reshape(D4, D4, D4, D4)[a, b, 0, 0])
    v = np.ones(D4 * D4, complex)
    for k, (a, b) in enumerate(itertools.product(range(2), repeat=2)):
        v[a * D4 + b] = np.exp(-1j * (np.angle(c[k]) - (math.pi if k == 3 else 0.0)))
    V = np.diag(v)
    return np.kron(V, V.conj()) @ Mc


def white_instead_of_quasi_static():
    """The quasi-static detuning (T2*) replaced by white frequency noise with the same dephasing over the gate, in the exact map and in
    the record: is it the size of the dephasing or its shot-to-shot character that the twirl misses?"""
    pr = ph.load()
    om = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    T_gate = sum(seg[0] for seg in T.PROTOCOLS[T.default_protocol(pr)].segments(om))
    extra = T_gate / pr.get("t2star_rydberg_us") ** 2                         # exp(-g T) = exp(-(T/T2*)^2)
    lw = pr.get("laser_linewidth_khz") + extra / (2 * math.pi * 1e-3)
    prw = pr.replace(laser_linewidth_khz=lw)
    flags = dict(dephase=False)
    M, theta, _ = exact_map(params=prw, flags=flags)
    rec = records(params=prw, flags=flags)["sd_lone"]
    Mex = calibrated(M, theta)
    res = residuals(Mex, {"sd_lone": twirled_map(rec)}, rec)
    res["gate_time_us"], res["extra_white_rate_per_us"] = float(T_gate), float(extra)
    res["diamond"] = dict(exact=diamond_lb(Mex, cz_superop()), sd_lone=diamond_lb(twirled_map(rec), cz_superop()))
    print("white instead of quasi-static: " + line(res, ["sd_lone"]), flush=True)
    return res


def dephasing_mixing_check():
    """The residual is a dephasing of one atom that depends on the other's qubit state. With the quasi-static detuning alone (Rydberg decay,
    scattering, laser noise and intensity off) the pulse is a random diagonal unitary, so a coherence picks up the phase slope s_ab with the
    detuning: atom b's coherence has slope D0 = s_01 - s_00 when a is in |0> and D1 = s_11 - s_10 when a is in |1>, its survival
    exp(-sigma^2 D^2 / 2) with sigma the detuning spread. The Pauli twirl keeps the average of the two; the PTM entry IX <- ZX is half their
    difference. Predicted from the noiseless slopes, against the entry of the exact map."""
    pr = ph.load()
    flags = dict(scatter=False, decay=False, phase=False, intensity=False)
    M, theta, _ = exact_map(flags=flags)
    R = qubit_ptm(calibrated(M, theta))
    base = T.PROTOCOLS[T.default_protocol(pr)]

    def phases(delta):
        M0, _, _ = exact_map(protocol=T.Miscalibrated(base, delta_mhz=delta / (2 * math.pi)), flags=dict(noise=False))
        out = []
        for a, b in itertools.product(range(2), repeat=2):
            rho = np.zeros((D4,) * 4, complex)
            rho[a, b, 0, 0] = 1
            out.append(np.angle((M0 @ rho.reshape(-1)).reshape(D4, D4, D4, D4)[a, b, 0, 0]))
        return np.array(out)
    eps = 2e-3
    pp, pm, p0 = phases(eps), phases(-eps), phases(0.0)
    s = np.angle(np.exp(1j * (pp - pm))) / (2 * eps)
    sigma = math.sqrt(2) / pr.get("t2star_rydberg_us")
    D0, D1 = s[1] - s[0], s[3] - s[2]
    m0 = np.angle(np.exp(1j * (p0[1] - p0[0] - theta)))
    m1 = np.angle(np.exp(1j * (p0[3] - p0[2] - theta - math.pi)))
    c0, c1 = math.exp(-sigma ** 2 * D0 ** 2 / 2) * np.exp(1j * m0), math.exp(-sigma ** 2 * D1 ** 2 / 2) * np.exp(1j * m1)
    return dict(phase_slope_b_given_a0=float(D0), phase_slope_b_given_a1=float(D1), detuning_sigma_rad_per_us=float(sigma),
                coherence_b_given_a0=float(abs(c0)), coherence_b_given_a1=float(abs(c1)),
                ptm_IX_from_ZX_predicted=float(0.5 * (c0.real - c1.real)), ptm_IX_from_ZX_exact=float(R[LABELS.index("IX"), LABELS.index("ZX")]))


def study():
    M, theta, pr = exact_map()
    Mex = calibrated(M, theta)
    rec = records()["sd_lone"]
    Mtw = twirled_map(rec)
    out = dict(circuits=list(circuit_set()), coherent=coherent_part())
    print("coherent:", json.dumps(out["coherent"]), flush=True)
    # 2. blocks
    models = {"twirl (sd_lone)": Mtw, **{f"exact {b}": with_blocks(Mtw, Mex, {b}) for b in BLOCKS},
              "exact QQ->QQ + QQ->one gone": with_blocks(Mtw, Mex, {"QQ->QQ", "QQ->one gone"}),
              "exact all QQ inputs": with_blocks(Mtw, Mex, {"QQ->QQ", "QQ->one gone", "QQ->both gone"})}
    out["blocks"] = residuals(Mex, models, rec)
    print("blocks:", line(out["blocks"], models), flush=True)
    # 3. correlation order
    Naf, Nbf = marginals(Mex)
    Nat, Nbt = marginals(Mtw)
    out["cluster_norms"] = cluster_norms(Mex, Mtw)
    print("cluster norms:", json.dumps(out["cluster_norms"]), flush=True)
    out["frame_corrected"] = residuals(frame_corrected(Mex), {"twirl (sd_lone)": Mtw}, rec)
    print("coherent frame removed from the exact map:", line(out["frame_corrected"], ["twirl (sd_lone)"]), flush=True)
    out["cluster_norms_frame_corrected"] = cluster_norms(frame_corrected(Mex), Mtw)
    print("cluster norms, coherent frame removed:", json.dumps(out["cluster_norms_frame_corrected"]), flush=True)
    prod = {"twirl (sd_lone)": Mtw, "product of exact marginals": with_product(Mtw, Naf, Nbf), "product of twirl marginals": with_product(Mtw, Nat, Nbt)}
    out["product"] = residuals(Mex, prod, rec)
    print("product:", line(out["product"], prod), flush=True)
    # 4. sources
    out["sources"] = source_study(None)
    out["white_instead_of_quasi_static"] = white_instead_of_quasi_static()
    out["dephasing_mixing"] = dephasing_mixing_check()
    print("dephasing mixing:", json.dumps(out["dephasing_mixing"]), flush=True)
    (DESIGN / "honest_twirl_clusters.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    study()
