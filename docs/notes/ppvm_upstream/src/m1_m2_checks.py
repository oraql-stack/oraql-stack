"""Numerical checks for M1 and M2. Run from /workspace/files:  python -m src.m1_m2_checks
Writes results/m1_m2_checks.json."""
import json, itertools
import numpy as np
from .m1_m2 import *
from .m1_m2 import _project
from .leak_model import TrackParams, ghz_chain, reset_case, subsets
from .leak_dm import run_dm, zproducts

rng = np.random.default_rng(12345)
out = {"tolerance": 1e-10, "identities": {}, "negative_controls": {}, "notes": {}}


def vec_cz(a, b, n): return fullcz(a, b, n)
def zc(q, n): return full1(Z, q, n)


# ------------------------------------------------ 1. M2 lemma on states
def e_state(m, psi_rest, a, n):
    """|m> on wire a, psi_rest on the other wires in increasing order."""
    t = psi_rest.reshape((2,) * (n - 1))
    full = np.tensordot(ket(m), t, axes=0)        # axes: a first, then others
    return np.moveaxis(full, 0, a).reshape(-1)


dev = 0.0
for n in (2, 3):
    for a in range(n):
        for b in range(n):
            if a == b: continue
            for m in (0, 1):
                for _ in range(40):
                    psi = e_state(m, rand_state(2 ** (n - 1), rng), a, n)
                    U = vec_cz(a, b, n) @ psi
                    U = (zc(b, n) @ U) if m else U      # CZ then Z_b^m
                    dev = max(dev, np.linalg.norm(U - psi))     # removal = identity
                # computational basis states of all 3 qubits (exhaustive)
            if n == 3:
                for bits in itertools.product([0, 1], repeat=3):
                    idx = int("".join(map(str, bits)), 2)
                    psi = np.zeros(8, complex); psi[idx] = 1
                    m = bits[a]
                    U = vec_cz(a, b, 3) @ psi
                    U = (zc(b, 3) @ U) if m else U
                    dev = max(dev, np.linalg.norm(U - psi))
out["identities"]["M2_lemma_single_CZ_and_3qubit_states"] = dict(
    max_dev=float(dev), cases="n=2,3, every ordered wire pair (a,b), m=0,1, 40 random partner states each, plus all 8 basis states of 3 qubits")

# longer sequences: a frozen in |m>, only CZ(a,.) touches a, random Clifford on b,c in between
dev = 0.0
for a in range(3):
    others = [q for q in range(3) if q != a]
    for m in (0, 1):
        for trial in range(30):
            psi0 = e_state(m, rand_state(4, rng), a, 3)
            phys, ref = psi0.copy(), psi0.copy()
            for step in range(8):
                kind = rng.integers(0, 5)
                if kind == 0:   # CZ(a,x): physical + correction vs removed
                    x = others[rng.integers(0, 2)]
                    phys = vec_cz(a, x, 3) @ phys
                    if m: phys = zc(x, 3) @ phys
                elif kind == 1:
                    x = others[rng.integers(0, 2)]
                    g = full1(H, x, 3); phys = g @ phys; ref = g @ ref
                elif kind == 2:
                    x = others[rng.integers(0, 2)]
                    g = full1(np.diag([1, 1j]), x, 3); phys = g @ phys; ref = g @ ref
                elif kind == 3:
                    g = vec_cz(others[0], others[1], 3); phys = g @ phys; ref = g @ ref
                else:   # diagonal gates on the frozen atom itself: S, T, Rz commute with |m>
                    g = full1(np.diag([1, np.exp(1j * rng.uniform(0, 6))]), a, 3)
                    phys = g @ phys; ref = g @ ref
            # compare up to global phase (diagonal gates on a give a phase)
            ov = abs(np.vdot(ref, phys))
            dev = max(dev, 1 - ov)
out["identities"]["M2_lemma_interleaved_Clifford_sequences_3qubit"] = dict(
    max_dev=float(dev), cases="a frozen in |m>, 240 random 8-step sequences, up to global phase; gates on a restricted to diagonal ones")

# X on the frozen atom flips m -> m xor 1: correction follows the *current* value
dev = 0.0
for m in (0, 1):
    for _ in range(30):
        psi = e_state(m, rand_state(4, rng), 0, 3)
        phys = full1(X, 0, 3) @ psi
        phys = vec_cz(0, 1, 3) @ phys
        if (m ^ 1): phys = zc(1, 3) @ phys
        dev = max(dev, np.linalg.norm(phys - full1(X, 0, 3) @ psi))
out["identities"]["M2_lemma_after_X_on_dark_atom_uses_current_m"] = dict(max_dev=float(dev), cases="3 qubits, m=0,1, 30 random states")

# ---------------------------------------------- negative controls of the lemma
def lemma_dev(prep, between=None, corr=lambda m: m):
    d = 0.0
    for m in (0, 1):
        for _ in range(30):
            rest = rand_state(2, rng)
            psi = np.kron(prep(m), rest)
            phys = psi if between is None else full1(between, 0, 2) @ psi
            ref = phys.copy()
            phys = fullcz(0, 1, 2) @ phys
            if corr(m): phys = zc(1, 2) @ phys
            d = max(d, np.linalg.norm(phys - ref))
    return float(d)
plus = np.array([1, 1], complex) / np.sqrt(2)
out["negative_controls"]["a_in_|+>_instead_of_Z_eigenstate"] = lemma_dev(lambda m: plus)
out["negative_controls"]["H_on_a_between_collapse_and_CZ"] = lemma_dev(ket, between=H)
out["negative_controls"]["correction_none_when_m=1"] = lemma_dev(ket, corr=lambda m: 0)
out["negative_controls"]["correction_Z^(1-m)"] = lemma_dev(ket, corr=lambda m: 1 - m)

# ---------------------------------- 2. collapse is a Pauli channel; dark atom == |0> control
dev_pauli, dev_park, dev_dark0 = 0.0, 0.0, 0.0
dev_none, dev_wrong = 0.0, 0.0
for a, b in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]:
    for _ in range(20):
        v = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        rho = v @ v.conj().T; rho /= np.trace(rho)
        meas = sum(_project(rho, a, m, 3) for m in (0, 1))
        zerr = 0.5 * (rho + conj(rho, zc(a, 3)))
        dev_pauli = max(dev_pauli, np.abs(meas - zerr).max())
        # model: leak a, later CZ(a,b) skipped; keep state of the other two atoms
        def others(r):
            t = r.reshape((2,) * 6)
            return np.trace(np.trace(t, axis1=a, axis2=a + 3).reshape(4, 4)) if False else None
        def tr_a(r):
            t = r.reshape((2,) * 6)
            t = np.trace(t, axis1=a, axis2=a + 3)
            return t.reshape(4, 4)
        model = tr_a(trace_park(rho, a, 3))             # parked |0>, CZ skipped
        # encoded: physical |m>, CZ executed, Z_b^m
        enc, none, wrong = 0, 0, 0
        for m in (0, 1):
            r = _project(rho, a, m, 3)
            r = conj(r, fullcz(a, b, 3))
            r1 = conj(r, zc(b, 3)) if m else r
            r0 = conj(r, zc(b, 3)) if m == 0 else r
            enc = enc + r1; wrong = wrong + r0; none = none + r
        dev_park = max(dev_park, np.abs(model - tr_a(enc)).max())
        dev_none = max(dev_none, np.abs(model - tr_a(none)).max())
        dev_wrong = max(dev_wrong, np.abs(model - tr_a(wrong)).max())
        # dark atom parked in |0>: CZ(a,b) with a=|0> is the identity, no correction
        r0s = trace_park(rho, a, 3)
        dev_dark0 = max(dev_dark0, np.abs(conj(r0s, fullcz(a, b, 3)) - r0s).max())
out["identities"]["collapse_with_discarded_outcome_equals_Z_error_prob_1/2"] = dict(max_dev=float(dev_pauli), cases="3-qubit random mixed states, each wire")
out["identities"]["dark_atom_control_|0>_needs_no_correction"] = dict(max_dev=float(dev_dark0), cases="3-qubit random mixed states, all ordered pairs")
out["identities"]["skip_CZ_equals_CZ_then_Z_b^m_for_frozen_|m>"] = dict(max_dev=float(dev_park), cases="3-qubit random mixed states, all 6 ordered pairs, partner marginal after leak")
out["negative_controls"]["frozen_|m>_no_correction_(partner marginal)"] = float(dev_none)
out["negative_controls"]["frozen_|m>_correction_Z^(1-m)_(partner marginal)"] = float(dev_wrong)

# ------------------------------- 3. program level vs the 4-level density-matrix reference
cases = {"ghz3": ghz_chain(3), "ghz4": ghz_chain(4), "reset3": reset_case()}
prog = {}
variants = {
    "M1_history_parked": lambda n, ops, p: history_parked(n, ops, p),
    "M2_frozen_correct_Zm_skipH": lambda n, ops, p: history_frozen(n, ops, p, "m", "skip"),
    "M2_frozen_skip_CZ": lambda n, ops, p: history_frozen(n, ops, p, "skip", "skip"),
    "M2_frozen_no_correction": lambda n, ops, p: history_frozen(n, ops, p, "none", "skip"),
    "M2_frozen_wrong_correction": lambda n, ops, p: history_frozen(n, ops, p, "wrong", "skip"),
    "M2_frozen_correct_Zm_but_H_applied_on_dark": lambda n, ops, p: history_frozen(n, ops, p, "m", "apply"),
    "naive_shared_collapse_in_all_shots": lambda n, ops, p: history_frozen(n, ops, p, "m", "skip", uncond=True),
}
for scale in (1.0, 30.0):
    prm = TrackParams(scale=scale)
    for cname, (n, ops) in cases.items():
        ref = zproducts(run_dm(n, ops, prm), n, prm)
        for vname, fn in variants.items():
            res = fn(n, ops, prm)
            d = max(abs(res[s] - ref[s]) for s in ref)
            prog[f"{vname}|{cname}|scale{scale:g}"] = float(d)
exact = {k: v for k, v in prog.items() if k.split("|")[0] in
         ("M1_history_parked", "M2_frozen_correct_Zm_skipH", "M2_frozen_skip_CZ")}
bad = {k: v for k, v in prog.items() if k not in exact}
out["identities"]["M1_per_history_map_and_M2_encoding_vs_density_matrix_reference"] = dict(
    max_dev=float(max(exact.values())), cases="GHZ3, GHZ4, reset3 at scale 1 and 30, all Z-products, full parameters (joint cells, Pauli, alone, Raman leak, readout)",
    per_case=exact)
out["negative_controls"]["program_level_variants_vs_density_matrix"] = bad

# ------------------------- 4. the explicit two-atom counterexample (closed form vs DM)
p = 0.05
prm2 = TrackParams(scale=1.0, leak1=0.0, readout_flip=0.0, readout_loss=0.0,
                   cells=(0, 0, p, 0, 0, 0, 0, 0), alone=(0.0, 0.0), pauli2=np.zeros(15))
ops2 = [("H", 0), ("H", 1), ("CZ", 0, 1), ("CZ", 0, 1), ("H", 0), ("H", 1)]
dm2 = zproducts(run_dm(2, ops2, prm2), 2, prm2)
# closed form: leak after CZ1 (prob p): r_b = m uniform, a dark;  no leak at CZ1 (1-p): r_b=0, a leaks after CZ2 w.p. p
# <Z_b> = (1-p)*1 + p*0 ;  <Z_a> = (1-p)^2 * 1 + (1-(1-p)^2)*(1-2*2/3)
closed = {(1,): 1 - p, (0,): (1 - p) ** 2 + (1 - (1 - p) ** 2) * (1 - 4 / 3)}
out["notes"]["two_atom_counterexample"] = dict(
    p=p, dm={"Zb": dm2[(1,)], "Za": dm2[(0,)], "ZaZb": dm2[(0, 1)]}, closed_form={"Zb": closed[(1,)], "Za": closed[(0,)]},
    max_dev_closed_vs_dm=float(max(abs(dm2[k] - closed[k]) for k in closed)))
out["identities"]["two_atom_closed_form_vs_density_matrix"] = dict(
    max_dev=out["notes"]["two_atom_counterexample"]["max_dev_closed_vs_dm"], cases="H H CZ CZ H H with leak of atom 0 after each CZ")
res_naive = history_frozen(2, ops2, prm2, "m", "skip", uncond=True)
out["notes"]["two_atom_counterexample"]["naive_shared_collapse"] = {"Zb": res_naive[(1,)], "Za": res_naive[(0,)]}
res_good = history_frozen(2, ops2, prm2, "m", "skip")
out["notes"]["two_atom_counterexample"]["M2_conditional_encoding"] = {"Zb": res_good[(1,)], "Za": res_good[(0,)]}

# --------------------------------------------- 5. coset (Pauli-translate) obstruction
def proj(v): return np.outer(v, v.conj())
pp = np.kron(plus, plus)
G = fullcz(0, 1, 2) @ pp
def R1(p):   # a collapsed in place
    G_ = proj(G); return (1 - p) * proj(pp) + p * 0.5 * (G_ + conj(G_, zc(0, 2)))
def R2(p):   # a parked in |0>
    return (1 - p) * proj(pp) + p * np.kron(proj(ket(0)), np.eye(2) / 2)
f0, f1 = ket(0), ket(1)
def R3(p):   # deferred collapse, flag qubit f
    return (1 - p) * proj(np.kron(pp, f0)) + p * proj(np.kron(G, f1))
def C1(p):   # control: Pauli Z_a error w.p. p/2 after the CZ
    G_ = proj(G); return (1 - p / 2) * G_ + (p / 2) * conj(G_, zc(0, 2))
sub2, sub3 = isotropic_subspaces(2), isotropic_subspaces(3)
tab = []
for pv in (0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
    row = {"p": pv}
    for nm, fn, n, sb in (("R1_collapsed_in_place", R1, 2, sub2), ("R2_parked_in_0", R2, 2, sub2),
                          ("R3_deferred_with_flag", R3, 3, sub3), ("control_Z_error", C1, 2, sub2)):
        row[nm] = float(coset_residual(fn(pv), n, sb)[0])
    tab.append(row)
out["coset_test"] = dict(
    description="Frobenius distance of the target state from the span of stabilizer-code projectors (min over all isotropic Pauli groups). 0 = a Pauli-translate mixture of one stabilizer state, the only form a Stim-class circuit can output from a stabilizer input.",
    n_groups_2q=len(sub2), n_groups_3q=len(sub3), rows=tab)
interior = [r for r in tab if 0 < r["p"] < 1]
out["identities"]["coset_test_sanity_p=0_and_control_are_inside_the_class"] = dict(
    max_dev=float(max(max(r["control_Z_error"] for r in tab), tab[0]["R1_collapsed_in_place"], tab[0]["R2_parked_in_0"], tab[0]["R3_deferred_with_flag"], tab[-1]["R1_collapsed_in_place"])),
    cases="residual must vanish at p=0 for R1-R3, at p=1 for R1, and for the Pauli control at all p")
out["notes"]["coset_min_residual_over_interior_p"] = {k: float(min(r[k] for r in interior)) for k in ("R1_collapsed_in_place", "R2_parked_in_0", "R3_deferred_with_flag")}
# channel statement: leak branch maps X_b -> X_b Z_a, so the mixture maps X_b to two Paulis
Xb = full1(X, 1, 2); Zax = zc(0, 2) @ Xb
pm = 0.3
lam = lambda r: (1 - pm) * r + pm * 0.5 * (conj(conj(r, fullcz(0, 1, 2)), np.eye(4)) + conj(conj(r, fullcz(0, 1, 2)), zc(0, 2)))
img = lam(Xb)
out["notes"]["channel_image_of_Xb"] = dict(p=pm, coeff_Xb=float(np.real(np.trace(img @ Xb)) / 4), coeff_ZaXb=float(np.real(np.trace(img @ Zax)) / 4))

# verdict flags
ident = out["identities"]
out["max_deviation_all_identities"] = float(max(v["max_dev"] for v in ident.values()))
out["all_identities_below_tolerance"] = bool(out["max_deviation_all_identities"] < 1e-10)
json.dump(out, open("results/m1_m2_checks.json", "w"), indent=1)
print("identities:")
for k, v in ident.items(): print(f"  {v['max_dev']:.2e}  {k}")
print("max over identities %.2e" % out["max_deviation_all_identities"])
print("negative controls:")
for k, v in out["negative_controls"].items():
    print("  ", k, v if not isinstance(v, dict) else "max %.3g" % max(v.values()))
print(out["notes"])
for r in tab: print(r)
