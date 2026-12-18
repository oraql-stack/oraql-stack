# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Independent QuTiP models of one-qubit pulses, waits and the CZ, written from the L1 definitions (`oraql.lab.operations`).

They check the L2 simulation (`oraql.pulse.twirl`) by a second implementation: own Hamiltonians and collapse operators from
the entries of a `Params`, QuTiP's Liouvillian and exponential, own twirl. They share with L2 only the physics both are
meant to implement (the L1 definitions, and the stated splits that are themselves L1 entries such as `raman_loss_fraction`)
and, for the CZ, the numerical quadrature of the quasi-static noise (Gauss-Hermite nodes over the detuning and the Rabi
scale), so that the comparison tests the code, not the quadrature. Needs the extra `oraql-lab[validate]` (QuTiP).

Conventions: |0>, |1> the qubit; one-atom pulse models add |o>, the other ground sublevels. The CZ model has five levels
per atom: |0>, |1>, |r>, |L> (ground sublevels outside the qubit) and |R'> (other Rydberg states, black-body transfer).
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import qutip as qt
from scipy.linalg import expm

from oraql.physical import physical as ph

PAULI = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)]
SX, SY = PAULI[1], PAULI[2]
KEYS = ("px", "py", "pz")


# ------------------------------------------------------------------ helpers: PTM, twirl
def ptm1(apply, U=None) -> np.ndarray:
    """4 x 4 PTM (not normalised) of the error map N = E o U^-1 of a one-qubit map `apply(rho_2x2) -> 2x2 qubit block`."""
    U = np.eye(2) if U is None else U
    R = np.zeros((4, 4))
    for j, Pj in enumerate(PAULI):
        Y = apply(U.conj().T @ Pj @ U)
        for i, Pi in enumerate(PAULI):
            R[i, j] = np.real(np.trace(Pi @ Y)) / 2
    return R


def pauli_of_ptm1(R: np.ndarray) -> dict:
    """Pauli twirl of a one-qubit error PTM, conditional on survival: px, py, pz from the normalised diagonal."""
    d = np.diag(R) / R[0, 0]
    return {"px": (1 + d[1] - d[2] - d[3]) / 4, "py": (1 - d[1] + d[2] - d[3]) / 4, "pz": (1 - d[1] - d[2] + d[3]) / 4}


def coherent_part(R: np.ndarray) -> float:
    """What the twirl drops: the Frobenius norm of the PTM's off-diagonal part over sqrt(4^n) (`twirl.twirl_residual`'s measure)."""
    return float(np.linalg.norm(R - np.diag(np.diag(R))) / math.sqrt(R.shape[0]))


def _anti(a, b) -> int:
    return sum(1 for x, y in zip(a, b) if x and y and x != y) % 2


def wht(R: np.ndarray) -> np.ndarray:
    """Pauli probabilities of the twirl of an n-qubit PTM, by the Walsh-Hadamard transform of its diagonal (unnormalised)."""
    n = int(round(math.log(R.shape[0], 4)))
    idx = list(itertools.product(range(4), repeat=n))
    return np.array([sum((-1) ** _anti(k, j) * R[jj, jj] for jj, j in enumerate(idx)) for k in idx]) / 4 ** n


# ------------------------------------------------------------------ one-qubit pulse (three levels: |0>, |1>, |o>)
def pulse(prim: str, theta: float, params: ph.Params) -> dict:
    """A resonant pulse by `theta` about x (`rx`, `global_r`, `r`) or y (`ry`) at L1's Rabi frequency (pi/2 in the pulse duration
    of its beam). Noise from L1: ground T1 as amplitude damping both ways at 1/T1 (the qubit's two levels are equally
    likely to scatter into each other in the trap), pure dephasing at 1/T2; Raman scattering at L1's error per pi/2 over its
    duration, `raman_loss_fraction` of it to the other ground sublevels from each qubit level and `raman_dephasing_fraction`
    as dephasing; `single_qubit_depol_error` (and, on a local pulse, `local_rz_error`, the light-shift rotation it contains)
    per pi/2 of rotation as a depolarizing channel. Returns the Pauli probabilities given survival, the loss, the time and
    the coherent part."""
    g = params.get
    beam = "global_pulse_duration_us" if prim in ("r", "global_r") else "local_pulse_duration_us"
    t_pi2 = g(beam)
    t = abs(theta) / (math.pi / 2) * t_pi2
    om = theta / t
    k = [qt.basis(3, i) for i in range(3)]
    s01, s10 = k[0] * k[1].dag(), k[1] * k[0].dag()
    H = 0.5 * om * (s01 + s10) if prim != "ry" else 0.5 * om * (-1j * s01 + 1j * s10)
    zq = k[0] * k[0].dag() - k[1] * k[1].dag()
    g1 = 1 / g("t1_ground_us")
    cops = [math.sqrt(g1) * s01, math.sqrt(g1) * s10, math.sqrt(0.5 / g("t2_ground_us")) * zq]
    gam = g("raman_scattering_error") / t_pi2
    if gam > 0:
        fl, fd = g("raman_loss_fraction"), g("raman_dephasing_fraction")
        cops += [math.sqrt(fl * gam) * k[2] * k[0].dag(), math.sqrt(fl * gam) * k[2] * k[1].dag(), math.sqrt(fd * gam) * zq]
    S = (qt.liouvillian(H, cops) * t).expm()
    U = expm(-1j * 0.5 * om * t * (SX if prim != "ry" else SY))
    eps = g("single_qubit_depol_error") * abs(theta) / (math.pi / 2)
    if prim in ("rx", "ry"):
        eps += g("local_rz_error") * abs(theta) / (math.pi / 2)

    def apply(rho2):
        r3 = np.zeros((3, 3), complex)
        r3[:2, :2] = rho2
        return qt.vector_to_operator(S * qt.operator_to_vector(qt.Qobj(r3))).full()[:2, :2]
    R = ptm1(apply, U)
    p = {q: v + eps / 3 for q, v in pauli_of_ptm1(R).items()}
    return {"pauli": p, "p_loss": float(1 - R[0, 0]), "duration_us": t, "coherent_part": coherent_part(R), "apply": apply, "U": U, "eps": eps}


# ------------------------------------------------------------------ waits
def wait(t_us: float, params: ph.Params, echoed: bool) -> dict:
    """An atom waiting `t_us`: amplitude damping to |0> at 1/T1 (a QuTiP Lindblad map), and pure dephasing that brings the coherence
    to the measured decay, in which T1's share exp(-t / 2 T1) is already included, as L1 defines both times: exp(-t/T2) for an
    `echoed` wait, the Gaussian exp(-(t/T2*)^2) of a Ramsey measurement for a free one. While the measured free decay is still
    above T1's share alone (t < T2*^2 / 2 T1), no dephasing is added. Trap loss at 1/lifetime."""
    g = params.get
    t1 = g("t1_ground_us")
    k = [qt.basis(2, i) for i in range(2)]
    sm = k[0] * k[1].dag()
    AD = (qt.liouvillian(qt.qzero(2), [math.sqrt(1 / t1) * sm]) * t_us).expm()
    measured = math.exp(-t_us / g("t2_ground_us")) if echoed else math.exp(-(t_us / g("t2star_ground_us")) ** 2)
    f = min(1.0, measured / math.exp(-t_us / (2 * t1)))                    # the dephasing beyond T1's share
    apply = lambda r: (lambda m: np.array([[m[0, 0], f * m[0, 1]], [f * m[1, 0], m[1, 1]]]))(
        qt.vector_to_operator(AD * qt.operator_to_vector(qt.Qobj(r))).full())
    R = ptm1(apply)
    return {"pauli": pauli_of_ptm1(R), "p_loss": 1 - math.exp(-t_us / (g("trap_lifetime_s") * 1e6))}


# ------------------------------------------------------------------ transport
def transport(distance_um: float, duration_us: float, trap_freq_khz: float, mass_amu: float, levels: int = 40) -> dict:
    """The motional quanta an atom gains when its harmonic trap is carried `distance_um` in `duration_us` with the sine-acceleration
    profile of L3 (`oraql.native.noise.move_duration`), integrated in QuTiP: in the trap's frame the atom feels the force -m a(t),
    so H = hbar w a^dag a + m a(t) x0 (a + a^dag), x0 = sqrt(hbar / 2 m w), solved in the interaction picture from the ground
    state over `levels` Fock states. The mean quanta gained do not depend on the initial state (a forced oscillator).
    `top_level_population` is the final population of the highest Fock state kept, near 0 when `levels` is enough. At 12 levels the
    solver returned 0.029 quanta for a Cs move of 0.023 with nothing in the top level (the integration failed, not the truncation);
    from 20 levels it agrees with the closed form to 1e-6, from 40 to 1e-10, hence 40."""
    hbar, amu = 1.054571817e-34, 1.66053906660e-27
    m, w_s = mass_amu * amu, 2 * math.pi * trap_freq_khz * 1e3
    x0 = math.sqrt(hbar / (2 * m * w_s))
    w = w_s * 1e-6                                             # rad/us
    a0 = 2 * math.pi * distance_um * 1e-6 / (duration_us * 1e-6) ** 2       # m/s^2, the profile's peak acceleration
    g0 = m * a0 * x0 / hbar * 1e-6                             # rad/us: the force's coupling at the peak
    W = 2 * math.pi / duration_us
    a = qt.destroy(levels)
    H = [[a, lambda t: g0 * math.sin(W * t) * complex(math.cos(w * t), -math.sin(w * t))],
         [a.dag(), lambda t: g0 * math.sin(W * t) * complex(math.cos(w * t), math.sin(w * t))]]
    res = qt.sesolve(H, qt.basis(levels, 0), [0.0, duration_us],
                     options={"atol": 1e-14, "rtol": 1e-12, "nsteps": 10 ** 7, "max_step": min(duration_us, 2 * math.pi / w) / 20})
    psi = res.states[-1]
    return {"quanta": float(np.real(qt.expect(a.dag() * a, psi))), "top_level_population": float(abs(psi.full()[-1, 0]) ** 2),
            "levels": levels}


# ------------------------------------------------------------------ the CZ (two five-level atoms)
NLV = 5
COMPQ = [0, 1, 5, 6]                       # |00>, |01>, |10>, |11> in the 25-level space
JOINT = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]     # (a, b) fates, 0 qubit 1 leaked 2 lost (record order)


def _b(i):
    return qt.basis(NLV, i)


def _P(i, j):
    return _b(i) * _b(j).dag()


def cz_cops(params: ph.Params) -> list:
    """Collapse operators of one atom (1/us) from L1: Rydberg decay 1/tau_r split by its branches (the loss branch into the
    ground sink |L> and, `rydberg_branch_bbr_fraction` of it, black-body transfer to |R'>); off-resonant scattering from the
    intermediate state on each leg, (Omega_leg / 2 Delta)^2 / tau_e, split by the intermediate branches (a return to the
    level it left is dephasing); ground pure dephasing at 1/T2; white laser frequency noise of FWHM dnu as |r> dephasing at
    2 pi dnu."""
    g = params.get
    gr = 1 / g("rydberg_lifetime_us")
    bl, fb = g("rydberg_branch_loss"), g("rydberg_branch_bbr_fraction")
    c = [math.sqrt(gr * bl * (1 - fb)) * _P(3, 2), math.sqrt(gr * bl * fb) * _P(4, 2),
         math.sqrt(gr * g("rydberg_branch_to_1")) * _P(1, 2), math.sqrt(gr * g("rydberg_branch_to_0")) * _P(0, 2)]
    tau_e, Dm = g("intermediate_lifetime_ns") * 1e-3, g("intermediate_detuning_ghz") * 1e3
    for src, om_leg in ((1, g("rabi_lower_mhz")), (2, g("rabi_upper_mhz"))):
        gam = (om_leg / (2 * Dm)) ** 2 / tau_e
        for tgt, br in ((3, g("intermediate_branch_loss")), (1, g("intermediate_branch_to_1")), (0, g("intermediate_branch_to_0"))):
            c.append(math.sqrt(gam * br) * _P(tgt, src))
    c.append(math.sqrt(0.5 / g("t2_ground_us")) * (_P(0, 0) - _P(1, 1)))
    c.append(math.sqrt(2 * math.pi * g("laser_linewidth_khz") * 1e-3) * _P(2, 2))
    return c


def _h1(om, delta):
    return 0.5 * om * (_P(2, 1) + _P(1, 2)) - delta * _P(2, 2)


def _h2(om, da, db, V, f_rp):
    I = qt.qeye(NLV)
    nr, nR = _P(2, 2), _P(4, 4)
    return qt.tensor(_h1(om, da), I) + qt.tensor(I, _h1(om, db)) + V * qt.tensor(nr, nr) + f_rp * V * (qt.tensor(nR, nr) + qt.tensor(nr, nR))


def _gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def _detunings(params: ph.Params, n_atoms: int, doppler: str, n_mean: int = 9, n_diff: int = 3, added=(0.0, 0.0)) -> list:
    """Quasi-static detuning nodes [((da, db), weight)]. `common`: one draw, sigma sqrt(2)/T2*, shared. `per_atom`: the Doppler
    width (L1 temperature and beams) independent per atom, the rest of T2* common; the pair is averaged along its mean and
    half difference (independent normals), a lone atom over the sum of both parts.
    `added` (quanta per atom, a lone atom the first): an atom whose moves added n quanta has the Doppler variance of a
    temperature higher by move_k_share n h f_trap / k_B along k_eff (kinetic energy hbar w / 2 per quantum, m v^2 = hbar w).
    Unequal widths make the pair's two detunings correlated; they are averaged along the principal axes of their 2 x 2
    covariance (n_mean nodes along the wider, n_diff along the narrower)."""
    total = math.sqrt(2) / params.get("t2star_rydberg_us")
    if doppler == "common":
        x, w = _gh(n_mean)
        return [((total * a, total * a), b) for a, b in zip(x, w)]
    per = ph.doppler_sigma_rad_us(params)
    common = math.sqrt(max(total ** 2 - per ** 2, 0.0))
    kT = 1.380649e-23 * params.get("atom_temperature_uk") * 1e-6
    hf = 6.62607015e-34 * params.get("trap_freq_radial_khz") * 1e3 if any(added) else 0.0
    var = [per ** 2 * (1 + params.get("move_k_share") * n * hf / kT) for n in added]
    if n_atoms == 1:
        x, w = _gh(n_mean)
        s = math.sqrt(common ** 2 + var[0])
        return [((s * a, s * a), b) for a, b in zip(x, w)]
    (x, w), (z, v) = _gh(n_mean), _gh(n_diff)
    if not any(added) or var[0] == var[1]:          # equal widths: mean and half difference are independent normals
        ph_ = math.sqrt(var[0])
        sm, sd = math.hypot(common, ph_ / math.sqrt(2)), ph_ / math.sqrt(2)
        return [((sm * a + sd * c, sm * a - sd * c), b * u) for (a, b), (c, u) in itertools.product(zip(x, w), zip(z, v))]
    a11, a22, a12 = common ** 2 + var[0], common ** 2 + var[1], common ** 2
    if abs(a12) < 1e-300:                                   # no common part: the two detunings are independent
        (l1, e1), (l2, e2) = sorted([(a11, (1.0, 0.0)), (a22, (0.0, 1.0))], key=lambda t: -t[0])
    else:
        mid, rad = (a11 + a22) / 2, math.hypot((a11 - a22) / 2, a12)
        l1, l2 = mid + rad, mid - rad
        e1, e2 = [(a12 / math.hypot(a12, lam - a11), (lam - a11) / math.hypot(a12, lam - a11)) for lam in (l1, l2)]
    s1, s2 = math.sqrt(l1), math.sqrt(max(l2, 0.0))
    return [((s1 * e1[0] * a + s2 * e2[0] * c, s1 * e1[1] * a + s2 * e2[1] * c), b * u)
            for (a, b), (c, u) in itertools.product(zip(x, w), zip(z, v))]


def cz_map(params: ph.Params, segments, n_atoms: int, doppler: str = "per_atom", noise: bool = True, n_amp: int = 5,
           added=(0.0, 0.0), spacing_um: float | None = None) -> np.ndarray:
    """Superoperator (column stacking) of the CZ pulse `segments` [(duration, Omega, phase, Delta)] on one or two five-level
    atoms, averaged over the quasi-static detuning (`_detunings`) and the shot-to-shot Rabi scale 1 + eps, eps ~ N(0,
    rabi_rel_sigma^2). The drive phase of a piece enters by conjugation with exp(i phi n_r). `spacing_um`: the pair's
    distance (default gate_spacing_um)."""
    V = 2 * math.pi * ph.interaction_mhz(params.get("gate_spacing_um") if spacing_um is None else spacing_um, params=params)
    f_rp = params.get("rprime_blockade_factor")
    I = qt.qeye(NLV)
    cops = cz_cops(params) if noise else []
    if n_atoms == 2:
        cops = [qt.tensor(c, I) for c in cops] + [qt.tensor(I, c) for c in cops]
        nd = np.real(np.diag((qt.tensor(_P(2, 2), I) + qt.tensor(I, _P(2, 2))).full()))
    else:
        nd = np.real(np.diag(_P(2, 2).full()))
    dets = _detunings(params, n_atoms, doppler, added=added) if noise else [((0.0, 0.0), 1.0)]
    ys, vs = _gh(n_amp) if noise else (np.array([0.0]), np.array([1.0]))
    sig_a = params.get("rabi_rel_sigma")
    D = NLV ** n_atoms
    tot = np.zeros((D * D, D * D), complex)
    cache = {}
    for ((da, db), w), (y, u) in itertools.product(dets, zip(ys, vs)):
        S = np.eye(D * D, dtype=complex)
        for dur, om, phi, Dl in segments:
            om_ = om * (1 + sig_a * y)
            key = (dur, om_, Dl + da, Dl + db)
            if key not in cache:
                Hm = _h2(om_, Dl + da, Dl + db, V, f_rp) if n_atoms == 2 else _h1(om_, Dl + da)
                cache[key] = (qt.liouvillian(Hm, cops) * dur).expm().full()
            dU = np.exp(1j * phi * nd)
            sd = np.kron(np.conj(dU), dU)
            S = (sd[:, None] * cache[key] * np.conj(sd)[None, :]) @ S
        tot += w * u * S
    return tot


def _apply(S, rho):
    d = rho.shape[0]
    return (S @ rho.reshape(-1, order="F")).reshape(d, d, order="F")


def _embed(X, idx, d):
    M = np.zeros((d, d), complex)
    M[np.ix_(idx, idx)] = X
    return M


def cz(params: ph.Params, segments, doppler: str = "per_atom", added=(0.0, 0.0), spacing_um: float | None = None) -> dict:
    """What the CZ record holds, recomputed from `cz_map`: the single-atom phase and conditional phase of the noiseless pulse,
    the 15 Pauli probabilities given both atoms survive (twirled against Rz(theta)^2 CZ), 1 - F_avg with and without the
    population outside the qubit, the joint fates of the pair (qubit, leaked, lost: an atom in |L> is leaked with
    `leak_trapped_fraction`, one left in the Rydberg manifold is lost, the ejection at once of `rydberg_ejection_us` = 0),
    a lone atom's fates and the Pauli error of the live atom of a CZ whose partner is dark. `added`: the motional quanta each
    atom carries in (`_detunings`). `spacing_um`: the pair's distance (default gate_spacing_um)."""
    if params.get("rydberg_ejection_us") != 0:
        raise ValueError("the independent CZ model takes an atom left in the Rydberg manifold as lost (rydberg_ejection_us = 0)")
    S0 = cz_map(params, segments, 2, noise=False, spacing_um=spacing_um)
    S = cz_map(params, segments, 2, doppler, added=added, spacing_um=spacing_um)
    S1 = cz_map(params, segments, 1, doppler, added=(added[0], 0.0))

    def amp(i):
        rho = np.zeros((25, 25), complex)
        rho[i, 0] = 1
        return _apply(S0, rho)[i, 0]
    a01, a11 = amp(1), amp(6)
    th = float(np.angle(a01))
    U = np.diag([1, np.exp(1j * th), np.exp(1j * th), np.exp(1j * (2 * th + math.pi))])
    Ps = [functools.reduce(np.kron, ps) for ps in itertools.product(PAULI, repeat=2)]
    R = np.zeros((16, 16))
    for j, Pj in enumerate(Ps):
        Y = _apply(S, _embed(U.conj().T @ Pj @ U, COMPQ, 25))[np.ix_(COMPQ, COMPQ)]
        for i, Pi in enumerate(Ps):
            R[i, j] = np.real(np.trace(Pi @ Y)) / 4
    p = wht(R)
    F_pro = np.trace(R) / 16
    f = params.get("leak_trapped_fraction")
    W = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, f, 1 - f], [0, 0, 1]])
    pops = []
    for i in COMPQ:
        rho = np.zeros((25, 25), complex)
        rho[i, i] = 1
        pops.append(np.real(np.diag(_apply(S, rho))).reshape(5, 5))
    J = W.T @ (sum(pops) / 4) @ W
    p1 = []
    for lv in (0, 1):
        rho = np.zeros((5, 5), complex)
        rho[lv, lv] = 1
        p1.append(np.real(np.diag(_apply(S1, rho))))
    J1 = W.T @ (sum(p1) / 2)
    u1 = np.diag([1, np.exp(1j * th)])
    rho_a = np.zeros((5, 5), complex)
    rho_a[3, 3] = 1

    def lone(rho2):
        xb = np.zeros((5, 5), complex)
        xb[:2, :2] = rho2
        out = _apply(S, np.kron(rho_a, xb)).reshape(5, 5, 5, 5)
        return np.einsum("aiaj->ij", out)[:2, :2]
    R1 = ptm1(lone, u1)
    return {"single_atom_phase_rad": th, "conditional_phase_rad": float(np.angle(a11) - 2 * th),
            "pauli15": (p[1:] / R[0, 0]).tolist(), "one_minus_F_avg": float(1 - (4 * F_pro + 1) / 5),
            "one_minus_F_avg_leak": float(1 - (4 * F_pro + R[0, 0]) / 5), "p_out_joint": [float(J[a, b]) for a, b in JOINT],
            "p_leak": float(J[1].sum()), "p_loss": float(1 - J[0].sum()), "p_out_alone": [float(J1[1]), float(J1[2])],
            "lone_pauli": [pauli_of_ptm1(R1)[q] for q in KEYS], "coherent_part": coherent_part(R)}


def cz_spread(params: ph.Params, segments, sigma_um: float, doppler: str = "per_atom", n_nodes: int = 5) -> dict:
    """The CZ averaged over the pair distance R ~ N(gate_spacing_um, sigma_um^2), quasi-static over the gate: the mean of `cz` at
    the nodes of an `n_nodes` Gauss-Hermite rule (the record uses three; this quadrature is the check's own). The 15 Pauli
    probabilities conditional on survival are averaged as the record averages them, with 1 - F_avg. Returns them with the
    distances and weights."""
    x, w = _gh(n_nodes)
    r0 = params.get("gate_spacing_um")
    at = [cz(params, segments, doppler, spacing_um=r0 + sigma_um * a) for a in x]
    return {"spacing_um": [float(r0 + sigma_um * a) for a in x], "weights": w.tolist(),
            "pauli15": np.einsum("i,ij->j", w, np.array([q["pauli15"] for q in at])).tolist(),
            "one_minus_F_avg": float(sum(wi * q["one_minus_F_avg"] for wi, q in zip(w, at)))}
