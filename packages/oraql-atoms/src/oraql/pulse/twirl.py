# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""L2: Lindblad simulation of each native primitive and its Pauli twirl to PPVM channels.

Atom levels: 0=|0>, 1=|1>, 2=|r>, 3=|L> (sink for every decay to ground sublevels outside the qubit; `departures` splits
it into leaked and lost), 4=|R'> (other Rydberg states, reached by black-body transfer: not driven, still blockades a
partner in |r>; at the end of a gate it follows the fate of |r>, `rydberg_fate`).
The superoperator is built with plain numpy (column-stacking vec), piecewise-constant pulses give exact
propagators exp(L t). The twirl turns the computational-subspace Pauli transfer matrix (PTM) into
Pauli probabilities plus loss probabilities. See design/03_pulse_calibration.md.
"""
from __future__ import annotations
import copy, functools, itertools, math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from oraql.contracts import idle as IDLE
from oraql.contracts.versions import version
from oraql.physical import physical as ph

NL = 5
RP = 4                                 # level |R'>
I2, X, Y, Z = (np.array(m, complex) for m in ([[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]))
PAULI = [I2, X, Y, Z]
PNAME = "IXYZ"


def ket(i, n=NL):
    v = np.zeros((n, 1), complex); v[i] = 1; return v


def op(i, j, n=NL):
    return ket(i, n) @ ket(j, n).T


# ------------------------------------------------------------------ superoperator helpers
def spre(A): return np.kron(np.eye(A.shape[0]), A)          # vec(A rho), column stacking
def spost(B): return np.kron(B.T, np.eye(B.shape[0]))       # vec(rho B)


def liouvillian(H, cops):
    L = -1j * (spre(H) - spost(H))
    for c in cops:
        cd = c.conj().T; cdc = cd @ c
        L = L + np.kron(c.conj(), c) - 0.5 * spre(cdc) - 0.5 * spost(cdc)
    return L


def live_dissipator(cops, live, d):
    """The jump terms of `liouvillian` on the entries `live` of vec(rho) (d levels), for `liouvillian_live`: per collapse
    operator c, kron(c*, c) and half of spre and spost of c^dag c, restricted. Column stacking puts rho[r, k] at r + d k,
    so kron(A, B)[(r, k), (r', k')] = A[k, k'] B[r, r']: each entry is the product np.kron forms, without the d^2 x d^2
    matrices."""
    r, k = live % d, live // d
    rr, kk = np.ix_(r, r), np.ix_(k, k)
    eye = np.eye(d)
    terms = []
    for c in cops:
        cdc = c.conj().T @ c
        terms.append((c.conj()[kk] * c[rr], 0.5 * (eye[kk] * cdc[rr]), 0.5 * (cdc.T[kk] * eye[rr])))
    return terms


def liouvillian_live(H, terms, live, d):
    """liouvillian(H, cops)[np.ix_(live, live)] from `terms = live_dissipator(cops, live, d)`, equal to it bit for bit
    (the same products, summed in the same order; tests/test_full_dm.py checks it) at the cost of the live block only."""
    r, k = live % d, live // d
    rr, kk = np.ix_(r, r), np.ix_(k, k)
    eye = np.eye(d)
    L = -1j * (eye[kk] * H[rr] - H.T[kk] * eye[rr])
    for K, P, Q in terms:
        L = L + K - P - Q
    return L


def vec(rho): return rho.reshape(-1, order="F")
def unvec(v, d): return v.reshape(d, d, order="F")


def embed2(a, b):  # two-atom operator
    return np.kron(a, b)


# ------------------------------------------------------------------ pulse protocols (pluggable)
CZ_PHASE = math.pi             # the conditional phase of a CZ, the default target of a protocol


class CZProtocol:
    """A CZ protocol is a list of constant segments (duration_us, Omega_rad_us, phase_rad, Delta_rad_us).
    `calibration_knob` = (`Miscalibrated` parameter, first secant step) that `oraql.pulse.honest` re-fits so the noisy gate's
    conditional phase is the target: by default the laser detuning (every pulse shape responds to it).
    `target_cphase` is the conditional phase the pulse is designed for (pi: a CZ); the record carries it and every ideal gate
    (`cz_ideal`, `honest.cz_status`) is built from it. `noiseless_tol` is the largest noiseless infidelity against that
    target, at the profile's V/Omega (`noiseless_infidelity`), for which the pulse counts as that gate: `default_protocol`
    and `build_record` check it, so a pulse is never used on a blockade ratio it does not suit."""
    name = "abstract"
    calibration_knob = ("delta_mhz", 0.01)
    target_cphase = CZ_PHASE
    noiseless_tol = 1e-3
    def segments(self, omega_rad_us: float):  # -> list[(dur, Omega, phase, Delta)]
        raise NotImplementedError


class PiecewiseProtocol(CZProtocol):
    def __init__(self, name, segs_dimless):
        """segs_dimless: [(Omega*T_seg, phase, Delta/Omega)] with Omega fixed by the caller."""
        self.name, self._s = name, segs_dimless
    def segments(self, omega):
        return [(a / omega, omega, ph_, d * omega) for a, ph_, d in self._s]


# Found by `python -m oraql.pulse.twirl --search`: equal two pulses, resonance on |1>-|r> shifted by Delta, phase jump xi.
TIME_OPTIMAL_TWO_PULSE = PiecewiseProtocol(
    "time_optimal_two_pulse",
    [(4.29266, 0.0, -0.377373), (4.29266, 3.90251, -0.377373)])   # (Omega T_seg, phase, Delta/Omega)
TIME_OPTIMAL_TWO_PULSE.calibration_knob = ("phase_rad", -0.01)      # the phase jump xi, what a lab scans
class SmoothPhaseProtocol(CZProtocol):
    """Constant amplitude, phase phi(t) = A cos(w t - phi0) + delta0 t, discretised into n constant pieces.
    Default parameters: Evered et al. 2023 Methods Eq. (1), the form of the Jandura-Pupillo time-optimal gate:
    A = 2 pi 0.1122, w = 1.0431 Omega, phi0 = -0.7318, delta0 = 0, Omega T / 2pi = 1.215."""
    name = "smooth_phase_sinusoid"
    def __init__(self, A=2 * math.pi * 0.1122, w_over_om=1.0431, phi0=-0.7318, d0_over_om=0.0, om_T_over_2pi=1.215, n=240):
        self.A, self.w, self.phi0, self.d0, self.OmT, self.n = A, w_over_om, phi0, d0_over_om, om_T_over_2pi * 2 * math.pi, n
    def segments(self, omega):
        T = self.OmT / omega; dt = T / self.n; segs = []
        for k in range(self.n):
            t = (k + 0.5) * dt
            segs.append((dt, omega, self.A * math.cos(self.w * omega * t - self.phi0) + self.d0 * omega * t, 0.0))
        return segs


SMOOTH_PHASE = SmoothPhaseProtocol()


class HarmonicPhaseProtocol(CZProtocol):
    """Constant amplitude, phase from oraql.pulse.cz_optimize.phase_profile (sinusoid, linear ramp, harmonics 2..K),
    optimised noiselessly for one blockade ratio `v_over_omega`; n constant pieces."""
    def __init__(self, name, x, K, v_over_omega, n=240):
        self.name, self.x, self.K, self.v_over_omega, self.n = name, list(x), K, v_over_omega, n
    def segments(self, omega):
        from oraql.pulse.cz_optimize import phase_profile
        _, phi, dt = phase_profile(self.x, self.n, self.K)
        return [(dt / omega, omega, float(p), 0.0) for p in phi]


# Found by `python -m oraql.pulse.cz_optimize 3.4333 1`: pure sinusoid at V/Omega = 10.3/3 (cs133_radnaev2024), 1-F < 1e-13
# noiseless, Omega T = 7.896 (the experiment's sinusoidal-phase pulse is 7.85/Omega, arXiv:2408.08288 p.5).
# x = (A, w/Omega, phi0, d0/Omega, Omega T).
SINUSOID_CS133 = HarmonicPhaseProtocol(
    "sinusoid_v3p43", [1.80634526, 0.65891463, 1.03045686, 0.39059671, 7.89556961], K=1, v_over_omega=10.3 / 3)
# Alternative, `python -m oraql.pulse.cz_optimize 3.4333 3`: two extra harmonics, Omega T = 7.667 (3% shorter).
HARMONIC3_CS133 = HarmonicPhaseProtocol(
    "harmonic3_v3p43", [0.50270361, 1.26722156, 0.14579325, -0.01547193, 7.66745517,
                        -0.05779038, 0.19254376, -0.2101932, -0.09828292], K=3, v_over_omega=10.3 / 3)
PROTOCOLS = {p.name: p for p in (TIME_OPTIMAL_TWO_PULSE, SMOOTH_PHASE, SINUSOID_CS133, HARMONIC3_CS133)}

# Default CZ, in order of preference: the first that is a CZ without noise at the profile's V/Omega (from L1: C6,
# gate_spacing_um, rabi_two_photon_mhz) within its `noiseless_tol`. The two-pulse gate is designed for V >> Omega, the
# sinusoid for V/Omega = 3.43; no profile id is named.
DEFAULT_ORDER = (TIME_OPTIMAL_TWO_PULSE.name, SINUSOID_CS133.name)


def rates_omega_v(params: ph.Params | None = None) -> tuple[float, float]:
    """(Omega, V) in rad/us of a profile's CZ: the two-photon Rabi frequency and the interaction at gate_spacing_um."""
    pr = ph.resolve(params)
    return 2 * math.pi * pr.get("rabi_two_photon_mhz"), 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)


@functools.lru_cache(maxsize=256)
def _noiseless(segs: tuple, V: float, target: float) -> tuple[float, float]:
    """(1 - F_avg, conditional phase) of the noiseless pulse in the blockade subspaces: |01> couples to |0r> (two
    levels), |11> to (|1r> + |r1>)/sqrt 2 and |rr> (three), with the Hamiltonian of `drive_h1` and `two_atom_h`. The
    single-atom phase is removed as in `ideal_cz_phase`; F_avg is against diag(1, e^{i th}, e^{i th}, e^{i (2 th + target)})."""
    a, b, s2 = np.array([1, 0], complex), np.array([1, 0, 0], complex), math.sqrt(2) / 2
    for dt, Om, phi, D in segs:
        e = np.exp(1j * phi)
        H1 = np.array([[0, 0.5 * Om * np.conj(e)], [0.5 * Om * e, -D]])
        H2 = np.array([[0, s2 * Om * np.conj(e), 0], [s2 * Om * e, -D, s2 * Om * np.conj(e)], [0, s2 * Om * e, V - 2 * D]])
        a, b = expm(-1j * H1 * dt) @ a, expm(-1j * H2 * dt) @ b
    th = np.angle(a[0])
    c = np.array([1, a[0], a[0], b[0]])
    tgt = np.array([1, np.exp(1j * th), np.exp(1j * th), np.exp(1j * (2 * th + target))])
    return float(1 - (np.sum(abs(c) ** 2) + abs(np.sum(np.conj(tgt) * c)) ** 2) / 20), float(np.angle(b[0]) - 2 * th)


def noiseless_infidelity(protocol: CZProtocol, params: ph.Params | None = None) -> float:
    """1 - F_avg of `protocol` without noise on a profile, against its own target gate (`_noiseless`)."""
    omega, V = rates_omega_v(params)
    return _noiseless(tuple(tuple(float(x) for x in s) for s in protocol.segments(omega)), V, float(protocol.target_cphase))[0]


def default_protocol(params: ph.Params | None = None) -> str:
    """The first protocol of DEFAULT_ORDER that is its target gate without noise on this profile (`noiseless_tol`)."""
    pr = ph.resolve(params)
    for name in DEFAULT_ORDER:
        if noiseless_infidelity(PROTOCOLS[name], pr) <= PROTOCOLS[name].noiseless_tol:
            return name
    omega, V = rates_omega_v(pr)
    raise ValueError(f"no default CZ protocol is a CZ on profile {pr.profile_id} at V/Omega = {V / omega:.3g} (noiseless 1 - F_avg: "
                     + ", ".join(f"{n} {noiseless_infidelity(PROTOCOLS[n], pr):.2g}" for n in DEFAULT_ORDER)
                     + "); design one with `python -m oraql.pulse.cz_optimize`, register it and pass it as the protocol")


def register_protocol(p: CZProtocol): PROTOCOLS[p.name] = p


class Miscalibrated(CZProtocol):
    """A protocol with systematic control errors, for calibration studies. Every segment of `base` gets
      omega_rel   Rabi frequency error: Omega -> Omega (1 + omega_rel); durations are unchanged (pulse area error)
      delta_mhz   laser detuning offset: Delta -> Delta + 2 pi delta_mhz (rad/us)
      phase_rad   phase step at the end of the first segment, added to every later segment: the error of the phase
                  jump xi of the two-pulse gate (for a smooth-phase protocol it is a step after its first piece)
    With all three zero the segments and the name are those of `base`. As for every protocol, the record removes the
    single-atom phase of this pulse's own noiseless evolution (a free frame change, `ideal_cz_phase`), so the error is
    the conditional-phase error plus the non-unitary part; a single-atom phase drift left uncorrected is not included."""

    KEYS = ("omega_rel", "delta_mhz", "phase_rad")

    def __init__(self, base: CZProtocol, omega_rel: float = 0.0, delta_mhz: float = 0.0, phase_rad: float = 0.0):
        self.base, self.omega_rel, self.delta_mhz, self.phase_rad = base, float(omega_rel), float(delta_mhz), float(phase_rad)
        off = [f"{k}={getattr(self, k):g}" for k in self.KEYS if getattr(self, k)]
        self.name = f"{base.name}[{','.join(off)}]" if off else base.name

    @property
    def calibration_knob(self):
        return self.base.calibration_knob

    @property
    def target_cphase(self):
        return self.base.target_cphase

    @property
    def noiseless_tol(self):              # a miscalibrated pulse misses its target without noise on purpose
        return self.base.noiseless_tol if self.name == self.base.name else math.inf

    def segments(self, omega):
        d = 2 * math.pi * self.delta_mhz
        return [(t, om * (1 + self.omega_rel), phi + (self.phase_rad if i else 0.0), D + d)
                for i, (t, om, phi, D) in enumerate(self.base.segments(omega))]


# ------------------------------------------------------------------ Hamiltonians and noise
def drive_h1(Om, phi, D):
    return 0.5 * Om * (np.exp(1j * phi) * op(2, 1) + np.exp(-1j * phi) * op(1, 2)) - D * op(2, 2)


def cops_atom(scatter=True, decay=True, phase=True, params: ph.Params | None = None):
    """Collapse operators of one atom (units 1/us), from physical.rates and the entries of `params`."""
    r = ph.rates(params); g = ph.resolve(params).get
    c = []
    gr = r["gamma_r"] if decay else 0.0
    b_out, f_bbr = g("rydberg_branch_loss"), g("rydberg_branch_bbr_fraction")
    for b, tgt in ((b_out * (1 - f_bbr), 3), (b_out * f_bbr, RP), (g("rydberg_branch_to_1"), 1), (g("rydberg_branch_to_0"), 0)):
        c.append(math.sqrt(gr * b) * op(tgt, 2))
    for gam, src in (((r["gamma_sc_1"], 1), (r["gamma_sc_r"], 2)) if scatter else ()):      # intermediate-state scattering
        for b, tgt in ((g("intermediate_branch_loss"), 3), (g("intermediate_branch_to_1"), 1), (g("intermediate_branch_to_0"), 0)):
            if tgt != src:
                c.append(math.sqrt(gam * b) * op(tgt, src))
            else:
                c.append(math.sqrt(gam * b) * op(src, src))            # return to itself: pure dephasing
    zq = op(0, 0) - op(1, 1)
    c.append(math.sqrt(0.5 * r["gamma_phi_g"]) * zq)                   # ground T2 (pure dephasing part)
    if phase:                                                          # white laser frequency noise on the ground-Rydberg coherence
        c.append(math.sqrt(r["gamma_laser"]) * op(2, 2))
    return c


def two_atom_cops(cops):
    I = np.eye(NL)
    return [np.kron(c, I) for c in cops] + [np.kron(I, c) for c in cops]


def two_atom_h(Om, phi, D, V, D_b=None, rprime=1.0):
    """Both atoms driven, atom b at detuning `D_b` (default `D`); |r>|r> shifted by V. An atom in |R'> shifts its
    partner's |r> by `rprime` V (L1 `rprime_blockade_factor`, assumed 1: the resonant dipole-dipole C3 interaction of nS
    with a neighbouring nP is at least the nS-nS van der Waals shift, so it blockades at least as well)."""
    I = np.eye(NL)
    h1 = drive_h1(Om, phi, D)
    hb = h1 if D_b is None else drive_h1(Om, phi, D_b)
    return (np.kron(h1, I) + np.kron(I, hb) + V * np.kron(op(2, 2), op(2, 2))
            + rprime * V * (np.kron(op(RP, RP), op(2, 2)) + np.kron(op(2, 2), op(RP, RP))))


COMP1 = [0, 1]
COMP2 = [a * NL + b for a in (0, 1) for b in (0, 1)]


def gh_nodes(n=9):
    """Gauss-Hermite nodes/weights for a standard normal (probabilists')."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


SINKS = (3, RP)
DOPPLER = ("common", "per_atom")   # how the quasi-static detuning of T2* is shared by the atoms of a pair (seg_superop)
N_GH_D = 3                         # nodes over half the pair's detuning difference (doppler="per_atom"); a solver setting


@functools.lru_cache(maxsize=4)
def live_indices(n_atoms: int) -> np.ndarray:
    """Indices of vec(rho) (column stacking) that can be nonzero when the input lies in the driven levels {0, 1, 2}.
    The sink levels (3 and |R'>) are reached only by jumps, which fill a sink's population from |r><r| (or a ground
    population); nothing couples a sink to the other levels coherently, so per atom only the (bra, ket) pairs inside
    {0, 1, 2} and the two sink populations occur: 11 of NL^2 = 25. That subspace is invariant under every Liouvillian
    here, so its block of exp(L t) is exact."""
    if n_atoms not in (1, 2):
        raise ValueError(f"n_atoms = {n_atoms}: the pulse superoperators cover one or two atoms")
    one = [(i, j) for i in range(3) for j in range(3)] + [(k, k) for k in SINKS]
    D = NL ** n_atoms
    if n_atoms == 1:
        return np.array(sorted(r + D * c for r, c in one))
    return np.array(sorted((ar * NL + br) + D * (ac * NL + bc) for ar, ac in one for br, bc in one))


def swap_perm(live: np.ndarray) -> np.ndarray:
    """Positions in `live` (two atoms) of each entry's image under exchanging the atoms: S[perm][:, perm] is the
    superoperator with the atoms' roles swapped."""
    D = NL ** 2
    pos = {int(k): n for n, k in enumerate(live)}
    sw = lambda r: (r % NL) * NL + r // NL
    return np.array([pos[sw(int(k) % D) + D * sw(int(k) // D)] for k in live])


def _heated_detuning(common: float, sigmas: list, n_atoms: int):
    """(sig, sig_d, mix) of `seg_superop` for Doppler widths `sigmas` per atom (rad/us) and the common part `common`: atom i's
    detuning is mix[0][i] sig x + mix[1][i] sig_d z with x, z independent standard normals. A lone atom has one width. For a
    pair, the covariance [[c^2 + sa^2, c^2], [c^2, c^2 + sb^2]] is split along its eigenvectors (u for the larger eigenvalue,
    w for the smaller), scaled so that equal widths give mix ((1, 1), (1, -1)) and the mean and half difference."""
    if n_atoms == 1:
        return math.hypot(common, sigmas[0]), 0.0, ((1.0, 1.0), (1.0, -1.0))
    if sigmas[0] == sigmas[1]:                     # equal widths: the mean and half difference, as for the cold pair
        return math.hypot(common, sigmas[0] / math.sqrt(2)), sigmas[0] / math.sqrt(2), ((1.0, 1.0), (1.0, -1.0))
    c2 = common ** 2
    lam, vec_ = np.linalg.eigh(np.array([[c2 + sigmas[0] ** 2, c2], [c2, c2 + sigmas[1] ** 2]]))
    u, w = vec_[:, 1] * math.copysign(1.0, vec_[0, 1]), vec_[:, 0] * math.copysign(1.0, vec_[0, 0])
    r2 = math.sqrt(2)
    return (math.sqrt(max(lam[1], 0.0) / 2), math.sqrt(max(lam[0], 0.0) / 2),
            ((float(r2 * u[0]), float(r2 * u[1])), (float(r2 * w[0]), float(r2 * w[1]))))


def seg_superop(segments, n_atoms, V, cops_fn=cops_atom, noise=True, quasi_static=True, n_gh=9, intensity=True, n_gh_amp=5,
                params: ph.Params | None = None, doppler="per_atom", n_gh_d=N_GH_D, added_quanta=(0.0, 0.0)):
    """Superoperator of a pulse sequence. Quasi-static Gaussian detuning noise on |r> (T2* of the table) is a
    convex average of unitary-plus-Lindblad evolutions over delta ~ N(0, sigma^2), exp(-(t/T2*)^2) coherence decay.
    `doppler="common"` gives both atoms of a pair the same delta. `doppler="per_atom"` (the default) splits it by origin
    (`physical.detuning_noise`): each atom's Doppler shift independent, the rest of T2* common; the two atoms' detunings
    are averaged over their mean (n_gh nodes) and half-difference (independent Gaussians; n_gh_d nodes, fewer since
    the difference is small: tests/test_doppler.py checks it against n_gh). A lone atom sees both parts.
    `added_quanta` (per atom; a lone atom takes the first) widens each atom's Doppler part by the motion its moves added
    (`physical.doppler_sigma_rad_us`); the common part stays the measured T2*'s. With unequal widths the pair's two detunings
    are averaged along the eigenvectors of their covariance, which are the mean and half difference when the widths agree.
    Shot-to-shot laser intensity noise is a second quasi-static average, Omega -> Omega (1 + eps), eps ~ N(0, rabi_rel_sigma^2).
    Exact on inputs in the driven levels {0, 1, 2} (every input used here), computed on the invariant subspace
    `live_indices`; the columns of other inputs are zero. One or two atoms (`n_atoms`), the two coupled by V."""
    if n_atoms not in (1, 2):
        raise ValueError(f"n_atoms = {n_atoms}: seg_superop covers one or two atoms (oraql.lab.full_dm has the noiseless many-atom evolution)")
    if doppler not in DOPPLER:
        raise ValueError(f"doppler {doppler!r}: use one of {DOPPLER}")
    g = ph.resolve(params).get
    cops = cops_fn(params=params) if noise else []
    sig = sig_d = 0.0                     # 1 sigma of the pair's mean detuning and of half their difference
    mix = ((1.0, 1.0), (1.0, -1.0))       # how the two quadrature directions enter atom a's and atom b's detuning
    if noise and quasi_static and doppler == "common":
        sig = math.sqrt(2) / g("t2star_rydberg_us")
    elif noise and quasi_static:
        dn = ph.detuning_noise(params)
        sig, sig_d = (math.hypot(dn["common"], dn["per_atom"]), 0.0) if n_atoms == 1 else \
            (math.hypot(dn["common"], dn["per_atom"] / math.sqrt(2)), dn["per_atom"] / math.sqrt(2))
        if any(added_quanta):
            sig, sig_d, mix = _heated_detuning(dn["common"], [ph.doppler_sigma_rad_us(params, n) for n in added_quanta], n_atoms)
    sig_a = g("rabi_rel_sigma") if (noise and intensity) else 0.0
    xs, ws = gh_nodes(n_gh) if sig > 0 else (np.array([0.0]), np.array([1.0]))
    zs, vz = gh_nodes(n_gh_d) if sig_d > 0 else (np.array([0.0]), np.array([1.0]))
    ys, vs = gh_nodes(n_gh_amp) if sig_a > 0 else (np.array([0.0]), np.array([1.0]))
    dim2 = (NL ** n_atoms) ** 2
    live = live_indices(n_atoms)
    terms = live_dissipator(two_atom_cops(cops) if n_atoms == 2 else cops, live, NL ** n_atoms)    # once per call
    tot = np.zeros((dim2, dim2), complex)
    # The drive phase enters only as e^{i phi}|r><1|, so L(phi) = R L(0) R^-1 with R the (diagonal) superoperator of
    # exp(i phi n_r); jump operators only pick up phases. One expm per (dur, Omega, Delta), phase applied elementwise.
    nr = np.diag(op(2, 2)).real
    nr = nr if n_atoms == 1 else (np.add.outer(nr, nr)).ravel()
    cache = {}
    perm = swap_perm(live) if n_atoms == 2 and sig_d > 0 and mix == ((1.0, 1.0), (1.0, -1.0)) else None   # mirror nodes need equal widths
    for (x, w), (z, v), (y, u) in itertools.product(zip(xs, ws), zip(zs, vz), zip(ys, vs)):
        w = w * v * u
        S = np.eye(len(live), dtype=complex)
        for dur, Om, phi, D in segments:
            Om = Om * (1 + sig_a * y)
            Da = D - mix[0][0] * sig * x - mix[1][0] * sig_d * z     # shift of |r> energy: H contains -D|r><r|
            Db = D - mix[0][1] * sig * x - mix[1][1] * sig_d * z     # mix = ((1, 1), (1, -1)): the mean and half difference
            key = (dur, Om, Da, Db)
            if key not in cache and perm is not None and (dur, Om, Db, Da) in cache:     # the mirror node: atoms exchanged
                cache[key] = cache[(dur, Om, Db, Da)][np.ix_(perm, perm)]
            if key not in cache:
                H = two_atom_h(Om, 0.0, Da, V, Db, g("rprime_blockade_factor")) if n_atoms == 2 else drive_h1(Om, 0.0, Da)
                cache[key] = expm(liouvillian_live(H, terms, live, NL ** n_atoms) * dur)
            u_ = np.exp(1j * phi * nr)
            d = np.kron(np.conj(u_), u_)[live]           # vec(U rho U^dag) = (U* kron U) vec(rho), column stacking
            S = (d[:, None] * cache[key] * np.conj(d)[None, :]) @ S
        tot[np.ix_(live, live)] += w * S
    return tot


# ------------------------------------------------------------------ twirl core
def embed_comp(Q, n_atoms):
    """Embed an operator on the computational subspace into the full space."""
    d = NL ** n_atoms
    idx = COMP1 if n_atoms == 1 else COMP2
    M = np.zeros((d, d), complex)
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            M[i, j] = Q[a, b]
    return M


def pauli_basis(n):
    return [functools_kron([PAULI[i] for i in ix]) for ix in itertools.product(range(4), repeat=n)]


def functools_kron(ms):
    out = np.eye(1)
    for m in ms: out = np.kron(out, m)
    return out


def comp_block(M, n_atoms):
    idx = COMP1 if n_atoms == 1 else COMP2
    return M[np.ix_(idx, idx)]


def ptm_error(S, n_atoms, U_ideal=None):
    """PTM of the error channel N with E = N o U: R_ij = Tr[P_i E(U^dag P_j U)] / d, restricted to the comp subspace."""
    d = 2 ** n_atoms
    P = pauli_basis(n_atoms)
    U = np.eye(d) if U_ideal is None else U_ideal
    R = np.zeros((d * d, d * d))
    for j, Pj in enumerate(P):
        X0 = embed_comp(U.conj().T @ Pj @ U, n_atoms)
        Y1 = unvec(S @ vec(X0), NL ** n_atoms)
        Yc = comp_block(Y1, n_atoms)
        for i, Pi in enumerate(P):
            R[i, j] = np.real(np.trace(Pi @ Yc)) / d
    return R


def wht_probs(R, n):
    """Pauli probabilities p_k = 4^-n sum_j (-1)^<k,j> R_jj; <k,j>=1 if P_k and P_j anticommute."""
    P = list(itertools.product(range(4), repeat=n))
    def anti(a, b):
        s = 0
        for x, y in zip(a, b):
            if x and y and x != y: s ^= 1
        return s
    p = np.zeros(len(P))
    for k, kk in enumerate(P):
        p[k] = sum((-1) ** anti(kk, jj) * R[j, j] for j, jj in enumerate(P)) / 4 ** n
    return p


def twirl_residual(R):
    off = R - np.diag(np.diag(R))
    return float(np.linalg.norm(off) / math.sqrt(R.shape[0]))


def survival_marginals(S, n_atoms):
    """Average over computational basis inputs: marginal survival per atom and joint survival probabilities."""
    D = NL ** n_atoms
    idx = COMP1 if n_atoms == 1 else COMP2
    pops = np.zeros(D)
    for i in idx:
        rho = np.zeros((D, D), complex); rho[i, i] = 1
        out = np.real(np.diag(unvec(S @ vec(rho), D)))
        pops += out / len(idx)
    if n_atoms == 1:
        return {"surv": pops[:2].sum(), "pops": pops}
    P = pops.reshape(NL, NL)
    ina = P[:2, :].sum(); inb = P[:, :2].sum()
    both = P[:2, :2].sum()
    only_a_lost = P[2:, :2].sum(); only_b_lost = P[:2, 2:].sum(); both_lost = P[2:, 2:].sum()
    return {"surv_a": ina, "surv_b": inb, "both_in": both, "only_a_lost": only_a_lost,
            "only_b_lost": only_b_lost, "both_lost": both_lost, "pops": P}


def rydberg_fate(params: ph.Params | None = None) -> list[float]:
    """[q, k, l]: what becomes of an atom left in the Rydberg manifold (|r> or |R'>) at the end of a gate, before the next
    one. Tweezer ejection (rate 1/`rydberg_ejection_us`, 0 = at once) competes with radiative decay to the ground manifold
    (the measured Rydberg decay rate without its black-body part); radiative decay lands in the qubit (q) with the share
    of the to_0 and to_1 branches, otherwise in another ground sublevel, leaked with `leak_trapped_fraction` (k) or lost.
    Ejection is loss (l). No coherence carries over: nothing drives |r> <-> |1> between gates."""
    g = ph.resolve(params).get
    t_ej = g("rydberg_ejection_us")
    if t_ej <= 0:
        return [0.0, 0.0, 1.0]
    b_q, b_out, f_bbr = g("rydberg_branch_to_0") + g("rydberg_branch_to_1"), g("rydberg_branch_loss"), g("rydberg_branch_bbr_fraction")
    g_rad = (1 - b_out * f_bbr) / g("rydberg_lifetime_us")
    p_dec = g_rad / (g_rad + 1 / t_ej)
    q = p_dec * b_q / (b_q + b_out * (1 - f_bbr))
    k = (p_dec - q) * g("leak_trapped_fraction")
    return [q, k, 1 - q - k]


def departures(pops, f, rf=(0.0, 0.0, 1.0)):
    """Split the end-of-map populations into qubit (q), leaked (k) and lost (l), per atom. Level 3 collects every decay to
    ground sublevels outside the qubit; a fraction f of it stays trapped (leaked), the rest is lost. Population left in
    the Rydberg manifold (|r> and |R'>) follows `rf` = `rydberg_fate` (default: lost, the tweezer ejects it at once).
    `pops` is the single-atom vector (NL) or the two-atom matrix (NL x NL); returns the category vector [q, k, l] or the
    joint 3x3 matrix. A Rydberg atom that decays back to the qubit counts as q here; `_cz_record` depolarizes it."""
    W = np.array([[1, 0, 0], [1, 0, 0], list(rf), [0, f, 1 - f], list(rf)])
    return W.T @ pops if np.ndim(pops) == 1 else W.T @ pops @ W


JOINT = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]     # (a, b) cells of p_out_joint, 0 q 1 k 2 l


# ------------------------------------------------------------------ CZ
def ideal_cz_phase(S_noiseless):
    """Single-atom phase theta (fixed by the noiseless unitary) so that U_ideal = Rz(theta)^2 CZ up to global phase."""
    D = NL * NL
    # unitary amplitudes of the noiseless superoperator on |ab><ab| coherences with |00>
    def amp(i, j):
        rho = np.zeros((D, D), complex); rho[i, j] = 1
        return unvec(S_noiseless @ vec(rho), D)[i, j]
    def coh(i):
        rho = np.zeros((D, D), complex); rho[i, 0] = 1
        return unvec(S_noiseless @ vec(rho), D)[i, 0]
    c01, c11 = coh(1), coh(NL + 1)           # <01|U|01> conj(<00|U|00>), same for |11>
    th = np.angle(c01)
    return th, np.angle(c11) - 2 * th, abs(c01), abs(c11)


def cz_ideal(th, target=CZ_PHASE):
    """The ideal gate of a pulse that leaves single-atom phase `th`: Rz(th) x Rz(th) times the conditional phase `target`."""
    return np.diag([1, np.exp(1j * th), np.exp(1j * th), np.exp(1j * (2 * th + target))])


def cz_record(protocol=None, omega_mhz=None, V_mhz=None, spacing_um=None, noise=True,
              scatter=True, decay=True, dephase=True, n_gh=9, intensity=True, phase=True, n_gh_amp=5,
              params: ph.Params | None = None, state_dependent=False, lone_atom=True, honest=False, recalibrate=False,
              doppler="per_atom", added_quanta=(0.0, 0.0), calibration_spacing_um=None):
    """CZ entry of the CalibrationRecord and extra quantities (fidelities, PTM, ...) of a protocol. Results are cached
    per process by the protocol's segments, the frequencies, the noise switches and the (immutable) parameters, so
    repeated calls with the same inputs (every task of a sweep, describe and fit calls) cost one simulation; each call
    returns its own copy.
    `recalibrate=True` changes the actual gate: the protocol's `calibration_knob` is re-fitted so the noisy pulse's conditional phase is
    pi and the Z correction is taken from the noisy pulse, as a lab calibrates the gate it runs (`extra["protocol_name"]` names it).
    `honest=True` (`oraql.pulse.honest`) changes the approximation: the Pauli probabilities and a factor on the departures are the
    closest record that never claims a better fidelity than the actual gate for any pure input (Setiawan et al., Eqs. 13 and 14),
    for the pair and for a live atom whose partner is gone; the record carries the gate's diamond distance (`epsilon_diamond`) and
    `extra["honest"]` the fits.
    `doppler` (`seg_superop`): "per_atom" (default) makes the Doppler part of T2* independent per atom
    (`physical.detuning_noise`, `extra["detuning_noise"]`); "common" gives both atoms one quasi-static detuning.
    `added_quanta` (a, b): the motional quanta the two atoms' moves added, which widen each one's Doppler part (`seg_superop`;
    the record's `heating` slope comes from it); a lone atom takes the first.
    `calibration_spacing_um` (with `recalibrate`): the distance at which the lab calibrated the pulse, when it runs at another
    (`spacing_um`, an atom pair off its sites: `cz_spread_record`); default the distance it runs at."""
    if doppler not in DOPPLER:
        raise ValueError(f"doppler {doppler!r}: use one of {DOPPLER}")
    pr = ph.resolve(params)
    protocol = PROTOCOLS[default_protocol(pr)] if protocol is None else protocol
    omega = 2 * math.pi * (pr.get("rabi_two_photon_mhz") if omega_mhz is None else omega_mhz)
    V = 2 * math.pi * (ph.interaction_mhz(pr.get("gate_spacing_um") if spacing_um is None else spacing_um, params=pr) if V_mhz is None else V_mhz)
    segs = tuple(tuple(float(x) for x in seg) for seg in protocol.segments(omega))
    flags = (noise, scatter, decay, dephase, n_gh, intensity, phase, n_gh_amp, doppler, state_dependent, lone_atom, honest, recalibrate)
    target = float(protocol.target_cphase)
    added = tuple(float(n) for n in added_quanta)
    if not recalibrate:
        return copy.deepcopy(_cz_record(segs, omega, V, flags, pr, target, added))
    from oraql.pulse import honest as H
    knob, step = protocol.calibration_knob
    V_cal = V if calibration_spacing_um is None else 2 * math.pi * ph.interaction_mhz(calibration_spacing_um, params=pr)
    offset = H.calibration_offset(segs, omega, V_cal, flags[:9], pr, knob, step, target)
    protocol = Miscalibrated(protocol, **{knob: offset})
    segs = tuple(tuple(float(x) for x in seg) for seg in protocol.segments(omega))
    rec, extra = copy.deepcopy(_cz_record(segs, omega, V, flags, pr, target, added))
    extra.update(protocol_name=protocol.name, calibration=dict(knob=knob, offset=offset))
    return rec, extra


def _pulse_kw(flags, pr) -> dict:
    """`seg_superop` keywords of the noise switches (the first 9 entries of a `cz_record` flags tuple)."""
    noise, scatter, decay, dephase, n_gh, intensity, phase, n_gh_amp, doppler = flags[:9]
    return dict(cops_fn=functools.partial(cops_atom, scatter=scatter, decay=decay, phase=phase), noise=noise, quasi_static=dephase,
                n_gh=n_gh, intensity=intensity, n_gh_amp=n_gh_amp, params=pr, doppler=doppler)


@functools.lru_cache(maxsize=128)
def _cz_record(segs, omega, V, flags, pr, target=CZ_PHASE, added=(0.0, 0.0)):
    state_dependent, lone_atom, honest, recalibrate = flags[9:]
    segs = list(segs)
    dur = sum(s[0] for s in segs)
    S0 = seg_superop(segs, 2, V, noise=False, params=pr)
    th, dphi, a1, a2 = ideal_cz_phase(S0)
    kw = _pulse_kw(flags, pr)
    S = seg_superop(segs, 2, V, **kw, added_quanta=added)
    if recalibrate:                                # the lab calibrates the Z correction on the gate it runs: the noisy one
        th = ideal_cz_phase(S)[0]
    U = cz_ideal(th, target)
    R = ptm_error(S, 2, U)
    r00 = R[0, 0]
    pc = wht_probs(R, 2) / r00                     # conditional on both atoms surviving
    pauli15 = pc[1:].tolist()
    m = survival_marginals(S, 2)
    S1 = seg_superop(list(segs), 1, 0.0, **kw, added_quanta=(added[0], 0.0))
    m1 = survival_marginals(S1, 1)
    f, rf = pr.get("leak_trapped_fraction"), rydberg_fate(pr)
    shape = depart_shape(S, S1) if state_dependent else None
    J = departures(m["pops"], f, rf)
    J1 = departures(m1["pops"], f, rf)
    # a Rydberg atom that decays back to the qubit before the next gate arrives in |0> or |1> with no memory: after the
    # twirl a full depolarization of that atom, mixed into the Pauli channel conditional on both atoms in the qubit
    ryd = [2, RP]
    ret = [m["pops"][np.ix_(ryd, COMP1)].sum() * rf[0], m["pops"][np.ix_(COMP1, ryd)].sum() * rf[0]]
    if ret[0] + ret[1] > 0:
        dep = [np.array([0.25 if k % 4 == 0 else 0.0 for k in range(16)]), np.array([0.25 if k < 4 else 0.0 for k in range(16)])]
        pc = (r00 * pc + ret[0] * dep[0] + ret[1] * dep[1]) / (r00 + ret[0] + ret[1])
        pauli15 = pc[1:].tolist()
    lone_p = lone_pauli(S, th) if lone_atom else None
    fits = None
    if honest:                                     # the closest honest record (oraql.pulse.honest), against this pulse as calibrated
        from oraql.pulse import honest as H
        M = H.frame(th) @ H.status_superop(S, S1, pr)                    # its pair fit is against cz_status(target)
        fp = H.fit(H.cz_pair_channel(M, [J[a, b] for a, b in JOINT], shape, pauli15, target))
        fl = H.fit(H.cz_lone_channel(M, J1[1:], shape, lone_p))
        pauli15 = [float(v) for v in fp["p"][1:]]
        J = J * fp["lam"]
        J[0, 0] = 0.0
        J[0, 0] = 1.0 - J.sum()
        J1 = np.array([0.0, J1[1] * fl["lam"], J1[2] * fl["lam"]])
        J1[0] = 1.0 - J1[1:].sum()
        if lone_atom:
            lone_p = [float(v) for v in fl["p"][1:]]
        fits = dict(pair=fp, lone=fl)
    # PPVM correlated loss: p0 both lost, p1 named qubit lost alone (symmetrised), p2 other lost given partner already lost
    rec = {
        "primitive": "cz", "arity": 2, "duration_us": dur,
        "pauli2": {"p": pauli15},
        "p_loss": [float(1 - J[0].sum()), float(1 - J[:, 0].sum())],
        "p_loss_corr": [float(J[1:, 1:].sum()), float(0.5 * (J[1:, 0].sum() + J[0, 1:].sum())), float(1 - J1[0])],
        "twirl_residual": twirl_residual(R), "target_cphase_rad": target,
    }
    rec["p_leak"] = [float(J[1].sum()), float(J[:, 1].sum())]
    rec["p_out_joint"] = [float(J[a, b]) for a, b in JOINT]
    rec["p_out_alone"] = [float(v) for v in J1[1:]]
    if state_dependent:
        rec["p_depart_shape"] = shape
    if lone_atom:
        rec["p_lone_pauli"] = lone_p
        rec["single_atom_phase_rad"] = float(th)
    if honest:
        rec["epsilon_diamond"] = H.diamond_lb(M, H.cz_status(target))
    d = 4
    # F_avg assumes trace preservation; F_avg_leak counts population left outside the qubit (R[0,0] = survival)
    extra = dict(F_pro=float(np.trace(R) / 16), F_avg=float((d * np.trace(R) / 16 + 1) / (d + 1)),
                 F_avg_leak=float((d * np.trace(R) / 16 + R[0, 0]) / (d + 1)), theta=th, conditional_phase=dphi, R=R, p_identity=1 - sum(pauli15), r00=r00, unitary_fid_hint=(a1, a2),
                 loss_by_state=None, honest=fits, detuning_noise=ph.detuning_noise(pr) if flags[8] == "per_atom" else None)
    return rec, extra


SPREAD_NODES = ((-math.sqrt(3), 1 / 6), (0.0, 2 / 3), (math.sqrt(3), 1 / 6))   # Gauss-Hermite, 3 nodes: exact to degree 5 in a normal


def _mix(entries: list, weights: list):
    """The weighted mean of record entries of the same shape: numbers (floats) mixed, dicts and lists entry by entry; a value
    the same in every entry (ints, strings, flags, a duration) is kept as it is."""
    a = entries[0]
    if all(e == a for e in entries[1:]):
        return copy.deepcopy(a)
    if isinstance(a, dict):
        return {k: _mix([e[k] for e in entries], weights) for k in a}
    if isinstance(a, list):
        return [_mix([e[i] for e in entries], weights) for i in range(len(a))]
    if isinstance(a, float):
        return float(sum(w * e for w, e in zip(weights, entries)))
    raise ValueError(f"cannot mix differing values {entries!r}")


def cz_spread_record(protocol=None, params: ph.Params | None = None, **kw):
    """The CZ entry averaged over the pair distance (CalibrationRecord 0.7 `position_spread`): the two atoms' thermal positions
    along the pair (L1 `position_sigma_um` each, `physical.pair_distance_sigma_um`) make the distance R ~ N(gate_spacing_um,
    sigma^2), quasi-static over a gate (the trap period is tens of us). The entry is the weighted mean of `cz_record` at
    R0 and R0 +- sqrt(3) sigma (`SPREAD_NODES`), the pulse as calibrated at R0 (`calibration_spacing_um`). Every entry is
    mixed with the same weights. For the probabilities that are not conditioned on survival that is exact, since they are
    linear in the channel:
    - loss, leak and `p_out_joint`;
    - `p_out_alone`, the [leaked, lost] departure of one atom given the incoming condition that its partner is already gone
      (the single-atom pulse). The condition is on the input, the same at every node, not on this atom's survival.
    `pauli2` and `p_lone_pauli` are conditioned on survival: the pair's, and the lone atom's (relative to its own R_00).
    The averaged channel's would weight each node by that survival; plain mixing differs from it by the spread of survival
    over the nodes times the Pauli error, second order (for `pauli2`, below 1e-4 of the largest entry on Rb and Cs,
    tests/test_position_spread.py; `p_lone_pauli` is not checked). `twirl_residual`, a norm, mixed is an upper bound on the averaged channel's.
    `epsilon_diamond` (honest) stays the gate spacing's.
    Returns (entry, extra); extra is R0's with F_avg, F_avg_leak, F_pro, p_identity mixed and `spread`: the three entries,
    the node distance `d_um` and the curvature of pauli2 in the distance, (p(R0 + d) + p(R0 - d) - 2 p(R0)) / d^2 per entry
    (`cz_heating` turns it into the slope per quantum). L1 position_sigma_um = 0: R0's entry and no `spread`."""
    pr = ph.resolve(params)
    r0 = pr.get("gate_spacing_um")
    rec0, ex0 = cz_record(protocol, params=pr, **kw)
    sig = ph.pair_distance_sigma_um(pr)
    if sig == 0:
        return rec0, ex0
    cal = dict(calibration_spacing_um=r0) if kw.get("recalibrate") else {}
    d = SPREAD_NODES[2][0] * sig
    lo, hi = (cz_record(protocol, params=pr, spacing_um=r0 + x, **kw, **cal) for x in (-d, d))
    w = [n[1] for n in SPREAD_NODES]
    nodes = [lo[0], rec0, hi[0]]
    rec = _mix(nodes, w)
    if "epsilon_diamond" in rec0:
        rec["epsilon_diamond"] = rec0["epsilon_diamond"]
    rec["position_spread"] = {"pair_sigma_um": sig, "spacing_um": [r0 - d, r0, r0 + d], "weights": w}
    ex = dict(ex0)
    for k in ("F_pro", "F_avg", "F_avg_leak", "p_identity"):
        ex[k] = float(sum(wi * e[k] for wi, e in zip(w, (lo[1], ex0, hi[1]))))
    p = [np.array(n["pauli2"]["p"]) for n in nodes]
    ex["spread"] = dict(entries=nodes, d_um=d, curvature=((p[0] + p[2] - 2 * p[1]) / d ** 2).tolist())
    return rec, ex


def lone_pauli(S2, theta, level=3) -> list[float]:
    """[X, Y, Z] error probability of the live atom of a CZ whose partner is dark (`level` 3, a leaked atom; the lost atom gives the
    same), given that it stays in the qubit, relative to the gate in which the calibrated Z rotation has removed the
    single-atom phase `theta`. From the two-atom map `S2` with the partner's input fixed and the partner traced out."""
    R = lone_ptm(S2, theta, level)
    return [float(v) for v in (wht_probs(R, 1) / R[0, 0])[1:]]


def lone_ptm(S2, theta, level=3) -> np.ndarray:
    """(4, 4) PTM (not normalised to survival) of the live atom's error channel in `lone_pauli`."""
    D = NL * NL
    rho_a = np.zeros((NL, NL), complex)
    rho_a[level, level] = 1
    U = np.diag([1, np.exp(1j * theta)])
    R = np.zeros((4, 4))
    for j, Pj in enumerate(PAULI):
        out = unvec(S2 @ vec(np.kron(rho_a, embed_comp(U.conj().T @ Pj @ U, 1))), D).reshape(NL, NL, NL, NL)
        Yc = comp_block(np.einsum("aiaj->ij", out), 1)
        for i, Pi in enumerate(PAULI):
            R[i, j] = np.real(np.trace(Pi @ Yc)) / 2
    return R


def depart_shape(S2, S1) -> list[float]:
    """How the probability that an atom leaves the qubit space depends on the qubit state, from the noisy two-atom and one-atom
    maps: [atom a given the pair input |00>, |01>, |10>, |11>, a lone atom in |0>, in |1>], divided by the largest."""
    D = NL * NL
    d2 = []
    for i in COMP2:
        rho = np.zeros((D, D), complex)
        rho[i, i] = 1
        pop = np.real(np.diag(unvec(S2 @ vec(rho), D))).reshape(NL, NL)
        d2.append(float(pop[2:, :].sum()))
    d1 = []
    for lv in COMP1:
        rho = np.zeros((NL, NL), complex)
        rho[lv, lv] = 1
        d1.append(float(np.real(np.diag(unvec(S1 @ vec(rho), NL)))[2:].sum()))
    top = max(d2 + d1)
    return [v / top for v in d2 + d1]


def cz_partner_channel(start_level, protocol=None, noise=True, params: ph.Params | None = None):
    """Channel of the CZ on atom b when atom a starts outside the qubit, in `start_level` (3: dark, a leaked atom; 2:
    left in |r>). Atom b's map is the two-atom map with a's input fixed and a traced out. Its Pauli part is twirled
    against the gate the compiler expects when a is absent, a CZ with control |0>: diag(1, e^{i theta}) on b, theta the
    single-atom phase of the CZ. Returns b's Pauli probabilities [X, Y, Z] given that b stays in the qubit, b's
    departures [leaked, lost] (`departures`), and a's end populations over the 4 levels."""
    pr = ph.resolve(params)
    protocol = PROTOCOLS[default_protocol(pr)] if protocol is None else protocol
    omega = 2 * math.pi * pr.get("rabi_two_photon_mhz")
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    segs = protocol.segments(omega)
    th = ideal_cz_phase(seg_superop(segs, 2, V, noise=False, params=pr))[0]
    S = seg_superop(segs, 2, V, noise=noise, params=pr)
    D = NL * NL
    rho_a = np.zeros((NL, NL), complex)
    rho_a[start_level, start_level] = 1

    def b_out(xb):                                     # b's 4-level output for a 2x2 input on b's qubit
        out = unvec(S @ vec(np.kron(rho_a, embed_comp(xb, 1))), D).reshape(NL, NL, NL, NL)
        return np.einsum("aiaj->ij", out), np.einsum("aibi->ab", out)
    U = np.diag([1, np.exp(1j * th)])
    R = np.zeros((4, 4))
    for j, Pj in enumerate(PAULI):
        Yc = comp_block(b_out(U.conj().T @ Pj @ U)[0], 1)
        for i, Pi in enumerate(PAULI):
            R[i, j] = np.real(np.trace(Pi @ Yc)) / 2
    p = wht_probs(R, 1) / R[0, 0]
    pops_b, pops_a = np.zeros(NL), np.zeros(NL)
    for k in COMP1:                                    # average over b's computational inputs, as survival_marginals
        e = np.zeros((2, 2), complex)
        e[k, k] = 1
        ob, oa = b_out(e)
        pops_b += np.real(np.diag(ob)) / 2
        pops_a += np.real(np.diag(oa)) / 2
    return {"pauli": [float(v) for v in p[1:]], "departures": [float(v) for v in departures(pops_b, pr.get("leak_trapped_fraction"))[1:]],
            "a_pops": [float(v) for v in pops_a], "theta": float(th)}


BUDGET_SOURCES = (("scattering", dict(scatter=False)), ("Rydberg T1", dict(decay=False)), ("Rydberg T2*", dict(dephase=False)),
                  ("laser intensity", dict(intensity=False)), ("laser phase noise", dict(phase=False)))


def cz_budget(protocol=None, params: ph.Params | None = None) -> dict:
    """Error budget of a CZ protocol: for each noise source, what switching it off removes from the average gate error
    1 - F_avg, from the leak-aware error 1 - F_avg_leak, and from the leaked and lost probability per atom; plus the
    error left with every source off ("finite blockade (noise off)": the pulse's own error). Sources interact, so the
    parts need not add up to the total. Returns {"total": {...}, "sources": {name: {...}}}."""
    def summary(rec, ex):
        leak = rec["p_leak"][0]
        return dict(error=1 - ex["F_avg"], error_leak=1 - ex["F_avg_leak"], p_leak=leak, p_lost=rec["p_loss"][0] - leak)
    base = summary(*cz_record(protocol, params=params))
    out = {}
    for name, kw in BUDGET_SOURCES:
        s = summary(*cz_record(protocol, params=params, **kw))
        out[name] = {k: base[k] - s[k] for k in base}
    off = summary(*cz_record(protocol, params=params, **{k: v for _, d in BUDGET_SOURCES for k, v in d.items()}))
    out["finite blockade (noise off)"] = off
    return {"total": base, "sources": out}


# ------------------------------------------------------------------ single qubit primitives
def pulse_duration_us(kind, params: ph.Params | None = None) -> float:
    """L1's duration of the pi/2 pulse of a one-qubit primitive: the global Raman beam for `global_r` and `r`, the local one
    otherwise. With the angle it fixes the Rabi frequency, (pi/2) / this."""
    return ph.get("global_pulse_duration_us" if kind in ("global_r", "r") else "local_pulse_duration_us", params)


def single_cops(t_us, kind, params: ph.Params | None = None):
    """Collapse operators of a one-qubit op. Raman scattering is a rate, L1's error of the pi/2 pulse over its duration
    (`pulse_duration_us`), so a longer rotation at the same Rabi frequency scatters more; `t_us` is not used for it."""
    g = ph.resolve(params).get; r = ph.rates(params)
    c = [math.sqrt(0.5 * r["gamma_phi_g"] if kind != "idle_echo" else 0.0) * (op(0, 0) - op(1, 1)),
         math.sqrt(r["gamma_1_g"]) * op(0, 1), math.sqrt(r["gamma_1_g"]) * op(1, 0)]
    if kind in ("rx", "ry", "r", "global_r"):
        gam = g("raman_scattering_error") / pulse_duration_us(kind, params)
        fl, fd = g("raman_loss_fraction"), g("raman_dephasing_fraction")                       # L1, both assumed
        c += [math.sqrt(fl * gam) * op(3, 0), math.sqrt(fl * gam) * op(3, 1),                  # spontaneous Raman out of the qubit
              math.sqrt(fd * gam) * (op(0, 0) - op(1, 1))]                                     # Rayleigh part: dephasing
    return c


LOCAL_PULSES = ("rx", "ry")            # one-qubit pulses driven by the local beam (`pulse_duration_us`)


def single_record(prim, theta=math.pi / 2, t_us=None, params: ph.Params | None = None, honest=False):
    g = ph.resolve(params).get
    if prim == "rz":                   # a frame change (virtual), or L1's physical light-shift rotation, depolarizing
        e, t = g("local_rz_error"), g("local_rz_duration_us")
        return {"primitive": "rz", "arity": 1, "duration_us": t, "pauli1": {"px": e / 3, "py": e / 3, "pz": e / 3}, "p_loss": [0.0],
                "virtual": e == 0 and t == 0}, {}
    if prim == "reset":
        e = g("reset_error")
        return {"primitive": "reset", "arity": 1, "duration_us": g("reset_duration_us"), "pauli1": {"px": e, "py": 0.0, "pz": 0.0},
                "p_loss": [g("reset_loss_prob")]}, {}
    if prim == "move":                 # idle twirl over the transport time; the quanta it adds dephase later (idle.thermal)
        t = g("move_duration_us")
        if honest:                     # the transport is an idle: its honest channel (oraql.pulse.honest.honest_idle)
            from oraql.pulse import honest as H
            p = H.honest_idle(t, g("t1_ground_us"), g("t2_ground_us"))
        else:
            p = idle_pauli1(t, params=params)
        transport = {"trap_freq_khz": g("trap_freq_radial_khz"), "atom_mass_amu": g("atom_mass_amu")}
        return {"primitive": "move", "arity": 1, "duration_us": t, "pauli1": p, "p_loss": [g("move_loss_prob")], "transport": transport}, {}
    t = t_us if t_us is not None else abs(theta) / (math.pi / 2) * pulse_duration_us(prim, params)   # L1's Rabi frequency
    Om = theta / t
    H = 0.5 * Om * (op(0, 1) + op(1, 0)) if prim in ("rx", "r", "global_r") else 0.5 * Om * (-1j * op(0, 1) + 1j * op(1, 0))
    S = expm(liouvillian(H, single_cops(t, prim, params)) * t)
    Ui = expm(-1j * H[:2, :2] * t)
    R = ptm_error(S, 1, Ui)
    p = wht_probs(R, 1) / R[0, 0]
    m = survival_marginals(S, 1)
    eps = g("single_qubit_depol_error") * abs(theta) / (math.pi / 2)      # per pi/2 of rotation
    if prim in LOCAL_PULSES:           # a local pulse includes one local light-shift RZ where L1 has a physical one (0 otherwise)
        eps += g("local_rz_error") * abs(theta) / (math.pi / 2)
    px, py, pz = p[1] + eps / 3, p[2] + eps / 3, p[3] + eps / 3
    rec = {"primitive": prim, "arity": 1, "duration_us": t, "angle_rad": abs(theta), "pauli1": {"px": px, "py": py, "pz": pz},
           "p_loss": [1 - m["surv"]], "p_leak": [float(departures(m["pops"], g("leak_trapped_fraction"))[1])],
           "twirl_residual": twirl_residual(R)}
    extra = {"R": R, "S": S, "U": Ui, "eps": eps}
    if honest:                         # the closest honest record of this pulse (oraql.pulse.honest)
        from oraql.pulse import honest as H
        fs = H.fit(H.single_channel(prim, S, Ui, eps, rec, params))
        rec["pauli1"] = dict(zip(("px", "py", "pz"), (float(v) for v in fs["p"][1:])))
        rec["p_loss"], rec["p_leak"] = [float(rec["p_loss"][0] * fs["lam"])], [float(rec["p_leak"][0] * fs["lam"])]
        extra["honest"] = fs
    return rec, extra


def idle_pauli1(t_us, t1_us=None, t2_us=None, params: ph.Params | None = None):
    """Analytic twirl of T1 plus T2 (section 4 of the spec); exact for the single-qubit Lindblad idle. The formula is the record's
    `IdleModel` evaluated at t (`oraql.contracts.idle`), so L3 reads the same one."""
    t1 = ph.get("t1_ground_us", params) if t1_us is None else t1_us
    t2 = ph.get("t2_ground_us", params) if t2_us is None else t2_us
    return dict(zip(("px", "py", "pz"), IDLE.idle_pauli1(t_us, {"t1_us": t1, "t2_us": t2})))


def idle_lindblad_check(t_us, t1_us, t2_us):
    """Twirl of the Lindblad idle (qubit only, no sink) via the generic engine, for the analytic check."""
    gp = 1 / t2_us - 0.5 / t1_us                      # pure dephasing rate: 1/T2 = 1/(2 T1) + 1/T_phi
    cops = [math.sqrt(0.5 * gp) * Z, math.sqrt(1 / t1_us) * op(0, 1, 2), math.sqrt(1 / t1_us) * op(1, 0, 2)] if False else None
    # amplitude damping |1>->|0| at 1/T1 (convention |0>=ground), full qubit
    sm = np.array([[0, 1], [0, 0]], complex)
    cops = [math.sqrt(1 / t1_us) * sm, math.sqrt(0.5 * gp) * Z]
    Lf = liouvillian(np.zeros((2, 2), complex), cops)
    S = expm(Lf * t_us)
    R = np.zeros((4, 4))
    for j, Pj in enumerate(PAULI):
        Yc = unvec(S @ vec(Pj), 2)
        for i, Pi in enumerate(PAULI):
            R[i, j] = np.real(np.trace(Pi @ Yc)) / 2
    p = wht_probs(R, 1)
    return p, R


HEAT_STEP_QUANTA = 1.0     # the finite difference of the CZ's heating slope; the pulse is linear in it far beyond (tests/test_heating.py)
HEAT_RANGE_QUANTA = 5.0    # quanta per atom up to which the operation checks compare the slope with the pulse simulation


def cz_heating(protocol, params: ph.Params, plain: dict | None = None, curvature: list | None = None, **kw) -> dict:
    """The record's `heating` block of the CZ. The wider Doppler shift: the change of the twirled Pauli channel per motional
    quantum on the first atom alone (`cz_record(added_quanta=(step, 0))` less the cold gate at the gate spacing), a finite
    difference of the pulse simulation. `plain`: the cold twirled entry at the gate spacing when the caller has it. The slope is
    the plain twirl's for an honest record too (an approximation the record's notes state).
    The wider spread of the pair distance (`curvature`, from `cz_spread_record`, given): the channel's curvature in the distance
    c times the variance of the distance one quantum on one atom adds, 2 x0^2 move_pair_share (`physical.position_sigma_pair_um`),
    over two: the three-node average is p(R0) + c sigma^2 / 2, linear in sigma^2 and so in the quanta."""
    cold = plain if plain is not None else cz_record(protocol, params=params, **kw)[0]
    hot = cz_record(protocol, params=params, added_quanta=(HEAT_STEP_QUANTA, 0.0), **kw)[0]
    out = {"pauli2_per_quantum": [(h - c) / HEAT_STEP_QUANTA for h, c in zip(hot["pauli2"]["p"], cold["pauli2"]["p"])],
           "step_quanta": HEAT_STEP_QUANTA, "range_quanta": HEAT_RANGE_QUANTA}
    if curvature is not None:
        dvar = 2 * ph.zero_point_um(params) ** 2 * params.get("move_pair_share")
        out["position_pauli2_per_quantum"] = [c * dvar / 2 for c in curvature]
    return out


def build_record(protocol_name=None, phys_hash=None, *, generated_at: str, params: ph.Params | None = None, state_dependent=False,
                 lone_atom=True, honest=False, recalibrate=False, doppler="per_atom"):
    """CalibrationRecord of `params` (default profile if None). `protocol_name` is a name in PROTOCOLS, a CZProtocol
    object (e.g. from another package) or None for the profile's default. `generated_at` is required and never read from
    the clock: `calibration_ref` hashes the whole record (01 section 4), so a stamp taken from the clock would give the same physics a new
    ref every second. `recalibrate=True`: the CZ is calibrated on the noisy pulse (`cz_record`; `cz_protocol` names the re-fitted
    protocol). `honest=True`: every one- and two-qubit channel is the closest record that is honest for every pure input
    (`oraql.pulse.honest`): the pulses by a fit to their Lindblad maps, the idle and the transport by `honest.honest_idle`; the readout
    flip carries both directions, so it is honest as it is. The record says so in `honest`, which `oraql.native.noise_for` reads
    for the idle. The fitted factor on the departures is in the record's note.
    `doppler="per_atom"`: the Doppler part of the Rydberg T2* is independent per atom in the CZ (`cz_record`); an
    approximation note gives the split and says when the Doppler width from L1 exceeds the measured T2*.
    `phys_hash` (`physical_ref`) defaults to the hash of `ph.to_document(params)`, so L3 can check that it is given the
    same L1 document (`oraql.native.compile.check_physical_ref`). A protocol chosen by the caller that is not its target gate
    even without noise on this profile (`noiseless_infidelity` above its `noiseless_tol`, e.g. a V >> Omega pulse at finite
    blockade) is still twirled against its target, so the miss is counted as error; the record says so in an approximation
    note. The default protocol is never such a pulse (`default_protocol` raises instead)."""
    pr = ph.resolve(params)
    phys_hash = ph.doc_hash(ph.to_document(params=pr))[:16] if phys_hash is None else phys_hash
    protocol_name = default_protocol(pr) if protocol_name is None else protocol_name
    protocol = protocol_name if isinstance(protocol_name, CZProtocol) else PROTOCOLS[protocol_name]
    protocol_name = protocol.name
    noiseless = noiseless_infidelity(protocol, pr)
    rec = []
    for prim in ("rz", "rx", "ry", "r", "global_r"):
        rec.append(single_record(prim, params=pr, honest=honest)[0])
    cz, ex = cz_spread_record(protocol, params=pr, state_dependent=state_dependent, lone_atom=lone_atom, honest=honest,
                              recalibrate=recalibrate, doppler=doppler)     # averaged over the pair distance (CalibrationRecord 0.7)
    protocol_name = ex.get("protocol_name", protocol_name)
    spread = ex.get("spread")
    if doppler == "per_atom":                     # the CZ's channel for atoms that moves heated (CalibrationRecord 0.6, 0.7)
        cz["heating"] = cz_heating(protocol, pr, state_dependent=state_dependent, lone_atom=lone_atom, recalibrate=recalibrate,
                                   plain=None if honest else (spread["entries"][1] if spread else cz),
                                   curvature=spread["curvature"] if spread else None)
    rec.append(cz)
    rec.append(single_record("move", params=pr, honest=honest)[0]); rec.append(single_record("reset", params=pr)[0])
    g = pr.get
    idle = {"t1_us": g("t1_ground_us"), "t2_us": g("t2_ground_us"), "loss_rate_per_us": 1.0 / (g("trap_lifetime_s") * 1e6),
            "t2star_us": g("t2star_ground_us")}
    rx = next(p for p in rec if p["primitive"] == "rx")
    idle["thermal"] = {"shift_rad_us_per_quantum": ph.trap_shift_rad_us(pr), "cold_quanta": ph.cold_quanta(pr)}
    idle["echo"] = {"sequence": "cpmg2", "pulse": "rx", "crossover_us": IDLE.echo_crossover_us(idle, rx, honest=honest)}
    ro = {"p_flip_0to1": g("readout_flip_0to1"), "p_flip_1to0": g("readout_flip_1to0"), "p_loss_readout": g("readout_loss_prob"),
          "duration_us": g("readout_duration_us"), "p_leak_reads_one": g("leak_reads_one")}
    approx = [
        {"kind": "coherent_error", "bound": cz["twirl_residual"], "note": "off-diagonal PTM of the CZ error; Pauli twirl turns coherent accumulation into incoherent"},
        {"kind": "leakage", "note": "black-body transfer to other Rydberg states (rydberg_branch_bbr_fraction of the Rydberg decay outside the qubit) moves the atom to level R', which is not driven and blockades its partner (assumed at least as strongly as |r>|r>); population left in |r> or R' at gate end follows rydberg_fate: lost at once with rydberg_ejection_us = 0, otherwise ejection competes with radiative decay, and an atom that decays back to the qubit is fully depolarized (folded into pauli2, both atoms treated independently); radiative decays to other ground sublevels leave the atom trapped (p_leak, leak_trapped_fraction): dark to later gates, repumped by a reset, read as a classical bit; the leak happens at gate end, the partner's dynamics after a mid-gate decay enter only through p_out_joint; Rydberg decay back to |0>,|1> is kept as Pauli noise; L3 option leakage='as_loss' counts leakage as loss"},
        {"kind": "amplitude_damping_twirl", "note": "T1 and Rydberg decay into |0>,|1> are twirled to px=py, pz; non-unital part dropped"},
        {"kind": "state_dependent_loss", "note": "loss is averaged over computational inputs; |0> and |1> lose differently"},
        {"kind": "crosstalk", "note": "no spectator terms in the primitive records; spectators see only the idle model"},
        {"kind": "motional_heating", "note": "the quanta an atom's moves add (move_heating_quanta per transfer, pick-up and drop-off, assumed, plus what each move's own distance and duration add in a harmonic trap of trap_freq_radial_khz, oraql.contracts.transport) dephase it while it waits, through the light shift of its trap (idle.thermal, L1 trap_light_shift_ratio: the mean potential energy of a harmonic trap, energy taken as thermal, the moving tweezer shifting the qubit as the static one does); L3 charges it over each stretch between gates that rotate the Z, with the echo pulses' signs, stretches independent. The CZ takes the quanta forward through its atoms' wider Doppler shift and their wider spread of the pair distance, move_pair_share of the motion along the pair (the record's cz `heating`, linear in the quanta, the plain twirl's Doppler slope on an honest record). Not modelled: the beam intensity over the spread, heating by the CZ's own trap release and by imaging, escape; reset recools the motion when flag reset_recools_motion is 1"},
        {"kind": "readout_flip", "note": "readout error is an X before the measurement with the probability of the atom's state (p_flip_0to1, p_flip_1to0); Stim text takes their mean"},
        {"kind": "other", "note": f"echo: a wait of at least idle.echo.crossover_us = {idle['echo']['crossover_us']:.4g} us gets a CPMG-2 echo (two rx(pi) "
                                  "pulses, each charged with this record's rx entry at pi) and dephases with t2_us; a shorter wait is not echoed "
                                  "and dephases with t2star_us, a Gaussian free decay (oraql.contracts.idle). The compiler charges the static "
                                  "detuning of t2star_us over each stretch between gates that rotate the Z, with the echo pulses' signs, and "
                                  "places them to balance it; the stretches of one shot share the detuning, which is not charged"},
        {"kind": "other", "note": "one-qubit pulse entries are the pi/2 pulse (angle_rad); a rotation by theta at the same Rabi frequency lasts |theta|/angle_rad as long, and its probabilities are the entry's times that factor (oraql.contracts.rotation), first order in the pulse's error; the single_qubit_depol_error is counted per pi/2 of rotation"},
    ]
    if "position_spread" in cz:
        ps = cz["position_spread"]
        approx.append({"kind": "other", "note": f"the CZ entry is averaged over the pair distance: each atom's thermal position along the pair, "
                                                f"position_sigma_um = {g('position_sigma_um'):.4g} um, spreads the distance by {ps['pair_sigma_um']:.4g} um "
                                                "rms, quasi-static over a gate; a three-node Gauss-Hermite rule (the pulse as calibrated at "
                                                "gate_spacing_um, at it and sqrt(3) sigma either side), exact for a channel quadratic in the distance. "
                                                "Offsets across the pair (second order) and the Rydberg beams' intensity over the spread are left out"
                                                + ("; epsilon_diamond is the gate spacing's" if honest else "")})
    if not rec[0]["virtual"]:
        approx.append({"kind": "other", "note": f"rz is a physical light-shift rotation of {g('local_rz_duration_us'):g} us with depolarizing error "
                                                f"{g('local_rz_error'):.3g} (L1 local_rz_*), the same for every angle; the local rx and ry include one "
                                                "such rotation, so their entries carry its error too"})
    if noiseless > protocol.noiseless_tol:
        omega, V = rates_omega_v(pr)
        approx.append({"kind": "coherent_error", "bound": noiseless,
                       "note": f"the CZ protocol {protocol.name} is not its target gate (conditional phase {protocol.target_cphase:.4g}) even "
                               f"without noise at V/Omega = {V / omega:.3g}: noiseless 1 - F_avg = {noiseless:.2g}, above its tolerance "
                               f"{protocol.noiseless_tol:g}; the twirl counts the miss as error. A pulse designed for this blockade ratio "
                               "(oraql.pulse.cz_optimize) removes it"})
    if doppler == "per_atom":
        dn = ex["detuning_noise"]
        note = (f"quasi-static detuning of the CZ split by origin (physical.detuning_noise): each atom's Doppler shift, "
                f"{dn['per_atom']:.4g} rad/us (doppler_sigma_rad_us from atom_temperature_uk and the Rydberg beams), independent per atom; "
                f"the rest of the measured t2star_rydberg_us ({dn['total']:.4g} rad/us), {dn['common']:.4g} rad/us, common to both atoms")
        if dn["excess"] > 0:
            note += (f"; the Doppler variance alone is {dn['excess']:.1%} above the measured T2*'s, so the common part is 0 and a lone "
                     "atom dephases faster than the measured T2*")
        approx.append({"kind": "other", "note": note})
    else:
        approx.append({"kind": "other", "note": "quasi-static detuning of the CZ common to both atoms (doppler='common'): the whole measured "
                                                "t2star_rydberg_us, so the antisymmetric state is never driven"})
    if recalibrate:
        cal = ex["calibration"]
        approx.append({"kind": "other", "note": f"recalibrated: the CZ's {cal['knob']} re-fitted on the noisy pulse by {cal['offset']:+.4g} so its "
                                                "conditional phase is pi, and the Z correction taken from the noisy pulse (the actual gate, as a lab calibrates it)"})
    if honest:
        fp = ex["honest"]["pair"]
        approx.append({"kind": "coherent_error", "bound": cz["epsilon_diamond"],
                       "note": "honest record (Setiawan et al., arXiv 2311.09305, Eqs. 13 and 14): every pulse channel's Pauli probabilities and a factor on its "
                               "departures are the closest record (Haar mean of 1 - sqrt F to the actual output) whose fidelity to the ideal output is at most "
                               "the actual one for every pure input (cutting planes); the CZ's departures times "
                               f"{fp['lam']:.4g}, a lone atom's times {ex['honest']['lone']['lam']:.4g}; the idle and the transport by honest_idle; the readout "
                               "flip is exact (both directions); the bound is half the diamond distance of the actual CZ to the ideal one (lower bound); honesty is "
                               "per gate: coherent errors that add up over gates are not covered"})
    return {"schema_version": version("calibration_record.json"), "physical_ref": phys_hash, "cz_protocol": protocol_name,
            "generated_at": generated_at,
            "primitives": rec, "idle": idle, "readout": ro, "approximations": approx, **({"honest": True} if honest else {})}, ex


# ------------------------------------------------------------------ protocol search (reproduces the constants above)
def search_two_pulse(B_mhz=1e5, target=CZ_PHASE):
    """Minimise infidelity of a noiseless 2-pulse protocol against conditional phase `target`: variables (Delta/Omega, xi, Omega T_seg)."""
    V = 2 * math.pi * B_mhz
    def fid(p):
        D, xi, T = p
        S = seg_superop([(T, 1.0, 0.0, D), (T, 1.0, xi, D)], 2, V / (2 * math.pi * ph.get("rabi_two_photon_mhz")), noise=False)
        th, _, a1, a2 = ideal_cz_phase(S)
        def coh(i):
            rho = np.zeros((NL * NL, NL * NL), complex); rho[i, 0] = 1
            return unvec(S @ vec(rho), NL * NL)[i, 0]
        c = np.array([1, coh(1), coh(1) if False else coh(NL), coh(NL + 1)])
        tgt = np.array([1, np.exp(1j * th), np.exp(1j * th), np.exp(1j * (2 * th + target))])
        s = np.sum(abs(c) ** 2)
        return (s + abs(np.sum(np.conj(tgt) * c)) ** 2) / 20
    best = None
    rng = np.random.default_rng(3)
    for _ in range(20):
        x0 = [rng.uniform(-1, 1), rng.uniform(0, 6.28), rng.uniform(2, 6)]
        r = minimize(lambda p: -fid(p), x0, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=3000))
        if -r.fun > 0.99999 and (best is None or r.x[2] < best[0][2]):
            best = (r.x, -r.fun)
    return best


if __name__ == "__main__":
    import sys
    if "--search" in sys.argv:
        print(search_two_pulse())
