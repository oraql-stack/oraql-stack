# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Exact density-matrix simulation of small compiled programs with postselection (check facility for L2 to L5).
Needs the extra `oraql-lab[validate]` (Cirq and QuTiP); `oraql.lab.validate` wraps it for the MCP server.

`simulate(program, circuit, ...)` runs a `NativeProgram` (at most MAX_ATOMS atoms) on a qubit density matrix and
returns the exact acceptance and logical error rates of the postselection decoder of `oraql.logical.memory_422.decode`:
a shot is kept when no detector fires and no atom reads LOST. There is no shot noise. `simulate_experiment` takes the
dict of `oraql.lab.pipeline.memory_experiment(spec, rounds, basis, record)`, `spec` from `oraql.logical.registry`
(e.g. `css_4_2_2()`).

- Postselection. Loss lowers the trace, because a shot with a LOST outcome is rejected. Mid-circuit measurements do
  not branch on every outcome: the state is a few unnormalized branches keyed by the parities of the detectors and
  observables of the Stim circuit, offset by Stim's reference sample as in its m2d converter. A measurement projects
  and XORs into every register that contains it; a detector that closes keeps parity 0 only. An atom after its last
  measurement is dropped (its loss is not seen by the decoder), so it must not take part in a later CZ.
- Channels are applied with `cirq.apply_channel`. Consecutive single-atom maps are fused per atom.
- Noise modes. "twirled": each op's own `noise` channels, the Pauli and loss channels that PPVM sees. "lindblad": the
  untwirled maps of `oraql.pulse.twirl` (CZ: computational block of `seg_superop` with the single-atom phase removed,
  averaged over the pair distance at the CZ's quanta (`lindblad_cz`);
  a CZ's `spectators`, the unpaired atoms in its zone: the one-atom map of the same pulse, `lindblad_lone`; Raman gates: `single_cops`; a physical rz (a record whose rz is not `virtual`): the ideal rotation and the record's
  depolarizing channel; idle and moves: T1 and T2 of the record, or for an op the compiler marked `echoed` false the
  record's free-decay T2* (`lindblad_unechoed`); readout: the record's asymmetric flips). Channels
  that L3 appends beyond the record (imaging dephasing, the detuning of a stretch) are kept as they are. Population outside the qubit at the end
  of a map (loss, leakage, residual |r>) counts as rejected, the leakage-as-loss rule of the twirl.
- `shot_correlated` (lindblad only): {"rabi": True} draws one Rydberg Rabi scale 1 + eps, eps ~ N(0, rabi_rel_sigma^2),
  per shot for every CZ (Gauss-Hermite, exact) instead of the per-gate average; {"ground_detuning": s} adds a detuning
  per atom delta ~ N(0, s^2 2/T2*^2) held for the shot (Monte Carlo over `draws`), applied over every op, so the program's
  echo pulses refocus it; every wait then gets the echoed T2 and no `detuning:static` channel, since the quasi-static part
  of T2* is the draw. s = 1 is the
  profile's T2*; it measures what charging each unechoed wait with T2* on its own leaves out (the waits of one shot share
  the draw and add coherently).
- `crosstalk` (lindblad only, needs `positions`): for every CZ layer, every two of its pairs, every pair with every
  spectator and every two spectators, the coherent error E = U (U_1 x U_2)^dagger of the noiseless Rydberg evolution of
  those atoms with all C6/r^6 couplings against that of each group alone (QuTiP, `cluster_error`), applied after the
  layer. Clusters of three groups and more are not formed. Atoms are placed by replaying the moves from `positions[0]`.
  E is taken at zero detuning, after each pair's own Doppler-averaged map. Against the exact detuning-averaged evolution
  of two pairs with all couplings (T2* of the profile, a draw per pair or per atom) that leaves 0.1-0.5% of the
  crosstalk's effect at pitches of 8 to 15 um, while averaging E over the detuning as well is 3 to 12 times worse: E and
  the pair maps share the draw, so averaging both counts the pair's dephasing twice
  (tests/test_full_dm.py::test_zero_detuning_crosstalk_matches_the_doppler_average).
"""
from __future__ import annotations

import functools
import itertools
import math

import cirq
import numpy as np
import qutip as qt
import stim
from scipy.linalg import expm

from oraql.native import compile as CP
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

MAX_ATOMS = 11
PRUNE = 1e-15                   # branches with less trace than this (relative to 1) are dropped
CROSSTALK_MIN = 1e-10           # pair-pair crosstalk infidelity below which the correction is skipped

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], complex)
Y2 = np.array([[0, -1j], [1j, 0]])
Z2 = np.diag([1.0, -1.0]).astype(complex)
PAULI = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}
KEYS2 = ["".join(k) for k in itertools.product("IXYZ", repeat=2)][1:]      # IX, IY, IZ, XI, ... ZZ (01 section 4)
CZ4 = np.diag([1, 1, 1, -1]).astype(complex)


# ------------------------------------------------------------------ maps
# A k-qubit map is either a list of Kraus operators (2^k x 2^k) or, for one qubit, a 4x4 superoperator in row-major
# vectorisation: vec(rho)[2a + b] = rho[a, b], so S = sum_K kron(K, conj(K)).

def sup(kraus) -> np.ndarray:
    return sum(np.kron(k, k.conj()) for k in kraus)


def kraus_of(S: np.ndarray, tol: float = 1e-14) -> list:
    """Kraus operators of a (possibly trace-decreasing) CP map from its row-major superoperator, via the Choi matrix."""
    d = int(round(math.sqrt(S.shape[0])))
    J = S.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)
    w, v = np.linalg.eigh((J + J.conj().T) / 2)
    if w.min() < -1e-9 * max(w.max(), 1e-300):
        raise ValueError(f"map is not completely positive (Choi eigenvalue {w.min():.2e})")
    return [math.sqrt(x) * v[:, i].reshape(d, d) for i, x in enumerate(w) if x > tol * max(w.max(), 1e-300)]


def rot(axis, theta) -> np.ndarray:
    h = axis[0] * X2 + axis[1] * Y2 + axis[2] * Z2
    return math.cos(theta / 2) * I2 - 1j * math.sin(theta / 2) * h


def rz(theta) -> np.ndarray:
    return rot((0, 0, 1), theta)


def pauli1_kraus(p) -> list:
    ks = [math.sqrt(max(1 - sum(p), 0.0)) * I2] + [math.sqrt(q) * PAULI[s] for q, s in zip(p, "XYZ") if q > 0]
    return ks


def pauli2_kraus(p) -> list:
    ks = [math.sqrt(max(1 - sum(p), 0.0)) * np.eye(4, dtype=complex)]
    return ks + [math.sqrt(q) * np.kron(PAULI[k[0]], PAULI[k[1]]) for q, k in zip(p, KEYS2) if q > 0]


RESET = np.zeros((4, 4), complex)
RESET[0, 0] = RESET[0, 3] = 1.0                 # rho -> tr(rho) |0><0|


def confusion(p01: float, p10: float) -> np.ndarray:
    """Classical readout flips 0->1 with p01 and 1->0 with p10 (CP map; coherences do not matter before a Z readout)."""
    S = np.zeros((4, 4), complex)
    S[0, 0], S[3, 0], S[0, 3], S[3, 3] = 1 - p01, p01, p10, 1 - p10
    S[1, 1] = S[2, 2] = math.sqrt((1 - p01) * (1 - p10))
    return S


def kron_super(SA: np.ndarray, SB: np.ndarray, dA: int, dB: int) -> np.ndarray:
    """Row-major superoperator of A x B on dA * dB levels from those of A (dA levels) and B. np.kron(SA, SB) is not it:
    its index order is (A out-row, A out-column, B out-row, B out-column), where the joint vec needs (A row, B row, A
    column, B column)."""
    return np.einsum("acbd,egfh->aecgbfdh", SA.reshape(dA, dA, dA, dA), SB.reshape(dB, dB, dB, dB)).reshape((dA * dB) ** 2, (dA * dB) ** 2)


def comp_super(S_col: np.ndarray, comp: list, D: int) -> np.ndarray:
    """Row-major superoperator on the computational subspace from a column-stacked one (twirl's convention) on D levels."""
    c = np.asarray(comp)
    k = len(c)
    out_r, out_c, in_r, in_c = np.meshgrid(c, c, c, c, indexing="ij")
    M = S_col[out_r + D * out_c, in_r + D * in_c]
    return M.reshape(k * k, k * k)


# ------------------------------------------------------------------ untwirled maps from L2 (cached per L1 parameters)
def cz_segments(protocol: T.CZProtocol | None, params: ph.Params) -> tuple:
    """Segments of the CZ pulse (`protocol`, or the profile's default) at the profile's Rabi frequency, hashable."""
    prot = protocol or T.PROTOCOLS[T.default_protocol(params)]
    return tuple(tuple(float(x) for x in s) for s in prot.segments(2 * math.pi * params.get("rabi_two_photon_mhz")))


def lindblad_cz(eps: float = 0.0, intensity_average: bool = True, params: ph.Params | None = None,
                protocol: T.CZProtocol | None = None, added_quanta=(0.0, 0.0), spread: bool = True) -> list:
    """Kraus operators of the CZ pulse (`protocol`, default: the profile's) on |00>,|01>,|10>,|11>, with the
    single-atom phase of the noiseless pulse removed (a free frame change), Rabi frequency scaled by 1 + eps. `added_quanta`:
    the motional quanta the two atoms carry in, which widen their Doppler shifts (`twirl.seg_superop`) and their spread along
    the pair. `spread`: the map averaged over the pair distance (`physical.pair_distance_sigma_um` at those quanta, the record's
    three nodes `twirl.SPREAD_NODES`); False, the pulse at gate_spacing_um."""
    pr = ph.resolve(params)
    return _lindblad_cz(eps, intensity_average, pr, cz_segments(protocol, pr), tuple(float(n) for n in added_quanta), spread)


@functools.lru_cache(maxsize=64)
def _lindblad_cz(eps, intensity_average, pr: ph.Params, segs: tuple, added=(0.0, 0.0), spread=True):
    r0 = pr.get("gate_spacing_um")
    V = 2 * math.pi * ph.interaction_mhz(r0, params=pr)
    segs = list(segs)
    th = T.ideal_cz_phase(T.seg_superop(segs, 2, V, noise=False, params=pr))[0]
    segs = [(d, om * (1 + eps), phi, D) for d, om, phi, D in segs]
    sig = ph.pair_distance_sigma_um(pr, added) if spread else 0.0
    nodes = T.SPREAD_NODES if sig > 0 else ((0.0, 1.0),)
    S = sum(w * comp_super(T.seg_superop(segs, 2, 2 * math.pi * ph.interaction_mhz(r0 + x * sig, params=pr), intensity=intensity_average,
                                         params=pr, added_quanta=added), T.COMP2, T.NL ** 2) for x, w in nodes)
    fix = np.kron(rz(-th), rz(-th)) * np.exp(1j * th)        # diag(1, e^-i th): undo the phase th per atom
    return kraus_of(sup([fix]) @ S)


def lindblad_lone(eps: float = 0.0, intensity_average: bool = True, params: ph.Params | None = None,
                  protocol: T.CZProtocol | None = None) -> np.ndarray:
    """Superoperator of the CZ pulse on an atom it drives alone (a zone spectator), on |0>,|1>, with the CZ's single-atom
    phase removed as for its targets, Rabi frequency scaled by 1 + eps."""
    pr = ph.resolve(params)
    return _lindblad_lone(eps, intensity_average, pr, cz_segments(protocol, pr))


@functools.lru_cache(maxsize=64)
def _lindblad_lone(eps, intensity_average, pr: ph.Params, segs: tuple):
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    th = T.ideal_cz_phase(T.seg_superop(list(segs), 2, V, noise=False, params=pr))[0]
    segs = [(d, om * (1 + eps), phi, D) for d, om, phi, D in segs]
    S = comp_super(T.seg_superop(segs, 1, 0.0, intensity=intensity_average, params=pr), T.COMP1, T.NL)
    return sup([rz(-th) * np.exp(1j * th / 2)]) @ S


def lindblad_single(name: str, theta: float, phi: float, t_us: float, params: ph.Params | None = None) -> np.ndarray:
    return _lindblad_single(name, theta, phi, t_us, ph.resolve(params))


@functools.lru_cache(maxsize=256)
def _lindblad_single(name, theta, phi, t_us, pr: ph.Params):
    """Superoperator of a Raman rotation exp(-i theta (cos phi X + sin phi Y)/2) of duration t with `twirl.single_cops` (the op's
    duration, which L3 sets from the record at its angle) and the residual control error per pi/2 of rotation, as in the record:
    `single_qubit_depol_error`, plus on a local pulse (rx, ry) the error of the light-shift rotation it contains, `local_rz_error`
    (`twirl.single_record`; 0 where rz is a virtual frame change)."""
    om = theta / t_us
    H = 0.5 * om * (np.exp(-1j * phi) * T.op(0, 1) + np.exp(1j * phi) * T.op(1, 0))
    S = comp_super(expm(T.liouvillian(H, T.single_cops(t_us, name, pr)) * t_us), [0, 1], T.NL)
    per_pi2 = pr.get("single_qubit_depol_error") + (pr.get("local_rz_error") if name in T.LOCAL_PULSES else 0.0)
    eps = per_pi2 * abs(theta) / (math.pi / 2)
    return sup(pauli1_kraus([eps / 3] * 3)) @ S if eps > 0 else S


@functools.lru_cache(maxsize=4096)
def lindblad_unechoed(t_us: float, t1_us: float, t2star_us: float) -> np.ndarray:
    """An unechoed wait: T1 amplitude damping, then the phase flip that brings the coherence to the free decay exp(-(t/T2*)^2)
    (a quasi-static detuning averaged over shots), none where T1 alone decays it further (the record's twirl clamps there too)."""
    q = max((1 - math.exp(-(t_us / t2star_us) ** 2 + t_us / (2 * t1_us))) / 2, 0.0)
    return sup(pauli1_kraus([0.0, 0.0, q])) @ lindblad_idle(t_us, t1_us, 2 * t1_us)


@functools.lru_cache(maxsize=4096)
def lindblad_idle(t_us: float, t1_us: float, t2_us: float) -> np.ndarray:
    """T1 amplitude damping |1> -> |0> and pure dephasing, 1/T2 = 1/(2 T1) + 1/T_phi (as `twirl.idle_lindblad_check`)."""
    gp = max(1 / t2_us - 0.5 / t1_us, 0.0)
    sm = np.array([[0, 1], [0, 0]], complex)
    L = T.liouvillian(np.zeros((2, 2), complex), [math.sqrt(1 / t1_us) * sm, math.sqrt(0.5 * gp) * Z2])
    return comp_super(expm(L * t_us), [0, 1], 2)


# ------------------------------------------------------------------ crosstalk (QuTiP)
def _rydberg_unitary(segments, pos: list, groups: tuple | None = None, params: ph.Params | None = None,
                     deltas: list | None = None) -> np.ndarray:
    """Noiseless evolution of len(pos) three-level atoms (|0>, |1>, |r>) under one pulse, all driven by the same laser,
    V_ij = C6/r^6 between every two atoms (`groups`, a tuple of index tuples: only within each group, e.g. ((0, 1), (2,))
    for a pair and a lone atom). `deltas`: a detuning per atom (rad/us, shifts its |r> as in `twirl.seg_superop`; default
    zero). Returns the qubit block."""
    n = len(pos)
    ids = [qt.qeye(3)] * n
    nr = qt.basis(3, 2) * qt.basis(3, 2).dag()
    up = qt.basis(3, 2) * qt.basis(3, 1).dag()

    def on(o, i):
        return qt.tensor(ids[:i] + [o] + ids[i + 1:])

    vv = 0
    for i, j in itertools.combinations(range(n), 2):
        if groups is not None and not any(i in g and j in g for g in groups):
            continue
        r = math.dist(pos[i], pos[j])
        vv = vv + 2 * math.pi * ph.interaction_mhz(r, params=params) * on(nr, i) * on(nr, j)
    dd = [0.0] * n if deltas is None else list(deltas)
    U = qt.qeye([3] * n)
    for dur, om, phase, D in segments:
        h = sum(on(0.5 * om * (np.exp(1j * phase) * up + np.exp(-1j * phase) * up.dag()) - (D - dd[i]) * nr, i) for i in range(n))
        U = (-1j * (h + vv) * dur).expm() * U
    idx = [sum(b * 3 ** (n - 1 - k) for k, b in enumerate(bits)) for bits in itertools.product((0, 1), repeat=n)]
    return U.full()[np.ix_(idx, idx)]


@functools.lru_cache(maxsize=1024)
def crosstalk_error(pos4: tuple, params: ph.Params | None = None, segs: tuple | None = None) -> np.ndarray:
    """E = U4 (U2 x U2)^dagger on the qubits of pairs (pos4[0], pos4[1]) and (pos4[2], pos4[3]), for the CZ pulse
    `segs` (`cz_segments`; None: the profile's default), at zero detuning (module docstring: why that is the accurate
    choice after the pairs' Doppler-averaged maps)."""
    pr = ph.resolve(params)
    segs = segs or cz_segments(None, pr)
    return cluster_error(pos4, ((0, 1), (2, 3)), pr, segs)


@functools.lru_cache(maxsize=1024)
def cluster_error(pos: tuple, groups: tuple, params: ph.Params | None = None, segs: tuple | None = None) -> np.ndarray:
    """E = U (U_1 x U_2 x ...)^dagger on the qubits of the atoms at `pos`: U with all C6/r^6 couplings, U_k the evolution of
    group k alone (`_rydberg_unitary`), so E is the coherent error the couplings between groups add to the CZ pulse.
    At zero detuning, as `crosstalk_error`."""
    pr = ph.resolve(params)
    segs = segs or cz_segments(None, pr)
    U = _rydberg_unitary(segs, list(pos), None, params=pr)
    Ug = _rydberg_unitary(segs, list(pos), groups, params=pr)
    return U @ Ug.conj().T


def infidelity(E: np.ndarray) -> float:
    d = E.shape[0]
    return float(1 - abs(np.trace(E)) ** 2 / d ** 2)


def crosstalk_steps(ops: list, positions: list, params: ph.Params | None = None, segs: tuple | None = None) -> tuple[dict, list]:
    """{index of the last CZ of a layer: [(targets, E)]} and a report row per layer, for ops in execution order. Per layer:
    every two pairs (`crosstalk_error`), every pair with every spectator of the layer (its CZs' `spectators`, which the
    pulse drives alone) and every two spectators (`cluster_error`)."""
    pos = {int(a): tuple(p) for a, p in positions[0]["pos"].items()}
    geo = CP.zone_geometry(ph.to_document(params=ph.resolve(params)))       # the zones L3 placed the atoms in
    layers: dict = {}
    for i, o in enumerate(ops):
        if o["name"] == "move":
            a = o["targets"][0]
            pos[a] = (pos[a][0] + o["params"][0], pos[a][1] + o["params"][1])
        elif o["name"] == "cz":
            key = o.get("parallel_group", ("t", o["start_us"]))
            L = layers.setdefault(key, {"last": i, "pairs": [], "zone": o.get("zone"), "pos": {}, "spect": []})
            L["last"] = i
            L["pairs"].append(tuple(o["targets"]))
            L["spect"] += o.get("spectators", [])
            L["pos"].update({a: pos[a] for a in list(o["targets"]) + list(o.get("spectators", []))})
            if L["zone"] in geo["zone_y"]:
                L["lone"] = [a for a, p in pos.items() if CP.zone_at(p, geo) == L["zone"]
                             and not any(a in pr for pr in L["pairs"])]
    pr = ph.resolve(params)

    def at(atoms):
        return tuple(tuple(round(c, 6) for c in L["pos"][a]) for a in atoms)

    steps, report = {}, []
    for L in layers.values():
        worst = {"pair_pair": 0.0, "pair_spectator": 0.0, "spectator_spectator": 0.0}
        terms = [("pair_pair", pa + pb, ((0, 1), (2, 3))) for pa, pb in itertools.combinations(L["pairs"], 2)]
        terms += [("pair_spectator", pa + (c,), ((0, 1), (2,))) for pa in L["pairs"] for c in L["spect"]]
        terms += [("spectator_spectator", (c, d), ((0,), (1,))) for c, d in itertools.combinations(L["spect"], 2)]
        for kind, atoms, groups in terms:
            E = cluster_error(at(atoms), groups, pr, segs)
            inf = infidelity(E)
            worst[kind] = max(worst[kind], inf)
            if inf > CROSSTALK_MIN:
                steps.setdefault(L["last"], []).append((list(atoms), E))
        report.append({"op_index": L["last"], "zone": L["zone"], "pairs": len(L["pairs"]), "spectators": sorted(L["spect"]),
                       "max_pair_pair_infidelity": worst["pair_pair"], "max_pair_spectator_infidelity": worst["pair_spectator"],
                       "max_spectator_spectator_infidelity": worst["spectator_spectator"],
                       "lone_atoms_in_zone": L.get("lone", [])})
    return steps, report


# ------------------------------------------------------------------ registers: detectors and observables
def registers(circuit: stim.Circuit) -> tuple[list, list, int]:
    """Measurement indices of every detector and observable, and the register bits of Stim's reference sample."""
    dets, obs = [], {}
    n = 0
    for ins in circuit.flattened():
        if ins.name == "DETECTOR":
            dets.append(sorted(n + t.value for t in ins.targets_copy()))
        elif ins.name == "OBSERVABLE_INCLUDE":
            obs.setdefault(int(ins.gate_args_copy()[0]), []).extend(n + t.value for t in ins.targets_copy())
        elif stim.gate_data(ins.name).produces_measurements:
            n += len([t for t in ins.targets_copy() if not t.is_combiner])
    regs = dets + [sorted(obs[k]) for k in sorted(obs)]
    ref = circuit.reference_sample()
    ref_bits = sum(1 << i for i, m in enumerate(regs) if int(ref[m].sum()) % 2) if regs else 0
    return regs, [k for k in sorted(obs)], ref_bits


# ------------------------------------------------------------------ engine
class _State:
    """Unnormalized branches {register key: rho}, rho a (2,)*2n tensor (rows then columns)."""

    def __init__(self, n: int, key0: int):
        rho = np.zeros((2,) * (2 * n), complex)
        rho[(0,) * (2 * n)] = 1.0
        self.n, self.b = n, {key0: rho}
        self.pending: dict[int, np.ndarray] = {}
        self.rejected = 0.0
        self.peak_pre_rejection = 1          # most branches after a measurement splits them, before closing detectors reject
        self.peak_post_merge = 1             # most branches kept after a measurement

    def _apply(self, kraus: list, targets: list):
        n = self.n

        class _K:
            def _kraus_(self):
                return kraus

        for key, rho in self.b.items():
            args = cirq.ApplyChannelArgs(target_tensor=rho, out_buffer=np.empty_like(rho), auxiliary_buffer0=np.empty_like(rho),
                                         auxiliary_buffer1=np.empty_like(rho), left_axes=list(targets),
                                         right_axes=[n + t for t in targets])
            self.b[key] = cirq.apply_channel(_K(), args)

    def map1(self, S: np.ndarray, a: int):
        self.pending[a] = S if a not in self.pending else S @ self.pending[a]

    def flush(self, atoms):
        for a in atoms:
            S = self.pending.pop(a, None)
            if S is not None and not np.allclose(S, np.eye(4)):
                self._apply(kraus_of(S), [a])

    def kraus(self, ks: list, targets: list):
        self.flush(targets)
        self._apply(ks, targets)

    def scale(self, f: float):
        """Multiply every branch by f (a state-independent survival probability)."""
        for key in self.b:
            self.b[key] *= f

    def measure(self, a: int, flip_mask: int, close_mask: int):
        self.flush([a])
        n, out = self.n, {}
        for key, rho in self.b.items():
            for bit in (0, 1):
                r = rho.copy()
                idx = [slice(None)] * (2 * n)
                idx[a] = 1 - bit
                r[tuple(idx)] = 0
                idx[a], idx[n + a] = slice(None), 1 - bit
                r[tuple(idx)] = 0
                k = key ^ (flip_mask if bit else 0)
                out[k] = out[k] + r if k in out else r
        self.peak_pre_rejection = max(self.peak_pre_rejection, len(out))
        self.b = {}
        for key, rho in out.items():
            tr = trace(rho, n)
            if key & close_mask:
                self.rejected += tr
            elif tr > PRUNE:
                self.b[key] = rho
        self.peak_post_merge = max(self.peak_post_merge, len(self.b))


def trace(rho, n) -> float:
    return float(np.real(np.trace(rho.reshape(2 ** n, 2 ** n))))


def _order(program: dict) -> list:
    return sorted(program["ops"], key=lambda o: (o["start_us"], o["op_id"]))


def _slots(op: dict) -> list:
    if "measure_slot" in op:
        if len(op["targets"]) != 1:
            raise ValueError(f"op {op['op_id']}: one measure_slot for several targets")
        return [op["measure_slot"]]
    return list(op["targets"])


_FATES = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]      # cells of correlated_leak_loss: 0 stays, 1 leaks, 2 lost


def _no_leak(p: list) -> bool:
    """A correlated_leak_loss with leaked atoms counted as lost (`oraql.native.noise.fold_leak_into_loss`): no cell leaks."""
    return all(c == 0 for (fa, fb), c in zip(_FATES, p[:8]) if 1 in (fa, fb)) and p[8] == 0


def _survival_amplitudes(p: list) -> np.ndarray:
    """Diagonal of the no-departure operator of a correlated_leak_loss on |00>, |01>, |10>, |11>: sqrt(1 - P(any atom leaves | ij)),
    with the state shape `p_depart_shape` (p[11:17]) when present, as `oraql.backend.dm_reference` applies it. The shot is kept
    only if both atoms stay, so this is all of the channel full_dm needs."""
    s2 = np.ones(4)
    if len(p) in (17, 20):
        w = np.array(p[11:15], float)
        s2 = w / w.mean()
    out = np.zeros(4)
    for i in (0, 1):
        for j in (0, 1):
            tot = sum(c * (s2[2 * i + j] if fa else 1.0) * (s2[2 * j + i] if fb else 1.0) for (fa, fb), c in zip(_FATES, p[:8]))
            out[2 * i + j] = math.sqrt(max(1.0 - tot, 0.0))
    return out


def _twirled_channel(st: _State, ch: dict, alive):
    """Apply one Pauli/loss channel of a NativeProgram op. Loss lowers the trace (the shot is rejected)."""
    k, t, p = ch["kind"], ch["targets"], ch["p"]
    if not all(alive(a) for a in t):
        if len(t) > 1 and any(alive(a) for a in t):
            raise ValueError(f"channel {k} on {t} mixes measured and unmeasured atoms")
        return
    if k == "pauli1":
        st.map1(sup(pauli1_kraus(p)), t[0])
    elif k == "pauli2":
        st.kraus(pauli2_kraus(p), t)
    elif k == "loss":
        st.map1((1 - p[0]) * np.eye(4), t[0])
    elif k == "correlated_loss":
        st.scale(max(1 - p[0] - 2 * p[1], 0.0))
    elif k == "readout_flip":
        st.map1(sup([math.sqrt(1 - p[0]) * I2, math.sqrt(p[0]) * X2]) if p[0] == p[1] else confusion(p[0], p[1]), t[0])
    elif k == "correlated_leak_loss" and _no_leak(p):
        st.kraus([np.diag(_survival_amplitudes(p))], t)
    elif k in ("leak", "correlated_leak_loss"):
        raise ValueError(f"full_dm does not model channel {k}: a leaked atom is not rejected, so compile with "
                         "leakage='as_loss' (the compiler's default)")
    else:
        raise ValueError(f"full_dm does not model channel {k}")


def _ideal_1q(o: dict, a: int) -> np.ndarray | None:
    name, prm = o["name"], o.get("params") or []
    if name in ("rx", "ry", "rz"):
        return sup([rot({"rx": (1, 0, 0), "ry": (0, 1, 0), "rz": (0, 0, 1)}[name], prm[0])])
    if name in ("r", "global_r"):
        phi = prm[1] if len(prm) > 1 else 0.0
        return sup([rot((math.cos(phi), math.sin(phi), 0), prm[0])])
    if name == "reset":
        return RESET
    if name in ("idle", "move", "measure"):
        return None
    raise ValueError(f"full_dm does not model op {name}")


def _expected_channels(o: dict, record: dict) -> int:
    """Number of leading channels of an op that come from the record (the rest were appended by L3)."""
    if o["name"] == "idle":
        return 2
    if o["name"] == "move" and o.get("segment") and o["segment"][0] < o["segment"][1]:
        return 1                                   # a leg before the last: the wait and its motion, no loss (compile._leg_noise)
    corr = any(c["kind"] in ("correlated_loss", "correlated_leak_loss") for c in o["noise"])
    return len(NZ.noise_for(o["name"], o["targets"], record, corr_loss=corr)) + \
        sum(len(NZ.spectator_channels(a, record)) for a in o.get("spectators", []))


def _lindblad_op(st: _State, o: dict, a_list: list, record: dict, eps: float | None, params: ph.Params, segs: tuple,
                 alive_spect: tuple = (), quasi_static: bool = False):
    """Untwirled maps of one op on its live targets (record channels replaced, see module docstring)."""
    name, d, prm = o["name"], o["duration_us"], o.get("params") or []
    prim = NZ.primitives(record)
    idle = record["idle"]
    if name == "cz":
        added = tuple(round(float(n), 12) for n in o.get("added_quanta", (0.0, 0.0)))     # the heat the atoms carry in (NativeProgram 1.2)
        st.kraus(_lindblad_cz(eps or 0.0, eps is None, params, segs, added), o["targets"])
        for a in o.get("spectators", []):
            if a in alive_spect:
                st.map1(_lindblad_lone(eps or 0.0, eps is None, params, segs), a)
        return
    for a in a_list:
        if name in ("rx", "ry", "r", "global_r") and d > 0:
            phi = {"rx": 0.0, "ry": math.pi / 2}.get(name, prm[1] if len(prm) > 1 else 0.0)
            st.map1(lindblad_single(name, float(prm[0]), float(phi), float(d), params), a)
        elif name == "rz" and not prim["rz"].get("virtual", True):        # L1's physical light-shift rotation
            st.map1(sup(pauli1_kraus(NZ.pauli1(prim["rz"]["pauli1"]))) @ _ideal_1q(o, a) * (1 - prim["rz"]["p_loss"][0]), a)
        elif name in ("rx", "ry", "r", "global_r", "rz"):
            st.map1(_ideal_1q(o, a), a)
        elif name == "reset":
            pr = prim["reset"]
            st.map1(sup(pauli1_kraus(NZ.pauli1(pr["pauli1"]))) @ RESET * (1 - pr["p_loss"][0]), a)
        elif name in ("idle", "move"):
            if o.get("echoed") is False and "t2star_us" in idle and not quasi_static:
                S = lindblad_unechoed(float(d), idle["t1_us"], idle["t2star_us"])
            else:
                S = lindblad_idle(float(d), idle["t1_us"], idle["t2_us"])
            if name == "idle":
                S = S * (1 - NZ.idle_loss(float(d), record))
            else:                                      # a move's own motion, every leg (compile._motion_noise)
                S = sup(pauli1_kraus([0.0, 0.0, NZ.move_motion(math.hypot(*o["params"][:2]), float(d), record)])) @ S
                if not (o.get("segment") and o["segment"][0] < o["segment"][1]):   # the transfer's heating and loss, on its last leg
                    S = sup(pauli1_kraus(NZ.move_heating(record))) @ S * (1 - prim["move"]["p_loss"][0])
            st.map1(S, a)
        elif name == "measure":
            ro = record["readout"]
            st.map1(confusion(ro["p_flip_0to1"], ro["p_flip_1to0"]) * (1 - ro["p_loss_readout"]), a)
        else:
            raise ValueError(f"full_dm does not model op {name}")


def _run(program: dict, regs: list, n_det: int, ref_bits: int, noise: str, record: dict | None, eps: float | None,
         delta: np.ndarray | None, xtalk: dict, params: ph.Params | None = None, segs: tuple | None = None) -> _State:
    """One run; `regs` are the detectors (first `n_det`) then the observables, which never close."""
    ops = _order(program)
    if delta is not None:       # the draw is the static detuning itself, at the pulses' times: not charged a second time
        ops = [dict(o, noise=[c for c in o["noise"] if c.get("origin") != NZ.DETUNING]) for o in ops]
    n = program["n_atoms"]
    meas_idx = {}                               # slot -> (op index, atom)
    last_meas = {a: -1 for a in range(n)}
    for i, o in enumerate(ops):
        if o["name"] == "measure":
            for a, s in zip(o["targets"], _slots(o)):
                meas_idx[s] = (i, a)
                last_meas[a] = i
    for i, o in enumerate(ops):
        if o["name"] == "cz" and any(last_meas[a] < i for a in o["targets"]):
            raise ValueError(f"op {o['op_id']}: CZ on an atom that is not measured afterwards (its loss would be invisible)")
    rank = {s: (i, k) for k, (s, (i, _)) in enumerate(sorted(meas_idx.items(), key=lambda kv: kv[1][0]))}
    missing = {m for r in regs for m in r} - set(rank)
    if missing:
        raise ValueError(f"measurements {sorted(missing)[:5]} of the circuit are not in the program")
    closes = {}
    for b, r in enumerate(regs[:n_det]):
        if r:
            closes.setdefault(max(r, key=lambda s: rank[s]), []).append(b)
    st = _State(n, ref_bits)
    for i, o in enumerate(ops):
        alive = (lambda a, i=i: last_meas[a] >= i)
        live = [a for a in o["targets"] if alive(a)]
        if not live and o["name"] != "cz":
            continue
        if noise == "twirled":
            chans = list(o["noise"])
            if o["name"] == "cz":                   # ideal CZ folded into the CZ's own pauli2 channel
                p2 = next((c for c in chans if c["kind"] == "pauli2" and c["targets"] == o["targets"]), None)
                st.kraus([k @ CZ4 for k in (pauli2_kraus(p2["p"]) if p2 else [np.eye(4)])], o["targets"])
                chans = [c for c in chans if c is not p2]
            else:
                for a in live:
                    S = _ideal_1q(o, a)
                    if S is not None:
                        st.map1(S, a)
            for ch in chans:
                _twirled_channel(st, ch, alive)
        else:
            _lindblad_op(st, o, live, record, eps, params, segs or cz_segments(None, ph.resolve(params)),
                         tuple(a for a in o.get("spectators", []) if alive(a)), quasi_static=delta is not None)
            for ch in o["noise"][_expected_channels(o, record):]:
                _twirled_channel(st, ch, alive)
        if delta is not None and o["duration_us"] > 0:
            for a in live:
                st.map1(sup([rz(delta[a] * o["duration_us"])]), a)
        if o["name"] == "measure":
            for a, s in zip(o["targets"], _slots(o)):
                flip = sum(1 << b for b, r in enumerate(regs) if s in r)
                close = sum(1 << b for b in closes.get(s, []))
                st.measure(a, flip, close)
        for targets, E in xtalk.get(i, []):
            st.kraus([E], targets)
    st.flush(list(range(n)))
    return st


def _summary(masses: dict, n_obs: int, n_det: int) -> dict:
    acc = sum(masses.values())
    pat = {}
    for key, m in masses.items():
        o = (key >> n_det) & ((1 << n_obs) - 1)
        pat[o] = pat.get(o, 0.0) + m
    p_obs = {format(k, f"0{n_obs}b")[::-1] if n_obs else "": v / acc for k, v in sorted(pat.items())} if acc > 0 else {}
    err = sum(v for k, v in pat.items() if k) / acc if acc > 0 else float("nan")
    per = [sum(v for k, v in pat.items() if k >> j & 1) / acc for j in range(n_obs)] if acc > 0 else []
    return {"acceptance": acc, "logical_error": err, "p_observables": p_obs, "logical_error_per_observable": per}


def monte_carlo(acc: list, err: list) -> dict:
    """Mean acceptance and P_L = E[accepted error mass] / E[acceptance] over parameter draws, with delta-method SEs.
    Draws of separate `simulate` calls (different seeds) can be concatenated and passed here again."""
    acc, err = np.asarray(acc, float), np.asarray(err, float)
    k = len(acc)
    A, B = acc.mean(), err.mean()
    cov = np.cov(np.vstack([acc, err])) / k if k > 1 else np.zeros((2, 2))
    p = B / A
    return {"acceptance": float(A), "acceptance_se": float(math.sqrt(cov[0, 0])), "logical_error": float(p),
            "logical_error_se": float(math.sqrt(max(cov[1, 1] - 2 * p * cov[0, 1] + p * p * cov[0, 0], 0.0)) / A),
            "draws": k, "draw_acceptance": acc.tolist(), "draw_error_mass": err.tolist()}


def simulate(program: dict, circuit: stim.Circuit, noise: str = "twirled", *, record: dict | None = None,
             positions: list | None = None, shot_correlated: dict | None = None, crosstalk: bool = False,
             draws: int = 256, seed: int = 0, n_gh: int = 7, params: ph.Params | str | None = None,
             protocol: T.CZProtocol | None = None) -> dict:
    """Exact acceptance and logical error of `program` under the postselection decoder of `circuit` (module docstring).
    `params` (L1 profile, default profile if None) supplies the Lindblad and crosstalk physics of noise="lindblad", and
    `protocol` its CZ pulse (None: the profile's default); it must be the pulse the record was built from.

    Returns acceptance, logical_error (any observable flipped, among accepted), p_observables (accepted probability of
    each observable pattern, observable 0 first), and for Monte Carlo runs their standard errors."""
    n = program["n_atoms"]
    if n > MAX_ATOMS:
        raise ValueError(f"{n} atoms: the exact density matrix is limited to {MAX_ATOMS} atoms (PPVM and Stim cover larger programs)")
    if noise not in ("twirled", "lindblad"):
        raise ValueError(noise)
    if noise == "lindblad" and record is None:
        raise ValueError("noise='lindblad' needs the CalibrationRecord")
    if (shot_correlated or crosstalk) and noise != "lindblad":
        raise ValueError("shot_correlated and crosstalk are options of noise='lindblad'")
    params = ph.resolve(params)
    segs = cz_segments(protocol, params)
    regs, obs_ids, ref_bits = registers(circuit)
    n_det = len(regs) - len(obs_ids)
    xtalk, xreport = ({}, [])
    if crosstalk:
        if positions is None:
            raise ValueError("crosstalk needs the compile `positions`")
        xtalk, xreport = crosstalk_steps(_order(program), positions, params, segs)
    sc = dict(shot_correlated or {})
    rabi, gd = bool(sc.get("rabi")), float(sc.get("ground_detuning", 0.0))

    def masses(st):
        return {k: trace(r, n) for k, r in st.b.items()}

    def run(eps, delta):
        return masses(_run(program, regs, n_det, ref_bits, noise, record, eps, delta, xtalk, params, segs))

    out = {"noise": noise, "shot_correlated": sc, "crosstalk": crosstalk, "n_atoms": n, "n_detectors": n_det,
           "n_observables": len(obs_ids)}
    if gd > 0:
        rng = np.random.default_rng(seed)
        sig_g = gd * math.sqrt(2) / params.get("t2star_ground_us")
        sig_a = params.get("rabi_rel_sigma")
        acc, err = [], []
        for _ in range(draws):
            eps = float(rng.normal(0, sig_a)) if rabi else None
            m = run(eps, rng.normal(0, sig_g, n))
            s = _summary(m, len(obs_ids), n_det)
            acc.append(s["acceptance"])
            err.append(s["acceptance"] * s["logical_error"] if s["acceptance"] > 0 else 0.0)
        out.update(monte_carlo(acc, err), ground_detuning_sigma_rad_per_us=sig_g)
    elif rabi:
        x, w = np.polynomial.hermite_e.hermegauss(n_gh)
        w = w / w.sum()
        tot: dict = {}
        for xi, wi in zip(x, w):
            for k, v in run(float(xi * params.get("rabi_rel_sigma")), None).items():
                tot[k] = tot.get(k, 0.0) + wi * v
        out.update(_summary(tot, len(obs_ids), n_det), gauss_hermite_nodes=n_gh)
    else:
        st = _run(program, regs, n_det, ref_bits, noise, record, None, None, xtalk, params, segs)
        out.update(_summary(masses(st), len(obs_ids), n_det), rejected_by_detectors=st.rejected, branches=len(st.b),
                   peak_branches_pre_rejection=st.peak_pre_rejection, peak_branches_post_merge=st.peak_post_merge)
    if crosstalk:
        out["crosstalk_layers"] = xreport
    return out


def simulate_experiment(e: dict, record: dict | None = None, **kw) -> dict:
    """`simulate` on the dict returned by `oraql.lab.pipeline.memory_experiment(spec, rounds, basis, record)` (NativeProgram,
    Stim circuit and layout trace), with `spec` from `oraql.logical.registry`, e.g. `css_4_2_2()`."""
    return simulate(e["native_program"], e["circuit"], record=record, positions=e.get("positions"), **kw)
