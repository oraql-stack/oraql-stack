# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Checks and figures for the twirl (design/03_pulse_calibration.md). Run: python -m scripts.check_twirl [--quick]

--quick (the slow tests' check tier, docs/plan_slow_suite.md step 4) compares the phase-conjugation shortcut with the direct
expm on every 24th of the gate's 240 segments instead of all of them, which is most of the run (about 30 of 35 minutes).

Writes design/twirl_checks.json and design/fig/twirl_checks.png, the overview figure of the `twirl_checks` result document
(scripts/result_views.py) in the paper theme, so the document's figure and the visualizer's draw the same numbers."""
import json, math, sys, os, itertools
from scipy.linalg import expm
import numpy as np
import jsonschema
from oraql.pulse import twirl as T
from oraql.physical import physical as ph
from oraql.paths import DESIGN, FIG, SCHEMAS

OUT = str(FIG); os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv[1:]
res = {}; ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, detail); res[name] = {"pass": bool(cond), "detail": str(detail)}

# 1. pure dephasing: Lindblad L = sqrt(1/(2 T2)) Z  -> pz = (1-exp(-t/T2))/2, px=py=0
T2 = 100.0; ts = np.linspace(0.0, 400, 41); err = 0.0
num = []
for t in ts:
    p, R = T.idle_lindblad_check(t, 1e30, T2)
    ana = (1 - math.exp(-t / T2)) / 2
    err = max(err, abs(p[3] - ana), abs(p[1]), abs(p[2]))
    num.append(p[3])
check("pure dephasing: pz=(1-exp(-t/T2))/2, px=py=0", err < 1e-12, f"max abs deviation {err:.2e} over {len(ts)} times, T2={T2} us")
res["dephasing"] = {"T2_us": T2, "t_us": [float(t) for t in ts], "pz": [float(x) for x in num],
                    "pz_analytic": [(1 - math.exp(-t / T2)) / 2 for t in ts]}

# 2. T1 + T2: px=py=(1-e^{-t/T1})/4, pz=(1-e^{-t/T2})/2 - px
T1, T2b = 150.0, 200.0; err = 0.0
for t in (1.0, 10.0, 50.0, 200.0, 800.0):
    p, R = T.idle_lindblad_check(t, T1, T2b)
    a = T.idle_pauli1(t, T1, T2b)
    err = max(err, abs(p[1] - a["px"]), abs(p[2] - a["py"]), abs(p[3] - a["pz"]))
check("T1+T2 idle: closed form matches generic twirl", err < 1e-12, f"max abs deviation {err:.2e}")

# 3. two-qubit index and order: correlated ZZ dephasing, p_ZZ = (1-exp(-2 g t))/2 is entry 15 (last)
g, t = 0.01, 30.0
ZZ = np.kron(T.Z, T.Z)
S = T.expm(T.liouvillian(np.zeros((4, 4), complex), [math.sqrt(g) * ZZ]) * t)
R = np.zeros((16, 16)); P = T.pauli_basis(2)
for j, Pj in enumerate(P):
    Y = T.unvec(S @ T.vec(Pj), 4)
    for i, Pi in enumerate(P): R[i, j] = np.real(np.trace(Pi @ Y)) / 4
p = T.wht_probs(R, 2)
exp_ = np.zeros(16); exp_[15] = (1 - math.exp(-2 * g * t)) / 2; exp_[0] = 1 - exp_[15]
check("two-qubit twirl: ZZ dephasing lands in the 15th entry (order IX..ZZ)", np.max(abs(p - exp_)) < 1e-12, f"p_ZZ={p[15]:.6f}")

# 4. noiseless CZ, large blockade -> ideal
rec0, ex0 = T.cz_record(noise=False, V_mhz=1e5)
check("noiseless CZ, V/Omega=2e4: process infidelity < 1e-6", 1 - ex0["F_pro"] < 1e-6, f"1-F_pro={1-ex0['F_pro']:.2e}")
check("noiseless CZ: |11> phase is pi relative to 2 theta", abs(abs(ex0['conditional_phase']) - math.pi) < 1e-3, f"{ex0['conditional_phase']:.5f}")

# 5. noisy CZ against Evered's simulated budget
rec, ex = T.cz_record()
err_tot = 1 - ex["F_avg"]
check("CZ total error within Evered simulated range 0.38-0.47% (x2 band)", 0.0019 < err_tot < 0.0094, f"1-F_avg={100*err_tot:.3f}%  (Evered simulation 0.38-0.47%, measured 0.52%)")
budget = {k: 100 * v["error"] for k, v in T.cz_budget()["sources"].items()}
srec, sex = T.cz_spread_record()                 # the record's CZ: the pulse averaged over the pair distance (CalibrationRecord 0.7)
budget["position spread"] = 100 * (ex["F_avg"] - sex["F_avg"])
print("budget [% avg-gate-fidelity removed by switching off]:", {k: round(v, 3) for k, v in budget.items()})
res["budget_pct"] = budget; res["cz"] = {"F_avg": sex["F_avg"], "F_avg_at_gate_spacing": ex["F_avg"], "duration_us": srec["duration_us"],
    "p_loss": srec["p_loss"], "p_loss_corr": srec["p_loss_corr"], "twirl_residual": srec["twirl_residual"],
    "pauli2_sum": sum(srec["pauli2"]["p"]), "pauli2": srec["pauli2"]["p"]}

# 6. convergence in quadrature order
_, e15 = T.cz_record(n_gh=15)
check("quasi-static quadrature converged (9 vs 15 nodes)", abs(e15["F_avg"] - ex["F_avg"]) < 1e-6, f"dF={abs(e15['F_avg']-ex['F_avg']):.2e}")
_, ea9 = T.cz_record(n_gh_amp=9)
check("intensity-noise quadrature converged (5 vs 9 nodes)", abs(ea9["F_avg"] - ex["F_avg"]) < 1e-6, f"dF={abs(ea9['F_avg']-ex['F_avg']):.2e}")
# phase-conjugation shortcut in seg_superop equals a direct expm per piece (30 pieces of the smooth-phase gate), in both
# Doppler modes: per_atom also takes the mirror-node shortcut (atoms exchanged, swap_perm) at the +-z difference nodes
_segs = T.SMOOTH_PHASE.segments(2 * math.pi * ph.get("rabi_two_photon_mhz"))[::8]
_V = 2 * math.pi * ph.interaction_mhz(ph.get("gate_spacing_um"))
_cops = T.two_atom_cops(T.cops_atom()); _sa = ph.get("rabi_rel_sigma"); _dn = ph.detuning_noise()
_xs, _ws = T.gh_nodes(3); _zs, _vz = T.gh_nodes(T.N_GH_D)
_sg = math.sqrt(2) / ph.get("t2star_rydberg_us")
_sp, _sd = math.hypot(_dn["common"], _dn["per_atom"] / math.sqrt(2)), _dn["per_atom"] / math.sqrt(2)
_shifts = {"common": [(_w, _sg * _x, _sg * _x) for _x, _w in zip(_xs, _ws)],      # (weight, shift of atom a, of atom b)
           "per_atom": [(_w * _v, _sp * _x + _sd * _z, _sp * _x - _sd * _z) for (_x, _w), (_z, _v) in itertools.product(zip(_xs, _ws), zip(_zs, _vz))]}
_lv = T.live_indices(2)                      # seg_superop is exact on inputs in the driven levels (its invariant subspace)
_diff = {}
for _mode, _nodes in _shifts.items():
    _fast = T.seg_superop(_segs, 2, _V, n_gh=3, n_gh_amp=3, doppler=_mode); _dir = 0
    for (_w, _da, _db), (_y, _u) in itertools.product(_nodes, zip(_xs, _ws)):
        _S = np.eye(T.NL ** 4, dtype=complex)
        for _d, _Om, _ph, _D in _segs:
            _S = expm(T.liouvillian(T.two_atom_h(_Om * (1 + _sa * _y), _ph, _D - _da, _V, _D - _db), _cops) * _d) @ _S
        _dir = _dir + _w * _u * _S
    _diff[_mode] = np.max(abs(_fast[:, _lv] - _dir[:, _lv]))
check("seg_superop phase-conjugation shortcut equals direct expm (both Doppler modes)", max(_diff.values()) < 1e-12, f"max diff {max(_diff.values()):.1e}")
# the same comparison segment by segment over all of the gate's segments (Paper 2 Fig. 9 plots this series): each segment's
# averaged map from the shortcut against the direct expm, elementwise maximum and Frobenius norm over the driven-level columns
_all = T.SMOOTH_PHASE.segments(2 * math.pi * ph.get("rabi_two_photon_mhz"))
_step = 24 if QUICK else 1
_per = {}
for _mode, _nodes in _shifts.items():
    _mx, _fr = [], []
    for _seg in _all[::_step]:
        _d, _Om, _ph, _D = _seg
        _fast = T.seg_superop([_seg], 2, _V, n_gh=3, n_gh_amp=3, doppler=_mode)
        _dir = sum(_w * _u * expm(T.liouvillian(T.two_atom_h(_Om * (1 + _sa * _y), _ph, _D - _da, _V, _D - _db), _cops) * _d)
                   for (_w, _da, _db), (_y, _u) in itertools.product(_nodes, zip(_xs, _ws)))
        _r = _fast[:, _lv] - _dir[:, _lv]
        _mx.append(float(np.max(abs(_r)))); _fr.append(float(np.linalg.norm(_r)))
    _per[_mode] = {"max_abs": _mx, "frobenius": _fr}
res["phase_conjugation_240_segments"] = {"segments": len(_all), "phase_rad": [float(sg[2]) for sg in _all[::_step]],
                                         "columns": "driven levels (live_indices(2))", **_per, **({"every": _step} if QUICK else {})}
check(f"seg_superop phase-conjugation shortcut equals direct expm on each of the {len(_all)} segments (both Doppler modes)"
      + (f", every {_step}th (--quick)" if QUICK else ""),
      max(max(v["max_abs"]) for v in _per.values()) < 1e-12, f"max diff {max(max(v['max_abs']) for v in _per.values()):.1e}, "
      f"max Frobenius {max(max(v['frobenius']) for v in _per.values()):.1e}")

# 7. physicality of the record
rec_all, _ = T.build_record(phys_hash=ph.doc_hash(ph.to_document())[:16], generated_at="check_twirl")
sch = json.load(open(f"{SCHEMAS}/calibration_record.json"))
sch_ = {"$ref": "#/$defs/CalibrationRecord", "$defs": sch["$defs"]}
common = json.load(open(f"{SCHEMAS}/common.json"))
from referencing import Registry, Resource
reg = Registry().with_resource("common.json", Resource.from_contents(common))
jsonschema.Draft202012Validator(sch_, registry=reg).validate(json.loads(json.dumps(rec_all, default=float)))
check("CalibrationRecord validates against calibration_record.json", True)
for pr in rec_all["primitives"]:
    pp = pr.get("pauli1") and [pr["pauli1"][k] for k in ("px", "py", "pz")] or pr["pauli2"]["p"]
    assert min(pp) >= -1e-12 and sum(pp) <= 1 + 1e-12 and all(0 <= x <= 1 for x in pr["p_loss"]), pr["primitive"]
    if "p_loss_corr" in pr:
        p0, p1, p2 = pr["p_loss_corr"]; assert p0 + 2 * p1 <= 1 and 0 <= p2 <= 1
check("all probabilities in [0,1], sums <= 1, p0+2p1 <= 1", True)

# 8. pluggable protocol: a different protocol gives a different record
alt = T.PiecewiseProtocol("detuned_two_pulse_demo", [(4.29266, 0.0, -0.30), (4.29266, 3.90251, -0.30)])
T.register_protocol(alt)
reca, exa = T.cz_record(alt)
check("pluggable protocol changes the record", abs(exa["F_avg"] - ex["F_avg"]) > 1e-4, f"F_avg {ex['F_avg']:.5f} vs {exa['F_avg']:.5f}")

# 9. protocol search reproduces constants
best = T.search_two_pulse()
check("search reproduces Delta/Omega=0.3774, xi=3.9025 (mod sign), Omega*T_seg=4.2927", best is not None and abs(abs(best[0][0]) - 0.37737) < 2e-3 and abs(best[0][2] - 4.29266) < 2e-3, f"{None if best is None else np.round(best[0],5)}")

# 10. numpy engine versus QuTiP liouvillian (survey decision: QuTiP is the reference Lindblad solver)
import qutip as qt
om = 2 * math.pi * ph.get("rabi_two_photon_mhz"); Vv = 2 * math.pi * ph.interaction_mhz(2.0)
seg = [(0.15, om, 0.7, -0.377373 * om)]       # nonzero phase also exercises the phase-conjugation shortcut
Sn = T.seg_superop(seg, 2, Vv, quasi_static=False, intensity=False)   # one fixed Liouvillian, as QuTiP builds it
Hq = qt.Qobj(T.two_atom_h(*seg[0][1:], Vv), dims=[[T.NL, T.NL], [T.NL, T.NL]])
cq = [qt.Qobj(c, dims=[[T.NL, T.NL], [T.NL, T.NL]]) for c in T.two_atom_cops(T.cops_atom())]
Sq = (qt.liouvillian(Hq, cq) * seg[0][0]).expm().full()
_lv = T.live_indices(2)
check("numpy superoperator equals QuTiP liouvillian exponential (inputs in the driven levels)", np.max(abs(Sn[:, _lv] - Sq[:, _lv])) < 1e-9, f"max abs diff {np.max(abs(Sn[:, _lv]-Sq[:, _lv])):.2e}")

# 11. second real protocol: Evered et al. sinusoidal-phase gate (Jandura-Pupillo form)
sp = T.SMOOTH_PHASE
r_s0, e_s0 = T.cz_record(sp, noise=False, V_mhz=1e5)
r_s, e_s = T.cz_record(sp)
check("Evered smooth-phase protocol (published parameters) is an exact CZ", 1 - e_s0["F_pro"] < 1e-4, f"noiseless 1-F_pro={1-e_s0['F_pro']:.2e}, T={r_s['duration_us']:.4f} us")
res["smooth_phase"] = {"duration_us": r_s["duration_us"], "F_avg": e_s["F_avg"], "p_loss": r_s["p_loss"], "twirl_residual": r_s["twirl_residual"], "noiseless_infidelity": 1 - e_s0["F_pro"]}

# 12. sensitivity to the assumed rprime_blockade_factor: how strongly an atom moved to |R'> by black-body transfer blockades
# its partner's |r>. 1 (the default) keeps the partner out of |r> as |r> itself does; 0 lets it be driven, so a mid-pulse
# transfer can leave both atoms out (cells kl, lk, ll of p_out_joint).
_rp = {}
for f in (0.0, 0.5, 1.0):
    r_f, e_f = T.cz_record(params=ph.load().replace(rprime_blockade_factor=f))
    _rp[f"{f:g}"] = {"kl": r_f["p_out_joint"][4], "ll": r_f["p_out_joint"][7], "F_avg": e_f["F_avg"]}
check("rprime_blockade_factor sensitivity: a weaker |R'> blockade raises the both-out cell ll",
      _rp["0"]["ll"] > _rp["1"]["ll"], f"ll {_rp['1']['ll']:.3e} at 1, {_rp['0']['ll']:.3e} at 0")
res["rprime_sensitivity"] = _rp

json.dump(res, open(f"{DESIGN}/twirl_checks.json", "w"), indent=1, default=float)

# ---------------- figure: the result document's overview (dephasing, the twirled CZ, the budget), paper theme
from oraql.lab import views as V
from scripts import result_views as RV
open(f"{OUT}/twirl_checks.png", "wb").write(V.to_png(RV.build("twirl_checks"), "overview", "paper", scale=3))
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
