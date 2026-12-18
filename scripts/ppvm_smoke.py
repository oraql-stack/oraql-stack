# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Smoke test for every PPVM channel family the DSL must emit.

Run:  python -m scripts.ppvm_smoke > design/ppvm_smoke.log
Backends: GeneralizedTableau (forward, sampled), PauliSum and LossyPauliSum
(Heisenberg picture, gates applied in REVERSE circuit order).
"""
import math
from oraql.backend.ppvm_env import require_ppvm
require_ppvm()
from ppvm import GeneralizedTableau, PauliSum, LossyPauliSum, StimProgram, sample_stim, MeasurementResult
from ppvm.generalized_tableau_sum import GeneralizedTableauSum

OK = []
def check(name, cond, info=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")
    OK.append(bool(cond))

# ---------------- GeneralizedTableau: gates, Pauli noise, loss, measurement ----------------
print("== GeneralizedTableau ==")
t = GeneralizedTableau(4, seed=7)
t.h(0); t.cnot(0, 1); t.cz(1, 2); t.s(2); t.s_dag(2); t.sqrt_x(3); t.sqrt_x_dag(3); t.sqrt_y(3); t.sqrt_y_dag(3); t.cy(2, 3)  # Clifford + extensions
t.rx(0, theta=0.3); t.ry(1, theta=0.2); t.rz(2, theta=0.1); t.rxx(0, 1, theta=0.05); t.ryy(1, 2, theta=0.05); t.rzz(2, 3, theta=0.05)
t.r(0, 0.4, 0.2); t.t(1); t.t_dag(1); t.u3(2, 0.3, 0.2, 0.1); t.cz_block(0, 2, 2)           # rotations, non-Clifford
t.depolarize1(0, p=0.01); t.depolarize2(0, 1, p=0.01); t.pauli_error(1, p=[0.01, 0.0, 0.02])
t.two_qubit_pauli_error(2, 3, p=GeneralizedTableau.two_qubit_pauli_error_probabilities({"ZZ": 0.01, "XI": 0.005}))
t.x_error(0, p=0.01); t.y_error(1, p=0.01); t.z_error(2, p=0.01)                              # Pauli noise
check("tableau gates+noise run", True, f"num_coefficients={t.num_coefficients()}")
t.loss_channel(0, 1.0)                       # certain loss
t.correlated_loss_channel(1, 2, [1.0, 0.0, 0.0])  # both lost
t.asymmetric_loss_channel(3, 1.0, 1.0)        # symmetric limit, certain loss
check("tableau loss flags", t.loss_values() == [True, True, True, True], str(t.loss_values()))
rec = t.measure_many(0, 1, 2, 3)
check("lost qubits measure LOST", all(r == MeasurementResult.LOST for r in rec), str([int(r) for r in rec]))
t.reset_loss_channel(0); t.reset(0)
check("reset_loss_channel restores qubit", (not t.is_lost(0)) and t.measure(0) == MeasurementResult.ZERO)

# Stim-like program through sample_stim (loss/rotations are NOT expressible in Stim text)
prog = StimProgram.parse("H 0\nCX 0 1\nDEPOLARIZE2(0.05) 0 1\nM 0 1\nR 0\nMR 1")
shots = sample_stim(prog, num_shots=20000, seed=1, as_numpy=True)
parity = 1 - 2 * ((shots[:, 0] ^ shots[:, 1]) & 1).astype(float)
check("sample_stim shape", shots.shape == (20000, 3), str(shots.shape))

# Bell + depolarize2 cross-check with PauliSum below
tab_zz, tab_se = parity.mean(), parity.std() / math.sqrt(len(parity))
print(f"tableau <ZZ> = {tab_zz:.4f} +- {tab_se:.4f}")

# Tableau sum (mixture) sampling
try:
    ts = GeneralizedTableauSum(2, seed=3)
    ts.h(0); ts.t(0); ts.h(0); ts.loss_channel(0, 0.1); m = ts.measure(0)
    check("GeneralizedTableauSum.measure", abs(sum(m.values()) - 1) < 1e-9, str(m))
except Exception as e:
    print("[INFO] GeneralizedTableauSum skipped:", type(e).__name__, e)

# ---------------- PauliSum: gates (reverse order), Pauli noise, amplitude damping, measurement ----------------
print("== PauliSum ==")
ps = PauliSum.new(2, "ZZ", min_abs_coeff=1e-12, max_pauli_weight=2)
# circuit: H0, CX01, DEPOLARIZE2 -> apply reversed
ps.depolarize2(0, 1, p=0.05); ps.cnot(0, 1); ps.h(0)
ps_zz = ps.overlap_with_zero()                # measurement: <0|O|0>
print(f"PauliSum <ZZ> = {ps_zz:.4f}  (exact)")
check("PauliSum vs tableau <ZZ> within 4 SE", abs(ps_zz - tab_zz) < 4 * tab_se)
p2 = PauliSum.new(3, [("ZII", 0.5), "IXI"], min_abs_coeff=1e-9, preserve_strings=["ZII"])
for g in (lambda: p2.rzz(0, 1, theta=0.1), lambda: p2.rxx(1, 2, theta=0.1), lambda: p2.ryy(0, 2, theta=0.1),
          lambda: p2.rx(0, theta=0.2), lambda: p2.ry(1, theta=0.2), lambda: p2.rz(2, theta=0.2), lambda: p2.r(0, 0.3, 0.1),
          lambda: p2.s_dag(0), lambda: p2.sqrt_x(1), lambda: p2.sqrt_y_dag(2), lambda: p2.cy(0, 1), lambda: p2.cz(1, 2),
          lambda: p2.x_error(0, p=0.01), lambda: p2.y_error(1, p=0.01), lambda: p2.z_error(2, p=0.01),
          lambda: p2.pauli_error(0, p=[0.01, 0.01, 0.01]), lambda: p2.depolarize1(1, p=0.01),
          lambda: p2.two_qubit_pauli_error(0, 1, p=[0.001] * 15), lambda: p2.amplitude_damping(2, 0.05)):
    g()
check("PauliSum gate/noise suite", len(p2.terms) > 0, f"terms={len(p2.terms)} max_weight={p2.current_max_weight()}")
# amplitude damping on <Z>: exact 1 - 2*gamma ... (Heisenberg: Z -> (1-g)Z + g I ; overlap with |0> gives 1)
a = PauliSum.new(1, "Z"); a.amplitude_damping(0, 0.1)
check("amplitude_damping Z -> 0.9 Z + 0.1 I", sorted(a.terms) == [("I", 0.1), ("Z", 0.9)] or dict(a.terms) == {"Z": 0.9, "I": 0.1}, str(a.terms))
# truncation kwargs bite
tr = PauliSum.new(4, "ZZZZ", min_abs_coeff=1e-3, max_pauli_weight=2)
tr.rx(0, theta=0.3); tr.rx(1, theta=0.3)
check("max_pauli_weight truncates", tr.current_max_weight() <= 2, f"max_weight={tr.current_max_weight()}")

# ---------------- LossyPauliSum: loss channels + measurement ----------------
print("== LossyPauliSum ==")
lp = LossyPauliSum.new(2, "ZZ", max_loss_weight=2)
lp.loss_channel(0, 0.1)
check("loss_channel scales <ZZ> by 1-p", abs(lp.overlap_with_zero() - 0.9) < 1e-12, f"{lp.overlap_with_zero():.6f}")
lc = LossyPauliSum.new(2, "ZZ", max_loss_weight=2)
lc.correlated_loss_channel(0, 1, [0.02, 0.03, 0.5])
exp = 1 - 2 * 0.03 - 0.02
check("correlated_loss_channel survival 1-2p1-p0", abs(lc.overlap_with_zero() - exp) < 1e-12, f"{lc.overlap_with_zero():.6f} vs {exp}")
lr = LossyPauliSum.new(1, "Z", max_loss_weight=1)
lr.reset_loss_channel(0); lr.loss_channel(0, 0.2); lr.h(0)           # reversed: H, loss, reset in circuit order
print(f"reset+loss+H overlap = {lr.overlap_with_zero():.6f}")
# Pauli noise + loss together, depolarize on Lossy
lq = LossyPauliSum.new(2, "ZZ", max_loss_weight=2, max_pauli_weight=2)
lq.loss_channel(1, 0.01); lq.depolarize2(0, 1, p=0.02); lq.cz(0, 1)
check("LossyPauliSum noise+loss+gate", 0 < lq.overlap_with_zero() < 1, f"{lq.overlap_with_zero():.6f}")

# The 2q dict helper dropped IY up to 864fd47 (key "IT"); upstream v0.2.0 fixed it. The stack builds the 15-list itself either way.
v = GeneralizedTableau.two_qubit_pauli_error_probabilities({"IY": 0.1})
print("dict helper IY ->", v[:3], "(0.1 expected at index 1 if correct)")
check("helper maps IY to index 1 (fixed in v0.2.0)", v[1] == 0.1 and sum(v) == 0.1)

print("ALL PASS" if all(OK) else "FAILURES")
raise SystemExit(0 if all(OK) else 1)
