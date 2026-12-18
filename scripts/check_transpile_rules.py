# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Numerical check (up to global phase) of the rewrite rules listed in 05_circuit.md."""
import numpy as np, sys
I2 = np.eye(2); X = np.array([[0,1],[1,0]],complex); Y = np.array([[0,-1j],[1j,0]]); Z = np.diag([1,-1]).astype(complex)
H = np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
def rx(t): return np.cos(t/2)*I2 - 1j*np.sin(t/2)*X
def ry(t): return np.cos(t/2)*I2 - 1j*np.sin(t/2)*Y
def rz(t): return np.cos(t/2)*I2 - 1j*np.sin(t/2)*Z
CZ = np.diag([1,1,1,-1]).astype(complex)
CX = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
def eq(A, B):
    k = np.argmax(abs(B)); ph = A.flat[k]/B.flat[k]
    return abs(abs(ph)-1) < 1e-9 and np.allclose(A, ph*B, atol=1e-9)
rules = {}
rules["h = ry(pi/2) after rz(pi)  [rz first]"] = eq(ry(np.pi/2) @ rz(np.pi), H)
rules["x = rx(pi)"] = eq(rx(np.pi), X); rules["y = ry(pi)"] = eq(ry(np.pi), Y); rules["z = rz(pi)"] = eq(rz(np.pi), Z)
rules["s = rz(pi/2)"] = eq(rz(np.pi/2), np.diag([1,1j]))
rules["t = rz(pi/4)"] = eq(rz(np.pi/4), np.diag([1,np.exp(1j*np.pi/4)]))
rules["cx = h(t) cz h(t)"] = eq(np.kron(I2,H) @ CZ @ np.kron(I2,H), CX)
SW = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]],complex)
CXr = np.kron(H,H) @ CX @ np.kron(H,H)      # cx with control and target exchanged
rules["swap = cx cx_rev cx"] = eq(CX @ CXr @ CX, SW)
th = 0.37
RZZ = np.diag(np.exp(-1j*th/2*np.array([1,-1,-1,1])))
rules["rzz(th) = cx rz(th)_t cx"] = eq(CX @ np.kron(I2, rz(th)) @ CX, RZZ)
rules["cy = sdg(t) cx s(t)"] = eq(np.kron(I2, np.diag([1,1j])) @ CX @ np.kron(I2, np.diag([1,-1j])), np.block([[I2, 0*I2],[0*I2, Y]]))
# the rule table the L3 compiler uses (oraql.native.transpile), checked gate by gate
from oraql.native import transpile as TR
def seq_matrix(stim_name):
    n = TR.ARITY.get(stim_name, 1); U = np.eye(2 ** n, dtype=complex)
    for name, atoms, prm in TR.RULES[stim_name][1](list(range(n))):
        g = TR.unitary(name, prm)
        if name != "cz" and n == 2:
            g = np.kron(g, I2) if atoms[0] == 0 else np.kron(I2, g)
        U = g @ U
    return U
S_ = np.diag([1, 1j])
CY_ = np.block([[I2, 0 * I2], [0 * I2, Y]])
T_ = np.diag([1, np.exp(1j * np.pi / 4)])
for g, target in (("H", H), ("X", X), ("Y", Y), ("Z", Z), ("S", S_), ("S_DAG", S_.conj().T), ("T", T_), ("T_DAG", T_.conj().T),
                  ("CX", CX), ("CY", CY_), ("CZ", CZ)):
    rules[f"{TR.RULES[g][0]}: {g}"] = eq(seq_matrix(g), target)
ry_m = TR.unitary("ry", [-np.pi / 2])
rules["mx_to_ry_measure: Ry(-pi/2) X Ry(pi/2) = Z"] = eq(ry_m @ X @ ry_m.conj().T, Z)
plus = TR.unitary("ry", [np.pi / 2]) @ np.array([1, 0])
rules["rx_to_reset_ry: Ry(pi/2)|0> = |+>"] = bool(np.allclose(plus, np.array([1, 1]) / np.sqrt(2)))
for k, v in rules.items(): print(("PASS " if v else "FAIL ") + k)
sys.exit(0 if all(rules.values()) else 1)
