# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Qubit and CZ counts for the L5 examples of 06_logical.md.

1. Repetition code, distance d, CZ-based syndrome extraction, built as a Stim circuit.
2. The PPVM msd example (5 blocks of 17 qubits), counted by running its build function on a recording stub.
"""
import ast, pathlib, collections
import stim

HERE = pathlib.Path(__file__).resolve().parent
REF = HERE / "ref" / "ppvm_msd_example.py"

def repetition_circuit(d: int, rounds: int, loss_free=True) -> stim.Circuit:
    """Z-basis repetition code. data qubits 0..d-1, ancillas d..2d-2. Parity check ZZ via H CZ CZ H."""
    c = stim.Circuit()
    data = list(range(d)); anc = list(range(d, 2 * d - 1))
    c.append("R", data + anc)
    for r in range(rounds):
        c.append("H", anc)
        for k, a in enumerate(anc):
            c.append("CZ", [data[k], a])
        for k, a in enumerate(anc):
            c.append("CZ", [data[k + 1], a])
        c.append("H", anc)
        c.append("M", anc)
        c.append("R", anc)
        for k in range(len(anc)):
            if r == 0:
                c.append("DETECTOR", [stim.target_rec(-(len(anc) - k))])
            else:
                c.append("DETECTOR", [stim.target_rec(-(len(anc) - k)), stim.target_rec(-(len(anc) - k) - len(anc))])
    c.append("M", data)
    for k in range(len(anc)):    # final detectors: last syndrome vs data parity
        c.append("DETECTOR", [stim.target_rec(-d + k), stim.target_rec(-d + k + 1), stim.target_rec(-d - len(anc) + k)])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-d)], 0)
    return c

def count(c: stim.Circuit):
    cnt = collections.Counter()
    def walk(circ, mult):
        for ins in circ:
            if isinstance(ins, stim.CircuitRepeatBlock):
                walk(ins.body_copy(), mult * ins.repeat_count)
            else:
                n = len(ins.targets_copy()) // (2 if ins.name in ("CZ", "CX") else 1)
                if ins.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "TICK"):
                    cnt[ins.name] += n * mult
    walk(c, 1)
    return cnt

class Rec:
    def __init__(self): self.ops = collections.Counter(); self.czs = []
    def __getattr__(self, name):
        def f(*a):
            self.ops[name] += 1
            if name == "cz": self.czs.append(tuple(a))
            return None
        return f

def msd_counts():
    src = REF.read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))
            and (isinstance(n, ast.FunctionDef) or getattr(n.targets[0], "id", "") == "QUBITS_PER_CODE_BLOCK")]
    ns = {"GeneralizedTableau": object, "MeasurementResult": object}
    exec(compile(ast.Module(keep, []), "msd", "exec"), ns)
    r = Rec(); ns["build_msd"](r)
    return r

if __name__ == "__main__":
    for d, rounds in [(3, 1), (3, 3), (5, 3)]:
        c = repetition_circuit(d, rounds)
        n = c.num_qubits; cnt = count(c)
        c.detector_error_model()      # raises if a detector is not deterministic
        print(f"d={d} rounds={rounds}: qubits={n} CZ={cnt['CZ']} H={cnt['H']} M={cnt['M']} detectors={c.num_detectors} "
              f"formula CZ=2(d-1)r={2*(d-1)*rounds}")
    for d in (3, 5):          # extension: rotated surface-code patch from Stim's generator, one round
        c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=1)
        cnt = count(c)
        # the generator uses CX; each CX is one native CZ plus two H on the target, so CZ = number of CX
        used = {t.value for ins in c.flattened() if ins.name in ('R','M','CX','H','RX','MX') for t in ins.targets_copy() if t.is_qubit_target}
        print(f"surface patch d={d}: qubits used={len(used)} CX={cnt['CX']} (formula 4d(d-1)={4*d*(d-1)}, qubits 2d^2-1={2*d*d-1})")
    # idle dephasing of a data qubit during one repetition-code round, using the native durations of 04
    import math
    t_round = 5 + 200 + 0.297 + 200 + 0.297 + 5 + 500 + 50
    print(f"round time estimate {t_round:.3f} us; data-qubit idle pz = {(1-math.exp(-t_round/1e6))/2:.3e} (T2 = 1e6 us)")
    r = msd_counts()
    print("msd example: ", dict(r.ops), "CZ total", len(r.czs), "qubits", max(max(p) for p in r.czs) + 1)
