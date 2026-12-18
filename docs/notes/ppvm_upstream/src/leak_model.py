"""Section 3 `track` noise numbers (Rb-87, time-optimal CZ) and native circuits.

Single source of truth for the parameters used by both the per-shot reference
(src/leak_ref.py) and the density-matrix reference (src/leak_dm.py).

Conventions
  * Cell order of the joint CZ table: qk ql kq kk kl lq lk ll, first letter =
    state of atom a, second = state of atom b (q qubit, k leaked, l lost).
    The table is symmetric under a<->b. Marginal leak of an atom
    kq+kk+kl = 4.47e-4 and marginal gone (leak+loss) = 1.26e-3, as in the brief.
  * Two-qubit Pauli list order IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ,
    first letter acts on atom a. The brief gives ZI=IZ=3.25e-4, ZZ=4.68e-4 and
    a total of 1.56e-3. ASSUMPTION: the remaining 1.56e-3-1.1175e-3 is spread
    uniformly over the other 12 entries.
  * No single-qubit Pauli error is given in the brief, so none is used.
  * `scale` multiplies every leak and loss probability (joint cells, p_out_alone,
    Raman leak, readout loss). Pauli and readout-flip probabilities are not scaled.
  * Z-product observable: each atom contributes s=+1/-1 for a read 0/1 and s=0
    for a LOST outcome, so <prod_S s_i> is well defined with loss.
"""
from dataclasses import dataclass, field
import itertools
import numpy as np

CELLS = ("qk", "ql", "kq", "kk", "kl", "lq", "lk", "ll")
JOINT_CELLS = (3.67e-4, 7.35e-4, 3.67e-4, 1.8e-7, 7.97e-5, 7.35e-4, 7.97e-5, 1.0e-7)
P_OUT_ALONE = (5.46e-4, 9.07e-4)          # [leaked, lost] for an atom whose partner is gone
PAULI2_NAMES = ("IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ").split()


def pauli2_default():
    p = {n: 0.0 for n in PAULI2_NAMES}
    p["ZI"] = p["IZ"] = 3.25e-4
    p["ZZ"] = 4.68e-4
    rest = 1.56e-3 - (2 * 3.25e-4 + 4.68e-4)
    others = [n for n in PAULI2_NAMES if n not in ("ZI", "IZ", "ZZ")]
    for n in others:
        p[n] = rest / len(others)
    return np.array([p[n] for n in PAULI2_NAMES])


@dataclass
class TrackParams:
    scale: float = 1.0
    leak1: float = 1.5e-4          # Raman single-qubit gate leak
    p_one: float = 2.0 / 3.0       # leak_reads_one
    readout_flip: float = 8.5e-4
    readout_loss: float = 1.0e-3
    cells: tuple = JOINT_CELLS
    alone: tuple = P_OUT_ALONE
    pauli2: np.ndarray = field(default_factory=pauli2_default)

    # scaled views
    def s_leak1(self): return self.leak1 * self.scale
    def s_rloss(self): return self.readout_loss * self.scale
    def s_cells(self):
        c = np.array(self.cells) * self.scale
        assert c.sum() < 1
        return c
    def s_alone(self):
        a = np.array(self.alone) * self.scale
        assert a.sum() < 1
        return a


# ---- native circuits: ops are ("H",q) ("CZ",a,b) ("RESET",q); final Z readout of all atoms
def ghz_chain(n):
    """GHZ on a chain, CX(i,i+1) = H(i+1) CZ(i,i+1) H(i+1). Final readout of all atoms."""
    ops = [("H", 0)]
    for i in range(n - 1):
        ops += [("H", i + 1), ("CZ", i, i + 1), ("H", i + 1)]
    return n, ops


def reset_case():
    """3 atoms: GHZ3, repump-reset atom 1 (ancilla-style reuse), then CX(0,1) and CX(1,2) again."""
    n, ops = ghz_chain(3)
    ops += [("RESET", 1)]
    for i in range(2):
        ops += [("H", i + 1), ("CZ", i, i + 1), ("H", i + 1)]
    return 3, ops


def subsets(n):
    return [s for r in range(1, n + 1) for s in itertools.combinations(range(n), r)]
