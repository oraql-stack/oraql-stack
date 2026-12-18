# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Rewrite rules from Stim gates to the native set (05 spec, section 5). Each rule has the id that goes into
`LoweredOp.rule`. Sequences are in time order; `rz` is a frame change. Checked as matrices by
scripts/check_transpile_rules.py.
"""
from __future__ import annotations

import math

HALF = math.pi / 2


def _h(q):
    return [("rz", [q], [math.pi]), ("ry", [q], [HALF])]


# Stim name -> (rule id, function of one target group -> [(native name, atoms, params)])
RULES = {
    "H": ("h_to_rz_ry", lambda t: _h(t[0])),
    "X": ("x_to_rx", lambda t: [("rx", [t[0]], [math.pi])]),
    "Y": ("y_to_ry", lambda t: [("ry", [t[0]], [math.pi])]),
    "Z": ("z_to_rz", lambda t: [("rz", [t[0]], [math.pi])]),
    "S": ("s_to_rz", lambda t: [("rz", [t[0]], [HALF])]),
    "CZ": ("cz", lambda t: [("cz", [t[0], t[1]], None)]),
    # CX(c, t) = Ry(pi/2)_t CZ Ry(-pi/2)_t: one CZ and two local pulses, no frame change (the GHZ form of 07)
    "CX": ("cx_to_ry_cz_ry", lambda t: [("ry", [t[1]], [-HALF]), ("cz", [t[0], t[1]], None), ("ry", [t[1]], [HALF])]),
    # CY(c, t) = S_t CX S_dag_t: the CX rule between two frame changes on the target
    "CY": ("cy_to_rz_ry_cz_ry_rz", lambda t: [("rz", [t[1]], [-HALF]), ("ry", [t[1]], [-HALF]), ("cz", [t[0], t[1]], None),
                                               ("ry", [t[1]], [HALF]), ("rz", [t[1]], [HALF])]),
    "S_DAG": ("s_dag_to_rz", lambda t: [("rz", [t[0]], [-HALF])]),
    # T is not in Stim; a ProgramDocument may still name it (05 section 1). A frame change, exact, but not Clifford
    "T": ("t_to_rz", lambda t: [("rz", [t[0]], [math.pi / 4])]),
    "T_DAG": ("t_dag_to_rz", lambda t: [("rz", [t[0]], [-math.pi / 4])]),
    "R": ("reset", lambda t: [("reset", [t[0]], None)]),
    "RX": ("rx_to_reset_ry", lambda t: [("reset", [t[0]], None), ("ry", [t[0]], [HALF])]),
    "M": ("measure", lambda t: [("measure", [t[0]], None)]),
    # Ry(-pi/2) maps X to Z, so a Z measurement afterwards reads X; Ry(pi/2) after it leaves the X eigenstate that
    # Stim's MX leaves. The compiler drops that restore when the qubit is reset next or never used again (RESTORE_ELIDED).
    "MX": ("mx_to_ry_measure_ry", lambda t: [("ry", [t[0]], [-HALF]), ("measure", [t[0]], None), ("ry", [t[0]], [HALF])]),
}
ARITY = {"CZ": 2, "CX": 2, "CY": 2}
RESTORE_ELIDED = {"MX": "mx_to_ry_measure"}      # rule id when the trailing frame restore is dropped
RESETS = {"R", "RX"}
NON_CLIFFORD = {"T", "T_DAG"}                     # compile_program flags them (L4-NON-CLIFFORD)


def unitary(name: str, params):
    """2x2 matrix of a one-qubit native rotation, or the 4x4 CZ (for the matrix checks)."""
    import numpy as np
    I2 = np.eye(2)
    P = {"rx": np.array([[0, 1], [1, 0]], complex), "ry": np.array([[0, -1j], [1j, 0]]),
         "rz": np.diag([1, -1]).astype(complex)}
    if name == "cz":
        return np.diag([1, 1, 1, -1]).astype(complex)
    th = params[0]
    return math.cos(th / 2) * I2 - 1j * math.sin(th / 2) * P[name]
