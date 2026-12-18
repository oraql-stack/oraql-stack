# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Worked 4-atom example of 04_native_gates_movement.md, section 8 (used by native_demo and native_schedule)."""

# Op list in program order; the scheduler is ASAP per atom.
# Geometry (um): atoms start in zone E1 on the row y=0 at x = 0, 14, 30, 44.
OPS = [
    ("global_r", [0, 1, 2, 3]),   # 0  pi/2 on every atom
    ("rx", [0]),                  # 1  local pi/2 on atom 0, no Rydberg pulse active in E1
    ("move", [1]),                # 2  group A: atom 1 from x=14 to x=2   (shift -12 um)
    ("move", [3]),                # 3  group A: atom 3 from x=44 to x=32  (shift -12 um)
    ("cz", [0, 1]),               # 4  group B, zone E1
    ("cz", [2, 3]),               # 5  group B, zone E1
    ("move", [1]),                # 6  group C: atom 1 from (2,0) to (14,30)
    ("move", [2]),                # 7  group C: atom 2 from (30,0) to (16,30)
    ("cz", [1, 2]),               # 8  zone E2 at y=30, atoms 0 and 3 stay in the dark zone E1
    ("rx", [0, 3]),               # 9  local pi/2 in E1, runs in parallel with the cz of op 8
    ("measure", [0, 1, 2, 3]),    # 10 imaging of all four atoms
]
MOVE_VEC = {2: (-12.0, 0.0), 3: (-12.0, 0.0), 6: (12.0, 30.0), 7: (-14.0, 30.0)}
ZONE = {0: "E1", 1: "E1", 4: "E1", 5: "E1", 8: "E2", 9: "E1"}
# ops in one parallel group start together; AOD moves of one group share one pass.
GROUPS = {2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 7: 2}
# zone exclusivity: in one zone a Rydberg pulse (cz) and a Raman rotation never overlap, because the
# zone-wide Rydberg beam would hit the addressed atoms. {op: [ops it must follow]}; empty in this example,
# E1 has no cz while ops 1 and 9 run and E2 holds only the cz.
AFTER = {}
