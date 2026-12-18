# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""A one-qubit pulse entry of a CalibrationRecord at another rotation angle (the one definition of it).

A record's `rx`, `ry`, `r` and `global_r` entries are each one pulse of angle `angle_rad` (pi/2; absent in records before
schema 0.3, which mean pi/2). A rotation by theta is the same drive, at the same Rabi frequency, for |theta| / angle_rad as
long; its errors (Raman scattering, dephasing, decay, all at constant rates over the pulse) accumulate over that time, so
its duration and every probability of the entry scale by the same factor. L2 writes the entry and checks the rule against
the exact pulse (tests/test_pulse_angle.py); L3 (`oraql.native.noise`, `oraql.native.compile`) and `oraql.lab.full_dm` read
it. Bug-fix plan 2026-11, item 10: L3 had given a pi rotation the pi/2 pulse's duration and error.
"""
from __future__ import annotations

import math

PULSES = ("rx", "ry", "r", "global_r")
DEFAULT_ANGLE = math.pi / 2


def angle_factor(entry: dict, theta: float) -> float:
    """|theta| over the angle the entry is for: how much longer the rotation lasts than the entry's pulse."""
    return abs(theta) / entry.get("angle_rad", DEFAULT_ANGLE)


def at_angle(entry: dict, theta: float) -> dict:
    """The entry for a rotation by `theta`: `duration_us`, `pauli1`, `p_loss` and `p_leak` times `angle_factor`. Raises
    ValueError when a scaled probability would exceed 1 (the rule is first order in the pulse's error)."""
    f = angle_factor(entry, theta)
    out = dict(entry, duration_us=entry["duration_us"] * f, angle_rad=abs(theta),
               pauli1={k: v * f for k, v in entry["pauli1"].items()}, p_loss=[v * f for v in entry["p_loss"]])
    if "p_leak" in entry:
        out["p_leak"] = [v * f for v in entry["p_leak"]]
    if sum(out["pauli1"].values()) > 1 or max(out["p_loss"]) > 1:
        raise ValueError(f"{entry['primitive']}({theta:g}): the scaled channel is not a probability (factor {f:g}); a rotation "
                         "that long is outside the record's first-order rule")
    return out
