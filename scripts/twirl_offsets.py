# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Is the twirled CZ good enough for calibration studies? validate_model at systematic control errors (no PPVM needed).

A miscalibrated CZ (`oraql.pulse.twirl.Miscalibrated`) is a coherent error. The record twirls it to a Pauli channel, so
repeated errors add in probability where the real gate adds amplitudes. This runs `oraql.lab.validate.validate_model`
(exact twirled against exact Lindblad logical error, postselection decoder) on the [[4,2,2]] memory for Rabi frequency
and phase-jump errors at 1, 2 and 4 rounds. Writes design/twirl_offsets.json.

Run: python -m scripts.twirl_offsets
"""
from __future__ import annotations

import json

from oraql.lab.validate import validate_model
from oraql.paths import DESIGN

OFFSETS = ({}, {"omega_rel": 0.02}, {"omega_rel": 0.05}, {"phase_rad": 0.05}, {"phase_rad": 0.15})
ROUNDS = (1, 2, 4)


def main():
    rows = []
    for params in OFFSETS:
        for rounds in ROUNDS:
            r = validate_model({"code": "css_4_2_2", "rounds": rounds, "pulse": "time_optimal_two_pulse", "params": params})
            rows.append(dict(params=params, rounds=rounds, twirled=r["twirled"]["logical_error"],
                             lindblad=r["lindblad"]["logical_error"], ratio=r["lindblad"]["logical_error"] / r["twirled"]["logical_error"],
                             verdict=r["verdict"]))
            print(f"{json.dumps(params):24s} rounds {rounds}: lindblad/twirled {rows[-1]['ratio']:.3f} ({r['verdict']})")
    (DESIGN / "twirl_offsets.json").write_text(json.dumps({"code": "css_4_2_2", "pulse": "time_optimal_two_pulse",
                                                           "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
