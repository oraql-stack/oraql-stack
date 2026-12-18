# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: 0BSD
"""A CZ pulse family of this project: the time-optimal two-pulse gate with its detuning scaled.

Referenced from a sweep as "my_research.pulses:ScaledDetuningCZ" with pulse_params={"detuning_scale": ...}. A scale of
1 is oraql's built-in time-optimal gate; other values show how sensitive the code is to a mis-set detuning.
"""
from oraql.pulse.twirl import TIME_OPTIMAL_TWO_PULSE, CZProtocol


class ScaledDetuningCZ(CZProtocol):
    def __init__(self, detuning_scale: float = 1.0):
        self.detuning_scale = detuning_scale
        self.name = f"time_optimal_detuning_x{detuning_scale:g}"

    def segments(self, omega_rad_us: float):
        return [(t, om, phi, self.detuning_scale * delta) for t, om, phi, delta in TIME_OPTIMAL_TWO_PULSE.segments(omega_rad_us)]
