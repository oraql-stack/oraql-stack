# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: 0BSD
"""Write pulses/two_pulse_pulser.json: a CZ as a Pulser sequence (JSON abstract representation), the format a lab's
pulse-design tools can export. Here it is the time-optimal two-pulse gate on Pulser's 1 ns grid."""
import math
import pathlib

from pulser import Pulse, Register, Sequence
from pulser.devices import MockDevice
from pulser.waveforms import ConstantWaveform

OMEGA = 2 * math.pi * 4.6                       # rad/us, the Rabi frequency of the rb87_evered2023 profile
T_NS = round(4.29266 / OMEGA * 1e3)             # each pulse, rounded to whole ns
DELTA = -0.377373 * OMEGA
PHASE_JUMP = 3.90251

seq = Sequence(Register.from_coordinates([(0, 0), (2, 0)], prefix="q"), MockDevice)
seq.declare_channel("ryd", "rydberg_global")
seq.add(Pulse(ConstantWaveform(T_NS, OMEGA), ConstantWaveform(T_NS, DELTA), 0.0), "ryd")
seq.add(Pulse(ConstantWaveform(T_NS, OMEGA), ConstantWaveform(T_NS, DELTA), PHASE_JUMP), "ryd")
out = pathlib.Path(__file__).parent / "pulses" / "two_pulse_pulser.json"
out.write_text(seq.to_abstract_repr() + "\n")
print(f"wrote {out}")
