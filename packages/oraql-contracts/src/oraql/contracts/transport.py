# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The motional quanta a move adds (the one definition of it): a harmonic trap carried over a distance d in a time T with the
sine-acceleration profile L3 gives every move, a(t) = (2 pi d / T^2) sin(2 pi t / T) (`oraql.native.noise.move_duration`).

An atom in a harmonic trap of angular frequency w that is carried along x0(t) feels, in the trap's frame, the force -m a(t). It
ends displaced in phase space by A = int_0^T a(t) e^{i w t} dt, and gains

    dn = m |A|^2 / (2 hbar w)

quanta whatever its initial state (a forced oscillator: the displacement adds a coherent amplitude, so the mean quanta add).
For the sine profile, with W = 2 pi / T, the integral is closed: |A| = a0 W |e^{i w T} - 1| / |w^2 - W^2| with a0 = 2 pi d / T^2,
and |e^{i w T} - 1| = 2 |sin(w T / 2)|. A move slow against the trap period (w T >> 2 pi) adds little; one at the trap period,
much more.

The producer (L2, `oraql.pulse.twirl`) puts the trap frequency and the atom's mass in the record's move entry (`transport`,
CalibrationRecord 0.5); every consumer reads this module, so they count the same quanta. A record before 0.8 also has `heating_kappa`, a
constant Z error per quantum (`heating_pz`); since 0.8 the quanta dephase the atom through its trap's light shift instead
(`oraql.contracts.idle.heat_variance`). Approximations: a harmonic trap (the move's
displacement in the trap frame is nanometres against a micrometre waist), motion along the move only, and the moving tweezer as
stiff as the static one (L1 `trap_freq_radial_khz`).

The quanta also feed forward: an atom carries them until a reset recools it, and a CZ adds the record's cz `heating` slope
(CalibrationRecord 0.6, L2 `oraql.pulse.twirl.cz_heating`) times each atom's quanta, the second atom's through the mirrored Pauli
order (`cz_heating_pauli2`): the wider Doppler shift, and since CalibrationRecord 0.7 the wider spread of the pair distance. L3 counts them (`oraql.native.feasibility.walk_quanta`) and writes them on the CZ (`added_quanta`).
"""
from __future__ import annotations

import math

HBAR = 1.054571817e-34      # J s
AMU = 1.66053906660e-27     # kg


def added_quanta(distance_um: float, duration_us: float, trap_freq_khz: float, mass_amu: float) -> float:
    """Mean motional quanta a move over `distance_um` in `duration_us` (sine-acceleration profile) adds in a harmonic trap of
    `trap_freq_khz` (radial frequency, not angular) for an atom of `mass_amu`. 0 for a move of no length or no duration."""
    if distance_um <= 0 or duration_us <= 0:
        return 0.0
    d, t = distance_um * 1e-6, duration_us * 1e-6
    w, W = 2 * math.pi * trap_freq_khz * 1e3, 2 * math.pi / t
    a0 = 2 * math.pi * d / t ** 2
    cycles = trap_freq_khz * 1e3 * t                     # w T / (2 pi), reduced to [0, 1) so the sine sees a small argument
    half = math.sin(math.pi * (cycles - math.floor(cycles)))
    if abs(w - W) < 1e-9 * w:                            # resonance: the limit of the closed form, |A| = a0 T / 2
        amp = a0 * t / 2
    else:
        amp = a0 * W * 2 * abs(half) / abs(w * w - W * W)
    return mass_amu * AMU * amp * amp / (2 * HBAR * w)


def heating_pz(distance_um: float, duration_us: float, transport: dict | None) -> float:
    """Z error of a move from its added quanta in a record before schema 0.8: `transport` is a record move entry's `transport` block
    (trap_freq_khz, atom_mass_amu, heating_kappa). 0 without `heating_kappa` (schema 0.8) or for None (an older record still)."""
    if not transport or "heating_kappa" not in transport:
        return 0.0
    return transport["heating_kappa"] * added_quanta(distance_um, duration_us, transport["trap_freq_khz"], transport["atom_mass_amu"])


_P = "IXYZ"
_ORDER = [_P[i // 4] + _P[i % 4] for i in range(1, 16)]          # the record's pauli2 order, IX IY IZ XI ... ZZ
MIRROR = [_ORDER.index(name[::-1]) for name in _ORDER]          # entry k of the mirrored channel (the qubits exchanged)


HEATING_PARTS = ("pauli2_per_quantum", "position_pauli2_per_quantum")    # the record's cz `heating` slopes: Doppler (0.6), position (0.7)


def cz_heating_pauli2(heating: dict | None, quanta_a: float, quanta_b: float, parts: tuple = HEATING_PARTS) -> list:
    """What a CZ's pauli2 channel gains when its first target carries `quanta_a` added quanta and its second `quanta_b`: the
    record's cz `heating` slopes (CalibrationRecord 0.6, the wider Doppler shift; 0.7, the wider spread of the pair distance)
    for the first, their mirror for the second, linear in each. `parts`: which slopes (default both; a record without one adds
    nothing for it). None (an older record) adds nothing."""
    if not heating or not (quanta_a or quanta_b):
        return [0.0] * 15
    s = [sum(heating[p][k] for p in parts if p in heating) for k in range(15)]
    return [quanta_a * s[k] + quanta_b * s[MIRROR[k]] for k in range(15)]
