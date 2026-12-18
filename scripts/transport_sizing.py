# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Transport heating, sized before modelling it (docs/gaps.md, "Transport physics"): the motional quanta a move adds, from the
acceleration profile L3 gives it, and what they would add to the next CZ through the atom's temperature.

Run: python -m scripts.transport_sizing           Writes design/transport_sizing.json (about 2 minutes: two records per profile).

A move with `move_timing="distance"` carries the trap along x0(t) with a sine acceleration a(t) = (2 pi d / T^2) sin(2 pi t / T),
T from `oraql.native.noise.move_duration` (L1's move_max_accel_um_us2 and move_min_duration_us). An atom at rest in a harmonic
trap of angular frequency w ends with energy (m / 2) |A|^2, A = int_0^T a(t) e^{i w t} dt (the forced oscillator; the quantum
mean is the same), so it gains dn = m |A|^2 / (2 hbar w) quanta (`oraql.contracts.transport`, the closed form the stack charges since 2026-11-14). The
rows cover 20, 50 and 100 kHz and L1's `trap_freq_radial_khz` (Rb 104.2 kHz, from the cited radial n of 1 to 2 at 10 uK; Cs
60.9 kHz, cited), which the stack assumes for the moving tweezer too; an AOD trap lowered for transport can be far shallower.

What the quanta would do to the next CZ: L2's CZ Pauli error at atom_temperature_uk and 10% above it gives its slope per uK, and
dn quanta raise the temperature by about dn hbar w / k_B. This reads coherent motion as heat, an order-of-magnitude estimate.
"""
from __future__ import annotations

import json
import math
import warnings

from oraql.contracts import transport as TP
from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

HBAR, KB = 1.054571817e-34, 1.380649e-23
PROFILES = ("rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024")
DISTANCES_UM = (2.0, 10.0, 15.0, 20.0, 40.0)
TRAP_KHZ = (20, 50, 100)


def cz_pauli(params: ph.Params) -> float:
    rec, _ = T.build_record(params=params, generated_at="transport_sizing")
    return float(sum(NZ.primitives(rec)["cz"]["pauli2"]["p"]))


def profile(name: str) -> dict:
    p = ph.load(name)
    g = p.get
    t_uk = g("atom_temperature_uk")
    base = cz_pauli(p)
    slope = (cz_pauli(p.replace(atom_temperature_uk=1.1 * t_uk)) - base) / (0.1 * t_uk)
    rows = []
    for d in DISTANCES_UM:
        t_us = NZ.move_duration(d, g("move_max_accel_um_us2"), g("move_min_duration_us"))
        for f in (*TRAP_KHZ, g("trap_freq_radial_khz")):
            dn = TP.added_quanta(d, t_us, f, g("atom_mass_amu"))
            uk = dn * HBAR * 2 * math.pi * f * 1e3 / KB * 1e6
            rows.append(dict(distance_um=d, duration_us=float(f"{t_us:.4g}"), trap_khz=f, added_quanta=float(f"{dn:.3g}"),
                             added_uk=float(f"{uk:.3g}"), next_cz_pauli_added=float(f"{uk * slope:.3g}")))
    return dict(atom_temperature_uk=t_uk, l1_trap_freq_khz=g("trap_freq_radial_khz"), assumed_move_heating_quanta=g("move_heating_quanta"),
                cz_pauli=float(f"{base:.4g}"),
                cz_pauli_per_uk=float(f"{slope:.4g}"), rows=rows)


def main():
    warnings.simplefilter("ignore")
    out = dict(note=__doc__.split("\n\n")[0], profiles={n: profile(n) for n in PROFILES})
    (DESIGN / "transport_sizing.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, r in out["profiles"].items():
        worst = {f: max(x["next_cz_pauli_added"] for x in r["rows"] if x["trap_khz"] == f) for f in (*TRAP_KHZ, r["l1_trap_freq_khz"])}
        print(f"{n}: CZ Pauli {r['cz_pauli']:.3g}; largest addition to the next CZ per trap frequency {worst}")


if __name__ == "__main__":
    main()
