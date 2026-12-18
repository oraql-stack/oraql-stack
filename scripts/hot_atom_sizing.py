# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""What a hot atom pays beyond the cold CZ, sized against what the stack charges (docs/gaps.md, "Heating fed forward"): since
2026-11-15 the CZ takes the quanta an atom's moves added through its wider Doppler shift, and since 2026-11-16 through its
wider spread of the pair distance as well (the record's cz `heating` and `position_spread`). The trap light shift is not
modelled. This script sizes the three per profile at 0, 1, 2 and 5 added quanta on both atoms.

Run: python -m scripts.hot_atom_sizing            Writes design/hot_atom_sizing.json (a few minutes: CZ records at shifted spacings).

1. Position spread and the interaction. Each atom's position along the pair has L1's cold spread position_sigma_um and, per
   added quantum, 2 x0^2 move_pair_share more variance, x0 = sqrt(hbar / (2 m w)) (`physical.position_sigma_pair_um`); the
   pair's distance spreads by the quadrature sum, quasi-static over a gate. The CZ's Pauli error averaged over that spread by a
   three-node Gauss-Hermite rule, less the error at the gate spacing, is what the spread costs (`cz_error_from_spread`); the
   record charges its cold entry (averaged at the cold spread) plus its position slope per quantum (`spread_charge`).
2. The Doppler charge: the record's Doppler slope times the quanta on both atoms (`doppler_charge`).
3. The trap's differential light shift. A hotter atom sees, on average, less of the trap light, and the spread of that shift over
   the thermal distribution dephases a free wait (Kuhr et al., PRA 72, 023406 (2005)): T2* proportional to 1/T. L1 has no trap
   wavelength, so the bound takes all of L1's t2star_ground_us as this thermal dephasing (an upper bound: on Cs it is cited as
   magnetic) and every added quantum as heat on all axes, T -> T + dn h f / k_B, at the longest wait the stack leaves unechoed (the
   record's echo crossover). Echoed waits refocus it: the shift is static over one shot.
Beam intensity over the spread is not sized: L1 has no Rydberg beam waist (Evered et al. use top-hat beams).
"""
from __future__ import annotations

import json
import math
import warnings

from oraql.native import noise as NZ
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

H, KB = 6.62607015e-34, 1.380649e-23
PROFILES = ("rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024")
QUANTA = (0.0, 1.0, 2.0, 5.0)


def _pauli(params: ph.Params, spacing_um: float) -> float:
    return float(sum(T.cz_record(params=params, spacing_um=spacing_um)[0]["pauli2"]["p"]))


def profile(name: str) -> dict:
    p = ph.load(name)
    g = p.get
    r0 = g("gate_spacing_um")
    at_r0 = _pauli(p, r0)
    rec = T.build_record(params=p, generated_at="hot_atom_sizing")[0]
    cz = NZ.primitives(rec)["cz"]
    slope = sum(cz["heating"]["pauli2_per_quantum"])
    pos_slope = sum(cz["heating"]["position_pauli2_per_quantum"])
    record_cold = sum(cz["pauli2"]["p"])
    t_wait = rec["idle"]["echo"]["crossover_us"]
    t2s = g("t2star_ground_us")
    pz = lambda t2: (1 - math.exp(-(t_wait / t2) ** 2)) / 2
    rows = []
    for dn in QUANTA:
        sig_r = ph.pair_distance_sigma_um(p, (dn, dn))
        d = math.sqrt(3) * sig_r
        spread = 2 / 3 * at_r0 + (_pauli(p, r0 - d) + _pauli(p, r0 + d)) / 6 - at_r0
        t_eff = g("atom_temperature_uk") + dn * H * g("trap_freq_radial_khz") * 1e3 / KB * 1e6
        rows.append(dict(added_quanta=dn, position_sigma_um=ph.position_sigma_pair_um(p, dn), pair_distance_sigma_um=sig_r,
                         cz_error_from_spread=spread, spread_charge=record_cold - at_r0 + 2 * dn * pos_slope,
                         doppler_charge=2 * dn * slope,
                         light_shift_t2star_us=t2s * g("atom_temperature_uk") / t_eff,
                         unechoed_wait_extra_pz=pz(t2s * g("atom_temperature_uk") / t_eff) - pz(t2s)))
    return dict(trap_freq_khz=g("trap_freq_radial_khz"), x0_um=ph.zero_point_um(p), gate_spacing_um=r0, cz_pauli_at_gate_spacing=at_r0,
                cz_pauli_record=record_cold, doppler_slope_per_quantum=slope, position_slope_per_quantum=pos_slope,
                move_pair_share=g("move_pair_share"), longest_unechoed_wait_us=t_wait, t2star_ground_us=t2s,
                l1_position_sigma_um=g("position_sigma_um"), thermal_position_sigma_um=ph.thermal_position_sigma_um(p), rows=rows)


def main():
    warnings.filterwarnings("ignore")
    out = dict(note="scripts/hot_atom_sizing.py: what a hot atom's CZ pays from its position spread and Doppler shift, against what the record charges, and the trap light shift's bound (docstring); quanta on both atoms",
               profiles={n: profile(n) for n in PROFILES})
    (DESIGN / "hot_atom_sizing.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, r in out["profiles"].items():
        top = r["rows"][-1]
        print(f"{n}: at {top['added_quanta']:g} quanta, spread {top['cz_error_from_spread']:.2e} (charged {top['spread_charge']:.2e}; cold {r['rows'][0]['cz_error_from_spread']:.2e}), "
              f"Doppler charge {top['doppler_charge']:.2e}, light shift on a {r['longest_unechoed_wait_us']:.0f} us free wait "
              f"{top['unechoed_wait_extra_pz']:.2e}")


if __name__ == "__main__":
    main()
