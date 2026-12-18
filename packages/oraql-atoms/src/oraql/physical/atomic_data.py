# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Atomic data from ARC (survey row 15) for the Rydberg and intermediate states of every L1 profile.

`python -m oraql.physical.atomic_data` writes oraql/physical/data/atomic_data.json (package data, read by oraql.physical.profiles for `computed` entries)
and design/atomic_data.log (ARC value next to the cited value). ARC is only needed to regenerate the JSON.
Sign convention: ARC returns C6 with V(R) = -C6/R^6; we store C6 with V(R) = +C6/R^6 (repulsive > 0).
"""
from __future__ import annotations
import json
from importlib.resources import files

DATA = files("oraql.physical") / "data" / "atomic_data.json"

# state per profile: atom class, Rydberg (n, l, j, mj), intermediate (n, l, j), temperature
STATES = {
    "Rb87_53S": dict(atom="Rubidium87", ryd=(53, 0, 0.5, 0.5), inter=(6, 1, 1.5), T=300.0),
    "Cs133_69S": dict(atom="Caesium", ryd=(69, 0, 0.5, -0.5), inter=(7, 1, 0.5), T=300.0),
}

# cited value to compare with: (quantity, value, source)
CITED = {
    "Rb87_53S": {"c6_ghz_um6": (28.8, "arXiv:2304.05420 p.10, derived from V(2 um) = 450 MHz"),
                 "rydberg_lifetime_us": (88.0, "arXiv:2304.05420 Ext. Data Fig. 3a, measured T1 minus 1013 scattering"),
                 "rydberg_lifetime_rad_us": (170.0, "arXiv:2304.05420 Ext. Data Fig. 3a, rescaled to n=53"),
                 "intermediate_lifetime_ns": (110.0, "arXiv:2304.05420 Ext. Data Fig. 3a, value used in simulation")},
    "Cs133_69S": {"c6_ghz_um6": (10.3e-3 * 6 ** 6, "arXiv:2408.08288 p.5, derived from V = 10.3 MHz at 6 um")},
}


def compute() -> dict:
    import arc
    from arc import PairStateInteractions
    out = {"arc_version": arc.__version__, "states": {}}
    for key, s in STATES.items():
        atom = getattr(arc, s["atom"])()
        n, l, j, mj = s["ryd"]
        ni, li, ji = s["inter"]
        c6 = PairStateInteractions(atom, n, l, j, n, l, j, mj, mj).getC6perturbatively(0, 0, 5, 25e9)
        d = {
            "c6_ghz_um6": {"value": -float(c6), "method": f"ARC {arc.__version__} PairStateInteractions({s['atom']},{n},{l},{j},{n},{l},{j},{mj},{mj}).getC6perturbatively(0,0,5,25e9), sign flipped to V=+C6/r^6"},
            "rydberg_lifetime_us": {"value": atom.getStateLifetime(n, l, j, temperature=s["T"], includeLevelsUpTo=n + 30) * 1e6,
                                    "method": f"ARC {arc.__version__} {s['atom']}.getStateLifetime({n},{l},{j},temperature={s['T']:g},includeLevelsUpTo={n + 30})"},
            "rydberg_lifetime_rad_us": {"value": atom.getStateLifetime(n, l, j, temperature=0) * 1e6,
                                        "method": f"ARC {arc.__version__} {s['atom']}.getStateLifetime({n},{l},{j},temperature=0)"},
            "intermediate_lifetime_ns": {"value": atom.getStateLifetime(ni, li, ji) * 1e9,
                                         "method": f"ARC {arc.__version__} {s['atom']}.getStateLifetime({ni},{li},{ji})"},
        }
        out["states"][key] = d
    out["pulser"] = pulser_c6(arc)
    return out


def pulser_c6(arc) -> list[dict]:
    """Pulser device C6 (interaction_coeff, rad/us um^6) against ARC for the same Rb nS state."""
    try:
        import importlib.metadata as md
        from pulser.devices import AnalogDevice, DigitalAnalogDevice
        from arc import PairStateInteractions
    except ImportError:
        return []
    rows = []
    for dev in (AnalogDevice, DigitalAnalogDevice):
        n = dev.rydberg_level
        c6_arc = -PairStateInteractions(arc.Rubidium87(), n, 0, 0.5, n, 0, 0.5, 0.5, 0.5).getC6perturbatively(0, 0, 5, 25e9)
        c6_p = dev.interaction_coeff / (2 * 3.141592653589793) / 1e3      # rad/us um^6 -> GHz um^6
        rows.append({"device": f"pulser-core {md.version('pulser-core')} {dev.name}", "n": n, "c6_pulser_ghz_um6": c6_p,
                     "c6_arc_ghz_um6": float(c6_arc), "min_atom_distance_um": dev.min_atom_distance})
    return rows


def load() -> dict:
    return json.loads(DATA.read_text())


def value(state: str, qty: str) -> tuple[float, str]:
    e = load()["states"][state][qty]
    return e["value"], e["method"]
