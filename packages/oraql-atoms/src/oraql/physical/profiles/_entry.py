# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""ParameterEntry as a dataclass, the reference keys and the profile helpers shared by all L1 profiles."""
from __future__ import annotations
import copy
from dataclasses import dataclass

EVERED = "arXiv:2304.05420"       # Evered et al. 2023, Nature 622, 268
BLUV = "arXiv:2312.03982"         # Bluvstein et al. 2023, Nature 626, 58
RADNAEV = "arXiv:2408.08288"      # Radnaev et al. 2024 (Infleqtion), universal Cs processor
STECK_RB = "https://steck.us/alkalidata (Rb-87 D line data)"
STECK_CS = "https://steck.us/alkalidata (Cs D line data)"
ARC_PAPER = "arXiv:2007.12016"    # Robertson et al. 2021, ARC 3.0


@dataclass
class P:
    name: str
    value: float
    unit: str
    source: str            # citation | computed | assumed | calibrated
    citation: str = ""
    note: str = ""
    valid_lo: float | None = None
    valid_hi: float | None = None
    group: str = ""
    locator: str = ""      # figure, table or page in the cited work
    method: str = ""       # package, version and call, for computed entries


def derive(base: list[P], base_id: str, overrides: list[P]) -> list[P]:
    """Copy `base`, replace entries by name with `overrides`, mark the rest as inherited."""
    by = {p.name: p for p in overrides}
    unknown = set(by) - {p.name for p in base}
    if unknown:
        raise KeyError(f"override of names not in {base_id}: {sorted(unknown)}")
    out = []
    for p in base:
        if p.name in by:
            out.append(by[p.name])
        else:
            q = copy.copy(p)
            q.note = f"inherited from {base_id}" + (f"; {p.note}" if p.note else "")
            out.append(q)
    return out


ZONED = ("the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling "
         "zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md)")


def zoned_layout(pitch_um: float, pitch_note: str, pitch_source: str = "assumed") -> list[P]:
    """The array geometry entries L3 places atoms from (04 section 2): the y of each zone, the half-height of a zone's
    Rydberg beam, and the x spacing of the entangling and storage sites. Shared by the profiles; only the pitch differs."""
    g = "geometry"
    return [
        P("zone_readout_y_um", -40.0, "um", "assumed", "", f"y of the readout zone R; {ZONED}", -1000, 1000, g),
        P("zone_storage_y_um", -20.0, "um", "assumed", "", f"y of the storage zone S; {ZONED}", -1000, 1000, g),
        P("zone_e1_y_um", 0.0, "um", "assumed", "", f"y of the entangling zone E1 (cat preparation); {ZONED}", -1000, 1000, g),
        P("zone_e2_y_um", 40.0, "um", "assumed", "", f"y of the entangling zone E2 (data); {ZONED}", -1000, 1000, g),
        P("zone_half_width_um", 5.0, "um", "assumed", "", "an atom with |y - y_zone| below this is in the zone and its "
          "beam; the beam's tail outside it is checked against L0's beam model by scripts/halo_check.py", 0.5, 100, g),
        P("site_pitch_um", pitch_um, "um", pitch_source, "", pitch_note, 1, 500, g),
        P("storage_pitch_um", 10.0, "um", "assumed", "", f"x spacing of the storage and readout sites; {ZONED}", 1, 500, g),
        P("storage_offset_um", 5.0, "um", "assumed", "", "x of the first storage and readout site, half a storage pitch "
          "off the entangling columns", 0, 500, g),
    ]

