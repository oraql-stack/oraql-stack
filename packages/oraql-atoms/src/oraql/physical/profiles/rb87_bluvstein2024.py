# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Rb-87 zoned logical processor: Bluvstein et al. 2023/2024 (arXiv:2312.03982, Nature 626, 58).

Same group and Rydberg scheme as rb87_evered2023 (their Ref. [8]); only values that Bluvstein et al.
report for the logical-processor runs are overridden. Page numbers refer to the arXiv PDF.
"""
from oraql.physical.profiles._entry import P, BLUV, derive
from oraql.physical import derived as D
from oraql.physical.profiles import rb87_evered2023 as base

PROFILE_ID = "rb87_bluvstein2024"
SPECIES = "Rb87"
TITLE = "Rb-87 zoned logical processor (Bluvstein 2024)"
REFERENCES = list(dict.fromkeys([BLUV] + base.REFERENCES))


def table() -> list[P]:
    given = [
        P("t2_ground_us", 1.5e6, "us", "citation", BLUV, "effective coherence 1-2 s including movement within and between zones (midpoint)", 1e3, 1e8, "coherence", locator="p.13"),
        P("local_pulse_duration_us", 6.5, "us", "citation", BLUV, "local rotation per row 5-8 us (midpoint)", 0.05, 20, "pulse", locator="p.13"),
        P("raman_scattering_error", 7.0e-4, "1", "citation", BLUV, "Raman scattering limit of the local sigma+- scheme, ~7e-4 per pi/2 pulse; global pulses are closer to 1e-4, so global_r error is overestimated", 0, 1e-2, "pulse", locator="p.14"),
        P("single_qubit_depol_error", 1.8e-4, "1", "citation", BLUV, "derived: local RB F = 99.912(7)% => 8.8e-4 minus the 7e-4 scattering limit", 0, 1e-2, "pulse", locator="p.14, Ext. Data Fig. 2d"),
        P("readout_fidelity", 0.998, "1", "citation", BLUV, "local mid-circuit imaging, conservative estimate ~99.8% (fit gives > 99.9%)", 0.9, 1, "readout", locator="p.14"),
        P("readout_flip_0to1", 1.0e-3, "1", "assumed", "", "half of 1-F; split not reported", 0, 0.1, "readout"),
        P("readout_flip_1to0", 1.0e-3, "1", "assumed", "", "half of 1-F", 0, 0.1, "readout"),
        P("tweezer_wavelength_nm", 852.0, "nm", "assumed", "", "SLM tweezers at 852 nm (Bluvstein et al., Methods), read through a web reader and not checked against the PDF", 500, 1200, "motion"),
        P("cz_fidelity_measured", 0.995, "1", "citation", BLUV, "CZ 99.3-99.5% depending on calibration (upper end)", 0.9, 1, "benchmark", locator="p.12"),
    ]
    v = D.view(derive(base.table(), base.PROFILE_ID, given), SPECIES)       # the computed entries that depend on the overrides
    return derive(base.table(), base.PROFILE_ID, given + [
        P("trap_light_shift_ratio", D.trap_light_shift_ratio(v), "1", "computed", "", "differential over mean light shift of the qubit in the tweezer (rb87_evered2023's entry), at 852 nm", 1e-6, 1e-2, "motion", method="as rb87_evered2023, with tweezer_wavelength_nm = 852 nm"),
        P("trap_freq_axial_khz", round(D.trap_freq_axial_khz(v), 1), "kHz", "computed", "", "axial trap frequency of the tweezer (rb87_evered2023's entry), at 852 nm", 1, 500, "motion", method="as rb87_evered2023, with tweezer_wavelength_nm = 852 nm"),
    ])
