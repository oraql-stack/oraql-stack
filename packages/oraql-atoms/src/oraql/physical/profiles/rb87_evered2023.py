# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Rb-87, 53S Rydberg CZ: Evered et al. 2023 (arXiv:2304.05420). Default L1 profile.

Transport, local pulses and local imaging come from Bluvstein et al. 2023 (same group, same scheme),
because Evered et al. report none of them. Page numbers refer to the arXiv PDF.
"""
from oraql.physical.profiles._entry import P, EVERED, BLUV, STECK_RB, zoned_layout
from oraql.physical import derived as D

PROFILE_ID = "rb87_evered2023"
SPECIES = "Rb87"
TITLE = "Rb-87 Gemini-type array, 53S CZ (Evered 2023)"
REFERENCES = [EVERED, BLUV, STECK_RB]


def table() -> list[P]:
    t = []
    a = t.append
    v = lambda: D.view(t, SPECIES)      # the entries so far, for the computed ones (oraql.physical.derived)
    # ---- atom and qubit
    a(P("hyperfine_splitting_mhz", 6834.682611, "MHz", "citation", STECK_RB, "5S1/2 F=1 to F=2; qubit |0>=F=1,mF=0, |1>=F=2,mF=0", 1000, 20000, "atom"))
    a(P("atom_mass_amu", 86.909180527, "amu", "citation", STECK_RB, "Rb-87 mass", None, None, "atom"))
    a(P("rydberg_n", 53, "1", "citation", EVERED, "|r> = 53S1/2", 20, 200, "atom", locator="p.10"))
    # ---- interaction
    a(P("c6_ghz_um6", 28.8, "GHz*um^6", "citation", EVERED, "C6/2pi, derived: V(2 um)/2pi = 450 MHz => 450 MHz x 2^6 um^6; ARC 3.10.2 gives 31.27 (ratio 1.086, design/atomic_data.log)", 1, 5000, "interaction", locator="p.10"))
    a(P("rprime_blockade_factor", 1.0, "1", "assumed", "", "shift of a partner's |r> by an atom in |R'> (moved by black-body transfer to a neighbouring Rydberg state), in units of V: the resonant nS-nP dipole-dipole interaction is at least the nS-nS van der Waals shift, so it blockades at least as well", 0, 10, "atom"))
    a(P("gate_spacing_um", 2.0, "um", "citation", EVERED, "atom separation at the gate site", 1.5, 10, "interaction", locator="p.10"))
    a(P("rabi_two_photon_mhz", 4.6, "MHz", "citation", EVERED, "Omega/2pi, two-photon ground-Rydberg", 0.1, 10, "pulse", locator="p.10, Ext. Data Fig. 4"))
    a(P("rabi_lower_mhz", 237.0, "MHz", "citation", EVERED, "Omega_420/2pi, ground to intermediate 6P3/2", 1, 1000, "pulse", locator="p.10"))
    a(P("rabi_upper_mhz", 303.0, "MHz", "citation", EVERED, "Omega_1013/2pi, intermediate to Rydberg", 1, 1000, "pulse", locator="p.10"))
    a(P("intermediate_detuning_ghz", 7.8, "GHz", "citation", EVERED, "|Delta|/2pi from 6P3/2", 0.5, 50, "pulse", locator="Ext. Data Fig. 4"))
    a(P("rydberg_lower_wavelength_nm", 420.0, "nm", "citation", EVERED, "ground to intermediate 6P3/2, sigma+ polarized", 200, 2000, "pulse", locator="p.9"))
    a(P("rydberg_upper_wavelength_nm", 1013.0, "nm", "citation", EVERED, "intermediate 6P3/2 to 53S1/2, sigma- polarized", 200, 2000, "pulse", locator="p.9"))
    a(P("rydberg_beam_angle_deg", 180.0, "deg", "assumed", "", "angle between the propagation directions of the two Rydberg beams; 180 = counter-propagating, which gives the smallest Doppler wavevector |k_420 - k_1013|; not stated in Evered", 0, 180, "pulse"))
    # ---- coherence and decay
    a(P("t2_ground_us", 1.0e6, "us", "citation", BLUV, "T2 > 1 s with spin echo (lower bound)", 1e3, 1e8, "coherence", locator="p.2"))
    a(P("t2star_ground_us", 1.0e4, "us", "assumed", "", "Ramsey T2* of the hyperfine qubit without echo, ~10 ms; not given in either paper. The total of every static detuning, so no longer than the 10.6 ms the cold motion allows at atom_temperature_uk (oraql.physical.physical.thermal_t2star_us; L1's check)", 1e2, 1e7, "coherence"))
    a(P("t1_ground_us", 6.0e7, "us", "assumed", "", "hyperfine population relaxation, ~1 min, no scattering; negligible against T2", 1e6, 1e10, "coherence"))
    a(P("t2star_rydberg_us", 3.0, "us", "citation", EVERED, "ground-Rydberg T2*, quasi-static Gaussian detuning noise", 0.5, 20, "coherence", locator="p.4, p.12"))
    a(P("rydberg_lifetime_us", 88.0, "us", "citation", EVERED, "measured T1 of 53S with the 1013-nm scattering lifetime subtracted; ARC 3.10.2 at 300 K gives 72.6 us", 20, 500, "coherence", locator="Ext. Data Fig. 3a"))
    a(P("rabi_rel_sigma", 0.01, "1", "assumed", "", "shot-to-shot relative 1 sigma of the two-photon Rabi frequency, constant during a gate; Evered name 1013-nm intensity fluctuations (p.15) but give no number; typical stabilised Rydberg lasers give ~1% (Omega ~ sqrt(I_lower I_upper), so 1% of Omega is ~1.4% rms intensity per beam)", 0, 0.2, "coherence"))
    a(P("laser_linewidth_khz", 1.0, "kHz", "assumed", "", "FWHM of white (fast) two-photon frequency noise beyond the quasi-static part already in t2star_rydberg_us; not reported; cavity-locked Rydberg lasers are typically ~1 kHz", 0, 1000, "coherence"))
    a(P("intermediate_lifetime_ns", 110.0, "ns", "citation", EVERED, "6P3/2 lifetime used in their simulation; ARC 3.10.2 gives 118.1 ns", 10, 1000, "coherence", locator="Ext. Data Fig. 3a"))
    # ---- loss
    a(P("rydberg_branch_loss", 0.894, "1", "citation", EVERED, "Rydberg decay to states outside the qubit, eta_r->L", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("rydberg_branch_to_1", 0.053, "1", "citation", EVERED, "Rydberg decay into |1>", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("rydberg_branch_to_0", 0.053, "1", "citation", EVERED, "Rydberg decay into |0>", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("intermediate_branch_loss", 0.6142, "1", "citation", EVERED, "intermediate-state decay outside the qubit", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("intermediate_branch_to_1", 0.2504, "1", "citation", EVERED, "intermediate-state decay into |1>", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("intermediate_branch_to_0", 0.1354, "1", "citation", EVERED, "intermediate-state decay into |0>", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("rydberg_branch_bbr_fraction", 0.6381, "1", "citation", EVERED, "share of rydberg_branch_loss that is black-body transfer to other Rydberg states (the atom stays Rydberg: it still blockades and is ejected); the rest is radiative decay to the 6 non-qubit ground sublevels. Evered's lifetime has radiative (170 us) and black-body (128 us) parts, so black-body is 0.5705 of all Rydberg decay, 0.5705/0.894 of the branch", 0, 1, "loss", locator="Ext. Data Fig. 3a"))
    a(P("rydberg_ejection_us", 0.0, "us", "assumed", "", "time for the tweezer to eject an atom left in the Rydberg manifold after a gate, competing with its radiative decay; 0 = at once (Evered's assumption: population left in the Rydberg state is atom loss). Traps are off only during the gate and recapture within ~3 us (Evered Fig. 2), and the free-electron ponderomotive hill rolls an atom off in a few us to ~15 us", 0, 1000, "loss"))
    a(P("leak_trapped_fraction", 1.0, "1", "assumed", "", "fraction of the decays to ground sublevels outside the qubit (radiative Rydberg decay, intermediate state, Raman) that leave the atom trapped (leakage) rather than lost; these decays land in ground sublevels, so 1. Black-body transfer to other Rydberg states is split off by rydberg_branch_bbr_fraction", 0, 1, "loss"))
    a(P("leak_reads_one", 0.6667, "1", "assumed", "", "probability that a leaked atom reads as |1>: pushout readout removes F=2, and a leaked atom is spread evenly over the 6 non-qubit sublevels, 4 of them in F=2", 0, 1, "readout"))
    a(P("trap_lifetime_s", 10.0, "s", "citation", EVERED, "background loss 0.25% before and 0.1% after the circuit, 'dominated by a 10s vacuum lifetime'", 1, 1000, "loss", locator="p.9"))
    a(P("trap_depth_mk", 1.0, "mK", "citation", EVERED, "~1 mK deep traps", 0.1, 10, "loss", locator="p.9"))
    # ---- motion
    a(P("atom_temperature_uk", 5.0, "uK", "assumed", "", "Evered et al. (p.9) give ~10 uK after cooling, radial n ~ 1-2. Lowered to 5 uK (decided 2026-11-26) because at 10 uK the cold motion alone, through the trap light shift, limits T2* to 5.2 ms, below the assumed t2star_ground_us of 10 ms; at 5 uK it allows 10.6 ms over the two radial axes and the axial one (oraql.physical.physical.thermal_t2star_us), leaving about 30 ms for other dephasing. At the kept trap frequency the radial n is 0.58, below the cited 1-2", 0.5, 100, "motion"))
    a(P("trap_freq_radial_khz", 104.2, "kHz", "assumed", "", "radial trap frequency computed from Evered's cited ~10 uK at radial n = 1.5 (p.9; k_B T = h f (n + 1/2), 83 to 139 kHz over the cited n = 1 to 2), consistent with ~1 mK deep traps, and kept when atom_temperature_uk was lowered to 5 uK (decided 2026-11-26), where it gives radial n 0.58: no longer computed from the profile's own temperature. Sets the motional quanta a move adds (oraql.contracts.transport); the moving AOD tweezer is assumed as stiff as the static one (decided 2026-11-14)", 10, 500, "motion"))
    a(P("move_k_share", round(1 / 3, 6), "1", "assumed", "", "share of a move's added motion (along the move, in the array plane) that lies along the Rydberg beams' k_eff, the cos^2 of the angle between them; no profile gives the beam geometry against the move axis, so 1/3, the average over orientations (decided 2026-11-15). The CZ's Doppler width takes h f_trap * share per added quantum on top of k_B T (oraql.physical.physical.doppler_sigma_rad_us)", 0, 1, "motion"))
    a(P("move_pair_share", 0.5, "1", "assumed", "", "share of a move's added motion (along the move, in the array plane) that lies along the axis of the atom's next CZ pair (also in the plane), the cos^2 of the angle between them; the quanta are mostly L1's heating per transfer, whose direction no profile gives, so 1/2, the average over in-plane orientations (decided 2026-11-16). The CZ pays for the wider spread of the pair distance, 2 x0^2 n share more variance per atom (oraql.physical.physical.position_sigma_pair_um; the record's cz `heating`)", 0, 1, "motion"))
    a(P("move_duration_us", 200.0, "us", "citation", BLUV, "free-space AOD move between gates, ~200 us, cubic profile", 50, 2000, "motion", locator="p.13"))
    a(P("move_loss_prob", 1.0e-3, "1", "citation", BLUV, "upper bound: SLM-AOD transfer infidelity (dephasing plus loss) <~ 0.1%; free shuttling 'essentially no fidelity cost'", 0, 0.05, "motion", locator="p.13"))
    a(P("move_heating_quanta", 0.1, "1", "assumed", "", "mean added vibrational quanta per move; no per-move figure in either paper", 0, 5, "motion"))
    a(P("tweezer_wavelength_nm", 850.0, "nm", "citation", EVERED, "optical tweezers at 850 nm; with the hyperfine splitting and the D lines it sets how far a trap shifts the qubit (trap_light_shift_ratio)", 500, 1200, "motion", locator="p.9"))
    a(P("trap_light_shift_ratio", D.trap_light_shift_ratio(v()), "1", "computed", "", "differential over mean light shift of the qubit in the tweezer: each radial motional quantum shifts the qubit by this times pi times trap_freq_radial_khz (half an oscillator quantum of mean potential energy), so a hotter atom dephases (oraql.contracts.idle.heat_variance). The moving tweezer is assumed to shift the qubit as the static one does", 1e-6, 1e-2, "motion", method="hyperfine splitting x sum(g/D^2) / sum(g/D) over D1 (g = 1) and D2 (g = 2), D the detuning from tweezer_wavelength_nm (oraql.physical.derived.trap_light_shift_ratio)"))
    a(P("trap_freq_axial_khz", round(D.trap_freq_axial_khz(v()), 1), "kHz", "computed", "", "axial trap frequency (along the tweezer beam) of a Gaussian tweezer of trap_depth_mk and trap_freq_radial_khz at tweezer_wavelength_nm: waist w0 = 0.94 um, f_z = f_r lambda / (sqrt(2) pi w0). Its quanta at atom_temperature_uk (n_z = 4.45) dephase the cold atom through the trap light shift with the radial ones (oraql.physical.physical.thermal_t2star_us); moves heat only the radial axes. Not given by Evered et al.; belongs in L0 once the beam model gives it", 1, 500, "motion", method="oraql.physical.derived.trap_freq_axial_khz: w0 = sqrt(4 U / m) / (2 pi f_r), f_z = f_r lambda / (sqrt(2) pi w0)"))
    a(P("move_max_accel_um_us2", 2.2e-3, "um/us^2", "assumed", "", "peak AOD acceleration for compile option move_timing='distance' (sine-acceleration profile, T = sqrt(2 pi d / a)); chosen so a move of one site_pitch_um (15 um) takes ~200 us, the move_duration_us figure; no measured value", 1e-4, 1, "motion"))
    a(P("move_min_duration_us", 20.0, "us", "assumed", "", "shortest move pass for move_timing='distance' (a few trap periods, so short moves stay adiabatic)", 1, 500, "motion"))
    a(P("reset_recools_motion", 1.0, "1", "assumed", "", "FLAG (decided 2026-10-15, not from a paper): 1 means the optical-pumping reset also recools the motion, so added quanta restart from 0 at every reset; L3 checks the heating range between resets", 0, 1, "motion"))
    a(P("transport_available", 1.0, "1", "citation", BLUV, "FLAG: 1 means atoms are moved mid-circuit by AOD tweezers (zoned architecture); 0 makes L3 refuse a program that needs a move (L3-NO-TRANSPORT)", 0, 1, "motion", locator="p.13"))
    a(P("r_move_min_um", 2.0, "um", "assumed", "", "smallest distance between two atoms during a move pass (04 section 4, rule c); below it a moving tweezer can pick up or heat a neighbour. No measured value; set to gate_spacing_um so the approach of a CZ partner is allowed and anything closer is flagged", 0.5, 20, "motion"))
    a(P("move_partner_dip_frac", 0.05, "1", "assumed", "", "how far below their spacing two atoms meeting or parting (CZ partners) may come on the way, as a fraction of it (rule c, 04 section 4): two straight paths converging on their spacing at an angle dip below it before they arrive. Decided 2026-11-13: 5%; the check circuits dip at most 3.0% (scripts/full_dm.py and check_circuits on Rb, 1.94 um against 2 um), and without it the lane-routing motion compiler routes those approaches around through the lanes. Atoms that do not meet or part keep the full r_move_min_um. No measured value", 0, 0.5, "motion"))
    a(P("feedforward_latency_us", 100.0, "us", "assumed", "", "classical decision latency between the end of a readout and an operation that depends on it (04 section 6); 0.1 ms decided 2026-10-15", 0, 10000, "control"))
    a(P("position_sigma_um", round(D.position_sigma_um(v()), 4), "um", "computed", "", "rms radial position spread of the cold atom (dV/V = 6 dr/r); the cold spread of the CZ pair's distance (the record's cz `position_spread`). Was 0.05 um, assumed at 10 uK; computed since the temperature was lowered (2026-11-26)", 0.005, 0.3, "motion", method="oraql.physical.derived.position_sigma_um: sqrt(k_B T / m) / (2 pi trap_freq_radial_khz), T = atom_temperature_uk"))
    t.extend(zoned_layout(15.0, "x spacing of the sites in the entangling zones; L3 requires at least r_min + gate_spacing_um (04 section 2, rule 3)"))
    # ---- single qubit
    a(P("global_pulse_duration_us", 1.0, "us", "citation", BLUV, "global Raman pi/2 pulse, Rabi ~1 MHz", 0.05, 20, "pulse", locator="p.12"))
    a(P("local_pulse_duration_us", 5.0, "us", "citation", BLUV, "local pi/2 per row, 5-8 us (lower end used)", 0.05, 20, "pulse", locator="p.13"))
    a(P("local_rz_duration_us", 0.0, "us", "assumed", "", "Z rotations are virtual: a phase change of the later Raman pulses (frame change), so they take no time; L2 then writes a virtual rz", 0, 20, "pulse"))
    a(P("local_rz_error", 0.0, "1", "assumed", "", "a frame change has no error", 0, 1e-2, "pulse"))
    a(P("single_qubit_depol_error", 0.0, "1", "assumed", "", "residual control error; Evered attribute the whole single-qubit error to Raman scattering (row below), so 0 here", 0, 1e-2, "pulse"))
    a(P("raman_scattering_error", 3.0e-4, "1", "citation", EVERED, "global BB1 rotations F = 99.97%, 'consistent with the Raman scattering limit at our 180 GHz detuning'", 0, 1e-2, "pulse", locator="p.9"))
    a(P("raman_loss_fraction", 0.5, "1", "assumed", "", "share of the Raman scattering rate that takes the atom out of the qubit (spontaneous Raman to the other hyperfine sublevels, the sink); applied to local pulses too, although raman_scattering_error is cited for the global BB1 rotations", 0, 1, "pulse"))
    a(P("raman_dephasing_fraction", 0.25, "1", "assumed", "", "Rayleigh share of the Raman scattering rate, as the rate of the dephasing operator |0><0| - |1><1|; the rest of the scattering is not charged", 0, 1, "pulse"))
    # ---- readout
    a(P("readout_duration_us", 500.0, "us", "citation", BLUV, "imaging time", 100, 20000, "readout", locator="Fig. 1c"))
    a(P("readout_fidelity", 0.9983, "1", "citation", EVERED, "combined pushout and imaging fidelity ~99.83%", 0.9, 1, "readout", locator="p.9"))
    a(P("readout_flip_0to1", 8.5e-4, "1", "assumed", "", "half of 1-F; split between 0to1 and 1to0 not reported", 0, 0.1, "readout"))
    a(P("readout_flip_1to0", 8.5e-4, "1", "assumed", "", "half of 1-F", 0, 0.1, "readout"))
    a(P("readout_loss_prob", 1.0e-3, "1", "assumed", "", "atom loss during imaging; pushout readout is destructive for |1>, no figure for |0>", 0, 0.05, "readout"))
    a(P("reset_error", 0.0025, "1", "citation", EVERED, "optical pumping fidelity ~99.7-99.8%, X-type error after reset", 0, 0.05, "readout", locator="p.9"))
    a(P("reset_duration_us", 50.0, "us", "assumed", "", "optical pumping into |0>; no duration reported; 50 us is the value L2 had hard-coded before 2026-11", 1, 1000, "readout"))
    a(P("reset_loss_prob", 0.0, "1", "assumed", "", "atom loss during the reset; no figure for the reset alone (Evered p.14: 0.35(5)% lost over the whole sequence, an upper bound); optical pumping scatters a few photons in a deep trap, so taken as 0", 0, 0.05, "readout"))
    a(P("readout_scope_local", 1.0, "1", "citation", BLUV, "FLAG: 1 means a readout images only the atoms in the readout zone (local mid-circuit imaging); 0 means every readout images the whole array", 0, 1, "readout", locator="p.14"))
    a(P("local_imaging_dephasing", 1.0e-3, "1", "citation", BLUV, "data-qubit decoherence per local imaging, <= 0.1%", 0, 0.05, "readout", locator="Fig. 1c"))
    # ---- CZ benchmark (validation target, not input)
    a(P("cz_fidelity_measured", 0.9948, "1", "citation", EVERED, "time-optimal CZ, 99.48(2)%. Validation target for the twirl, not a model input", 0.9, 1, "benchmark", locator="p.3, Fig. 2"))
    return t
