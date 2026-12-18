# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Cs-133, 69S Rydberg CZ with individual addressing: Radnaev et al. 2024 (Infleqtion, arXiv:2408.08288).

Static array in the paper; this profile assumes AOD transport as for Rb (decided 2026-11-03: not shown on this hardware,
but feasible), with Rb's move values. Global microwave rotations, local light-shift RZ, non-destructive readout. Page numbers refer to the arXiv PDF. Atomic lifetimes the paper does not quote come from ARC
(oraql/physical/data/atomic_data.json, `python -m oraql.physical.atomic_data`).
"""
import math
from oraql.physical.profiles._entry import P, RADNAEV, STECK_CS, EVERED, ARC_PAPER, zoned_layout
from oraql.physical import atomic_data as AD
from oraql.physical import derived as D

PROFILE_ID = "cs133_radnaev2024"
SPECIES = "Cs133"
TITLE = "Cs-133 individually addressed array, 69S CZ (Radnaev 2024)"
REFERENCES = [RADNAEV, STECK_CS, ARC_PAPER, EVERED]

# derived numbers, kept here so the derivation is visible
_V_MHZ, _R_UM = 10.3, 6.0                       # measured blockade shift at the atom spacing (p.5, p.3)
_OMEGA, _LS, _DELTA = 3.0, 2.0, 2100.0          # MHz: two-photon Rabi, 459-nm light shift on |1>, |Delta| (p.5)
_OM_LO = math.sqrt(4 * _DELTA * _LS)            # light shift = Om_lo^2 / (4 Delta)
_OM_UP = 2 * _DELTA * _OMEGA / _OM_LO           # Omega = Om_lo Om_up / (2 Delta)
# radial position spread from sideband thermometry: n = 0.49, f = 60.9 kHz (p.13)
_HBAR, _AMU = 1.054571817e-34, 1.66053906660e-27
_F_RADIAL_KHZ = 60.9
_SIGMA_UM = math.sqrt(_HBAR / (2 * 132.905451961 * _AMU * 2 * math.pi * _F_RADIAL_KHZ * 1e3) * (2 * 0.49 + 1)) * 1e6
# site pitch of the zoned layout: another pair's atom must be r_min from both partners, r_min the distance where
# V = 0.01 Omega (04 section 2, rule 3), so pitch >= r_min + spacing; the next whole um
_R_MIN_UM = _R_UM * (_V_MHZ / (0.01 * _OMEGA)) ** (1 / 6)
_PITCH_UM = float(math.ceil(_R_MIN_UM + _R_UM))


def table() -> list[P]:
    m_r = AD.value("Cs133_69S", "rydberg_lifetime_us")[1]
    m_e = AD.value("Cs133_69S", "intermediate_lifetime_ns")[1]
    m_0 = AD.value("Cs133_69S", "rydberg_lifetime_rad_us")[1]
    t = []
    a = t.append
    v = lambda: D.view(t, SPECIES)      # the entries so far, for the computed ones (oraql.physical.derived)
    # ---- atom and qubit
    a(P("hyperfine_splitting_mhz", 9192.631770, "MHz", "citation", STECK_CS, "6S1/2 F=3 to F=4 (defines the SI second); qubit |0>=F=3,mF=0, |1>=F=4,mF=0", 1000, 20000, "atom"))
    a(P("atom_mass_amu", 132.905451961, "amu", "citation", STECK_CS, "Cs-133 mass", None, None, "atom"))
    a(P("rydberg_n", 69, "1", "citation", RADNAEV, "|R> = 69S1/2, mJ=-1/2, two-photon 459 nm + 1040 nm via 7P1/2", 20, 200, "atom", locator="p.5"))
    # ---- interaction
    a(P("c6_ghz_um6", _V_MHZ * 1e-3 * _R_UM ** 6, "GHz*um^6", "citation", RADNAEV, "derived: measured blockade 10.3(1) MHz at the 6 um spacing => 10.3 MHz x 6^6 um^6; ARC 3.10.2 gives 538 (ratio 1.12)", 1, 5000, "interaction", locator="p.5, Fig. 3b"))
    a(P("rprime_blockade_factor", 1.0, "1", "assumed", "", "as for Rb: an atom in |R'> shifts a partner's |r> by at least V (nS-nP dipole-dipole at least the nS-nS van der Waals shift)", 0, 10, "atom"))
    a(P("gate_spacing_um", _R_UM, "um", "citation", RADNAEV, "atom spacing, nearest-neighbour CZ", 1.5, 10, "interaction", locator="p.3"))
    a(P("rabi_two_photon_mhz", _OMEGA, "MHz", "citation", RADNAEV, "Omega/2pi, |1> to |R>", 0.1, 10, "pulse", locator="p.5, Fig. 3a"))
    a(P("rabi_lower_mhz", _OM_LO, "MHz", "citation", RADNAEV, "derived: 459-nm light shift 2 MHz = Om^2/(4|Delta|) at |Delta| = 2.1 GHz", 1, 1000, "pulse", locator="p.5"))
    a(P("rabi_upper_mhz", _OM_UP, "MHz", "citation", RADNAEV, "derived: Omega = Om_459 Om_1040 / (2|Delta|)", 1, 1000, "pulse", locator="p.5"))
    a(P("intermediate_detuning_ghz", _DELTA / 1e3, "GHz", "citation", RADNAEV, "|Delta|/2pi from 7P1/2 (red detuned, -2.1 GHz)", 0.5, 50, "pulse", locator="p.5"))
    a(P("rydberg_lower_wavelength_nm", 459.0, "nm", "citation", RADNAEV, "ground to intermediate 7P1/2, sigma+ polarized", 200, 2000, "pulse", locator="p.2, Fig. 1c"))
    a(P("rydberg_upper_wavelength_nm", 1040.0, "nm", "citation", RADNAEV, "intermediate 7P1/2 to 69S1/2, sigma- polarized", 200, 2000, "pulse", locator="p.2, Fig. 1c"))
    a(P("rydberg_beam_angle_deg", 180.0, "deg", "citation", RADNAEV, "counter-propagating: the 1040-nm light is focused onto the atoms from one side of the cell and the 459-nm light from the opposing side", 0, 180, "pulse", locator="p.2, Fig. 1c; p.12"))
    # ---- coherence and decay
    a(P("t2_ground_us", 2.8e6, "us", "citation", RADNAEV, "XY8 dynamical decoupling, best estimate 2.8 s, 97% CI lower bound 128 ms", 1e3, 1e8, "coherence", locator="p.4"))
    a(P("t2star_ground_us", 1.27e4, "us", "citation", RADNAEV, "clock-qubit Ramsey T2* = 12.7(5) ms, limited by ~1 mG field noise", 1e2, 1e7, "coherence", locator="p.4"))
    a(P("t1_ground_us", 6.0e7, "us", "assumed", "", "hyperfine population relaxation, ~1 min; not reported", 1e6, 1e10, "coherence"))
    a(P("t2star_rydberg_us", 15.0, "us", "citation", RADNAEV, "Doppler-limited ground-Rydberg T2* = 15(1) us", 0.5, 20, "coherence", locator="p.4"))
    a(P("rabi_rel_sigma", 0.01, "1", "assumed", "", "shot-to-shot relative 1 sigma of the two-photon Rabi frequency, constant during a gate; Radnaev name shot-to-shot Rydberg intensity fluctuations as a leading CZ error (p.5) but give no number; typical stabilised Rydberg lasers give ~1% (Omega ~ sqrt(I_lower I_upper), so 1% of Omega is ~1.4% rms intensity per beam)", 0, 0.2, "coherence"))
    a(P("laser_linewidth_khz", 1.0, "kHz", "assumed", "", "FWHM of white (fast) two-photon frequency noise beyond the quasi-static part already in t2star_rydberg_us; not reported; lasers locked to a high-finesse cavity (p.12); cavity-locked Rydberg lasers are typically ~1 kHz", 0, 1000, "coherence"))
    a(P("rydberg_lifetime_us", D.rydberg_lifetime_us(v()), "us", "computed", note="69S1/2 at 300 K, radiative plus blackbody; not quoted in the paper", valid_lo=20, valid_hi=500, group="coherence", method=m_r))
    a(P("intermediate_lifetime_ns", D.intermediate_lifetime_ns(v()), "ns", "computed", note="7P1/2 lifetime; not quoted in the paper", valid_lo=10, valid_hi=1000, group="coherence", method=m_e))
    # ---- loss
    a(P("rydberg_branch_loss", 0.894, "1", "assumed", "", "Rb-87 53S value of rb87_evered2023 reused; Cs 69S branching not reported", 0, 1, "loss"))
    a(P("rydberg_branch_to_1", 0.053, "1", "assumed", "", "Rb-87 value reused", 0, 1, "loss"))
    a(P("rydberg_branch_to_0", 0.053, "1", "assumed", "", "Rb-87 value reused", 0, 1, "loss"))
    a(P("rydberg_branch_bbr_fraction", round(D.rydberg_branch_bbr_fraction(v()), 4), "1", "computed", note="share of rydberg_branch_loss that is black-body transfer: 69S1/2 lifetime 328.6 us at 0 K and rydberg_lifetime_us = 134.4 us at 300 K, so black-body is 0.5911 of all decay, divided by the assumed branch 0.894", valid_lo=0, valid_hi=1, group="loss", method=f"oraql.physical.derived.rydberg_branch_bbr_fraction: (1 - tau_300K / tau_0K) / rydberg_branch_loss, tau_0K from {m_0}"))
    a(P("rydberg_ejection_us", 0.0, "us", "assumed", "", "time for the tweezer to eject an atom left in the Rydberg manifold after a gate; 0 = at once, as for rb87_evered2023", 0, 1000, "loss"))
    a(P("intermediate_branch_loss", 0.6142, "1", "assumed", "", "Rb-87 6P3/2 value reused; the paper gives a per-gate 4x4 transition matrix (Eq. 3, p.17) instead", 0, 1, "loss"))
    a(P("intermediate_branch_to_1", 0.2504, "1", "assumed", "", "Rb-87 value reused", 0, 1, "loss"))
    a(P("intermediate_branch_to_0", 0.1354, "1", "assumed", "", "Rb-87 value reused", 0, 1, "loss"))
    a(P("leak_trapped_fraction", 1.0, "1", "assumed", "", "fraction of decays to ground sublevels outside the qubit that leave the atom trapped (leakage) rather than lost; black-body transfer is split off by rydberg_branch_bbr_fraction; Rb-87 value of rb87_evered2023 reused", 0, 1, "loss"))
    a(P("leak_reads_one", 0.5714, "1", "assumed", "", "probability that a leaked atom reads as |1>: a leaked atom is spread evenly over the 14 non-qubit sublevels, 8 of them in F=4 (the level the readout counts as |1>)", 0, 1, "readout"))
    a(P("trap_lifetime_s", 26.0, "s", "citation", RADNAEV, "vacuum lifetime 26(2) s, background-gas limited", 1, 1000, "loss", locator="p.3"))
    a(P("trap_depth_mk", 1.0, "mK", "citation", RADNAEV, "estimated trap depth for the benchmarking data", 0.1, 10, "loss", locator="p.12"))
    # ---- motion
    a(P("atom_temperature_uk", 2.6, "uK", "citation", RADNAEV, "2.6(3) uK after Raman sideband cooling", 0.5, 100, "motion", locator="p.4"))
    a(P("move_duration_us", 200.0, "us", "assumed", "", "transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (Bluvstein et al., ~200 us between gates)", 50, 2000, "motion"))
    a(P("move_loss_prob", 1.0e-3, "1", "assumed", "", "transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (SLM-AOD transfer infidelity <~ 0.1%, Bluvstein et al.)", 0, 0.05, "motion"))
    a(P("trap_freq_radial_khz", _F_RADIAL_KHZ, "kHz", "citation", RADNAEV, "radial trap frequency from sideband thermometry (n = 0.49(22)). Sets the motional quanta a move adds (oraql.contracts.transport); transport is assumed on this profile (decided 2026-11-03), with the moving tweezer as stiff as the static one (decided 2026-11-14)", 10, 500, "motion", locator="p.13"))
    a(P("move_k_share", round(1 / 3, 6), "1", "assumed", "", "share of a move's added motion (along the move, in the array plane) that lies along the Rydberg beams' k_eff, the cos^2 of the angle between them; no profile gives the beam geometry against the move axis, so 1/3, the average over orientations (decided 2026-11-15). The CZ's Doppler width takes h f_trap * share per added quantum on top of k_B T (oraql.physical.physical.doppler_sigma_rad_us)", 0, 1, "motion"))
    a(P("move_pair_share", 0.5, "1", "assumed", "", "share of a move's added motion (along the move, in the array plane) that lies along the axis of the atom's next CZ pair (also in the plane), the cos^2 of the angle between them; the quanta are mostly L1's heating per transfer, whose direction no profile gives, so 1/2, the average over in-plane orientations (decided 2026-11-16). The CZ pays for the wider spread of the pair distance, 2 x0^2 n share more variance per atom (oraql.physical.physical.position_sigma_pair_um; the record's cz `heating`)", 0, 1, "motion"))
    a(P("move_heating_quanta", 0.1, "1", "assumed", "", "transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (mean added quanta per move, itself assumed)", 0, 5, "motion"))
    a(P("tweezer_wavelength_nm", 1064.0, "nm", "citation", RADNAEV, "optical tweezers at 1064 nm; with the hyperfine splitting and the D lines it sets how far a trap shifts the qubit (trap_light_shift_ratio)", 500, 1200, "motion", locator="p.3"))
    a(P("trap_light_shift_ratio", D.trap_light_shift_ratio(v()), "1", "computed", "", "differential over mean light shift of the qubit in the tweezer: each radial motional quantum shifts the qubit by this times pi times trap_freq_radial_khz (half an oscillator quantum of mean potential energy), so a hotter atom dephases (oraql.contracts.idle.heat_variance). The moving tweezer is assumed to shift the qubit as the static one does", 1e-6, 1e-2, "motion", method="hyperfine splitting x sum(g/D^2) / sum(g/D) over D1 (g = 1) and D2 (g = 2), D the detuning from tweezer_wavelength_nm (oraql.physical.derived.trap_light_shift_ratio)"))
    a(P("trap_freq_axial_khz", round(D.trap_freq_axial_khz(v()), 1), "kHz", "computed", "", "axial trap frequency (along the tweezer beam) of a Gaussian tweezer of trap_depth_mk and trap_freq_radial_khz at tweezer_wavelength_nm: waist w0 = 1.31 um, f_z = f_r lambda / (sqrt(2) pi w0). Its quanta at atom_temperature_uk (n_z = 4.35) dephase the cold atom through the trap light shift with the radial ones (oraql.physical.physical.thermal_t2star_us); moves heat only the radial axes. Not given by Radnaev et al.; belongs in L0 once the beam model gives it", 1, 500, "motion", method="oraql.physical.derived.trap_freq_axial_khz: w0 = sqrt(4 U / m) / (2 pi f_r), f_z = f_r lambda / (sqrt(2) pi w0)"))
    a(P("move_max_accel_um_us2", 2.2e-3, "um/us^2", "assumed", "", "transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (peak AOD acceleration for move_timing='distance')", 1e-4, 1, "motion"))
    a(P("move_min_duration_us", 20.0, "us", "assumed", "", "transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value", 1, 500, "motion"))
    a(P("reset_recools_motion", 1.0, "1", "assumed", "", "FLAG (decided 2026-10-15, not from a paper): 1 means the optical-pumping reset also recools the motion, so added quanta restart from 0 at every reset; L3 checks the heating range between resets", 0, 1, "motion"))
    a(P("transport_available", 1.0, "1", "assumed", "", "FLAG, decided 2026-11-03: 1, AOD transport assumed although the paper's array is static (Radnaev et al.); feasible for Cs, not shown on this hardware. 0 would make L3 refuse a program that needs a move (L3-NO-TRANSPORT)", 0, 1, "motion"))
    a(P("r_move_min_um", 2.0, "um", "assumed", "", "transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (smallest distance between atoms during a move pass, rule c)", 0.5, 20, "motion"))
    a(P("move_partner_dip_frac", 0.05, "1", "assumed", "", "how far below their spacing two atoms meeting or parting (CZ partners) may come on the way, as a fraction of it (rule c, 04 section 4): two straight paths converging on their spacing at an angle dip below it before they arrive. Decided 2026-11-13: 5%; the check circuits dip at most 3.0% (scripts/full_dm.py and check_circuits on Rb, 1.94 um against 2 um), and without it the lane-routing motion compiler routes those approaches around through the lanes. Atoms that do not meet or part keep the full r_move_min_um. No measured value", 0, 0.5, "motion"))
    a(P("feedforward_latency_us", 100.0, "us", "assumed", "", "classical decision latency between the end of a readout and an operation that depends on it (04 section 6); 0.1 ms decided 2026-10-15", 0, 10000, "control"))
    a(P("position_sigma_um", _SIGMA_UM, "um", "citation", RADNAEV, "derived: x0 sqrt(2n+1) with radial n = 0.49(22), f = 60.9 kHz; the cold spread of the CZ pair's distance (the record's cz `position_spread`)", 0.005, 0.3, "motion", locator="p.13"))
    t.extend(zoned_layout(_PITCH_UM, f"derived: the smallest whole um >= r_min + gate_spacing_um = {_R_MIN_UM:.2f} + "
                          f"{_R_UM:g} um (04 section 2, rule 3); Radnaev's array is static with individual addressing, "
                          "so the zoned layout and its pitch are this stack's, not the paper's"))
    # ---- single qubit
    a(P("global_pulse_duration_us", 4.1 / 2, "us", "citation", RADNAEV, "global microwave R(pi/2); R(pi) takes 4.1 us at 120 kHz", 0.05, 20, "pulse", locator="p.4"))
    a(P("local_pulse_duration_us", 4.1 / 2 + 0.25, "us", "assumed", "", "no local Rabi drive: local rx taken as global R(pi/2) plus local light-shift RZ(pi) of 0.25 us", 0.05, 20, "pulse"))
    a(P("single_qubit_depol_error", 2.0e-4, "1", "citation", RADNAEV, "global R Clifford RB, F = 99.980% on 24 qubits", 0, 1e-2, "pulse", locator="p.4"))
    a(P("local_rz_duration_us", 0.25, "us", "citation", RADNAEV, "local light-shift RZ(pi), 0.25 us", 0, 20, "pulse"))
    a(P("local_rz_error", 9.8e-4, "1", "citation", RADNAEV, "local RZ fidelity 99.902%; L2 makes rz a physical op with this error and adds it to the local rx and ry, which include one local RZ", 0, 1e-2, "pulse"))
    a(P("raman_scattering_error", 0.0, "1", "assumed", "", "microwave rotations scatter no photons; the local light-shift RZ's error is local_rz_error", 0, 1e-2, "pulse"))
    a(P("raman_loss_fraction", 0.5, "1", "assumed", "", "no effect: microwave rotations scatter no photons (raman_scattering_error 0); the Rb value", 0, 1, "pulse"))
    a(P("raman_dephasing_fraction", 0.25, "1", "assumed", "", "no effect: raman_scattering_error is 0; the Rb value", 0, 1, "pulse"))
    # ---- readout
    a(P("readout_duration_us", 6000.0, "us", "citation", RADNAEV, "non-destructive state-selective readout, 6 ms camera exposure", 100, 20000, "readout", locator="p.7"))
    a(P("readout_fidelity", 0.996, "1", "citation", RADNAEV, "bright-dark discrimination 99.6(2)%", 0.9, 1, "readout", locator="p.7"))
    a(P("readout_flip_0to1", 1.3617e-3, "1", "assumed", "", "1-F (0.4%) split in the ratio of the raw dark and bright errors, 1.6% : 3.1% (p.7; decided 2026-11-07): 0.004 x 16/47. The raw errors include state preparation, so the ratio, not their size, is used. |0> is F=3, read dark: this is a dark atom read bright", 0, 0.1, "readout"))
    a(P("readout_flip_1to0", 2.6383e-3, "1", "assumed", "", "1-F (0.4%) split in the ratio of the raw dark and bright errors (p.7): 0.004 x 31/47, a bright atom (|1>, F=4) read dark", 0, 0.1, "readout"))
    a(P("readout_loss_prob", 9.0e-3, "1", "citation", RADNAEV, "state-averaged loss 0.9(3)% (bright 1.0%, dark 0.8%)", 0, 0.05, "readout", locator="p.7"))
    a(P("reset_error", 5.0e-3, "1", "assumed", "", "state preparation error not separated; dark-state error 1.6% bounds it from above", 0, 0.05, "readout"))
    a(P("local_imaging_dephasing", 0.0, "1", "assumed", "", "0 holds only for a readout of every atom at once. Readout is global (readout_scope_local = 0), so a mid-circuit readout images the data atoms too, and no channel models what that does to them (a projective or shelved channel is deferred to v0.3): the compiler refuses such a circuit (L3-GLOBAL-READOUT) unless a study or check allows it, and then charges the data atoms nothing for the imaging", 0, 0.05, "readout"))
    a(P("reset_duration_us", 50.0, "us", "assumed", "", "optical pumping into |0>; no reset duration reported, so the Rb value is kept. Radnaev's 10 ms of optical pumping (p.13, Methods 6.2) is the first step of initial state preparation, into the stretched state before cooling and microwave transfer, and is not a reset", 1, 1000, "readout"))
    a(P("reset_loss_prob", 0.0, "1", "assumed", "", "atom loss during the reset; no figure reported; taken as 0, as for Rb", 0, 0.05, "readout"))
    a(P("readout_scope_local", 0.0, "1", "citation", RADNAEV, "FLAG: 0, every readout images the whole array (non-destructive global readout)", 0, 1, "readout", locator="p.7"))
    # ---- CZ benchmark (validation target, not input)
    a(P("cz_fidelity_measured", 0.9935, "1", "citation", RADNAEV, "CZ 99.35(4)%; 99.73(3)% post-selected on retention; fitted model loss |1>->L 0.39% per gate", 0.9, 1, "benchmark", locator="p.5, p.17"))
    return t
