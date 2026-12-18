# 02. Physical layer: atoms, traps, interaction, coherence, loss, motion, readout

Layer L1 of [01_architecture.md](01_architecture.md). This document fixes the physical model and the **parameter names, units and provenance** that the pulse and calibration layer ([03_pulse_calibration.md](03_pulse_calibration.md)) reads. Parameters come as **named device profiles**, one per published experiment (section 9). The default profile `rb87_evered2023` is a Rb-87 tweezer array of the Gemini type, with values from [Evered et al. 2023](https://arxiv.org/abs/2304.05420) (CZ gate, 53S Rydberg state) and [Bluvstein et al. 2023](https://arxiv.org/abs/2312.03982) (transport, local gates, mid-circuit readout). Sections 1 to 8 describe the default; numbers in them are its values. A value with no source carries the flag `assumed` and a reason; a value from ARC carries `computed` and the call that produced it.

Produced by this layer: the `PhysicalParameters` contract ([physical_parameters.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/physical_parameters.json), section 5.1 of the architecture). Consumed from the layer above: `CalibrationUpdate`, which changes entries in place and flips their source to `calibrated`. Code: [physical.py](../packages/oraql-atoms/src/oraql/physical/physical.py), profiles in [packages/oraql-atoms/src/oraql/physical/profiles/](../packages/oraql-atoms/src/oraql/physical/profiles/), atomic data in [atomic_data.py](../packages/oraql-atoms/src/oraql/physical/atomic_data.py). A full default document is in [PhysicalParameters_rb87.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/PhysicalParameters_rb87.json). Check log: [physical_check.log](physical_check.log).

## 1. Atoms and qubit encoding

- Species Rb-87. Qubit $|0\rangle = |5S_{1/2}, F{=}1, m_F{=}0\rangle$, $|1\rangle = |F{=}2, m_F{=}0\rangle$, a clock pair split by 6834.68 MHz.
- Rydberg state $|r\rangle = |53S_{1/2}\rangle$, reached from $|1\rangle$ through the intermediate $|6P_{3/2}\rangle$ with 420 nm and 1013 nm light, detuning $\Delta/2\pi = 7.8$ GHz. At large $\Delta$ this is an effective two-level coupling $|1\rangle \leftrightarrow |r\rangle$ with Rabi frequency $\Omega$ (`rabi_two_photon_mhz`, 4.6 MHz). $|0\rangle$ is not coupled.
- The model has four levels per atom: $|0\rangle, |1\rangle, |r\rangle$ and a sink $|L\rangle$ that stands for every state outside the qubit. Leaving the qubit subspace is treated as loss (section 6).

## 2. Array, traps and zones

| Item | Definition | Schema field |
|---|---|---|
| Site | trap position $(x,y)$ in um, with zone and trap type | `Site.x`, `Site.y`, `Site.zone`, `Site.trap` |
| Trap type | `slm` (static, 850 nm), `aod` (mobile, 810 nm, rearrangement and transport), `tweezer_array` (generic) | `Site.trap` |
| Zones | `storage` (idle data, long coherence), `entangling` (pairs at gate spacing, global Rydberg beam), `readout` (imaging) | `Site.zone` |
| Gate pair | two atoms at `gate_spacing_um` = 2 um in an entangling zone | parameter |
| Register import | Pulser `Register` JSON maps to `Site` list and back (survey row 5) | adapter |

Geometry rule the scheduler (document 04) must enforce: atoms not in the same gate pair stay outside the blockade region of the pair. Section 3 gives the distances.

## 3. Rydberg interaction

van der Waals shift between two atoms in $|r\rangle$ at distance $r$:

$$\frac{V(r)}{2\pi} = \frac{C_6/2\pi}{r^6}, \qquad R_b = \left(\frac{C_6}{\hbar\,\Omega}\right)^{1/6}\ \text{(definition: } V(R_b) = \hbar\Omega\text{)}.$$

$C_6/2\pi = 28.8\ \text{GHz}\,\mu\text{m}^6$ is not quoted in the papers. It is **derived** from the reported $V(2\,\mu\text{m})/2\pi \approx 450$ MHz of Evered et al.: $450\ \text{MHz} \times 2^6\ \mu\text{m}^6 = 28.8\ \text{GHz}\,\mu\text{m}^6$. ARC 3.10.2 gives 31.27 GHz um^6 for the 53S pair (ratio 1.086, [atomic_data.log](atomic_data.log)), so the measured interaction is 8% below the perturbative value. The entry keeps the measured, derived value because it is what the gate saw.

Computed by [physical.py](../packages/oraql-atoms/src/oraql/physical/physical.py) (log: [physical_check.log](physical_check.log)):

| Distance $r$ (um) | $V(r)/2\pi$ (MHz) | $V/\hbar\Omega$ | Meaning |
|---|---|---|---|
| 2.0 | **450.00** | 97.8 | gate pair, strongly blockaded |
| 3.0 | 39.51 | 8.6 | |
| **4.293** | **4.600** | 1.0 | blockade radius $R_b$, stated value used in the parameter table |
| 4.0 | 7.03 | 1.5 | a spectator at 2x gate spacing is still inside the interaction range |
| 6.0 | 0.617 | 0.13 | |
| 8.0 | 0.110 | 0.024 | |
| 10.0 | 0.029 | 0.006 | |

**At the stated blockade radius $R_b = 4.293\ \mu$m the interaction is 4.60 MHz, equal to $\Omega/2\pi$ by definition.** At the 2 um gate spacing it is 450 MHz, so the residual blockade error of the gate is $O((\Omega/V)^2)$ (measured: 0.006% average fidelity in the noiseless run of document 03). Because $V \propto r^{-6}$, a position spread $\sigma_r$ gives $\delta V/V = 6\sigma_r/r$, 15% for 0.05 um at 2 um. V stays far above $\Omega$, but the pulse is tuned at the gate spacing, so the spread still costs a little; since 2026-11-16 the record's CZ is averaged over the pair distance, $\sqrt{2}$ `position_sigma_um` rms (document 03, CalibrationRecord 0.7 `position_spread`). Distance $r = 9.25$ um gives $V = \Omega/100$, which is the separation at which a spectator pair is blockade-free to 1%.

## 4. Coherence, decay and the four loss mechanisms

| Mechanism | Parameters | Effect in the model | PPVM channel after the twirl |
|---|---|---|---|
| Ground-state dephasing | `t2_ground_us` (echoed), `t2star_ground_us` (Ramsey) | $L = \sqrt{1/2T_2}\,Z$ on the qubit | `pauli_error` with $p_z$ |
| Ground-state relaxation | `t1_ground_us` | amplitude damping on the qubit | $p_x = p_y$ and part of $p_z$ |
| Rydberg decay | `rydberg_lifetime_us`, branching `rydberg_branch_*` | $|r\rangle \to |L\rangle, |1\rangle, |0\rangle$ at $1/T_1$ | loss and Pauli noise |
| Rydberg dephasing | `t2star_rydberg_us` | quasi-static Gaussian detuning noise, coherence $e^{-(t/T_2^*)^2}$ | $p_z$ and loss (a missed de-excitation is leakage) |
| Intermediate-state scattering | `rabi_lower_mhz`, `rabi_upper_mhz`, `intermediate_detuning_ghz`, `intermediate_lifetime_ns`, `intermediate_branch_*` | rate $\gamma_{sc} = (\Omega_i/2\Delta)^2/\tau_e$ from $|1\rangle$ and $|r\rangle$ | loss and Pauli noise |
| Trap loss (vacuum) | `trap_lifetime_s` | $p_{loss}(t) = 1 - e^{-t/\tau_{trap}}$ | `loss_channel` on idle |
| Transport loss | `move_loss_prob`, `move_duration_us` | one loss event per move | `loss_channel` |
| Imaging loss | `readout_loss_prob` | loss during readout | `loss_channel` before `measure` |

Rydberg decay branching and lifetimes follow Extended Data Fig. 3a of Evered et al. The 88 us lifetime is their measured $T_1$ with the 1013-nm scattering lifetime subtracted; ARC gives 72.6 us at 300 K and 155 us radiative for 53S, against the 170 us radiative value Evered rescale from the literature. The exponential Lindblad stand-in is wrong for the Rydberg dephasing, because a quasi-static distribution has a Gaussian, not exponential, decay. The twirl module therefore averages the superoperator over a static detuning with $\sigma = \sqrt{2}/T_2^*$ (Gauss-Hermite, 9 nodes, converged to $10^{-15}$ against 15 nodes). Using an exponential decay with the same $T_2^*$ gave 1.6% loss per atom in the first trial, an order of magnitude above the loss and leakage in Evered's budget (about 0.2%), which is why the quasi-static form is used.

## 5. Motion

Atoms sit at temperature `atom_temperature_uk` (5 uK, assumed) in `trap_depth_mk` (1 mK) traps. Evered et al. give ~10 uK; at 10 uK the cold motion alone would limit the ground-state $T_2^*$, through the trap light shift, below the assumed `t2star_ground_us`, which is the total of every static detuning and cannot be longer. The temperature was lowered on 2026-11-26 so that it leaves room for the rest (L1's check now enforces the bound); the trap frequency stays the one computed from the cited 10 uK, now `assumed` because the profile's own temperature no longer gives it, so the radial occupation falls below the cited 1 to 2. The bound counts the two radial axes and the axial mode along the tweezer beam, `trap_freq_axial_khz` (PhysicalParameters 0.9), computed from the trap depth, the radial frequency and the tweezer wavelength for a Gaussian beam; at its low frequency the axial mode is nearly classical and adds about half as much light-shift variance again as the two radial axes together (Rb and Cs). Moves heat only the radial axes. Three effects reach the error model:

1. Position spread changes $V(r)$, see section 3. Entry `position_sigma_um` is computed from the temperature and the trap frequency (it was assumed, 0.05 um, at 10 uK); L1's check holds it within 25% of the thermal spread $\sqrt{k_B T/m}/\omega$ of `atom_temperature_uk` and `trap_freq_radial_khz`. The record's CZ is averaged over the pair distance it spreads, and an atom whose moves added quanta spreads further: $2 x_0^2$ more variance per quantum along the move, of which `move_pair_share` (assumed, 1/2, the in-plane orientation average, decided 2026-11-16) lies along the pair.
2. A transport takes `move_duration_us` (about 200 us between gates in Bluvstein et al.). Free shuttling has "essentially no fidelity cost"; an SLM-AOD transfer has infidelity (dephasing plus loss) of at most 0.1%, which `move_loss_prob` uses as an upper bound. The added motional quanta (`move_heating_quanta`) stay `assumed`, because neither paper reports a per-move number. The added quanta dephase the atom through the light shift of its tweezer (`trap_light_shift_ratio`, computed from `tweezer_wavelength_nm` and the D lines, PhysicalParameters 0.8; it replaced an unsourced Z error per quantum, `move_heating_kappa`, on 2026-11-25) and raise its later CZs, and `reset_recools_motion` (an assumed flag, 1) states that a reset also recools the motion, so the added quanta restart from 0 at each reset. Two more transport entries (PhysicalParameters 0.2, 2026-11): `transport_available` is a flag, 1 for this zoned architecture and 0 for a static array, for which the native layer refuses a program that needs a move (`L3-NO-TRANSPORT`). The Cs profile sets it to 1 by assumption (decided 2026-11-03): Radnaev et al.'s array is static, but AOD transport is feasible for Cs, so it takes Rb's move values, all `assumed`; `r_move_min_um` (assumed, 2 um, the partner spacing) is the smallest distance two atoms may come during a move pass (rule c of document 04, section 4).
3. Doppler shift of the Rydberg beams is part of the measured `t2star_rydberg_us`, as Evered et al. state. L1 derives its width per atom (below), and the twirl makes that part independent per atom.

## 6. Readout

Global pushout plus imaging has a combined fidelity of about 99.83% (Evered et al., p.9); local imaging of 500 us in the readout zone about 99.8% (Bluvstein et al.). Neither paper gives the flip asymmetry or the imaging loss, so `readout_flip_0to1`, `readout_flip_1to0` (each half of $1-F$) and `readout_loss_prob` are `assumed`. Lost atoms read as dark, which the native layer reports as `LOST`, distinguishable from `ZERO` only if the hardware supports loss detection (document 04). Local imaging adds at most 0.1% decoherence per exposure to spectator data qubits (`local_imaging_dephasing`). Reset uses optical pumping with fidelity 99.7 to 99.8% (`reset_error` = 0.25%, an X-type error); its duration `reset_duration_us` and loss `reset_loss_prob` are not reported and stay `assumed` (50 us, the value document 03 had fixed before, and 0). `readout_scope_local` (a flag) says whether a readout images only the readout zone (1, Bluvstein et al.) or the whole array (0, the Cs profile). Z rotations are frame changes here, so `local_rz_duration_us` and `local_rz_error` are 0; a profile with a physical light-shift Z rotation (the Cs profile, 0.25 us and 9.8e-4) gives both, and document 03 then makes `rz` a physical op.

## 7. Parameter schema

Each row is one `ParameterEntry` of the `PhysicalParameters` document: `name`, `value`, `unit`, `source` in {`citation`, `computed`, `assumed`, `calibrated`}, plus `citation` and `locator` (figure, table or page) when the source is a citation, `method` (package, version, call) when it is computed, and `note` for derivations, bounds and the reason for every assumption. `valid_lo` and `valid_hi` are in the JSON document. "Citation" entries marked "derived" are computed from cited numbers and the derivation is in the note column. Unit strings: `us` microseconds, `um` micrometres, `MHz` and `GHz` mean $f$ (divide by $2\pi$ for angular, multiply by $2\pi$ for rad/us), `1` dimensionless.

| Name | Value | Unit | Source | Citation or method, locator, note |
|---|---|---|---|---|
| `hyperfine_splitting_mhz` | 6834.68 | MHz | citation | https://steck.us/alkalidata (Rb-87 D line data). 5S1/2 F=1 to F=2; qubit /0>=F=1,mF=0, /1>=F=2,mF=0 |
| `atom_mass_amu` | 86.9092 | amu | citation | https://steck.us/alkalidata (Rb-87 D line data). Rb-87 mass |
| `rydberg_n` | 53 | 1 | citation | arXiv:2304.05420 (p.10). /r> = 53S1/2 |
| `c6_ghz_um6` | 28.8 | GHz*um^6 | citation | arXiv:2304.05420 (p.10). C6/2pi, derived: V(2 um)/2pi = 450 MHz => 450 MHz x 2^6 um^6; ARC 3.10.2 gives 31.27 (ratio 1.086, design/atomic_data.log) |
| `rprime_blockade_factor` | 1 | 1 | assumed | shift of a partner's /r> by an atom in /R'> (moved by black-body transfer to a neighbouring Rydberg state), in units of V: the resonant nS-nP dipole-dipole interaction is at least the nS-nS van der Waals shift, so it blockades at least as well |
| `gate_spacing_um` | 2 | um | citation | arXiv:2304.05420 (p.10). atom separation at the gate site |
| `rabi_two_photon_mhz` | 4.6 | MHz | citation | arXiv:2304.05420 (p.10, Ext. Data Fig. 4). Omega/2pi, two-photon ground-Rydberg |
| `rabi_lower_mhz` | 237 | MHz | citation | arXiv:2304.05420 (p.10). Omega_420/2pi, ground to intermediate 6P3/2 |
| `rabi_upper_mhz` | 303 | MHz | citation | arXiv:2304.05420 (p.10). Omega_1013/2pi, intermediate to Rydberg |
| `intermediate_detuning_ghz` | 7.8 | GHz | citation | arXiv:2304.05420 (Ext. Data Fig. 4). /Delta//2pi from 6P3/2 |
| `rydberg_lower_wavelength_nm` | 420 | nm | citation | arXiv:2304.05420 (p.9). ground to intermediate 6P3/2, sigma+ polarized |
| `rydberg_upper_wavelength_nm` | 1013 | nm | citation | arXiv:2304.05420 (p.9). intermediate 6P3/2 to 53S1/2, sigma- polarized |
| `rydberg_beam_angle_deg` | 180 | deg | assumed | angle between the propagation directions of the two Rydberg beams; 180 = counter-propagating, which gives the smallest Doppler wavevector /k_420 - k_1013/; not stated in Evered |
| `t2_ground_us` | 1e+06 | us | citation | arXiv:2312.03982 (p.2). T2 > 1 s with spin echo (lower bound) |
| `t2star_ground_us` | 10000 | us | assumed | Ramsey T2* of the hyperfine qubit without echo, ~10 ms; not given in either paper. The total of every static detuning, so no longer than the 10.6 ms the cold motion allows at atom_temperature_uk (oraql.physical.physical.thermal_t2star_us; L1's check) |
| `t1_ground_us` | 6e+07 | us | assumed | hyperfine population relaxation, ~1 min, no scattering; negligible against T2 |
| `t2star_rydberg_us` | 3 | us | citation | arXiv:2304.05420 (p.4, p.12). ground-Rydberg T2*, quasi-static Gaussian detuning noise |
| `rydberg_lifetime_us` | 88 | us | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). measured T1 of 53S with the 1013-nm scattering lifetime subtracted; ARC 3.10.2 at 300 K gives 72.6 us |
| `rabi_rel_sigma` | 0.01 | 1 | assumed | shot-to-shot relative 1 sigma of the two-photon Rabi frequency, constant during a gate; Evered name 1013-nm intensity fluctuations (p.15) but give no number; typical stabilised Rydberg lasers give ~1% (Omega ~ sqrt(I_lower I_upper), so 1% of Omega is ~1.4% rms intensity per beam) |
| `laser_linewidth_khz` | 1 | kHz | assumed | FWHM of white (fast) two-photon frequency noise beyond the quasi-static part already in t2star_rydberg_us; not reported; cavity-locked Rydberg lasers are typically ~1 kHz |
| `intermediate_lifetime_ns` | 110 | ns | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). 6P3/2 lifetime used in their simulation; ARC 3.10.2 gives 118.1 ns |
| `rydberg_branch_loss` | 0.894 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). Rydberg decay to states outside the qubit, eta_r->L |
| `rydberg_branch_to_1` | 0.053 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). Rydberg decay into /1> |
| `rydberg_branch_to_0` | 0.053 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). Rydberg decay into /0> |
| `intermediate_branch_loss` | 0.6142 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). intermediate-state decay outside the qubit |
| `intermediate_branch_to_1` | 0.2504 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). intermediate-state decay into /1> |
| `intermediate_branch_to_0` | 0.1354 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). intermediate-state decay into /0> |
| `rydberg_branch_bbr_fraction` | 0.6381 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). share of rydberg_branch_loss that is black-body transfer to other Rydberg states (the atom stays Rydberg: it still blockades and is ejected); the rest is radiative decay to the 6 non-qubit ground sublevels. Evered's lifetime has radiative (170 us) and black-body (128 us) parts, so black-body is 0.5705 of all Rydberg decay, 0.5705/0.894 of the branch |
| `rydberg_ejection_us` | 0 | us | assumed | time for the tweezer to eject an atom left in the Rydberg manifold after a gate, competing with its radiative decay; 0 = at once (Evered's assumption: population left in the Rydberg state is atom loss). Traps are off only during the gate and recapture within ~3 us (Evered Fig. 2), and the free-electron ponderomotive hill rolls an atom off in a few us to ~15 us |
| `leak_trapped_fraction` | 1 | 1 | assumed | fraction of the decays to ground sublevels outside the qubit (radiative Rydberg decay, intermediate state, Raman) that leave the atom trapped (leakage) rather than lost; these decays land in ground sublevels, so 1. Black-body transfer to other Rydberg states is split off by rydberg_branch_bbr_fraction |
| `leak_reads_one` | 0.6667 | 1 | assumed | probability that a leaked atom reads as /1>: pushout readout removes F=2, and a leaked atom is spread evenly over the 6 non-qubit sublevels, 4 of them in F=2 |
| `trap_lifetime_s` | 10 | s | citation | arXiv:2304.05420 (p.9). background loss 0.25% before and 0.1% after the circuit, 'dominated by a 10s vacuum lifetime' |
| `trap_depth_mk` | 1 | mK | citation | arXiv:2304.05420 (p.9). ~1 mK deep traps |
| `atom_temperature_uk` | 5 | uK | assumed | Evered et al. (p.9) give ~10 uK after cooling, radial n ~ 1-2. Lowered to 5 uK (decided 2026-11-26) because at 10 uK the cold motion alone, through the trap light shift, limits T2* to 5.2 ms, below the assumed t2star_ground_us of 10 ms; at 5 uK it allows 10.6 ms over the two radial axes and the axial one (oraql.physical.physical.thermal_t2star_us), leaving about 30 ms for other dephasing. At the kept trap frequency the radial n is 0.58, below the cited 1-2 |
| `trap_freq_radial_khz` | 104.2 | kHz | assumed | radial trap frequency computed from Evered's cited ~10 uK at radial n = 1.5 (p.9; k_B T = h f (n + 1/2), 83 to 139 kHz over the cited n = 1 to 2), consistent with ~1 mK deep traps, and kept when atom_temperature_uk was lowered to 5 uK (decided 2026-11-26), where it gives radial n 0.58: no longer computed from the profile's own temperature. Sets the motional quanta a move adds (oraql.contracts.transport); the moving AOD tweezer is assumed as stiff as the static one (decided 2026-11-14) |
| `move_k_share` | 0.333333 | 1 | assumed | share of a move's added motion (along the move, in the array plane) that lies along the Rydberg beams' k_eff, the cos^2 of the angle between them; no profile gives the beam geometry against the move axis, so 1/3, the average over orientations (decided 2026-11-15). The CZ's Doppler width takes h f_trap * share per added quantum on top of k_B T (oraql.physical.physical.doppler_sigma_rad_us) |
| `move_pair_share` | 0.5 | 1 | assumed | share of a move's added motion (along the move, in the array plane) that lies along the axis of the atom's next CZ pair (also in the plane), the cos^2 of the angle between them; the quanta are mostly L1's heating per transfer, whose direction no profile gives, so 1/2, the average over in-plane orientations (decided 2026-11-16). The CZ pays for the wider spread of the pair distance, 2 x0^2 n share more variance per atom (oraql.physical.physical.position_sigma_pair_um; the record's cz `heating`) |
| `move_duration_us` | 200 | us | citation | arXiv:2312.03982 (p.13). free-space AOD move between gates, ~200 us, cubic profile |
| `move_loss_prob` | 0.001 | 1 | citation | arXiv:2312.03982 (p.13). upper bound: SLM-AOD transfer infidelity (dephasing plus loss) <~ 0.1%; free shuttling 'essentially no fidelity cost' |
| `move_heating_quanta` | 0.1 | 1 | assumed | mean added vibrational quanta per move; no per-move figure in either paper |
| `tweezer_wavelength_nm` | 850 | nm | citation | arXiv:2304.05420 (p.9). optical tweezers at 850 nm; with the hyperfine splitting and the D lines it sets how far a trap shifts the qubit (trap_light_shift_ratio) |
| `trap_light_shift_ratio` | 0.000241563 | 1 | computed | hyperfine splitting x sum(g/D^2) / sum(g/D) over D1 (g = 1) and D2 (g = 2), D the detuning from tweezer_wavelength_nm (oraql.physical.derived.trap_light_shift_ratio). differential over mean light shift of the qubit in the tweezer: each radial motional quantum shifts the qubit by this times pi times trap_freq_radial_khz (half an oscillator quantum of mean potential energy), so a hotter atom dephases (oraql.contracts.idle.heat_variance). The moving tweezer is assumed to shift the qubit as the static one does |
| `trap_freq_axial_khz` | 21.1 | kHz | computed | oraql.physical.derived.trap_freq_axial_khz: w0 = sqrt(4 U / m) / (2 pi f_r), f_z = f_r lambda / (sqrt(2) pi w0). axial trap frequency (along the tweezer beam) of a Gaussian tweezer of trap_depth_mk and trap_freq_radial_khz at tweezer_wavelength_nm: waist w0 = 0.94 um, f_z = f_r lambda / (sqrt(2) pi w0). Its quanta at atom_temperature_uk (n_z = 4.45) dephase the cold atom through the trap light shift with the radial ones (oraql.physical.physical.thermal_t2star_us); moves heat only the radial axes. Not given by Evered et al.; belongs in L0 once the beam model gives it |
| `move_max_accel_um_us2` | 0.0022 | um/us^2 | assumed | peak AOD acceleration for compile option move_timing='distance' (sine-acceleration profile, T = sqrt(2 pi d / a)); chosen so a move of one site_pitch_um (15 um) takes ~200 us, the move_duration_us figure; no measured value |
| `move_min_duration_us` | 20 | us | assumed | shortest move pass for move_timing='distance' (a few trap periods, so short moves stay adiabatic) |
| `reset_recools_motion` | 1 | 1 | assumed | FLAG (decided 2026-10-15, not from a paper): 1 means the optical-pumping reset also recools the motion, so added quanta restart from 0 at every reset; L3 checks the heating range between resets |
| `transport_available` | 1 | 1 | citation | arXiv:2312.03982 (p.13). FLAG: 1 means atoms are moved mid-circuit by AOD tweezers (zoned architecture); 0 makes L3 refuse a program that needs a move (L3-NO-TRANSPORT) |
| `r_move_min_um` | 2 | um | assumed | smallest distance between two atoms during a move pass (04 section 4, rule c); below it a moving tweezer can pick up or heat a neighbour. No measured value; set to gate_spacing_um so the approach of a CZ partner is allowed and anything closer is flagged |
| `move_partner_dip_frac` | 0.05 | 1 | assumed | how far below their spacing two atoms meeting or parting (CZ partners) may come on the way, as a fraction of it (rule c, 04 section 4): two straight paths converging on their spacing at an angle dip below it before they arrive. Decided 2026-11-13: 5%; the check circuits dip at most 3.0% (scripts/full_dm.py and check_circuits on Rb, 1.94 um against 2 um), and without it the lane-routing motion compiler routes those approaches around through the lanes. Atoms that do not meet or part keep the full r_move_min_um. No measured value |
| `feedforward_latency_us` | 100 | us | assumed | classical decision latency between the end of a readout and an operation that depends on it (04 section 6); 0.1 ms decided 2026-10-15 |
| `position_sigma_um` | 0.0334 | um | computed | oraql.physical.derived.position_sigma_um: sqrt(k_B T / m) / (2 pi trap_freq_radial_khz), T = atom_temperature_uk. rms radial position spread of the cold atom (dV/V = 6 dr/r); the cold spread of the CZ pair's distance (the record's cz `position_spread`). Was 0.05 um, assumed at 10 uK; computed since the temperature was lowered (2026-11-26) |
| `zone_readout_y_um` | -40 | um | assumed | y of the readout zone R; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_storage_y_um` | -20 | um | assumed | y of the storage zone S; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_e1_y_um` | 0 | um | assumed | y of the entangling zone E1 (cat preparation); the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_e2_y_um` | 40 | um | assumed | y of the entangling zone E2 (data); the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_half_width_um` | 5 | um | assumed | an atom with /y - y_zone/ below this is in the zone and its beam; the beam's tail outside it is checked against L0's beam model by scripts/halo_check.py |
| `site_pitch_um` | 15 | um | assumed | x spacing of the sites in the entangling zones; L3 requires at least r_min + gate_spacing_um (04 section 2, rule 3) |
| `storage_pitch_um` | 10 | um | assumed | x spacing of the storage and readout sites; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `storage_offset_um` | 5 | um | assumed | x of the first storage and readout site, half a storage pitch off the entangling columns |
| `global_pulse_duration_us` | 1 | us | citation | arXiv:2312.03982 (p.12). global Raman pi/2 pulse, Rabi ~1 MHz |
| `local_pulse_duration_us` | 5 | us | citation | arXiv:2312.03982 (p.13). local pi/2 per row, 5-8 us (lower end used) |
| `local_rz_duration_us` | 0 | us | assumed | Z rotations are virtual: a phase change of the later Raman pulses (frame change), so they take no time; L2 then writes a virtual rz |
| `local_rz_error` | 0 | 1 | assumed | a frame change has no error |
| `single_qubit_depol_error` | 0 | 1 | assumed | residual control error; Evered attribute the whole single-qubit error to Raman scattering (row below), so 0 here |
| `raman_scattering_error` | 0.0003 | 1 | citation | arXiv:2304.05420 (p.9). global BB1 rotations F = 99.97%, 'consistent with the Raman scattering limit at our 180 GHz detuning' |
| `raman_loss_fraction` | 0.5 | 1 | assumed | share of the Raman scattering rate that takes the atom out of the qubit (spontaneous Raman to the other hyperfine sublevels, the sink); applied to local pulses too, although raman_scattering_error is cited for the global BB1 rotations |
| `raman_dephasing_fraction` | 0.25 | 1 | assumed | Rayleigh share of the Raman scattering rate, as the rate of the dephasing operator /0><0/ - /1><1/; the rest of the scattering is not charged |
| `readout_duration_us` | 500 | us | citation | arXiv:2312.03982 (Fig. 1c). imaging time |
| `readout_fidelity` | 0.9983 | 1 | citation | arXiv:2304.05420 (p.9). combined pushout and imaging fidelity ~99.83% |
| `readout_flip_0to1` | 0.00085 | 1 | assumed | half of 1-F; split between 0to1 and 1to0 not reported |
| `readout_flip_1to0` | 0.00085 | 1 | assumed | half of 1-F |
| `readout_loss_prob` | 0.001 | 1 | assumed | atom loss during imaging; pushout readout is destructive for /1>, no figure for /0> |
| `reset_error` | 0.0025 | 1 | citation | arXiv:2304.05420 (p.9). optical pumping fidelity ~99.7-99.8%, X-type error after reset |
| `reset_duration_us` | 50 | us | assumed | optical pumping into /0>; no duration reported; 50 us is the value L2 had hard-coded before 2026-11 |
| `reset_loss_prob` | 0 | 1 | assumed | atom loss during the reset; no figure for the reset alone (Evered p.14: 0.35(5)% lost over the whole sequence, an upper bound); optical pumping scatters a few photons in a deep trap, so taken as 0 |
| `readout_scope_local` | 1 | 1 | citation | arXiv:2312.03982 (p.14). FLAG: 1 means a readout images only the atoms in the readout zone (local mid-circuit imaging); 0 means every readout images the whole array |
| `local_imaging_dephasing` | 0.001 | 1 | citation | arXiv:2312.03982 (Fig. 1c). data-qubit decoherence per local imaging, <= 0.1% |
| `cz_fidelity_measured` | 0.9948 | 1 | citation | arXiv:2304.05420 (p.3, Fig. 2). time-optimal CZ, 99.48(2)%. Validation target for the twirl, not a model input |
| `blockade_radius_um` | 4.2931 | um | computed | oraql.physical.physical.blockade_radius_um: (C6/Omega)^(1/6). derived, never stored: V(R_b) = Omega |
| `doppler_sigma_rad_us` | 0.191534 | rad/us | computed | oraql.physical.physical.doppler_sigma_rad_us: k_eff sqrt(k_B T / m). derived, never stored: rms Doppler detuning of one atom, independent per atom; oraql.pulse.twirl option doppler='per_atom' |

Counts: 78 entries, 37 `citation`, 3 `computed`, 38 `assumed`, 0 `calibrated`.

`blockade_radius_um` is not stored: the document carries it as a `computed` entry from $(C_6/\Omega)^{1/6}$, so it cannot disagree with the two inputs.

Rules, enforced by [physical.py](../packages/oraql-atoms/src/oraql/physical/physical.py) for every profile: every profile defines exactly the core names; every entry has a unit; every `citation` has a reference, every `computed` entry a method and a function in [derived.py](../packages/oraql-atoms/src/oraql/physical/derived.py) that reproduces its stored value from the other entries (so an entry whose inputs changed cannot stay stale), every `assumed` entry a reason; `valid_lo <= value <= valid_hi`; both branching sets sum to 1; the two readout flips sum to $1-F$; in the default profile $V(2\ \mu\text{m}) = 450$ MHz to $10^{-9}$.

## 8. Limits and what was not checked

- $C_6$ is derived from one quoted interaction value per profile. ARC reproduces it to 9% (Rb 53S) and 12% (Cs 69S), both above experiment; pairinteraction was not run.
- The Rydberg level model has one Rydberg state. Evered et al. include the $m_J = -1/2$ state 24 MHz below, which contributes 0.06 to 0.15% to their CZ error. It is absent here and appears in the gap discussion of document 03.
- 38 entries of the default profile are `assumed`. The ones that matter for the CZ twirl (`t2star_rydberg_us`, `rydberg_lifetime_us`, branching, scattering inputs) are cited. The assumed ones control ground-state $T_1$ and $T_2^*$, heating, position spread, the readout split, imaging loss, the two leakage entries (how many decays outside the qubit stay trapped, and how a leaked atom reads) and the eight array-geometry entries L3 places atoms from (`zone_*_y_um`, `zone_half_width_um`, `site_pitch_um`, `storage_pitch_um`, `storage_offset_um`). The geometry is the zoned layout of 04 section 2, not a paper's: `site_pitch_um` must be at least $r_{min}$ plus `gate_spacing_um` (rule 3), which the Cs profile's pitch is derived from.
- `t2_ground_us` is a lower bound (">1 s"), so idle dephasing in the channel table is an upper bound for echoed storage.
- Intermediate-state scattering uses the lowest-order rate $(\Omega_i/2\Delta)^2/\tau_e$, not the full 8-level model of Evered et al.

## 9. Device profiles

A profile is one module in [packages/oraql-atoms/src/oraql/physical/profiles/](../packages/oraql-atoms/src/oraql/physical/profiles/) and one `PhysicalParameters` document ([schemas/examples/](../packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/), `PhysicalParameters_<profile_id>.json`). `physical.load(profile_id)` returns it as an immutable `Params`, which the twirl, calibration and density-matrix code take as `params`; L3 reads the `PhysicalParameters` document instead. A derived profile copies its base and overrides only what its paper reports; inherited entries say so in their note.

| Profile | Species | Device | References | Entries | citation | computed | assumed |
|---|---|---|---|---|---|---|---|
| `rb87_evered2023` (default) | Rb87 | Rb-87 Gemini-type array, 53S CZ (Evered 2023) | arXiv:2304.05420, arXiv:2312.03982 | 78 | 37 | 3 | 38 |
| `rb87_bluvstein2024` | Rb87 | Rb-87 zoned logical processor (Bluvstein 2024) | arXiv:2312.03982, arXiv:2304.05420 | 78 | 37 | 3 | 38 |
| `cs133_radnaev2024` | Cs133 | Cs-133 individually addressed array, 69S CZ (Radnaev 2024) | arXiv:2408.08288, arXiv:2007.12016, arXiv:2304.05420 | 78 | 30 | 5 | 43 |

### 9.1 Twirl on each profile

[check_profiles.py](../scripts/check_profiles.py) runs the unchanged L2 twirl (time-optimal two-pulse CZ) on every profile (log: [profile_checks.log](profile_checks.log)). The Bloqade column holds the default channels of `bloqade-circuit` (survey row 1), summed over $p_x+p_y+p_z$; they are a comparison, not an input.

| Quantity | `rb87_evered2023` | `rb87_bluvstein2024` | `cs133_radnaev2024` | Bloqade 0.15.3 default |
|---|---|---|---|---|
| CZ $1-F$, model (%) | 0.331 | 0.331 | 0.392 |  |
| CZ $1-F$, measured (%) | 0.520 | 0.500 | 0.650 |  |
| CZ Pauli sum | 1.71e-03 | 1.71e-03 | 1.42e-03 | 4.49e-03 |
| CZ loss per atom | 1.30e-03 | 1.30e-03 | 1.86e-03 | 0.0e+00 |
| $V/\Omega$ at gate spacing | 97.8 | 97.8 | 3.4 |  |
| CZ duration (us) | 0.2970 | 0.2970 | 0.4189 |  |
| `rx` Pauli sum (+ loss) | 7.76e-05 (+1.5e-04) | 3.57e-04 (+3.5e-04) | 1.18e-03 (+0.0e+00) | 1.23e-03 |
| `global_r` Pauli sum | 7.55e-05 | 3.55e-04 | 2.00e-04 | 1.95e-04 |
| `move` Pauli sum (+ loss) | 1.01e-04 (+1.0e-03) | 6.75e-05 (+1.0e-03) | 3.65e-05 (+1.0e-03) | 4.07e-03 (+0.0e+00) |
| idle loss per ms | 1.00e-04 | 1.00e-04 | 3.85e-05 |  |

Every profile whose protocol is exact without noise (`rb87_evered2023`, `rb87_bluvstein2024`, `cs133_radnaev2024`) gives a model CZ error of 0.60 to 0.66 of the measured one, with laser noise at its assumed values (1% Rabi, 1 kHz; section 9.2). The missing part is common to the profiles: other Rydberg Zeeman states, calibration error and laser noise above the assumed level. The Cs gate (`sinusoid_v3p43`, from `oraql.pulse.cz_optimize`) is a pure sinusoidal phase profile re-optimised for $V/\Omega$ = 3.4; its length, 7.90/$\Omega$, agrees with the 7.85/$\Omega$ sinusoidal-phase pulse of the experiment. The `F_avg` of the twirl assumes trace preservation and so misses leakage/5; the leak-aware value is in profile_checks.json. 

**Per-atom Doppler (twirl option `doppler`, default `"per_atom"` since 2026-11-02).** Option `"common"` gives both atoms of a CZ one quasi-static detuning, the whole measured $T_2^*$. Physically each atom's Doppler shift $k_\mathrm{eff} v$ is its own; only laser frequency and light-shift noise are common to a pair, and a common detuning never drives the antisymmetric state $(|1r\rangle - |r1\rangle)/\sqrt{2}$. L1 derives the Doppler width from `atom_temperature_uk`, `atom_mass_amu` and the two Rydberg beams (`rydberg_*_wavelength_nm`, `rydberg_beam_angle_deg`; the derived entry `doppler_sigma_rad_us`), and `physical.detuning_noise` leaves the rest of the measured $T_2^*$ as the common part. `seg_superop` averages over the pair's mean detuning (`n_gh` nodes) and half their difference (`N_GH_D` = 3 nodes, enough since the difference is small; mirror nodes are the same map with the atoms exchanged), so a CZ record costs about twice the common one. When the Doppler width alone exceeds the measured $T_2^*$, the common part is 0 and the record's approximation note says by how much. The table compares the two on every profile.

| Quantity | `rb87_evered2023` | `rb87_bluvstein2024` | `cs133_radnaev2024` |
|---|---|---|---|
| Doppler width per atom (rad/us) | 0.1915 | 0.1915 | 0.0975 |
| Doppler share of the $T_2^*$ variance | 0.17 | 0.17 | 1.07 |
| CZ $1-F$, common (%) | 0.313 | 0.313 | 0.369 |
| CZ $1-F$, per atom (%) | 0.331 | 0.331 | 0.377 |
| $p_{IZ}$, common / per atom | 4.45e-04 / 5.37e-04 | 4.45e-04 / 5.37e-04 | 4.13e-04 / 4.52e-04 |
| $p_{ZZ}$, common / per atom | 5.24e-04 / 4.89e-04 | 5.24e-04 / 4.89e-04 | 6.47e-05 / 5.60e-05 |
| CZ loss per atom, common / per atom | 1.262e-03 / 1.298e-03 | 1.262e-03 / 1.298e-03 | 1.799e-03 / 1.813e-03 |

### 9.2 Laser intensity and phase noise

No profile's paper quotes a laser-noise level, so `rabi_rel_sigma` (shot-to-shot relative Rabi error, 1%) and `laser_linewidth_khz` (white frequency noise FWHM, 1 kHz) are `assumed` everywhere. [laser_noise_sweep.py](../scripts/laser_noise_sweep.py) varies each one with the other held at its profile value (log: [laser_noise.log](laser_noise.log)). `rb87_bluvstein2024` has the same CZ inputs as `rb87_evered2023` and is not swept separately.

![CZ error against laser noise](fig/laser_noise.png)

CZ error $1-F_{avg}$ in %:

| Profile | CZ protocol | no laser noise | at assumed values | measured | $\sigma_\Omega$ = 0% | $\sigma_\Omega$ = 0.5% | $\sigma_\Omega$ = 1% | $\sigma_\Omega$ = 1.5% | $\sigma_\Omega$ = 2% | $\sigma_\Omega$ = 3% | 0 kHz | 1 kHz | 3 kHz | 10 kHz | 30 kHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `rb87_evered2023` | `time_optimal_two_pulse` | 0.264 | 0.331 | 0.520 | 0.307 | 0.313 | 0.331 | 0.361 | 0.403 | 0.522 | 0.288 | 0.331 | 0.417 | 0.716 | 1.562 |
| `cs133_radnaev2024` | `sinusoid_v3p43` | 0.274 | 0.377 | 0.650 | 0.336 | 0.346 | 0.377 | 0.428 | 0.499 | 0.703 | 0.315 | 0.377 | 0.501 | 0.932 | 2.146 |

Either term alone closes the gap to the measured CZ error in both profiles: about 3% shot-to-shot Rabi error, or a white-noise linewidth of roughly 3 to 5 kHz. The two are not separable from a CZ fidelity alone; a Rabi-oscillation decay (intensity, amplitude-dependent) and a spin-echo ground-Rydberg measurement (fast phase noise survives the echo, the quasi-static part in $T_2^*$ does not) would tell them apart. The sweep sets an upper bound: a laser noise level above the crossing points would make the model worse than the experiment.

### 9.3 ARC against the cited values

[atomic_data.py](../packages/oraql-atoms/src/oraql/physical/atomic_data.py) runs ARC (survey row 15) for the Rydberg and intermediate states of every profile (log: [atomic_data.log](atomic_data.log)). A profile uses an ARC value only where its paper quotes none (`computed`); otherwise ARC is a cross-check. The second table checks the C6 that Pulser (survey row 5) ships in its device specs.

| state | quantity | ARC | cited | ARC/cited | cited source |
|---|---|---|---|---|---|
| Rb87_53S | c6_ghz_um6 | 31.27 | 28.8 | 1.086 | arXiv:2304.05420 p.10, derived from V(2 um) = 450 MHz |
| Rb87_53S | rydberg_lifetime_us | 72.59 | 88 | 0.825 | arXiv:2304.05420 Ext. Data Fig. 3a, measured T1 minus 1013 scattering |
| Rb87_53S | rydberg_lifetime_rad_us | 155 | 170 | 0.912 | arXiv:2304.05420 Ext. Data Fig. 3a, rescaled to n=53 |
| Rb87_53S | intermediate_lifetime_ns | 118.1 | 110 | 1.074 | arXiv:2304.05420 Ext. Data Fig. 3a, value used in simulation |
| Cs133_69S | c6_ghz_um6 | 538 | 480.6 | 1.120 | arXiv:2408.08288 p.5, derived from V = 10.3 MHz at 6 um |
| Cs133_69S | rydberg_lifetime_us | 134.4 | - | - | not cited |
| Cs133_69S | rydberg_lifetime_rad_us | 328.6 | - | - | not cited |
| Cs133_69S | intermediate_lifetime_ns | 154.4 | - | - | not cited |

| Pulser device | Rb nS | C6 Pulser | C6 ARC | ARC/Pulser | min distance (um) |
|---|---|---|---|---|---|
| pulser-core 1.9.1 AnalogDevice | 60 | 137.8 | 138.9 | 1.008 | 5 |
| pulser-core 1.9.1 DigitalAnalogDevice | 70 | 862.6 | 862.7 | 1.000 | 4 |

### 9.4 Non-default profiles

#### `rb87_bluvstein2024`: Rb-87 zoned logical processor (Bluvstein 2024)

| Name | Value | Unit | Source | Citation or method, locator, note |
|---|---|---|---|---|
| `hyperfine_splitting_mhz` | 6834.68 | MHz | citation | https://steck.us/alkalidata (Rb-87 D line data). inherited from rb87_evered2023; 5S1/2 F=1 to F=2; qubit /0>=F=1,mF=0, /1>=F=2,mF=0 |
| `atom_mass_amu` | 86.9092 | amu | citation | https://steck.us/alkalidata (Rb-87 D line data). inherited from rb87_evered2023; Rb-87 mass |
| `rydberg_n` | 53 | 1 | citation | arXiv:2304.05420 (p.10). inherited from rb87_evered2023; /r> = 53S1/2 |
| `c6_ghz_um6` | 28.8 | GHz*um^6 | citation | arXiv:2304.05420 (p.10). inherited from rb87_evered2023; C6/2pi, derived: V(2 um)/2pi = 450 MHz => 450 MHz x 2^6 um^6; ARC 3.10.2 gives 31.27 (ratio 1.086, design/atomic_data.log) |
| `rprime_blockade_factor` | 1 | 1 | assumed | inherited from rb87_evered2023; shift of a partner's /r> by an atom in /R'> (moved by black-body transfer to a neighbouring Rydberg state), in units of V: the resonant nS-nP dipole-dipole interaction is at least the nS-nS van der Waals shift, so it blockades at least as well |
| `gate_spacing_um` | 2 | um | citation | arXiv:2304.05420 (p.10). inherited from rb87_evered2023; atom separation at the gate site |
| `rabi_two_photon_mhz` | 4.6 | MHz | citation | arXiv:2304.05420 (p.10, Ext. Data Fig. 4). inherited from rb87_evered2023; Omega/2pi, two-photon ground-Rydberg |
| `rabi_lower_mhz` | 237 | MHz | citation | arXiv:2304.05420 (p.10). inherited from rb87_evered2023; Omega_420/2pi, ground to intermediate 6P3/2 |
| `rabi_upper_mhz` | 303 | MHz | citation | arXiv:2304.05420 (p.10). inherited from rb87_evered2023; Omega_1013/2pi, intermediate to Rydberg |
| `intermediate_detuning_ghz` | 7.8 | GHz | citation | arXiv:2304.05420 (Ext. Data Fig. 4). inherited from rb87_evered2023; /Delta//2pi from 6P3/2 |
| `rydberg_lower_wavelength_nm` | 420 | nm | citation | arXiv:2304.05420 (p.9). inherited from rb87_evered2023; ground to intermediate 6P3/2, sigma+ polarized |
| `rydberg_upper_wavelength_nm` | 1013 | nm | citation | arXiv:2304.05420 (p.9). inherited from rb87_evered2023; intermediate 6P3/2 to 53S1/2, sigma- polarized |
| `rydberg_beam_angle_deg` | 180 | deg | assumed | inherited from rb87_evered2023; angle between the propagation directions of the two Rydberg beams; 180 = counter-propagating, which gives the smallest Doppler wavevector /k_420 - k_1013/; not stated in Evered |
| `t2_ground_us` | 1.5e+06 | us | citation | arXiv:2312.03982 (p.13). effective coherence 1-2 s including movement within and between zones (midpoint) |
| `t2star_ground_us` | 10000 | us | assumed | inherited from rb87_evered2023; Ramsey T2* of the hyperfine qubit without echo, ~10 ms; not given in either paper. The total of every static detuning, so no longer than the 10.6 ms the cold motion allows at atom_temperature_uk (oraql.physical.physical.thermal_t2star_us; L1's check) |
| `t1_ground_us` | 6e+07 | us | assumed | inherited from rb87_evered2023; hyperfine population relaxation, ~1 min, no scattering; negligible against T2 |
| `t2star_rydberg_us` | 3 | us | citation | arXiv:2304.05420 (p.4, p.12). inherited from rb87_evered2023; ground-Rydberg T2*, quasi-static Gaussian detuning noise |
| `rydberg_lifetime_us` | 88 | us | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; measured T1 of 53S with the 1013-nm scattering lifetime subtracted; ARC 3.10.2 at 300 K gives 72.6 us |
| `rabi_rel_sigma` | 0.01 | 1 | assumed | inherited from rb87_evered2023; shot-to-shot relative 1 sigma of the two-photon Rabi frequency, constant during a gate; Evered name 1013-nm intensity fluctuations (p.15) but give no number; typical stabilised Rydberg lasers give ~1% (Omega ~ sqrt(I_lower I_upper), so 1% of Omega is ~1.4% rms intensity per beam) |
| `laser_linewidth_khz` | 1 | kHz | assumed | inherited from rb87_evered2023; FWHM of white (fast) two-photon frequency noise beyond the quasi-static part already in t2star_rydberg_us; not reported; cavity-locked Rydberg lasers are typically ~1 kHz |
| `intermediate_lifetime_ns` | 110 | ns | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; 6P3/2 lifetime used in their simulation; ARC 3.10.2 gives 118.1 ns |
| `rydberg_branch_loss` | 0.894 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; Rydberg decay to states outside the qubit, eta_r->L |
| `rydberg_branch_to_1` | 0.053 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; Rydberg decay into /1> |
| `rydberg_branch_to_0` | 0.053 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; Rydberg decay into /0> |
| `intermediate_branch_loss` | 0.6142 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; intermediate-state decay outside the qubit |
| `intermediate_branch_to_1` | 0.2504 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; intermediate-state decay into /1> |
| `intermediate_branch_to_0` | 0.1354 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; intermediate-state decay into /0> |
| `rydberg_branch_bbr_fraction` | 0.6381 | 1 | citation | arXiv:2304.05420 (Ext. Data Fig. 3a). inherited from rb87_evered2023; share of rydberg_branch_loss that is black-body transfer to other Rydberg states (the atom stays Rydberg: it still blockades and is ejected); the rest is radiative decay to the 6 non-qubit ground sublevels. Evered's lifetime has radiative (170 us) and black-body (128 us) parts, so black-body is 0.5705 of all Rydberg decay, 0.5705/0.894 of the branch |
| `rydberg_ejection_us` | 0 | us | assumed | inherited from rb87_evered2023; time for the tweezer to eject an atom left in the Rydberg manifold after a gate, competing with its radiative decay; 0 = at once (Evered's assumption: population left in the Rydberg state is atom loss). Traps are off only during the gate and recapture within ~3 us (Evered Fig. 2), and the free-electron ponderomotive hill rolls an atom off in a few us to ~15 us |
| `leak_trapped_fraction` | 1 | 1 | assumed | inherited from rb87_evered2023; fraction of the decays to ground sublevels outside the qubit (radiative Rydberg decay, intermediate state, Raman) that leave the atom trapped (leakage) rather than lost; these decays land in ground sublevels, so 1. Black-body transfer to other Rydberg states is split off by rydberg_branch_bbr_fraction |
| `leak_reads_one` | 0.6667 | 1 | assumed | inherited from rb87_evered2023; probability that a leaked atom reads as /1>: pushout readout removes F=2, and a leaked atom is spread evenly over the 6 non-qubit sublevels, 4 of them in F=2 |
| `trap_lifetime_s` | 10 | s | citation | arXiv:2304.05420 (p.9). inherited from rb87_evered2023; background loss 0.25% before and 0.1% after the circuit, 'dominated by a 10s vacuum lifetime' |
| `trap_depth_mk` | 1 | mK | citation | arXiv:2304.05420 (p.9). inherited from rb87_evered2023; ~1 mK deep traps |
| `atom_temperature_uk` | 5 | uK | assumed | inherited from rb87_evered2023; Evered et al. (p.9) give ~10 uK after cooling, radial n ~ 1-2. Lowered to 5 uK (decided 2026-11-26) because at 10 uK the cold motion alone, through the trap light shift, limits T2* to 5.2 ms, below the assumed t2star_ground_us of 10 ms; at 5 uK it allows 10.6 ms over the two radial axes and the axial one (oraql.physical.physical.thermal_t2star_us), leaving about 30 ms for other dephasing. At the kept trap frequency the radial n is 0.58, below the cited 1-2 |
| `trap_freq_radial_khz` | 104.2 | kHz | assumed | inherited from rb87_evered2023; radial trap frequency computed from Evered's cited ~10 uK at radial n = 1.5 (p.9; k_B T = h f (n + 1/2), 83 to 139 kHz over the cited n = 1 to 2), consistent with ~1 mK deep traps, and kept when atom_temperature_uk was lowered to 5 uK (decided 2026-11-26), where it gives radial n 0.58: no longer computed from the profile's own temperature. Sets the motional quanta a move adds (oraql.contracts.transport); the moving AOD tweezer is assumed as stiff as the static one (decided 2026-11-14) |
| `move_k_share` | 0.333333 | 1 | assumed | inherited from rb87_evered2023; share of a move's added motion (along the move, in the array plane) that lies along the Rydberg beams' k_eff, the cos^2 of the angle between them; no profile gives the beam geometry against the move axis, so 1/3, the average over orientations (decided 2026-11-15). The CZ's Doppler width takes h f_trap * share per added quantum on top of k_B T (oraql.physical.physical.doppler_sigma_rad_us) |
| `move_pair_share` | 0.5 | 1 | assumed | inherited from rb87_evered2023; share of a move's added motion (along the move, in the array plane) that lies along the axis of the atom's next CZ pair (also in the plane), the cos^2 of the angle between them; the quanta are mostly L1's heating per transfer, whose direction no profile gives, so 1/2, the average over in-plane orientations (decided 2026-11-16). The CZ pays for the wider spread of the pair distance, 2 x0^2 n share more variance per atom (oraql.physical.physical.position_sigma_pair_um; the record's cz `heating`) |
| `move_duration_us` | 200 | us | citation | arXiv:2312.03982 (p.13). inherited from rb87_evered2023; free-space AOD move between gates, ~200 us, cubic profile |
| `move_loss_prob` | 0.001 | 1 | citation | arXiv:2312.03982 (p.13). inherited from rb87_evered2023; upper bound: SLM-AOD transfer infidelity (dephasing plus loss) <~ 0.1%; free shuttling 'essentially no fidelity cost' |
| `move_heating_quanta` | 0.1 | 1 | assumed | inherited from rb87_evered2023; mean added vibrational quanta per move; no per-move figure in either paper |
| `tweezer_wavelength_nm` | 852 | nm | assumed | SLM tweezers at 852 nm (Bluvstein et al., Methods), read through a web reader and not checked against the PDF |
| `trap_light_shift_ratio` | 0.000234484 | 1 | computed | as rb87_evered2023, with tweezer_wavelength_nm = 852 nm. differential over mean light shift of the qubit in the tweezer (rb87_evered2023's entry), at 852 nm |
| `trap_freq_axial_khz` | 21.1 | kHz | computed | as rb87_evered2023, with tweezer_wavelength_nm = 852 nm. axial trap frequency of the tweezer (rb87_evered2023's entry), at 852 nm |
| `move_max_accel_um_us2` | 0.0022 | um/us^2 | assumed | inherited from rb87_evered2023; peak AOD acceleration for compile option move_timing='distance' (sine-acceleration profile, T = sqrt(2 pi d / a)); chosen so a move of one site_pitch_um (15 um) takes ~200 us, the move_duration_us figure; no measured value |
| `move_min_duration_us` | 20 | us | assumed | inherited from rb87_evered2023; shortest move pass for move_timing='distance' (a few trap periods, so short moves stay adiabatic) |
| `reset_recools_motion` | 1 | 1 | assumed | inherited from rb87_evered2023; FLAG (decided 2026-10-15, not from a paper): 1 means the optical-pumping reset also recools the motion, so added quanta restart from 0 at every reset; L3 checks the heating range between resets |
| `transport_available` | 1 | 1 | citation | arXiv:2312.03982 (p.13). inherited from rb87_evered2023; FLAG: 1 means atoms are moved mid-circuit by AOD tweezers (zoned architecture); 0 makes L3 refuse a program that needs a move (L3-NO-TRANSPORT) |
| `r_move_min_um` | 2 | um | assumed | inherited from rb87_evered2023; smallest distance between two atoms during a move pass (04 section 4, rule c); below it a moving tweezer can pick up or heat a neighbour. No measured value; set to gate_spacing_um so the approach of a CZ partner is allowed and anything closer is flagged |
| `move_partner_dip_frac` | 0.05 | 1 | assumed | inherited from rb87_evered2023; how far below their spacing two atoms meeting or parting (CZ partners) may come on the way, as a fraction of it (rule c, 04 section 4): two straight paths converging on their spacing at an angle dip below it before they arrive. Decided 2026-11-13: 5%; the check circuits dip at most 3.0% (scripts/full_dm.py and check_circuits on Rb, 1.94 um against 2 um), and without it the lane-routing motion compiler routes those approaches around through the lanes. Atoms that do not meet or part keep the full r_move_min_um. No measured value |
| `feedforward_latency_us` | 100 | us | assumed | inherited from rb87_evered2023; classical decision latency between the end of a readout and an operation that depends on it (04 section 6); 0.1 ms decided 2026-10-15 |
| `position_sigma_um` | 0.0334 | um | computed | oraql.physical.derived.position_sigma_um: sqrt(k_B T / m) / (2 pi trap_freq_radial_khz), T = atom_temperature_uk. inherited from rb87_evered2023; rms radial position spread of the cold atom (dV/V = 6 dr/r); the cold spread of the CZ pair's distance (the record's cz `position_spread`). Was 0.05 um, assumed at 10 uK; computed since the temperature was lowered (2026-11-26) |
| `zone_readout_y_um` | -40 | um | assumed | inherited from rb87_evered2023; y of the readout zone R; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_storage_y_um` | -20 | um | assumed | inherited from rb87_evered2023; y of the storage zone S; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_e1_y_um` | 0 | um | assumed | inherited from rb87_evered2023; y of the entangling zone E1 (cat preparation); the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_e2_y_um` | 40 | um | assumed | inherited from rb87_evered2023; y of the entangling zone E2 (data); the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_half_width_um` | 5 | um | assumed | inherited from rb87_evered2023; an atom with /y - y_zone/ below this is in the zone and its beam; the beam's tail outside it is checked against L0's beam model by scripts/halo_check.py |
| `site_pitch_um` | 15 | um | assumed | inherited from rb87_evered2023; x spacing of the sites in the entangling zones; L3 requires at least r_min + gate_spacing_um (04 section 2, rule 3) |
| `storage_pitch_um` | 10 | um | assumed | inherited from rb87_evered2023; x spacing of the storage and readout sites; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `storage_offset_um` | 5 | um | assumed | inherited from rb87_evered2023; x of the first storage and readout site, half a storage pitch off the entangling columns |
| `global_pulse_duration_us` | 1 | us | citation | arXiv:2312.03982 (p.12). inherited from rb87_evered2023; global Raman pi/2 pulse, Rabi ~1 MHz |
| `local_pulse_duration_us` | 6.5 | us | citation | arXiv:2312.03982 (p.13). local rotation per row 5-8 us (midpoint) |
| `local_rz_duration_us` | 0 | us | assumed | inherited from rb87_evered2023; Z rotations are virtual: a phase change of the later Raman pulses (frame change), so they take no time; L2 then writes a virtual rz |
| `local_rz_error` | 0 | 1 | assumed | inherited from rb87_evered2023; a frame change has no error |
| `single_qubit_depol_error` | 0.00018 | 1 | citation | arXiv:2312.03982 (p.14, Ext. Data Fig. 2d). derived: local RB F = 99.912(7)% => 8.8e-4 minus the 7e-4 scattering limit |
| `raman_scattering_error` | 0.0007 | 1 | citation | arXiv:2312.03982 (p.14). Raman scattering limit of the local sigma+- scheme, ~7e-4 per pi/2 pulse; global pulses are closer to 1e-4, so global_r error is overestimated |
| `raman_loss_fraction` | 0.5 | 1 | assumed | inherited from rb87_evered2023; share of the Raman scattering rate that takes the atom out of the qubit (spontaneous Raman to the other hyperfine sublevels, the sink); applied to local pulses too, although raman_scattering_error is cited for the global BB1 rotations |
| `raman_dephasing_fraction` | 0.25 | 1 | assumed | inherited from rb87_evered2023; Rayleigh share of the Raman scattering rate, as the rate of the dephasing operator /0><0/ - /1><1/; the rest of the scattering is not charged |
| `readout_duration_us` | 500 | us | citation | arXiv:2312.03982 (Fig. 1c). inherited from rb87_evered2023; imaging time |
| `readout_fidelity` | 0.998 | 1 | citation | arXiv:2312.03982 (p.14). local mid-circuit imaging, conservative estimate ~99.8% (fit gives > 99.9%) |
| `readout_flip_0to1` | 0.001 | 1 | assumed | half of 1-F; split not reported |
| `readout_flip_1to0` | 0.001 | 1 | assumed | half of 1-F |
| `readout_loss_prob` | 0.001 | 1 | assumed | inherited from rb87_evered2023; atom loss during imaging; pushout readout is destructive for /1>, no figure for /0> |
| `reset_error` | 0.0025 | 1 | citation | arXiv:2304.05420 (p.9). inherited from rb87_evered2023; optical pumping fidelity ~99.7-99.8%, X-type error after reset |
| `reset_duration_us` | 50 | us | assumed | inherited from rb87_evered2023; optical pumping into /0>; no duration reported; 50 us is the value L2 had hard-coded before 2026-11 |
| `reset_loss_prob` | 0 | 1 | assumed | inherited from rb87_evered2023; atom loss during the reset; no figure for the reset alone (Evered p.14: 0.35(5)% lost over the whole sequence, an upper bound); optical pumping scatters a few photons in a deep trap, so taken as 0 |
| `readout_scope_local` | 1 | 1 | citation | arXiv:2312.03982 (p.14). inherited from rb87_evered2023; FLAG: 1 means a readout images only the atoms in the readout zone (local mid-circuit imaging); 0 means every readout images the whole array |
| `local_imaging_dephasing` | 0.001 | 1 | citation | arXiv:2312.03982 (Fig. 1c). inherited from rb87_evered2023; data-qubit decoherence per local imaging, <= 0.1% |
| `cz_fidelity_measured` | 0.995 | 1 | citation | arXiv:2312.03982 (p.12). CZ 99.3-99.5% depending on calibration (upper end) |
| `blockade_radius_um` | 4.2931 | um | computed | oraql.physical.physical.blockade_radius_um: (C6/Omega)^(1/6). derived, never stored: V(R_b) = Omega |
| `doppler_sigma_rad_us` | 0.191534 | rad/us | computed | oraql.physical.physical.doppler_sigma_rad_us: k_eff sqrt(k_B T / m). derived, never stored: rms Doppler detuning of one atom, independent per atom; oraql.pulse.twirl option doppler='per_atom' |

#### `cs133_radnaev2024`: Cs-133 individually addressed array, 69S CZ (Radnaev 2024)

| Name | Value | Unit | Source | Citation or method, locator, note |
|---|---|---|---|---|
| `hyperfine_splitting_mhz` | 9192.63 | MHz | citation | https://steck.us/alkalidata (Cs D line data). 6S1/2 F=3 to F=4 (defines the SI second); qubit /0>=F=3,mF=0, /1>=F=4,mF=0 |
| `atom_mass_amu` | 132.905 | amu | citation | https://steck.us/alkalidata (Cs D line data). Cs-133 mass |
| `rydberg_n` | 69 | 1 | citation | arXiv:2408.08288 (p.5). /R> = 69S1/2, mJ=-1/2, two-photon 459 nm + 1040 nm via 7P1/2 |
| `c6_ghz_um6` | 480.557 | GHz*um^6 | citation | arXiv:2408.08288 (p.5, Fig. 3b). derived: measured blockade 10.3(1) MHz at the 6 um spacing => 10.3 MHz x 6^6 um^6; ARC 3.10.2 gives 538 (ratio 1.12) |
| `rprime_blockade_factor` | 1 | 1 | assumed | as for Rb: an atom in /R'> shifts a partner's /r> by at least V (nS-nP dipole-dipole at least the nS-nS van der Waals shift) |
| `gate_spacing_um` | 6 | um | citation | arXiv:2408.08288 (p.3). atom spacing, nearest-neighbour CZ |
| `rabi_two_photon_mhz` | 3 | MHz | citation | arXiv:2408.08288 (p.5, Fig. 3a). Omega/2pi, /1> to /R> |
| `rabi_lower_mhz` | 129.615 | MHz | citation | arXiv:2408.08288 (p.5). derived: 459-nm light shift 2 MHz = Om^2/(4/Delta/) at /Delta/ = 2.1 GHz |
| `rabi_upper_mhz` | 97.2111 | MHz | citation | arXiv:2408.08288 (p.5). derived: Omega = Om_459 Om_1040 / (2/Delta/) |
| `intermediate_detuning_ghz` | 2.1 | GHz | citation | arXiv:2408.08288 (p.5). /Delta//2pi from 7P1/2 (red detuned, -2.1 GHz) |
| `rydberg_lower_wavelength_nm` | 459 | nm | citation | arXiv:2408.08288 (p.2, Fig. 1c). ground to intermediate 7P1/2, sigma+ polarized |
| `rydberg_upper_wavelength_nm` | 1040 | nm | citation | arXiv:2408.08288 (p.2, Fig. 1c). intermediate 7P1/2 to 69S1/2, sigma- polarized |
| `rydberg_beam_angle_deg` | 180 | deg | citation | arXiv:2408.08288 (p.2, Fig. 1c; p.12). counter-propagating: the 1040-nm light is focused onto the atoms from one side of the cell and the 459-nm light from the opposing side |
| `t2_ground_us` | 2.8e+06 | us | citation | arXiv:2408.08288 (p.4). XY8 dynamical decoupling, best estimate 2.8 s, 97% CI lower bound 128 ms |
| `t2star_ground_us` | 12700 | us | citation | arXiv:2408.08288 (p.4). clock-qubit Ramsey T2* = 12.7(5) ms, limited by ~1 mG field noise |
| `t1_ground_us` | 6e+07 | us | assumed | hyperfine population relaxation, ~1 min; not reported |
| `t2star_rydberg_us` | 15 | us | citation | arXiv:2408.08288 (p.4). Doppler-limited ground-Rydberg T2* = 15(1) us |
| `rabi_rel_sigma` | 0.01 | 1 | assumed | shot-to-shot relative 1 sigma of the two-photon Rabi frequency, constant during a gate; Radnaev name shot-to-shot Rydberg intensity fluctuations as a leading CZ error (p.5) but give no number; typical stabilised Rydberg lasers give ~1% (Omega ~ sqrt(I_lower I_upper), so 1% of Omega is ~1.4% rms intensity per beam) |
| `laser_linewidth_khz` | 1 | kHz | assumed | FWHM of white (fast) two-photon frequency noise beyond the quasi-static part already in t2star_rydberg_us; not reported; lasers locked to a high-finesse cavity (p.12); cavity-locked Rydberg lasers are typically ~1 kHz |
| `rydberg_lifetime_us` | 134.374 | us | computed | ARC 3.10.2 Caesium.getStateLifetime(69,0,0.5,temperature=300,includeLevelsUpTo=99). 69S1/2 at 300 K, radiative plus blackbody; not quoted in the paper |
| `intermediate_lifetime_ns` | 154.368 | ns | computed | ARC 3.10.2 Caesium.getStateLifetime(7,1,0.5). 7P1/2 lifetime; not quoted in the paper |
| `rydberg_branch_loss` | 0.894 | 1 | assumed | Rb-87 53S value of rb87_evered2023 reused; Cs 69S branching not reported |
| `rydberg_branch_to_1` | 0.053 | 1 | assumed | Rb-87 value reused |
| `rydberg_branch_to_0` | 0.053 | 1 | assumed | Rb-87 value reused |
| `rydberg_branch_bbr_fraction` | 0.6612 | 1 | computed | oraql.physical.derived.rydberg_branch_bbr_fraction: (1 - tau_300K / tau_0K) / rydberg_branch_loss, tau_0K from ARC 3.10.2 Caesium.getStateLifetime(69,0,0.5,temperature=0). share of rydberg_branch_loss that is black-body transfer: 69S1/2 lifetime 328.6 us at 0 K and rydberg_lifetime_us = 134.4 us at 300 K, so black-body is 0.5911 of all decay, divided by the assumed branch 0.894 |
| `rydberg_ejection_us` | 0 | us | assumed | time for the tweezer to eject an atom left in the Rydberg manifold after a gate; 0 = at once, as for rb87_evered2023 |
| `intermediate_branch_loss` | 0.6142 | 1 | assumed | Rb-87 6P3/2 value reused; the paper gives a per-gate 4x4 transition matrix (Eq. 3, p.17) instead |
| `intermediate_branch_to_1` | 0.2504 | 1 | assumed | Rb-87 value reused |
| `intermediate_branch_to_0` | 0.1354 | 1 | assumed | Rb-87 value reused |
| `leak_trapped_fraction` | 1 | 1 | assumed | fraction of decays to ground sublevels outside the qubit that leave the atom trapped (leakage) rather than lost; black-body transfer is split off by rydberg_branch_bbr_fraction; Rb-87 value of rb87_evered2023 reused |
| `leak_reads_one` | 0.5714 | 1 | assumed | probability that a leaked atom reads as /1>: a leaked atom is spread evenly over the 14 non-qubit sublevels, 8 of them in F=4 (the level the readout counts as /1>) |
| `trap_lifetime_s` | 26 | s | citation | arXiv:2408.08288 (p.3). vacuum lifetime 26(2) s, background-gas limited |
| `trap_depth_mk` | 1 | mK | citation | arXiv:2408.08288 (p.12). estimated trap depth for the benchmarking data |
| `atom_temperature_uk` | 2.6 | uK | citation | arXiv:2408.08288 (p.4). 2.6(3) uK after Raman sideband cooling |
| `move_duration_us` | 200 | us | assumed | transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (Bluvstein et al., ~200 us between gates) |
| `move_loss_prob` | 0.001 | 1 | assumed | transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (SLM-AOD transfer infidelity <~ 0.1%, Bluvstein et al.) |
| `trap_freq_radial_khz` | 60.9 | kHz | citation | arXiv:2408.08288 (p.13). radial trap frequency from sideband thermometry (n = 0.49(22)). Sets the motional quanta a move adds (oraql.contracts.transport); transport is assumed on this profile (decided 2026-11-03), with the moving tweezer as stiff as the static one (decided 2026-11-14) |
| `move_k_share` | 0.333333 | 1 | assumed | share of a move's added motion (along the move, in the array plane) that lies along the Rydberg beams' k_eff, the cos^2 of the angle between them; no profile gives the beam geometry against the move axis, so 1/3, the average over orientations (decided 2026-11-15). The CZ's Doppler width takes h f_trap * share per added quantum on top of k_B T (oraql.physical.physical.doppler_sigma_rad_us) |
| `move_pair_share` | 0.5 | 1 | assumed | share of a move's added motion (along the move, in the array plane) that lies along the axis of the atom's next CZ pair (also in the plane), the cos^2 of the angle between them; the quanta are mostly L1's heating per transfer, whose direction no profile gives, so 1/2, the average over in-plane orientations (decided 2026-11-16). The CZ pays for the wider spread of the pair distance, 2 x0^2 n share more variance per atom (oraql.physical.physical.position_sigma_pair_um; the record's cz `heating`) |
| `move_heating_quanta` | 0.1 | 1 | assumed | transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (mean added quanta per move, itself assumed) |
| `tweezer_wavelength_nm` | 1064 | nm | citation | arXiv:2408.08288 (p.3). optical tweezers at 1064 nm; with the hyperfine splitting and the D lines it sets how far a trap shifts the qubit (trap_light_shift_ratio) |
| `trap_light_shift_ratio` | 0.000147584 | 1 | computed | hyperfine splitting x sum(g/D^2) / sum(g/D) over D1 (g = 1) and D2 (g = 2), D the detuning from tweezer_wavelength_nm (oraql.physical.derived.trap_light_shift_ratio). differential over mean light shift of the qubit in the tweezer: each radial motional quantum shifts the qubit by this times pi times trap_freq_radial_khz (half an oscillator quantum of mean potential energy), so a hotter atom dephases (oraql.contracts.idle.heat_variance). The moving tweezer is assumed to shift the qubit as the static one does |
| `trap_freq_axial_khz` | 11.2 | kHz | computed | oraql.physical.derived.trap_freq_axial_khz: w0 = sqrt(4 U / m) / (2 pi f_r), f_z = f_r lambda / (sqrt(2) pi w0). axial trap frequency (along the tweezer beam) of a Gaussian tweezer of trap_depth_mk and trap_freq_radial_khz at tweezer_wavelength_nm: waist w0 = 1.31 um, f_z = f_r lambda / (sqrt(2) pi w0). Its quanta at atom_temperature_uk (n_z = 4.35) dephase the cold atom through the trap light shift with the radial ones (oraql.physical.physical.thermal_t2star_us); moves heat only the radial axes. Not given by Radnaev et al.; belongs in L0 once the beam model gives it |
| `move_max_accel_um_us2` | 0.0022 | um/us^2 | assumed | transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (peak AOD acceleration for move_timing='distance') |
| `move_min_duration_us` | 20 | us | assumed | transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value |
| `reset_recools_motion` | 1 | 1 | assumed | FLAG (decided 2026-10-15, not from a paper): 1 means the optical-pumping reset also recools the motion, so added quanta restart from 0 at every reset; L3 checks the heating range between resets |
| `transport_available` | 1 | 1 | assumed | FLAG, decided 2026-11-03: 1, AOD transport assumed although the paper's array is static (Radnaev et al.); feasible for Cs, not shown on this hardware. 0 would make L3 refuse a program that needs a move (L3-NO-TRANSPORT) |
| `r_move_min_um` | 2 | um | assumed | transport assumed (decided 2026-11-03): Radnaev's array is static, but AOD transport is feasible for Cs; Rb value (smallest distance between atoms during a move pass, rule c) |
| `move_partner_dip_frac` | 0.05 | 1 | assumed | how far below their spacing two atoms meeting or parting (CZ partners) may come on the way, as a fraction of it (rule c, 04 section 4): two straight paths converging on their spacing at an angle dip below it before they arrive. Decided 2026-11-13: 5%; the check circuits dip at most 3.0% (scripts/full_dm.py and check_circuits on Rb, 1.94 um against 2 um), and without it the lane-routing motion compiler routes those approaches around through the lanes. Atoms that do not meet or part keep the full r_move_min_um. No measured value |
| `feedforward_latency_us` | 100 | us | assumed | classical decision latency between the end of a readout and an operation that depends on it (04 section 6); 0.1 ms decided 2026-10-15 |
| `position_sigma_um` | 0.035161 | um | citation | arXiv:2408.08288 (p.13). derived: x0 sqrt(2n+1) with radial n = 0.49(22), f = 60.9 kHz; the cold spread of the CZ pair's distance (the record's cz `position_spread`) |
| `zone_readout_y_um` | -40 | um | assumed | y of the readout zone R; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_storage_y_um` | -20 | um | assumed | y of the storage zone S; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_e1_y_um` | 0 | um | assumed | y of the entangling zone E1 (cat preparation); the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_e2_y_um` | 40 | um | assumed | y of the entangling zone E2 (data); the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `zone_half_width_um` | 5 | um | assumed | an atom with /y - y_zone/ below this is in the zone and its beam; the beam's tail outside it is checked against L0's beam model by scripts/halo_check.py |
| `site_pitch_um` | 22 | um | assumed | derived: the smallest whole um >= r_min + gate_spacing_um = 15.88 + 6 um (04 section 2, rule 3); Radnaev's array is static with individual addressing, so the zoned layout and its pitch are this stack's, not the paper's |
| `storage_pitch_um` | 10 | um | assumed | x spacing of the storage and readout sites; the zoned layout of L3 (04 section 2) after Bluvstein et al. 2023 (readout and storage below two entangling zones), not from a paper: a mixed design with single-zone gate parameters (docs/gaps.md) |
| `storage_offset_um` | 5 | um | assumed | x of the first storage and readout site, half a storage pitch off the entangling columns |
| `global_pulse_duration_us` | 2.05 | us | citation | arXiv:2408.08288 (p.4). global microwave R(pi/2); R(pi) takes 4.1 us at 120 kHz |
| `local_pulse_duration_us` | 2.3 | us | assumed | no local Rabi drive: local rx taken as global R(pi/2) plus local light-shift RZ(pi) of 0.25 us |
| `single_qubit_depol_error` | 0.0002 | 1 | citation | arXiv:2408.08288 (p.4). global R Clifford RB, F = 99.980% on 24 qubits |
| `local_rz_duration_us` | 0.25 | us | citation | arXiv:2408.08288. local light-shift RZ(pi), 0.25 us |
| `local_rz_error` | 0.00098 | 1 | citation | arXiv:2408.08288. local RZ fidelity 99.902%; L2 makes rz a physical op with this error and adds it to the local rx and ry, which include one local RZ |
| `raman_scattering_error` | 0 | 1 | assumed | microwave rotations scatter no photons; the local light-shift RZ's error is local_rz_error |
| `raman_loss_fraction` | 0.5 | 1 | assumed | no effect: microwave rotations scatter no photons (raman_scattering_error 0); the Rb value |
| `raman_dephasing_fraction` | 0.25 | 1 | assumed | no effect: raman_scattering_error is 0; the Rb value |
| `readout_duration_us` | 6000 | us | citation | arXiv:2408.08288 (p.7). non-destructive state-selective readout, 6 ms camera exposure |
| `readout_fidelity` | 0.996 | 1 | citation | arXiv:2408.08288 (p.7). bright-dark discrimination 99.6(2)% |
| `readout_flip_0to1` | 0.0013617 | 1 | assumed | 1-F (0.4%) split in the ratio of the raw dark and bright errors, 1.6% : 3.1% (p.7; decided 2026-11-07): 0.004 x 16/47. The raw errors include state preparation, so the ratio, not their size, is used. /0> is F=3, read dark: this is a dark atom read bright |
| `readout_flip_1to0` | 0.0026383 | 1 | assumed | 1-F (0.4%) split in the ratio of the raw dark and bright errors (p.7): 0.004 x 31/47, a bright atom (/1>, F=4) read dark |
| `readout_loss_prob` | 0.009 | 1 | citation | arXiv:2408.08288 (p.7). state-averaged loss 0.9(3)% (bright 1.0%, dark 0.8%) |
| `reset_error` | 0.005 | 1 | assumed | state preparation error not separated; dark-state error 1.6% bounds it from above |
| `local_imaging_dephasing` | 0 | 1 | assumed | 0 holds only for a readout of every atom at once. Readout is global (readout_scope_local = 0), so a mid-circuit readout images the data atoms too, and no channel models what that does to them (a projective or shelved channel is deferred to v0.3): the compiler refuses such a circuit (L3-GLOBAL-READOUT) unless a study or check allows it, and then charges the data atoms nothing for the imaging |
| `reset_duration_us` | 50 | us | assumed | optical pumping into /0>; no reset duration reported, so the Rb value is kept. Radnaev's 10 ms of optical pumping (p.13, Methods 6.2) is the first step of initial state preparation, into the stretched state before cooling and microwave transfer, and is not a reset |
| `reset_loss_prob` | 0 | 1 | assumed | atom loss during the reset; no figure reported; taken as 0, as for Rb |
| `readout_scope_local` | 0 | 1 | citation | arXiv:2408.08288 (p.7). FLAG: 0, every readout images the whole array (non-destructive global readout) |
| `cz_fidelity_measured` | 0.9935 | 1 | citation | arXiv:2408.08288 (p.5, p.17). CZ 99.35(4)%; 99.73(3)% post-selected on retention; fitted model loss /1>->L 0.39% per gate |
| `blockade_radius_um` | 7.3695 | um | computed | oraql.physical.physical.blockade_radius_um: (C6/Omega)^(1/6). derived, never stored: V(R_b) = Omega |
| `doppler_sigma_rad_us` | 0.097531 | rad/us | computed | oraql.physical.physical.doppler_sigma_rad_us: k_eff sqrt(k_B T / m). derived, never stored: rms Doppler detuning of one atom, independent per atom; oraql.pulse.twirl option doppler='per_atom' |
