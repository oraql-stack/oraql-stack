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

{{PARAM_TABLE}}

Counts: {{COUNTS}}.

`blockade_radius_um` is not stored: the document carries it as a `computed` entry from $(C_6/\Omega)^{1/6}$, so it cannot disagree with the two inputs.

Rules, enforced by [physical.py](../packages/oraql-atoms/src/oraql/physical/physical.py) for every profile: every profile defines exactly the core names; every entry has a unit; every `citation` has a reference, every `computed` entry a method and a function in [derived.py](../packages/oraql-atoms/src/oraql/physical/derived.py) that reproduces its stored value from the other entries (so an entry whose inputs changed cannot stay stale), every `assumed` entry a reason; `valid_lo <= value <= valid_hi`; both branching sets sum to 1; the two readout flips sum to $1-F$; in the default profile $V(2\ \mu\text{m}) = 450$ MHz to $10^{-9}$.

## 8. Limits and what was not checked

- $C_6$ is derived from one quoted interaction value per profile. ARC reproduces it to 9% (Rb 53S) and 12% (Cs 69S), both above experiment; pairinteraction was not run.
- The Rydberg level model has one Rydberg state. Evered et al. include the $m_J = -1/2$ state 24 MHz below, which contributes 0.06 to 0.15% to their CZ error. It is absent here and appears in the gap discussion of document 03.
- {{N_ASSUMED}} entries of the default profile are `assumed`. The ones that matter for the CZ twirl (`t2star_rydberg_us`, `rydberg_lifetime_us`, branching, scattering inputs) are cited. The assumed ones control ground-state $T_1$ and $T_2^*$, heating, position spread, the readout split, imaging loss, the two leakage entries (how many decays outside the qubit stay trapped, and how a leaked atom reads) and the eight array-geometry entries L3 places atoms from (`zone_*_y_um`, `zone_half_width_um`, `site_pitch_um`, `storage_pitch_um`, `storage_offset_um`). The geometry is the zoned layout of 04 section 2, not a paper's: `site_pitch_um` must be at least $r_{min}$ plus `gate_spacing_um` (rule 3), which the Cs profile's pitch is derived from.
- `t2_ground_us` is a lower bound (">1 s"), so idle dephasing in the channel table is an upper bound for echoed storage.
- Intermediate-state scattering uses the lowest-order rate $(\Omega_i/2\Delta)^2/\tau_e$, not the full 8-level model of Evered et al.

## 9. Device profiles

A profile is one module in [packages/oraql-atoms/src/oraql/physical/profiles/](../packages/oraql-atoms/src/oraql/physical/profiles/) and one `PhysicalParameters` document ([schemas/examples/](../packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/), `PhysicalParameters_<profile_id>.json`). `physical.load(profile_id)` returns it as an immutable `Params`, which the twirl, calibration and density-matrix code take as `params`; L3 reads the `PhysicalParameters` document instead. A derived profile copies its base and overrides only what its paper reports; inherited entries say so in their note.

{{PROFILE_SUMMARY}}

### 9.1 Twirl on each profile

[check_profiles.py](../scripts/check_profiles.py) runs the unchanged L2 twirl (time-optimal two-pulse CZ) on every profile (log: [profile_checks.log](profile_checks.log)). The Bloqade column holds the default channels of `bloqade-circuit` (survey row 1), summed over $p_x+p_y+p_z$; they are a comparison, not an input.

{{PROFILE_CHANNELS}}

{{PROFILE_FINDING}}

**Per-atom Doppler (twirl option `doppler`, default `"per_atom"` since 2026-11-02).** Option `"common"` gives both atoms of a CZ one quasi-static detuning, the whole measured $T_2^*$. Physically each atom's Doppler shift $k_\mathrm{eff} v$ is its own; only laser frequency and light-shift noise are common to a pair, and a common detuning never drives the antisymmetric state $(|1r\rangle - |r1\rangle)/\sqrt{2}$. L1 derives the Doppler width from `atom_temperature_uk`, `atom_mass_amu` and the two Rydberg beams (`rydberg_*_wavelength_nm`, `rydberg_beam_angle_deg`; the derived entry `doppler_sigma_rad_us`), and `physical.detuning_noise` leaves the rest of the measured $T_2^*$ as the common part. `seg_superop` averages over the pair's mean detuning (`n_gh` nodes) and half their difference (`N_GH_D` = 3 nodes, enough since the difference is small; mirror nodes are the same map with the atoms exchanged), so a CZ record costs about twice the common one. When the Doppler width alone exceeds the measured $T_2^*$, the common part is 0 and the record's approximation note says by how much. The table compares the two on every profile.

{{DOPPLER_SPLIT}}

### 9.2 Laser intensity and phase noise

No profile's paper quotes a laser-noise level, so `rabi_rel_sigma` (shot-to-shot relative Rabi error, 1%) and `laser_linewidth_khz` (white frequency noise FWHM, 1 kHz) are `assumed` everywhere. [laser_noise_sweep.py](../scripts/laser_noise_sweep.py) varies each one with the other held at its profile value (log: [laser_noise.log](laser_noise.log)). `rb87_bluvstein2024` has the same CZ inputs as `rb87_evered2023` and is not swept separately.

![CZ error against laser noise](fig/laser_noise.png)

{{LASER_NOISE}}

Either term alone closes the gap to the measured CZ error in both profiles: about 3% shot-to-shot Rabi error, or a white-noise linewidth of roughly 3 to 5 kHz. The two are not separable from a CZ fidelity alone; a Rabi-oscillation decay (intensity, amplitude-dependent) and a spin-echo ground-Rydberg measurement (fast phase noise survives the echo, the quasi-static part in $T_2^*$ does not) would tell them apart. The sweep sets an upper bound: a laser noise level above the crossing points would make the model worse than the experiment.

### 9.3 ARC against the cited values

[atomic_data.py](../packages/oraql-atoms/src/oraql/physical/atomic_data.py) runs ARC (survey row 15) for the Rydberg and intermediate states of every profile (log: [atomic_data.log](atomic_data.log)). A profile uses an ARC value only where its paper quotes none (`computed`); otherwise ARC is a cross-check. The second table checks the C6 that Pulser (survey row 5) ships in its device specs.

{{ARC_TABLE}}

### 9.4 Non-default profiles

{{PROFILE_TABLES}}
