# 03. Pulse and calibration layer: Lindblad simulation, Pauli twirl, parameter updates

Layer L2 of [01_architecture.md](01_architecture.md). Input: `PhysicalParameters` ([02_physical.md](02_physical.md)). Output: `CalibrationRecord`, the Pauli and loss channels per native primitive in exactly the form PPVM accepts (`pauli_error`, `two_qubit_pauli_error`, `loss_channel`, `correlated_loss_channel`, see [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md)). Feedback input: `CalibrationUpdate`. Code: [twirl.py](../packages/oraql-atoms/src/oraql/pulse/twirl.py), [calibration.py](../packages/oraql-atoms/src/oraql/pulse/calibration.py), checks in [check_twirl.py](../scripts/check_twirl.py) (log [twirl_checks.log](twirl_checks.log)) and [check_calibration.py](../scripts/check_calibration.py) (log [calibration_demo.log](calibration_demo.log)). Example output: [CalibrationRecord_rb87.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json), validated against [calibration_record.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/calibration_record.json).

![Twirl checks: dephasing against the analytic formula, the twirled CZ, and its error budget](fig/twirl_checks.png)

## 1. Pipeline

1. Pick the primitive (`rz`, `rx`, `ry`, `r`, `global_r`, `cz`, `move`, `reset`) and its pulse sequence.
2. Build $H(t)$ and the collapse operators from the parameter table (section 2).
3. Integrate the Lindblad equation to the superoperator $\mathcal{E}$ on the four-level space (exact for piecewise-constant pulses, $\mathcal{S} = \prod_k e^{\mathcal{L}_k \tau_k}$).
4. Remove the ideal gate to obtain the error channel $\mathcal{N}$ with $\mathcal{E} = \mathcal{N}\circ\mathcal{U}$.
5. Compute the Pauli transfer matrix of $\mathcal{N}$ on the computational subspace, read the loss, and twirl (section 4).
6. Write the result into `CalibrationRecord.primitives`, add every discarded effect to `approximations` (section 7).

QuTiP is the reference Lindblad solver chosen in the survey (row 17). The module builds the same Liouvillian in plain numpy so that the 16-dimensional two-atom problem needs no solver loop. [check_twirl.py](../scripts/check_twirl.py) asserts the numpy superoperator equals `qutip.liouvillian` exponentiated to $10^{-9}$. That test confirms conventions (vectorisation order and dissipator form), not independent physics, because both use the same formula.

## 2. Pulse and noise model per primitive

Hamiltonian of the two-atom CZ (units rad/us), per atom $H_i = \tfrac{\Omega}{2}\left(e^{i\varphi}|r\rangle\langle 1| + \text{h.c.}\right) - \Delta|r\rangle\langle r|$ and the pair term $V|rr\rangle\langle rr|$ with $V = 2\pi \cdot 450$ MHz.

| Noise term | Collapse operator | Rate (1/us) | Source parameter |
|---|---|---|---|
| Rydberg decay | $\sqrt{\gamma_r \eta}\,|k\rangle\langle r|$, $k \in \{L, 1, 0\}$ | $\gamma_r = 1/88$ | `rydberg_lifetime_us`, `rydberg_branch_*` |
| Scattering from $|1\rangle$ | $\sqrt{\gamma_{sc,1}\eta_e}\,|k\rangle\langle 1|$ | $\gamma_{sc,1} = 2.1\times10^{-3}$ | `rabi_lower_mhz`, $\Delta$, `intermediate_*` |
| Scattering from $|r\rangle$ | $\sqrt{\gamma_{sc,r}\eta_e}\,|k\rangle\langle r|$ | $\gamma_{sc,r} = 3.4\times10^{-3}$ | `rabi_upper_mhz` |
| Rydberg dephasing | static detuning $\delta \sim \mathcal{N}(0,\sigma^2)$ on $|r\rangle$, $\sigma = \sqrt2/T_2^*$ | $\sigma = 0.471$ | `t2star_rydberg_us` |
| Laser intensity noise | static Rabi error $\Omega \to \Omega(1+\epsilon)$, $\epsilon \sim \mathcal{N}(0,\sigma_\Omega^2)$, constant per gate (shot to shot); 5-node Gauss-Hermite average | $\sigma_\Omega = 0.01$ (relative) | `rabi_rel_sigma` (assumed) |
| Position spread | the pair distance $R \sim \mathcal{N}(R_0, \sigma_R^2)$, quasi-static over a gate, $\sigma_R = \sqrt2$ `position_sigma_um`; the entry is the mean of the pulse (calibrated at $R_0$) at $R_0$ and $R_0 \pm \sqrt3\,\sigma_R$, weights 2/3, 1/6, 1/6 (`position_spread`) | static | `position_sigma_um` |
| Laser phase noise | $\sqrt{\gamma_L}\,|r\rangle\langle r|$ per atom, white frequency noise, ground-Rydberg coherence decays at $\gamma_L/2 = \pi\Delta\nu$ | $\gamma_L = 2\pi\Delta\nu = 6.3\times10^{-3}$ | `laser_linewidth_khz` (assumed) |
| Ground dephasing | $\sqrt{1/2T_2}\,(|0\rangle\langle0| - |1\rangle\langle1|)$ | $5\times10^{-7}$ | `t2_ground_us` |
| Raman scattering (single-qubit gates) | half loss to $|L\rangle$, quarter Rayleigh dephasing (split assumed) | $\epsilon_R/t_{\pi/2}$ | `raman_scattering_error` |

Other primitives:

- `rx`, `ry`, `r`, `global_r`: resonant rotation by $\pi/2$ with Rabi frequency $\theta/t$, durations 5 us (local) and 1 us (global), plus the terms above. The entry records its angle (`angle_rad`); a rotation by $\theta$ at the same Rabi frequency lasts $|\theta|/(\pi/2)$ as long, and the consumer scales the entry's probabilities by that factor (`oraql.contracts.rotation`). Raman scattering is therefore a rate, $\epsilon_R$ over the $\pi/2$ duration, not a fixed error per pulse. An assumed depolarizing floor `single_qubit_depol_error` is added after the twirl, $\epsilon/3$ on each of X, Y, Z.
- `rz`: a frame change with zero duration and zero noise (`virtual`) when L1's `local_rz_duration_us` and `local_rz_error` are 0, as for Rb. Otherwise a physical light-shift rotation of that duration with depolarizing error `local_rz_error`, the same for every angle (Cs: 0.25 us, 9.8e-4); the local `rx` and `ry` then include one such rotation, so their entries carry its error too.
- `move`: idle dephasing over `move_duration_us` (closed form below) and loss `move_loss_prob`. L3 charges a move as the idle over its actual time, echoed or not; the quanta it adds dephase the atom over its stretch (`idle.thermal`, schema 0.8).
- `reset`: an X error with probability `reset_error`, lasting `reset_duration_us`, with loss `reset_loss_prob` (all from L1).
- Idle: closed form, section 5. Evaluated by the consumer at the waiting time.

## 3. Pluggable CZ implementation

A CZ protocol is any object with `segments(omega_rad_us)` that returns a list of constant pulses `(duration_us, Omega, phase, Delta)`. Register it with `twirl.register_protocol`; the record stores its name in `cz_protocol`. Everything downstream (ideal-gate phase fit, twirl, record) is unchanged. `PiecewiseProtocol` wraps a list of $(\Omega T_k, \varphi_k, \Delta_k/\Omega)$.

**Default `time_optimal_two_pulse`.** Two constant-amplitude global pulses with the same detuning and a phase jump. This is the protocol of [Levine et al. 2019](https://doi.org/10.1103/PhysRevLett.123.170503). [Jandura and Pupillo 2022](https://arxiv.org/abs/2202.00903) quote its duration as $T\Omega_{max} = 8.58536$ and find a smooth-phase pulse about 10% faster, $T^*\Omega_{max} = 7.612$. The id keeps the name from the plan, but in the Jandura and Pupillo sense the time-optimal pulse is the second protocol below. A numerical search for the shortest noiseless solution with $V\to\infty$ ([twirl.py](../packages/oraql-atoms/src/oraql/pulse/twirl.py) `search_two_pulse`, 20 random starts) gives

| Parameter | Found | Reference |
|---|---|---|
| $\Delta/\Omega$ | $-0.37737$ | 0.377371 as I recall from Levine et al., sign convention differs (not read in this session) |
| phase jump $\xi$ | $3.9025$ rad | 3.90242 as I recall (not read in this session) |
| $\Omega T$ total | $8.5852$ | **8.58536** in Jandura and Pupillo (read in the PDF) |
| gate time at $\Omega/2\pi = 4.6$ MHz | **0.2970 us** | |

The total duration matches the published value to $2\times10^{-5}$, which independently confirms the Hamiltonian convention ($\Omega/2$ coupling, $-\Delta|r\rangle\langle r|$). With these constants the noiseless gate at $V/\Omega = 2\times10^{4}$ has process infidelity $7\times10^{-9}$ ([twirl_checks.log](twirl_checks.log)).

**Second protocol `smooth_phase_sinusoid`.** Constant amplitude and phase $\varphi(t) = A\cos(\omega t - \varphi_0)$, discretised into 240 pieces, with the published parameters of Evered et al. (Methods Eq. 1): $A = 2\pi\times0.1122$, $\omega = 1.0431\,\Omega$, $\varphi_0 = -0.7318$, $\Omega T/2\pi = 1.215$. It is an exact gate (noiseless infidelity $6.6\times10^{-6}$, from the four-digit published constants and the discretisation), lasts 0.2641 us, and has a total average error of 0.311% against 0.331% for the two-pulse protocol. Switching the default is one argument, `cz_protocol` in the record. A third, deliberately detuned `PiecewiseProtocol` changes $F_{avg}$ from 0.99669 to 0.97414, which verifies that the plug-in point reaches the record. Other candidates are a three-pulse protocol or a measured waveform from a Pulser abstract-representation JSON.

**Ideal gate.** The CZ is only defined up to single-atom phases, which real devices remove with a calibrated Z rotation (Evered et al. scan it as a gate parameter). The module fits the single-atom phase $\theta$ from the noiseless unitary, $\theta = \arg\langle 01|U|01\rangle \langle 00|U|00\rangle^{*}$, and takes $U_{ideal} = \mathrm{diag}(1, e^{i\theta}, e^{i\theta}, -e^{2i\theta})$. The residual phase error is $\pi$ to $3\times10^{-4}$ rad.

**Protocol per profile and finite blockade.** Both protocols above assume $V \gg \Omega$. The Cs profile `cs133_radnaev2024` of document 02 has $V/\Omega = 3.4$, where the two-pulse gate has 3.96% error even without noise and a two-pulse search finds nothing better. [cz_optimize.py](../packages/oraql-atoms/src/oraql/pulse/cz_optimize.py) optimises a phase profile $\varphi(t) = A\cos(\omega t-\varphi_0) + \delta_0 t + \sum_{k=2}^{K}(a_k\cos k\omega t + b_k \sin k\omega t)$ at a given $V/\Omega$, using the exact noiseless evolution of $|01\rangle$ (two levels) and $|11\rangle$ (three levels, $|rr\rangle$ shifted by $V$) with the twirl's Hamiltonian. At $V/\Omega = 10.3/3$ the pure sinusoid ($K=1$) reaches an exact CZ ($1-F < 10^{-13}$) at $\Omega T = 7.896$, close to the 7.85/$\Omega$ sinusoidal-phase pulse the experiment uses; $K=3$ shortens it to 7.667. The sinusoid is registered as `sinusoid_v3p43`. No profile is named: `twirl.default_protocol` takes the first protocol of `twirl.DEFAULT_ORDER` (`time_optimal_two_pulse`, then `sinusoid_v3p43`) that is a CZ without noise at the profile's $V/\Omega$, computed from L1's $C_6$, spacing and $\Omega$, within the protocol's `noiseless_tol` ($10^{-3}$ in $1-F_\mathrm{avg}$). `build_record` raises for a protocol that is not its target gate without noise on the profile, so a calibration update of $C_6$, spacing or $\Omega$ that moves $V/\Omega$ away from the sinusoid's design point fails loudly, and the optimiser has to be rerun. Each protocol also carries its target conditional phase `target_cphase` ($\pi$ for every protocol here); the record carries it as `target_cphase_rad`, every ideal gate of the twirl and of the honest fit is built from it, and the L3 compiler lowers `cz` only from a record whose target is $\pi$. Results per profile: section 9.1 of document 02.

**Leakage in $F_{avg}$.** `cz_record` reports `F_avg` $= (d F_{pro}+1)/(d+1)$, which assumes the map stays in the qubit subspace, and `F_avg_leak` $= (d F_{pro}+R_{00})/(d+1)$ with $R_{00}$ the mean survival. The first understates the error by leakage/5: 0.036 percentage points for the Rb default, 0.055 for Cs. Loss is in the record either way, as `p_loss`.

## 4. Twirling procedure

Let $d = 2^n$ for $n$ qubits and $P_j$ the Pauli strings (for $n=2$ in the order $II, IX, IY, IZ, XI, \dots, ZZ$, first letter is the first atom).

1. **Embed.** Computational operators $Q$ are embedded into the four-level space (zero outside $\{|0\rangle,|1\rangle\}$).
2. **Error channel.** $\mathcal{N}(\sigma) = \mathcal{E}(\mathcal{U}^{-1}\sigma)$, so the error acts after the ideal gate.
3. **Pauli transfer matrix** on the computational subspace,
$$R_{ij} = \frac{1}{d}\,\mathrm{Tr}\!\left[P_i\ \Pi\,\mathcal{E}\!\left(U^\dagger P_j U\right)\Pi\right],$$
where $\Pi$ projects both atoms onto $\{|0\rangle,|1\rangle\}$. Population that left the subspace is not in $R$.
4. **Twirl.** Averaging $\mathcal{N}$ over the Pauli group keeps only $R_{jj}$. The Pauli probabilities are the Walsh-Hadamard transform of the diagonal,
$$p_k = \frac{1}{4^{n}} \sum_j (-1)^{\langle k, j\rangle} R_{jj}, \qquad \langle k,j\rangle = 1\ \text{iff}\ P_k\ \text{and}\ P_j\ \text{anticommute}.$$
5. **Loss.** Start from each computational basis state, evolve, and read the population outside the subspace per atom, averaged over the four inputs. $p^{loss}_a = 1 - \text{surv}_a$.
6. **Conditioning.** $\sum_k p_k = R_{00}$ is the average survival of both atoms. The record stores $p_k / R_{00}$ for $k \neq 0$, the Pauli probabilities **given both atoms survived**. PPVM applies loss first and Pauli noise on the survivors, so the two pieces compose as the simulation does.
7. **Correlated loss.** For two atoms, `p_loss_corr = [p0, p1, p2]` follows PPVM's `correlated_loss_channel`: $p_0$ = probability that both are lost, $p_1$ = probability that one named atom is lost alone (average of the two), $p_2$ = loss probability of an atom whose partner is already lost, taken from a one-atom simulation without blockade. The marginals satisfy $p^{loss}_a = p_0 + p_1$ (checked: $3.02\times10^{-4} + 7.60\times10^{-4} = 1.06\times10^{-3}$). A consumer uses either `p_loss` (independent) **or** `p_loss_corr`, not both.
8. **Residual.** `twirl_residual` $= \lVert R - \mathrm{diag}(R)\rVert_F / \sqrt{d^2}$, the size of the off-diagonal (coherent) part that the twirl removed.
9. **Physicality.** All $p_k \ge 0$ (the diagonal of a CP map's PTM gives non-negative Walsh coefficients), $\sum p_k \le 1$, $p_0 + 2p_1 \le 1$. [check_twirl.py](../scripts/check_twirl.py) asserts them for every primitive.

For a single qubit $n=1$ the same formula gives $p_x = (R_{II} + R_{xx} - R_{yy} - R_{zz})/4$ and cyclic permutations.

## 5. Analytic checks

**Pure dephasing (required check).** With the single collapse operator $L = \sqrt{1/(2T_2)}\,Z$ the coherence decays as $e^{-t/T_2}$, the PTM diagonal is $(1, e^{-t/T_2}, e^{-t/T_2}, 1)$, and the Walsh-Hadamard transform gives

$$p_z = \frac{1 - e^{-t/T_2}}{2}, \qquad p_x = p_y = 0.$$

The generic engine reproduces this to $1.1\times10^{-16}$ at 41 times from 0 to $4T_2$ with $T_2 = 100$ us (left panel of the figure).

**$T_1$ plus $T_2$.** Amplitude damping $|1\rangle\to|0\rangle$ at $1/T_1$ and pure dephasing so that the total is $1/T_2 = 1/2T_1 + 1/T_\phi$ twirl to

$$p_x = p_y = \frac{1 - e^{-t/T_1}}{4}, \qquad p_z = \frac{1 - e^{-t/T_2}}{2} - p_x.$$

Valid for $T_2 \le 2T_1$. Matches the engine to $1.1\times10^{-16}$ for $T_1 = 150$, $T_2 = 200$ us. This is the closed form the idle model in `CalibrationRecord.idle` uses (it is my derivation, now verified against the engine, not against PPVM).

**Echo or not (schema 0.4).** $T_2$ above is the echoed time (`t2_ground_us`). A wait with no echo dephases with the free-decay $T_2^*$ (`t2star_ground_us`), a Gaussian $p_z = (1 - e^{-(t/T_2^*)^2})/2 - p_x$ for the quasi-static detuning, with the same $p_x$. $T_2^*$ is the total decay, so below $t = (T_2^*)^2/(2T_1)$ (0.83 us at the defaults) no completely positive map has both this coherence and this $T_1$; there $p_z$ would be negative and is set to 0, a model choice that overstates the dephasing by at most $p_x$ (`oraql.contracts.idle.idle_pauli1`). An echo (CPMG-2: two `rx`($\pi$) half the wait apart, at $1/4$ and $3/4$ when the atom does not move) costs two pulses, each the record's `rx` entry at $\pi$. The record publishes the shortest wait at which the echo pays, `idle.echo.crossover_us`: the first $t$ at which the unechoed idle error reaches the echoed one plus the two pulses (`oraql.contracts.idle.echo_crossover_us`). It follows from L1's $T_1$, $T_2$, $T_2^*$ and the pulse alone, for an isolated wait of a cold atom. The record cannot see what else a wait shares a stretch with: the static detuning of the stretch's other waits adds to it coherently, and the quanta its moves added dephase it further. So the compiler starts from the crossover and chooses per stretch, keeping the echoed waits it charges least: one balanced pair can refocus a whole stretch, and a stretch of short waits can need one (`EchoPolicy.rule` `stretch`, decided 2026-12-04). A program that sets its own `echo_min_us` gets that threshold wait by wait (document 04). The compiler balances the stretch between gates that do not commute with Z: an echo of a wait $W$ with its pulses $d$ apart acts on a static detuning for $b = W - 2d$, and the $b$ of the stretch's echoes are chosen to cancel its unechoed waits where the moves allow. What is left, $B$ in all, is charged once as $p_z = (1 - e^{-(B/T_2^*)^2})/2$ (less what unechoed ops already carry; `oraql.contracts.idle.detuning_pz`), and an echo with $W^2 - b^2$ below the crossover squared is left out (`idle.refocuses`).

**Two-qubit ordering.** A correlated $ZZ$ dephasing $L = \sqrt{\gamma}\,Z\otimes Z$ gives $p_{ZZ} = (1 - e^{-2\gamma t})/2$ in the fifteenth slot and zero elsewhere, which fixes the index convention and the Walsh-Hadamard signs for $n=2$.

**Gate-level reference.** Noiseless CZ with $V/\Omega = 2\times10^4$ has process infidelity $7\times10^{-9}$.

## 6. Derived channel table (default Rb-87 parameters)

| Primitive | Duration (us) | $p_x$ | $p_y$ | $p_z$ | Loss per atom | Twirl residual |
|---|---|---|---|---|---|---|
| `rz` | 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0e+00 |
| `rx` | 5 | 4.26e-08 | 3.88e-05 | 3.88e-05 | 1.50e-04 | 3.5e-05 |
| `ry` | 5 | 3.88e-05 | 4.26e-08 | 3.88e-05 | 1.50e-04 | 3.5e-05 |
| `r` | 1 | 9.18e-09 | 3.78e-05 | 3.78e-05 | 1.50e-04 | 3.4e-05 |
| `global_r` | 1 | 9.18e-09 | 3.78e-05 | 3.78e-05 | 1.50e-04 | 3.4e-05 |
| `cz` | 0.2970 | see 15 entries | | | 1.298e-03 | 0.0122 |
| `move` | 200 | 8.33e-07 | 8.33e-07 | 9.92e-05 | 1.00e-03 | 0.0e+00 |
| `reset` | 50 | 2.50e-03 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0e+00 |

Idle: $T_1$ = 6e+07 us, $T_2$ = 1e+06 us, trap loss rate 1.00e-07 /us. Readout: flip 0 to 1 0.00085, 1 to 0 0.00085, loss 0.001, 500 us.

CZ details: gate time 0.2970 us; Pauli probabilities given survival (1.710e-03 total) are dominated by $Z$ errors, $p_{IZ} = p_{ZI} = $ 5.38e-04, $p_{ZZ} = $ 4.90e-04, the eight other non-zero entries are 1.8e-05 each (IX, IY, XI, XZ, YI, YZ, ZX, ZY). Loss is 1.298e-03 per atom, 12% of it joint; 4.467e-04 of it is leakage (the atom stays trapped in another sublevel), and in 1.59e-04 of gates one atom leaks while the other is left in $|r\rangle$ and lost (the leaked atom no longer blocks it, so the rest of the pulse re-excites it). Average gate error $1 - F_{avg} = $ 0.331%.

**Comparison with the Evered et al. budget** (Extended Data Fig. 4 of the paper; "this model" is the drop in $F_{avg}$ when one mechanism is switched off, so the entries are not additive):

| Source | Evered simulation (% error) | This model (% error) |
|---|---|---|
| Scattering from $|1\rangle$ and $|0\rangle$ | 0.06 to 0.12 | 0.058 |
| Rydberg $T_1 = 88$ us | 0.113 | 0.102 |
| Rydberg $T_2^* = 3$ us | 0.134 | 0.097 |
| Laser intensity noise, assumed 1% Rabi (02) | not listed | 0.024 |
| Laser phase noise, assumed 1 kHz (02) | not listed | 0.043 |
| Position fluctuation | 0.012 | 0.000 (the pair distance over `position_sigma_um`, assumed) |
| $m_J = -1/2$ Rydberg state | 0.06 to 0.15 | not modelled |
| Finite blockade | not listed | 0.006 |
| **Total** | **0.38 to 0.47** (simulation), 0.52 (measured, 99.48%) | **0.331%** (two-pulse), 0.311% (smooth phase) |

$T_1$ and scattering agree with Evered's budget. $T_2^*$ is 40% smaller. The model has no $m_J$ term, and its decay of the Rydberg state uses a lowest-order scattering rate. The two laser-noise rows are not in Evered's budget, and their size rests on assumed values (no paper quotes them); the sweep in section 9.1 of document 02 and [laser_noise.png](fig/laser_noise.png) show how the CZ error moves with each. The phase-noise term is the white part only: slow frequency noise is already inside the measured $T_2^*$, so a linewidth that includes it would count it twice. About 0.2% of the measured error remains unexplained. This is the quantity the calibration loop in section 8 absorbs, and it should not be read as agreement with the measured fidelity.

## 7. What the twirl discards

Each row becomes an `ApproximationNote` in the record (kinds are those of [common.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/common.json)).

| Discarded | `kind` | Size in the default CZ | Consequence | Recovery |
|---|---|---|---|---|
| Off-diagonal PTM, coherent error (over-rotation, residual phase, finite blockade) | `coherent_error` | `twirl_residual` = 0.0125 (amplitude), 0.006% fidelity | a coherent error that adds as $N$ in amplitude is modelled as incoherent, so repeated-gate error scales as $N$ instead of $N^2$ in the infidelity | emit a small `rzz` or `rz` gate in PPVM (non-Clifford cost), or reduce the twirl residual by compiling Pauli frames |
| Leakage placed at the end of the gate; an atom left in the Rydberg manifold follows `rydberg_fate` (lost at once by default) | `leakage` | 4.467e-04 leaked per atom of 1.298e-03 loss; joint outcomes in `p_out_joint` | black-body transfer to other Rydberg states (`rydberg_branch_bbr_fraction`) moves the atom to level $|R'\rangle$, undriven and still blockading its partner (by `rprime_blockade_factor`, assumed 1: at the nominal pair distance the both-out cell ll of `p_out_joint` is 1.03e-07 at 1, 1.53e-07 at 0.5 and 1.43e-04 at 0, while kl stays 7.97e-05 and the survival-conditioned $F_{avg}$ does not change, `check_twirl`), which then follows the fate of $|r\rangle$ (`rydberg_ejection_us`, 0 = ejected at once, as Evered et al. assume); a radiative decay to another ground sublevel leaves the atom trapped (`leak_trapped_fraction`): with L3 `leakage="track"` it is dark to later gates (PPVM sees a lost atom), a reset returns it and it reads as 1 with `leak_reads_one`; `leakage="as_loss"`, the compiler's default for the reference studies, counts it as loss; the partner's dynamics after a mid-gate decay enter only through the joint outcomes | a leaked atom in $|r\rangle$ that later decays back is not modelled; the tweezer is assumed to eject it |
| Amplitude damping (non-unital part of $T_1$ and of Rydberg decay into $|0\rangle,|1\rangle$) | `amplitude_damping_twirl` | $p_x = p_y$ terms only | the twirled channel is unital, so the fixed point is the maximally mixed state, not $|0\rangle$ | `amplitude_damping` on PauliSum only, not on the tableau |
| Loss that depends on the qubit state | `state_dependent_loss` | $|1\rangle$ scatters, $|0\rangle$ does not | the record stores the average over inputs; the tableau `asymmetric_loss_channel` is a trajectory approximation without back-action | per-input loss pair $(p_0, p_1)$ with the caveat in the PPVM spec |
| Crosstalk and spectator errors | `crosstalk` | none in the primitive records | beam leakage onto neighbours and the blockade between a pair and a spectator are absent | an unpaired atom in a CZ zone gets the lone-atom channel of the CZ (`noise.spectator_channels`), other spectators the idle model; blockade with neighbours only in `full_dm` crosstalk |
| Motional heating and position-dependent gate error | `motional_heating` | an atom's added quanta dephase it through the light shift of its trap (the record's `idle.thermal`, since 2026-11-25, in place of an unsourced constant per quantum), charged over each stretch between gates that rotate its Z; the CZ entry is averaged over the pair distance that the atoms' thermal positions spread (`position_spread`, three Gauss-Hermite nodes, since 2026-11-16), and the quanta an atom carries raise its later CZs through the record's `heating` slopes: the wider Doppler shift (2026-11-15) and the wider spread of the pair distance (2026-11-16) | the Rydberg beams' intensity over the spread, heating by the CZ's trap release and by imaging, and a moving tweezer that shifts the qubit differently are not modelled | assumes reset recools (flag `reset_recools_motion`); the compiler checks the heating range between resets and warns past the record's `range_quanta` |
| Non-Markovian and quasi-static noise memory | `other` | $T_2^*$ is averaged inside one gate | slow detuning noise is correlated from gate to gate, the twirled record is independent per use | echo sequences or a correlated noise model upstream |
| Time dependence inside the primitive | `other` | all errors are applied after the gate | errors that occur before a Pauli-frame update are not ordered correctly with it | split the primitive into segments |
| Measurement back-action | `readout_flip` | an X before the Z measurement with each state's flip probability; the split is assumed equal on Rb and follows the raw dark and bright errors on Cs | | readout calibration histogram |
| Correlations between the two atoms' Pauli errors beyond the 15-element joint | `other` | none, joint is exact | the twirled channel is a legal 2-qubit Pauli channel, so nothing is lost here | |

## 8. How calibration data updates the parameters

Chain: experiment data (L1) $\to$ fit $\to$ `CalibrationUpdate` $\to$ `PhysicalParameters` entry $\to$ re-run the twirl $\to$ new `CalibrationRecord`. Code: [calibration.py](../packages/oraql-atoms/src/oraql/pulse/calibration.py).

| Experiment (`experiment_kind`) | Fitted quantity | Updates parameter |
|---|---|---|
| Ground Ramsey / echo (`ramsey_t2`) | $T_2^*$ or $T_2$ of the qubit | `t2star_ground_us`, `t2_ground_us` |
| Ground-Rydberg Ramsey (`ramsey_t2`) | $T_2^*$ of the transition | `t2star_rydberg_us` |
| Rydberg Rabi scan (`rabi`) | $\Omega$, damping | `rabi_two_photon_mhz`, with the blockade radius re-derived |
| Rydberg lifetime scan (`t1`) | $T_1$ of $|r\rangle$ | `rydberg_lifetime_us` |
| Recapture or hold-time scan (`loss_scan`) | trap lifetime, loss per move | `trap_lifetime_s`, `move_loss_prob` |
| Imaging histogram (`readout_histogram`) | flips and loss | `readout_flip_*`, `readout_loss_prob` |
| CZ randomized benchmarking (`cz_benchmark`) | $F_{CZ}$ | none directly, see below |

**Update rule.** Each fit has a value $x$ and standard error $s$; the old entry has prior width $\sigma_p$ (its `uncertainty`, or 50% of the value when it has none). The new value is the inverse-variance blend $\text{new} = w\,\text{old} + (1-w)\,x$ with prior weight $w = s^2/(s^2 + \sigma_p^2)$, stored as `ParameterUpdate.prior_weight`. A result outside `[valid_lo, valid_hi]` is rejected (architecture invariant 2 of `CalibrationUpdate`), and the entry source becomes `calibrated`. Updates are append-only.

**Worked example** ([calibration_demo.log](calibration_demo.log)). A synthetic Ramsey fit $T_2^* = 2.4 \pm 0.2$ us on the Rydberg transition, prior width 0.5 us, gives $w = 0.138$ and $T_2^* = 2.483$ us. $F_{avg}$ of the CZ moves from 0.99753 to 0.99717. A fit that would push $T_2^*$ to 51.5 us is rejected by the range check. The fit is synthetic: no measured data were used.

**Benchmarks under-determine the parameters.** A CZ benchmark gives one number. Holding everything else fixed, matching the measured 99.48% needs $T_2^* = 1.42$ us **or** a Rydberg lifetime of 23.9 us, so a benchmark alone cannot assign the 0.2% gap of section 6. The rule is to update parameters from the dedicated experiments above and use $F_{CZ}$ as a consistency test: its gap to the model is reported, and a residual Pauli-Z plus loss term (labelled `calibrated`, not physical) absorbs what is left.

**Reading plots.** The `CalibrationUpdate.data_ref` points to either a CSV or a plot image. [QCalEval](https://github.com/nvidia/QCalEval) ([survey](00_survey.md) row 25) tests whether a vision model reads neutral-atom calibration plots (MOT loading, tweezer array, Rydberg spectroscopy, Ramsey, CZ benchmark). In this design a model reading a plot proposes a `FitResult`, and a human or a numerical refit accepts it before it becomes a `ParameterUpdate`, because QCalEval measures reading accuracy, not fitting accuracy. The fit and graph structure are borrowed from Qibocal (row 22), Qiskit Experiments (row 23), ndscan (row 27) and Qualibrate (row 29), none of which is a dependency (survey gap 2: no existing tool turns neutral-atom scan fits into Pauli and loss parameters). ARC (row 15) supplies reference $C_6$ and lifetimes as priors. Pulser's `NoiseModel` (row 5) can import SPAM and dephasing numbers.

## 9. Limits and what was not checked

- The CZ twirl is checked against analytic formulas for dephasing and against Evered's budget only to the extent of section 6. It is **not** checked against a measured process tomography, nor against PPVM output. The PPVM side is the lowering spec.
- The Raman scattering split (half loss, a quarter dephasing) and the depolarizing floor are assumed.
- Single-qubit gates are simulated as resonant square pulses with no light-shift or addressing-crosstalk model.
- Quasi-static averaging assumes Gaussian detuning noise with $\sigma$ set by $T_2^*$. By default (`doppler="per_atom"`) the Doppler part (from L1: temperature, mass and the Rydberg beams) is independent per atom and the rest of $T_2^*$ is common; `doppler="common"` gives both atoms of a pair the same detuning ([02 section 9.1](02_physical.md)).
