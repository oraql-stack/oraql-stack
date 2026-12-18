# 04. Native gates and movement layer (L3): gate set, zones, AOD moves, scheduler

Layer L3 of [01_architecture.md](01_architecture.md). This layer turns a circuit into a timed list of native operations with the noise of each operation attached. It is the layer where durations, parallelism, spectators and motion are decided.

## 0. Contracts and reuse

| Direction | Contract | Producer | What L3 uses or produces |
|---|---|---|---|
| Input | `CalibrationRecord` | L2 ([03_pulse_calibration.md](03_pulse_calibration.md)) | `primitives` (duration, Pauli and loss channels per primitive), `idle`, `readout`, `approximations` |
| Input | `PhysicalParameters` | L1 ([02_physical.md](02_physical.md)) | `sites` (atom positions, zones), $C_6$, blockade radius, gate spacing, move parameters |
| Input | `ProgramDocument` | L4 ([05_circuit.md](05_circuit.md)) | the circuit to lower, already in the native gate vocabulary or transpiled by the rules of 05 |
| Output | `NativeProgram` | L3 scheduler | ordered `NativeOpRecord` list with `NoiseChannel` entries, `total_duration_us` |
| Output | `CircuitLowering` | L3 compiler | `qubit_map`, `LoweredOp` provenance, `diagnostics`; returned to L4 |
| Hand-off | `BackendRequest` | driver | built from `NativeProgram` by the lowering of [07_ppvm_lowering.md](07_ppvm_lowering.md) |

Records used inside these contracts: `NativeOpRecord`, `NoiseChannel`, `PrimitiveChannel`, `IdleModel`, `ReadoutModel`, `ApproximationNote`, `Diagnostic`, `QubitPlacement`, `LoweredOp`.

Reuse, from the decisions of [00_survey.md](00_survey.md):

| Project | Use here | Interface |
|---|---|---|
| MQT QMAP (row 11) | optional placement and routing for zoned architectures | Python API `mqt.qmap.na.zoned`, `.naviz` schedule in, durations and noise attached afterwards |
| bloqade-lanes (row 2) | optional lane-based move planner | `.sst` text and architecture JSON, `PPVMSimulatorBackend` for the Pauli+loss path |
| bloqade-circuit (row 1) | `native.gate` dialect names, `GeminiNoiseModelABC` field names | import and export of the gate list |
| Enola (row 13) | stage-wise scheduling and the fidelity-product estimate | ideas only |
| ARTIQ (row 26) | timeline semantics: an op has a start and a duration, parallel ops share a start | ideas only |

Neither QMAP nor Enola attaches channels, so the noise attachment of section 5 is new code. The built-in scheduler of section 6 is deliberately small (as soon as possible, per atom) so that a delegated placement can replace it without changing `NativeProgram`.

## 1. Native gate set

Names are the `NativeOpRecord.name` enum. Durations and channels are the Rb-87 values of [CalibrationRecord_rb87.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json), produced by 03.

| Native op | Targets | Duration (us) | Channels attached (all from `CalibrationRecord`) |
|---|---|---|---|
| `rz` | 1 atom | 0 | none, frame change (assumption of 03, section 2) |
| `rx`, `ry`, `r` | 1 atom, local | 5.0 per $\pi/2$ | `pauli1` $(p_x,p_y,p_z)$ and `loss` per target, per $\pi/2$ |
| `global_r` | all atoms of the array | 1.0 per $\pi/2$ | `pauli1` and `loss` per atom, per $\pi/2$ |
| `cz` | 2 atoms | 0.2970 | `pauli2` (15 entries) and one `loss` per atom |
| `move` | 1 atom per op, ops of one group share an AOD pass | 200 | `pauli1` (dephasing) and `loss`; the heating of section 4 acts on the stretch |
| `idle` | 1 atom | gap length | `pauli1` with $p_z$ from `idle`, and `loss` |
| `measure` | 1 atom per op | 500 | `loss`, then `readout_flip`, section 5 |
| `reset` | 1 atom | 50 | `pauli1` $p_x = 0.0025$ |

Rotations: `rx`, `ry` and `r` (angle and phase) carry their angle in `params` (rad). The record's pulse entries are the $\pi/2$ pulse (`angle_rad`); a rotation by $\theta$ is the same drive at L1's Rabi frequency for $|\theta|/(\pi/2)$ as long, so its duration and every probability of its channel scale by that factor (`oraql.contracts.rotation`; L2 checks the rule against the exact pulse at $\pi$, `tests/test_pulse_angle.py`). An $X$ or $Y$ gate and an echo pulse are $\pi$ rotations: twice the time and error of a $\pi/2$. A circuit rotation by any other axis is rewritten into `rz` plus one `ry` or `rx` by the rules of 05. Because `rz` is a frame change it costs nothing and commutes into later pulses.

**Global versus local rotations.** `global_r` addresses every atom with one Raman pulse (1 us). A local `rx` addresses chosen atoms with the tweezer-based beam (5 us per layer). The compiler chooses `global_r` when every atom in the array receives the same rotation in that layer, which includes the case where the rotation is a no-op on unused atoms because they are in $|0\rangle$ and the rotation is applied before they are needed. Otherwise it emits local ops. Atoms that are in the addressed zone and not targeted receive no extra noise in v0.1. Crosstalk of the local beam is reduced to nothing and recorded as an `ApproximationNote` of kind `crosstalk` with a `Diagnostic` of severity `warning` (code `L3-CROSSTALK-DROPPED`).

## 2. CZ with blockade pairing

The CZ is applied by the zone-wide Rydberg beam to every atom in a zone at once, as in [Evered et al. 2023](https://arxiv.org/abs/2304.05420) and [Bluvstein et al. 2023](https://arxiv.org/abs/2312.03982). Three rules follow, all checked by the scheduler.

1. **Every atom illuminated is a participant.** All atoms inside a Rydberg-illuminated zone during a `cz` must be members of a pair. An unpaired atom in the zone would receive an unintended single-atom Rydberg pulse. The scheduler raises an error `Diagnostic` (`L3-ZONE-SPECTATOR`) and does not insert a hidden gate. The way out is to move the atom out of the zone first. An SLM atom cannot move, so a program that keeps one in the zone still compiles, and the atom gets the pulse's noise: the CZ lists it in `spectators` and carries its lone-atom channel (`noise.spectator_channels`, decided 2026-10-24), the channel of a CZ's live atom whose partner is dark. Its Pauli part needs a record built with `lone_atom=True`; without one only its departures are attached, and the diagnostic says so. Its blockade with the pair is only in `full_dm`'s crosstalk.

**Light outside the zone (a mixed design, noted 2026-10-25).** The rules above treat the zone's beam as all or nothing: atoms outside a lit zone get no Rydberg light. The default gate parameters are Evered et al. 2023's (one gate region, SLM top-hats, a differential light shift of about 1.1 MHz), while this layout is zoned after Bluvstein et al. 2023, whose top-hat tail is about 0.1 of the intensity at storage and whose storage atoms are protected by a ~20 MHz light shift. With the default parameters that protection is small, so a tail of 1e-2 of the intensity would cost each atom outside the zone 3.4e-4 to 4.8e-4 loss per CZ layer ([halo_check.json](halo_check.json), `scripts/halo_check.py`; gap "Zoned layout with single-zone gate parameters" in [docs/gaps.md](../docs/gaps.md)). Results on zoned layouts assume that tail is well below 1e-2.
2. **Pair spacing.** Partners sit at `gate_spacing_um` = 2 um, where $V/2\pi = C_6/r^6 = 450$ MHz (02 spec). The blockade radius is $R_b = 4.293$ um.
3. **Pair separation.** Another atom in the same zone must couple weakly to both partners. The threshold is $V/2\pi < 0.01\,\Omega/2\pi = 0.046$ MHz, which gives a minimum distance
$$ r_{min} = \left(\frac{C_6}{0.01\,\Omega}\right)^{1/6} = \left(\frac{28\,800}{0.046}\right)^{1/6} = 9.25 \text{ um}. $$
The 1% threshold is my choice for v0.1 (assumed, not from the papers). A violation raises `L3-BLOCKADE-VIOLATION`.

`parallel_group`: all pairs of one zone that satisfy rule 3 form one group and run in one Rydberg pulse, so they share `start_us`. Pairs in two different zones can run in parallel as two groups with the same start, because the zones have independent beams ("parallel zones").

## 3. Zones and exclusivity

A zone is a named region of the array. Its position comes from L1: the `PhysicalParameters` entries `zone_readout_y_um`, `zone_storage_y_um`, `zone_e1_y_um` and `zone_e2_y_um` give the y of R, S, E1 and E2, and `zone_half_width_um` the half-height of its beam (`compile.zone_geometry`; decided 2026-11-02, bug-fix plan item 8). They are entries rather than `sites`, because a `Site` has no provenance. An op that acts on a zone (`cz`, global or local Raman rotations, `measure`) occupies it. The exclusivity rules of the scheduler are:

| Rule | Reason |
|---|---|
| Per atom, ops never overlap | `NativeProgram` invariant 2 |
| In one zone a `cz` and a Raman rotation never overlap | the zone-wide Rydberg beam would hit the addressed atoms (assumed) |
| In one zone at most one Rydberg pulse at a time | one beam per zone |
| Moves do not occupy a zone | the AOD moves atoms independently of the beams |
| `measure` of a zone images all atoms of its field, unmeasured atoms in the field receive the imaging dephasing of section 5 | `local_imaging_dephasing` = 0.001 per 500 us (Bluvstein et al.) |

## 4. AOD moves: timing and heating

**Feasibility.** One AOD pass moves atoms picked at the intersections of active columns and rows. Columns move independently in $x$ and rows independently in $y$, order preserved. The scheduler accepts the ops of a `parallel_group` as one pass when (a) their moves are consistent with column and row tones (two atoms in one row share the same $y$ shift), (b) the intersection of the active rows and columns contains only intended atoms, (c) no two atoms come closer than $r_{move,min}$ at any time, nor closer than they start or end (CZ partners meeting or parting; a straight-line check, closed form). A pair that meets or parts may dip L1's `move_partner_dip_frac` (assumed, 5%, decided 2026-11-13) below that spacing on the way: two straight paths converging on their spacing at an angle pass slightly inside it before they arrive, at most 3.0% (60 nm at 2 um) in the check circuits. Every other pair keeps the full $r_{move,min}$. A failure of (a) or (b) splits the group into sequential passes; a failure of (c) is routed (below).

**Motion compilers (2026-11-12).** How atoms travel is chosen by `compile_program(motion=...)` ([motion.py](../packages/oraql-native/src/oraql/native/motion.py)). The default, the **lane-routing motion compiler** (`lane`), runs a pass straight when it keeps rules (a) to (c). Otherwise it moves the atoms through *lanes*, horizontal lines midway between neighbouring zone rows (from L1's `zone_*_y_um`), which no atom ever sits in: lift into the lane next to the atom's row, along it, across to the lane next to the target row on a column at least $r_{move,min}$ from every atom in the rows crossed, along, and down. It moves all the movers together if every leg keeps the rules, else one at a time, and refuses a pass it cannot route (`L3-NO-ROUTE`). A routed transfer's legs carry `segment` [k, n]; L1's loss and heating per move are charged once, on the last leg (the atom stays in its tweezer; the measured per-move figures come mostly from pick-up and drop-off), and every leg carries the idle over its own duration. `straight` keeps the earlier behaviour, straight lines with `L3-MOVE-MIN-DISTANCE` warnings, for comparison. Other motion compilers can be added.

**Duration.** v0.1 uses one fixed duration per pass, the `move` duration of the record (200 us, `move_duration_us` of 02, Bluvstein et al.). A distance-dependent model, for example $t \propto \sqrt{L}$ for constant acceleration, is an extension. Its exponent is unchecked.

**Noise attached to a move.**

| Channel | Source | Value in the example |
|---|---|---|
| `loss` | `move_loss_prob` (cited upper bound for an SLM-AOD transfer, Bluvstein et al.; see 02 section 5) | 0.001 |
| `pauli1`, dephasing during transport | closed form of 03 section 5 over 200 us | $p_z = 9.9\times10^{-5}$ |
| `pauli1`, `detuning:heat` (on the stretch, not the move) | trap light shift of the added quanta, below | depends on the stretch |

A move adds $\Delta\bar n$ = `move_heating_quanta` (0.1, assumed in 02) per transfer, plus the quanta of its own acceleration. PPVM has no motional state, so they act through channels. Each radial quantum shifts the qubit by $s$ = `trap_light_shift_ratio` $\times\,\pi f$ (the mean potential energy of a harmonic trap, L1), and $N$ added quanta add $V(N) = s^2[(2 n_0 + 1)N + N^2/2]$ to the variance of the detuning ($n_0$ the cold quanta per axis; the cold spread is in $T_2^*$). Over a stretch between gates that rotate the atom's $Z$, the quanta carried in act for the signed time $B$ (an echo pulse flips the sign) and those a move adds from its end for the signed time $R$ left, so the phase has variance $V(N_0)B^2 + \sum_j \Delta V_j R_j^2$, one $Z$ channel of origin `detuning:heat` (`compile._heat_noise`, record `idle.thermal`, schema 0.8). It replaced, on 2026-11-25, a constant $\kappa$ = 0.002 of $Z$ per quantum, which had no source and did not depend on the wait, the echo or the species. Under the flag `reset_recools_motion` (assumed in 02: a reset also recools the motion) the compiler tracks $\bar n$ per atom between resets. When $\bar n > 1$ the compiler raises `L3-HEATING-RANGE` (warning). That is a threshold on the schedule; it removes nothing from the program. Since schema 0.6 the dependence of later gate error on $\bar n$ is not discarded either: each CZ carries its atoms' quanta (`added_quanta`), and its `pauli2` channel adds the record's slope for them. That slope has its own range, `range_quanta` = 5 in the record's cz `heating`, up to which it was checked against the pulse simulated at the quanta (the `cz_heated` case of [docs/operations.md](../docs/operations.md)); above it the compiler raises `L3-CZ-HEATING-RANGE`. So the 3-round $[[5,1,3]]$ programs raise the first warning (3.50 quanta before the next reset) and not the second (at most 3.30 enter a CZ), and all their CZ heating is kept. What is left out (the beam intensity over the spread, heating by the CZ's trap release and by imaging) is listed as `motional_heating` in `approximations`.

## 5. Idle noise, measurement and reset

**Idle noise.** Time for which an atom is not the target of any op is covered by `idle` ops inserted by the scheduler. Every maximal gap of every atom gets one `idle` op with `source_op = -1`. Its channels are evaluated from `CalibrationRecord.idle` at the gap length $t$:

$$ p_x = p_y = \frac{1-e^{-t/T_1}}{4},\qquad p_z = \frac{1-e^{-t/T_2}}{2} - p_x,\qquad p_{loss} = 1-e^{-\Gamma t}. $$

With pure dephasing, $p_z = (1-e^{-t/T_2})/2$ (checked in 03). In an honest record the bit flip is doubled, $p_x = p_y = (1-e^{-t/T_1})/2$ and $p_z = (1-e^{-t/T_2})/2 - p_x/2$ ([docs/honest_twirl.md](../docs/honest_twirl.md)). L2 writes and L3 reads these through one function, `oraql.contracts.idle`, so the scheduler never re-derives them; a move is the idle over its duration (plus the constant heating of a record before 0.8, `noise.move_heating`). The busy ops and the idle ops of one atom tile $[0, T]$ without overlap, which the check script asserts.

Decision on `NativeOpRecord.spectators`. It lists atoms in the zone of an op that are not targets, and the scheduler uses it for rules 1 and 3 of section 2. Their idle noise comes from the idle ops, which already cover that time, so the field adds no idle noise. On a CZ (2026-10-24) it lists the zone spectators of rule 1, and the CZ's `noise` carries their lone-atom channels after its own: that is the pulse, not the wait, so nothing is counted twice except the idle dephasing over the gate's duration.

**Measurement.** One `measure` op per atom, each with a unique `measure_slot`, all with the same `parallel_group` when imaged together.

| Step | PPVM call (07 gives the mapping) | Parameter |
|---|---|---|
| imaging loss | `loss_channel(p)` before the measurement | `p_loss_readout` = 0.001 (assumed) |
| readout error | `readout_flip` $p$ = mean of the two flip probabilities, applied as an `x_error` before the measurement | 0.00085 each way (half of $1-F$ = 0.17%, split assumed) |
| outcome | `measure`, result ZERO, ONE or LOST | lost atoms report LOST, never 0 or 1 |

`NoiseChannel` has one flip probability, so asymmetric flips are averaged and an `ApproximationNote` of kind `readout_flip` is added. Unmeasured atoms in the imaging field get $p_z$ = `local_imaging_dephasing` = 0.001 per 500 us (mapping assumed).

**Reset.** `reset` is optical pumping into $|0\rangle$ with an $X$ error of 0.0025 (`reset_error`, Evered et al.), lasting `reset_duration_us` (50 us, assumed in every profile) with loss `reset_loss_prob`. A lost atom stays lost after `reset`. Reloading is not part of v0.1 and the `reset_loss` channel kind is reserved for it.

## 6. Scheduler and duration model

**Algorithm (ASAP, per atom).** Walk the lowered ops in program order. The start of an op is the latest of (i) the time at which all its target atoms are free, (ii) the end of every op it must follow under the zone rules of section 3, (iii) the common start of its `parallel_group`, which is the latest start any member would have alone. Then record `start_us`, `duration_us`, mark the atoms busy until the end, and attach the channels of section 1. ALAP and `layered` (barrier between circuit layers) are the other two `CircuitLowering.scheduler` values. They use the same cost model.

**Duration model.**

$$ T = \max_k\,(\text{start}_k + d_k) = \text{length of the longest path in the dependency graph}, $$

where the graph has an edge from an op to the next op on each of its atoms and to every op it must follow by a zone rule. The edge weight is the duration of the op the edge leaves. The slack of an op is its latest start minus its earliest start. The critical path is the set of ops with slack 0. `NativeProgram.total_duration_us` is $T$.

Feed-forward adds latency. A feed-forward op cannot start before its measurement ends plus a classical latency $t_{ff}$ that the user supplies. It is not in `PhysicalParameters` v0.1 and defaults to 0 (ideal). Atoms wait during $t_{ff}$ and receive idle ops.

**Diagnostics** raised by L3, each naming the construct and the layer (`Diagnostic.layer = L3`):

| Code | Construct | Severity |
|---|---|---|
| `L3-ZONE-SPECTATOR` | unpaired atom in a Rydberg zone | error |
| `L3-BLOCKADE-VIOLATION` | non-partner within $r_{min}$ in the zone | error |
| `L3-GLOBAL-READOUT` | a readout of some atoms on a profile whose readout images the whole array (`readout_scope_local` 0): no channel carries the imaging of the others | error |
| `L3-MOVE-RESONANT` | a move of at most 3 trap periods whose own motion adds more quanta than L1's `move_heating_quanta` (near the resonance $\omega T = 2\pi$) | error |
| `L3-AOD-INFEASIBLE` | move group not realisable as one pass | warning, group split |
| `L3-HEATING-RANGE` | $\bar n > 1$ between resets, the move's linear heating out of range (no channel is dropped) | warning |
| `L3-CZ-HEATING-RANGE` | a CZ atom carries more quanta than the 5 up to which the record's CZ slope is checked (no channel is dropped) | warning |
| `L3-CROSSTALK-DROPPED` | local-beam crosstalk reduced to nothing | warning |
| `L3-COHERENT-CROSSTALK` | a user-supplied coherent crosstalk (a unitary on neighbours) | error, PPVM cannot represent it |

The errors `L3-BLOCKADE-VIOLATION`, `L3-GLOBAL-READOUT` and `L3-MOVE-RESONANT` are one rule, the physical envelope (`compile.ENVELOPE`): the program asks for something the profile cannot do or no channel carries, so `compile_program` refuses it unless the caller names the diagnostic in `allow` (`blockade_violation`, `global_readout`, `move_resonant`), for a study that sizes the effect or a check harness. An allowed one stays in the program's diagnostics.

## 7. Compile step and `CircuitLowering`

1. Read the circuit (`ProgramDocument`) and the placement. Atoms map to circuit qubits through `qubit_map` (injective).
2. Apply the native rewrite rules (rule ids in 05). Each circuit statement gets exactly one `LoweredOp` with the list of `NativeOpRecord.op_id` it became, the rule id, and `exact`.
3. Insert moves so that every `cz` satisfies section 2, either with the built-in planner (greedy, one pair per zone slot) or by delegating to QMAP or bloqade-lanes.
4. Schedule (section 6), attach channels, insert idle ops, validate invariants 1 to 6 of `NativeProgram`.
5. Return `NativeProgram` and `CircuitLowering`, with the hash of one in the other.

Feed-forward conditions stay on every lowered op (`LoweredOp.feed_forward`). `NativeProgram` for a program with feed-forward is still valid, but the backend must be a sampled one (`GT`).

## 8. Worked example: a 4-atom schedule with its critical path

Native program with four atoms and two entangling zones. Durations (us) come from the Rb-87 record: `global_r` 1, local `rx` 5, `move` 200, `cz` 0.297 (0.2970426 exactly, rounded to three digits for the hand calculation), `measure` 500.

Geometry in um. Atoms start in zone E1 on the row $y=0$: atom 0 at $x=0$, atom 1 at 14, atom 2 at 30, atom 3 at 44. Zone E2 is at $y=30$.

| Op | Native op | Atoms | Zone | Group | Geometry |
|---|---|---|---|---|---|
| 0 | `global_r` $\pi/2$ | 0 1 2 3 | E1 | | |
| 1 | `rx` $\pi/2$ | 0 | E1 | | no Rydberg pulse in E1 now |
| 2, 3 | `move` | 1, 3 | | A | shift $(-12, 0)$: atom 1 to $x=2$, atom 3 to $x=32$ |
| 4, 5 | `cz` | (0,1), (2,3) | E1 | B | pair spacing 2 um, pairs 28 um apart |
| 6, 7 | `move` | 1, 2 | | C | atom 1 by $(+12,+30)$ to $(14,30)$, atom 2 by $(-14,+30)$ to $(16,30)$ |
| 8 | `cz` | (1,2) | E2 | | spacing 2 um, atoms 0 and 3 stay in the dark zone E1 |
| 9 | `rx` $\pi/2$ | 0, 3 | E1 | | local Raman in E1, parallel to op 8 |
| 10 | `measure` | 0 1 2 3 | | | |

Geometry checks (from [native_demo.log](native_demo.log)): every pair is at 2.00 um with $V/2\pi = 450$ MHz, and the nearest non-participant in a zone is 28 um away with $V/2\pi = 6\times10^{-5}$ MHz, far below the 0.046 MHz threshold. Group A shifts the active columns $x=14$ and $x=44$ rigidly by $-12$ um in row $y=0$, picking only atoms 1 and 3. Group C uses columns $x=2$ and $x=30$ in row $y=0$, picking only atoms 1 and 2, and the paths do not cross atoms 0 or 3.

**Earliest starts by hand (rounded cz = 0.297).**

| Op | Waits for | Start | End |
|---|---|---|---|
| 0 `global_r` | nothing | 0 | 1 |
| 1 `rx` atom 0 | op 0 | 1 | 6 |
| 2, 3 `move` atoms 1, 3 | op 0 | 1 | 201 |
| 4 `cz` (0,1) | atom 0 free at 6, atom 1 free at 201 | 201 | 201.297 |
| 5 `cz` (2,3) | atom 2 free at 1, atom 3 free at 201 | 201 | 201.297 |
| 6, 7 `move` atoms 1, 2 | ops 4 and 5 | 201.297 | 401.297 |
| 8 `cz` (1,2) | ops 6 and 7 | 401.297 | 401.594 |
| 9 `rx` atoms 0, 3 | atom 0 free at 201.297, atom 3 free at 201.297 | 201.297 | 206.297 |
| 10 `measure` | all atoms free: atoms 1, 2 at 401.594 | 401.594 | 901.594 |

Ops 4 and 5 form one group, so they start together. Op 4 alone could start at 201 and op 5 also at 201, since atoms 1 and 3 both arrive at 201. If one partner arrived later, the group start would be the later arrival.

**Critical path.** The path has zero slack from op 0 to the end:

$$ 1 \;(\text{global\_r}) + 200 \;(\text{move A}) + 0.297 \;(\text{cz B}) + 200 \;(\text{move C}) + 0.297 \;(\text{cz E2}) + 500 \;(\text{measure}) = \mathbf{901.594\ \mu s}. $$

The path runs through op 0, ops 2 or 3, ops 4 or 5, ops 6 or 7, op 8 and op 10. Each of the pairs 2/3, 4/5 and 6/7 has an equal length, so there are several tied critical chains. The non-critical ops have slack:

| Op | Earliest start | Latest start | Slack (us) |
|---|---|---|---|
| 1 `rx` atom 0 | 1 | 196 | 195 |
| 9 `rx` atoms 0, 3 | 201.297 | 396.594 | 195.297 |

Op 1 must end by 201, the start of op 4, so it can start as late as 196, which leaves 195 us of slack. Op 9 must end by 401.594, the start of op 10, so it can start as late as 396.594.

**Idle time by hand.** Busy time is the sum of the op durations on that atom. Idle is $901.594$ minus busy.

| Atom | Busy ops (us) | Busy | Idle gaps (us) | Idle | $p_z = t/2T_2$ |
|---|---|---|---|---|---|
| 0 | 1 + 5 + 0.297 + 5 + 500 | 511.297 | 195 + 195.297 | 390.297 | $1.95\times10^{-4}$ |
| 1 | 1 + 200 + 0.297 + 200 + 0.297 + 500 | 901.594 | none | 0 | 0 |
| 2 | 1 + 0.297 + 200 + 0.297 + 500 | 701.594 | 200 | 200 | $1.00\times10^{-4}$ |
| 3 | 1 + 200 + 0.297 + 5 + 500 | 706.297 | 195.297 | 195.297 | $9.76\times10^{-5}$ |

With $T_2 = 10^6$ us the closed form $p_z = (1-e^{-t/T_2})/2$ is $t/2T_2$ to better than $10^{-3}$ relative. Atom 1 never waits, since it is in a chain with the critical path.

**Machine check.** [native_schedule.py](../packages/oraql-native/src/oraql/native/native_schedule.py) implements the ASAP rule and the slack pass ([native_schedule.log](native_schedule.log)). It gives $T = 901.5940853$ us with the exact $cz = 0.2970426$ us, and the rounded run gives 901.594 and the same busy and idle table. [native_demo.py](../scripts/native_demo.py) writes the result as a `NativeProgram` ([native_4atom.json](examples/native_4atom.json), 18 ops with idle ops), validates it against [native_program.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/native_program.json) and asserts invariants 1 to 6 plus the geometry rules ([native_demo.log](native_demo.log), 10 checks pass).

## 9. What this layer discards

| Discarded | `ApproximationNote.kind` | Consequence |
|---|---|---|
| Heating dependence of later gates | `motional_heating` | the CZ's error is linear in each atom's quanta (Doppler shift and position spread), and a hot atom dephases over its stretches (trap light shift, independent from stretch to stretch) |
| Local-beam crosstalk | `crosstalk` | neighbours of an addressed atom are untouched |
| Asymmetric readout | `readout_flip` | one mean flip probability |
| Distance-dependent move time | `other` | 200 us for every pass, an upper bound for short moves |
| Phase noise correlated across gates | `other` | idle and gate noise are independent |

## 10. Unchecked

- The general compiler ([compile.py](../packages/oraql-native/src/oraql/native/compile.py)) applies rules 1 to 3 of section 2 to a zoned layout with E1, E2, R and S whose zones and site pitches are L1 entries (section 3). The entangling-site pitch defaults to `site_pitch_um`, and a document whose pitch is below $r_{min}$ + `gate_spacing_um` is refused, while an explicit smaller `Layout(pitch=...)` compiles with `L3-BLOCKADE-VIOLATION`. The compiler inserts one AOD move pass before each CZ layer and each mid-circuit measurement. Its first program is the [[4,2,2]] memory of [08_memory_422.md](08_memory_422.md). `L3-AOD-INFEASIBLE` is not raised there. [feasibility.py](../packages/oraql-native/src/oraql/native/feasibility.py) checks rules (a) and (b) of section 4 and the heating range on a compiled schedule, and `compile_program(aod_split=True)` replaces an infeasible pass by sequential feasible sub-passes. The default compiler does not enforce them yet, and their cost on the [[4,2,2]] memory is measured overnight ([08_memory_422.md](08_memory_422.md), section 6). Rule (c) uses L1's `r_move_min_um` (assumed, the Rb partner spacing) and is kept by the lane-routing motion compiler (section 4). The scheduler is the ASAP scheduler of section 6 with explicit precedence between move passes and CZ layers. The common start of a parallel group now includes the precedence constraints of all its members.

- The quanta per transfer, the 1% blockade threshold, the zone exclusivity rule between Rydberg and Raman pulses, and the AOD feasibility rules are assumptions of this spec, not measured values.
- The mapping of `readout_flip` and `reset` to PPVM calls follows [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) and is run in the prototype of 07.
- I did not run QMAP or bloqade-lanes. The interface rows come from the survey.
