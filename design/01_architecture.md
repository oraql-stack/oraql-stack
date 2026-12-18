# 01. Architecture and interface contracts

Root of the design hierarchy for a neutral-atom software stack whose error-model target is PPVM. It fixes the layers, the contracts between them and the vocabulary. Later documents ([map in section 9](#9-document-map)) refine one layer each and must not change a contract without changing this file and the schemas.

Inputs: the reuse decisions of [00_survey.md](00_survey.md) and the backend capabilities of [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md). Machine-readable schemas: [schemas/](../packages/oraql-contracts/src/oraql/contracts/data/schemas/). Everything in sections 5 and 6 is generated from [contracts.py](../packages/oraql-contracts/src/oraql/contracts/contracts.py), so the tables and the schemas cannot differ ([check_contracts.py](../scripts/check_contracts.py) verifies it).

## 1. Scope and design rules

1. **One error currency.** Every physical effect reaches the backend as a Pauli channel, a loss channel or a recorded diagnostic. PPVM cannot represent anything else ([ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md), section 7).
2. **Adjacent layers only.** A layer reads the contracts of its neighbour and nothing else. The backend reads only `NativeProgram` and `BackendRequest`.
3. **Reuse before invention.** A contract that matches an existing format uses it (Stim text, Bloqade noise fields, QMAP and bloqade-lanes schedules). The DSL builds only the gaps listed in the survey (section 6 there).
4. **Nothing is dropped silently.** A construct the next layer cannot take becomes a `Diagnostic` with the construct name and the layer.
5. **Units.** Time in us, length in um, angles in rad, rates in 1/us, frequencies in MHz (angular frequencies in rad/us, named as such), probabilities dimensionless in [0,1].

## 2. Layer model

Five layers and the backend. The survey used seven IDs (L0 to L6); the table gives the mapping.

| ID | Layer | Responsibility | Survey IDs | Main reused projects |
|---|---|---|---|---|
| L1 | Physical hardware and array | atoms, traps, array geometry, $C_6/r^6$, lifetimes, loss, heating, readout | L0 | ARC, pairinteraction (ideas), Pulser `Register` |
| L2 | Pulse and calibration | pulse sequences per primitive, Lindblad simulation, Pauli twirl, parameter update from data | L1, L2 | QuTiP, Pulser abstract repr, QCalEval, Qibocal (ideas) |
| L3 | Native gates and movement | native gate set, CZ blockade pairing, zones, AOD moves, scheduler, durations, idle noise | L3 | QMAP, bloqade-lanes, Enola (ideas) |
| L4 | Circuit | gates, mid-circuit measurement, feed-forward, transpilation to native, DSL text form | L4 | Stim, OpenQASM 3, Qiskit, Cirq, bloqade-circuit |
| L5 | Logical / QEC | repetition code, magic-state distillation, detectors and observables, decoding input | L5 | Stim, tqec, PyMatching |
| B | PPVM backend | lowers `NativeProgram` to GT, GTS, PS or LPS calls and Stim text | L6 | PPVM, bloqade-lanes `PPVMSimulatorBackend` |

The backend is a side branch of L3: it consumes the native program and returns results to L4 and L5. L5 is the only layer that needs `LOST` outcomes to be visible, which fixes the sampled tableau as the default for loss-aware logical examples.

## 3. Dependency diagram

![Layers, contracts and external formats. Every contract sits on an arrow between the layers that produce and consume it.](architecture_diagram.png)

Source: [architecture_diagram.py](../scripts/architecture_diagram.py). Node list for the checker: [architecture_diagram_nodes.json](architecture_diagram_nodes.json). Vector version: [architecture_diagram.svg](architecture_diagram.svg).

Reading rules. Blue boxes are layers, green boxes are contracts, the orange box is the backend, dashed grey boxes are existing formats that a contract imports from or exports to. The ProgramDocument and CircuitLowering contracts both sit between L4 and L3: the first is what L4 hands down, the second is what L3 reports back about how it was lowered.

## 4. Conventions shared by all contracts

- **Serialisation.** JSON, validated by the JSON Schema 2020-12 files in [schemas/](../packages/oraql-contracts/src/oraql/contracts/data/schemas/). Every document has `schema_version` (semver) or `format_version`. A consumer rejects a different major version: the versions are constants in `oraql.contracts.versions`, the schemas pin the major with a `pattern`, and `check_version` covers readers that do not validate the whole document.
- **References.** `*_ref` fields hold the first 16 hex digits of the sha256 of the canonical JSON of the referenced document (sorted keys). Producers and consumers can then detect stale inputs.
- **Pauli order.** Two-qubit probabilities use the PPVM order `IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ`, which is also the key order of Bloqade `GeminiNoiseModelABC`. The identity weight is implicit, one minus the sum. The 15-list is always built explicitly, because the PPVM helper `two_qubit_pauli_error_probabilities` drops `IY` (task finding in [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md)).
- **Outcome codes.** 0 ZERO, 1 ONE, 2 LOST, the PPVM `MeasurementResult` values.
- **Ids.** Atom ids and circuit qubit ids are non-negative integers. The map between them is `CircuitLowering.qubit_map`.
- **Examples.** One valid instance per contract is in [schemas/examples/](../packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/). The checker validates each against its schema.

## 5. Contract index

| Contract | Interface | Producer | Consumer | Status | Existing format used | Schema |
|---|---|---|---|---|---|---|
| `PhysicalParameters` | L1-L2 | L1 parameter store (ARC, literature, assumed) | L2 twirl and calibration | new | values imported from ARC (Python API); Pulser `Register` JSON for `sites` import and export | [physical_parameters.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/physical_parameters.json) |
| `CalibrationUpdate` | L1-L2 | calibration experiment fit (data from L1) | L2 parameter store | new | plot and data references follow the QCalEval layout; fit result shape borrowed from Qibocal and Qiskit Experiments | [calibration_update.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/calibration_update.json) |
| `CalibrationRecord` | L2-L3 | L2 Lindblad simulation plus Pauli twirl | L3 scheduler | adapter | convertible to and from `GeminiNoiseModelABC` fields of bloqade-circuit (same 15-key two-qubit order as PPVM); `p` lists map one to one to PPVM `pauli_error`, `two_qubit_pauli_error`, `loss_channel`, `correlated_loss_channel` | [calibration_record.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/calibration_record.json) |
| `NativeProgram` | L3-B | L3 scheduler | backend lowering | adapter | ops map to bloqade-lanes `.sst` and QMAP `.naviz` schedules for the ideal part; noise attaches in `NoiseChannel` | [native_program.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/native_program.json) |
| `CircuitLowering` | L3-L4 | L3 compiler | L4 users and L3 scheduler | adapter | input is a `ProgramDocument` (Stim, OpenQASM 3, Qiskit, Cirq or Bloqade squin import); output feeds bloqade-lanes or QMAP when the placement is delegated | [circuit_lowering.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/circuit_lowering.json) |
| `LogicalLowering` | L4-L5 | L5 code library | L4 circuit builder | adapter | emits Stim-compatible `DETECTOR` and `OBSERVABLE_INCLUDE` semantics (Stim, tqec); decoder input is a Stim DEM for PyMatching | [logical_lowering.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/logical_lowering.json) |
| `ProgramDocument` | L3-L4 | L4 builder or parser | L3 compiler, printer, exporters | existing | text dialects `stim` (Stim text, loss rejected), `openqasm3`, `bloqade_squin` import and export; the `nadsl` dialect is Stim-like text extended with loss, rotations and feed-forward | [program_document.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/program_document.json) |
| `BackendRequest` | L3-B | driver of L3 or L4 | backend lowering | adapter | PPVM Python API; Stim text via `StimProgram.parse` for the restricted subset | [backend_request.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/backend_request.json) |
| `BackendResult` | L3-B | backend | L4 (feed-forward, analysis) and L5 (decoding) | adapter | `outcomes` equals the PPVM `sample_stim(as_numpy=True)` array layout (0 ZERO, 1 ONE, 2 LOST); Stim measurement record layout otherwise | [backend_result.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/backend_result.json) |

Status: *existing* means the contract is an existing format with a wrapper, *adapter* means the schema is ours but converts losslessly to the named format, *new* means no existing format covers it (survey gap).

### 5.1 Interface L1 Physical / L2 Pulse and calibration

#### Contract `PhysicalParameters`

Producer: L1 parameter store (ARC, literature, assumed). Consumer: L2 twirl and calibration. Schema: [physical_parameters.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/physical_parameters.json). Status: new.

Reuse: values imported from ARC (Python API); Pulser `Register` JSON for `sites` import and export.

`PhysicalParameters`: Parameters of atoms, traps, interaction and hardware. Produced by L1, consumed by L2.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | semver of this schema |
| `profile_id` | string | - | - | yes | named device profile, for example `rb87_evered2023` |
| `species` | string | - | - | yes | for example `Rb87` |
| `sites` | array of Site | - | - | yes | atom array geometry |
| `parameters` | array of ParameterEntry | - | - | yes | named parameters, names fixed in 02_physical.md |

`Site`: One trap site.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `id` | integer | - | [0, inf] | yes | atom or site index, unique |
| `x` | number | um | - | yes | x position |
| `y` | number | um | - | yes | y position |
| `zone` | string | - | - | yes | storage, entangling or readout zone name |
| `trap` | enum slm / aod / tweezer_array | - | - | yes | - |

`ParameterEntry`: One physical parameter with its provenance.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `name` | string | - | - | yes | for example `t2_us`, `c6`, `blockade_radius_um` |
| `value` | number | per entry `unit` | - | yes | value in the unit stated by `unit` |
| `unit` | string | - | - | yes | unit string, for example `us`, `um`, `MHz`, `rad/us*um^6` |
| `source` | enum citation / computed / assumed / calibrated | - | - | yes | the `assumed` flag is mandatory for unsourced values |
| `citation` | string | - | - | no | DOI or arXiv id, required when source is citation |
| `method` | string | - | - | no | package, version and call, required when source is computed |
| `locator` | string | - | - | no | figure, table or page in the cited work |
| `note` | string | - | - | no | free text: derivation, bound or reason for an assumption |
| `uncertainty` | number | per entry `unit` | [0, inf] | no | 1 sigma |
| `valid_lo` | number | per entry `unit` | - | no | lowest physical value |
| `valid_hi` | number | per entry `unit` | - | no | highest physical value |

Invariants:

1. Every `ParameterEntry` has a unit; `source=citation` requires `citation`; `source=assumed` is never promoted without a `CalibrationUpdate`.
2. `valid_lo <= value <= valid_hi` when both are given.
3. `Site.id` is unique and `Site` coordinates are in um.

#### Contract `CalibrationUpdate`

Producer: calibration experiment fit (data from L1). Consumer: L2 parameter store. Schema: [calibration_update.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/calibration_update.json). Status: new.

Reuse: plot and data references follow the QCalEval layout; fit result shape borrowed from Qibocal and Qiskit Experiments.

`CalibrationUpdate`: Fitted result of one calibration experiment and the parameter updates it implies. Produced from L1 data, consumed by L2.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `experiment_id` | string | - | - | yes | - |
| `experiment_kind` | enum ramsey_t2 / rabi / t1 / cz_benchmark / loss_scan / readout_histogram / other | - | - | yes | - |
| `timestamp` | string | - | - | yes | ISO 8601, UTC |
| `data_ref` | string | - | - | no | path or URI of raw data or the plot image (QCalEval style) |
| `fits` | array of FitResult | - | - | yes | - |
| `updates` | array of ParameterUpdate | - | - | yes | - |

`FitResult`: One fitted quantity.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `name` | string | - | - | yes | must match a `ParameterEntry.name` |
| `value` | number | per `unit` | - | yes | - |
| `unit` | string | - | - | yes | - |
| `stderr` | number | per `unit` | [0, inf] | yes | - |
| `reduced_chi2` | number | - | [0, inf] | no | goodness of fit |

`ParameterUpdate`: Change applied to a `PhysicalParameters` entry.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `name` | string | - | - | yes | - |
| `old_value` | number | per `unit` | - | yes | - |
| `new_value` | number | per `unit` | - | yes | - |
| `unit` | string | - | - | yes | - |
| `prior_weight` | number | - | [0.0, 1.0] | yes | weight of the old value in a Bayesian blend |

Invariants:

1. `FitResult.name` matches a `ParameterEntry.name`; units agree.
2. `ParameterUpdate.new_value` lies in `[valid_lo, valid_hi]` of that entry, or the update is rejected with a `Diagnostic`.
3. Updates are append-only, `old_value` equals the value at the time.

Shared records (`Diagnostic`, `Pauli1Probs`, `Pauli2Probs`, `ApproximationNote`) are in [schemas/common.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/common.json), section 5.6.

### 5.2 Interface L2 Pulse and calibration / L3 Native gates and movement

#### Contract `CalibrationRecord`

Producer: L2 Lindblad simulation plus Pauli twirl. Consumer: L3 scheduler. Schema: [calibration_record.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/calibration_record.json). Status: adapter.

Reuse: convertible to and from `GeminiNoiseModelABC` fields of bloqade-circuit (same 15-key two-qubit order as PPVM); `p` lists map one to one to PPVM `pauli_error`, `two_qubit_pauli_error`, `loss_channel`, `correlated_loss_channel`.

`CalibrationRecord`: Pauli+loss channels per native primitive, exactly as PPVM consumes them. Produced by L2, consumed by L3.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `physical_ref` | string | - | - | yes | sha256 of the `PhysicalParameters` document it was derived from |
| `cz_protocol` | string | - | - | yes | pluggable CZ implementation id, default `time_optimal_two_pulse` |
| `generated_at` | string | - | - | yes | ISO 8601, UTC |
| `primitives` | array of PrimitiveChannel | - | - | yes | - |
| `idle` | IdleModel | - | - | yes | rates for spectators and waiting atoms |
| `readout` | ReadoutModel | - | - | yes | - |
| `approximations` | array of ApproximationNote | - | - | yes | everything the twirl discarded |
| `honest` | boolean | - | - | no | optional: the record is honest (`build_record(honest=True)`): no channel claims a better fidelity to the ideal output than the actual one, for any pure input; consumers then take the idle as its honest channel (`oraql.contracts.idle.idle_pauli1(honest=True)`) and the readout flip as the larger of the two |

`PrimitiveChannel`: Noise attached to one native primitive.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `primitive` | enum rz / rx / ry / r / global_r / cz / move / reset | - | - | yes | native primitive name |
| `arity` | integer | - | [1, 2] | yes | - |
| `duration_us` | number | us | [0, inf] | yes | - |
| `pauli1` | Pauli1Probs | - | - | no | present when arity is 1, per target qubit |
| `pauli2` | Pauli2Probs | - | - | no | present when arity is 2 |
| `p_loss` | array of number | - | [0.0, 1.0] | yes | independent loss probability per target, length equals arity |
| `p_loss_corr` | array[3] of number | - | [0.0, 1.0] | no | optional [p0,p1,p2] of `correlated_loss_channel`, arity 2 only |
| `p_leak` | array of number | - | [0.0, 1.0] | no | part of `p_loss` per target that stays trapped in a non-qubit sublevel (leaked: dark to later gates until a reset, read as a classical bit); the rest is lost |
| `p_out_joint` | array[8] of number | - | [0.0, 1.0] | no | arity 2: joint probabilities of the two atoms ending in qubit (q), leaked (k) or lost (l), cells qk ql kq kk kl lq lk ll (first letter = first target); q,q is 1 minus the sum |
| `p_out_alone` | array[2] of number | - | [0.0, 1.0] | no | arity 2: [leaked, lost] of an atom whose partner is already gone (single-atom pulse); its sum is p2 of `p_loss_corr` |
| `p_depart_shape` | array[6] of number | - | [0.0, 1.0] | no | optional, arity 2, opt-in: how the probability that an atom leaves the qubit space depends on the qubit state, normalised to a maximum of 1. [a in |00>, |01>, |10>, |11> (the pair's computational input, a first), the lone atom in |0>, in |1>]. The scale factor of a state is its entry over the mean of the entries over the four pair inputs (or the two lone ones), so the mean departure rate of `p_loss` is unchanged |
| `p_lone_pauli` | array[3] of number | - | [0.0, 1.0] | no | optional, arity 2, opt-in: [px, py, pz] error on the live atom of a CZ whose partner is already lost or leaked (a dark atom and a lost one give the same), relative to the gate in which the calibrated Z rotation has removed the single-atom phase. PPVM's own two-qubit Pauli channel is skipped when an atom is gone, so this is not otherwise applied |
| `single_atom_phase_rad` | number | rad | [-3.1416, 3.1416] | no | optional, with `p_lone_pauli`: the phase theta of |01> that the pulse leaves on each atom (the pair gate is Rz(theta) x Rz(theta) CZ) and that the calibrated Z rotation removes |
| `twirl_residual` | number | - | [0.0, 1.0] | no | norm of the discarded non-Pauli part of the simulated process |
| `angle_rad` | number | rad | [0, 6.2832] | no | optional, one-qubit pulses (schema 0.3): the rotation angle of the pulse the entry is for, pi/2 (absent means pi/2). A rotation by theta at the same Rabi frequency lasts |theta|/angle_rad times `duration_us`, and every probability of the entry scales by the same factor (`oraql.contracts.rotation`) |
| `target_cphase_rad` | number | rad | [-6.2832, 6.2832] | no | optional, arity 2 (schema 0.2): the conditional phase the pulse is designed and calibrated for (the protocol's `target_cphase`); every ideal gate the record is twirled against has it. Absent means pi. The L3 compiler lowers `cz` only from a record whose value is pi |
| `epsilon_diamond` | number | - | [0.0, 1.0] | no | optional, CZ of an honest record (`build_record(honest=True)`): half the diamond distance of the actual CZ (the pulse as calibrated) to the ideal CZ, with leaked and lost as outcomes (a lower bound, by maximisation over inputs) |
| `heating_pauli1` | Pauli1Probs | - | - | no | optional, `move`, only in records before schema 0.8: the part of the move's error that is not waiting (a constant Z error per added quantum, since replaced by `IdleModel.thermal`). A consumer charges a move of duration t as the idle over t, echoed or not (`oraql.contracts.idle`), plus this; `pauli1` is that sum at `duration_us` with the echoed idle |
| `transport` | MoveTransport | - | - | no | optional, `move` (schema 0.5): what a consumer needs to charge each move the motional quanta its own distance and duration add (`oraql.contracts.transport`) |
| `heating` | CZHeating | - | - | no | optional, `cz` (schema 0.6): how the CZ's Pauli channel grows with the motional quanta its atoms' moves added since their last recooling, through the wider Doppler shift of a hotter atom (and, schema 0.7, its wider spread in position along the pair) |
| `position_spread` | CZPositionSpread | - | - | no | optional, `cz` (schema 0.7): the entry's channels are averaged over the pair distance, which the atoms' thermal position spread makes uncertain; the nodes and weights of that average |
| `virtual` | boolean | - | - | no | optional, `rz` (schema 0.4): true, the rotation is a frame change with no duration and no error; false, a physical light-shift rotation with the entry's duration and channel (L1 `local_rz_duration_us`, `local_rz_error`). Absent means true |

`MoveTransport`: The trap a move carries its atom in, for the motional quanta of each move: a harmonic trap carried with the sine-acceleration profile of L3 (`oraql.contracts.transport`).

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `trap_freq_khz` | number | kHz | [0, inf] | yes | radial trap frequency of the moving tweezer (L1 `trap_freq_radial_khz`) |
| `atom_mass_amu` | number | amu | [0, inf] | yes | L1 `atom_mass_amu` |
| `heating_kappa` | number | - | [0.0, 1.0] | no | only in records before schema 0.8: Z error probability per added quantum |

`CZHeating`: The CZ's channel for atoms carrying added motional quanta: a hotter atom has a wider Doppler shift on the Rydberg transition (L1 `doppler_sigma_rad_us` with `move_k_share`) and, schema 0.7, a wider spread of the pair distance (`position_pauli2_per_quantum`). A consumer adds n_a times `pauli2_per_quantum` (plus `position_pauli2_per_quantum` when present) and n_b times its mirror (the two qubits exchanged) to `pauli2.p`, n_a and n_b the quanta of the first and second target.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `pauli2_per_quantum` | array[15] of number | - | - | yes | change of `pauli2.p` per quantum on the first target alone, order as `pauli2.p` (a finite difference of the pulse simulation at `step_quanta`) |
| `step_quanta` | number | - | [0, inf] | yes | the quanta of the finite difference |
| `range_quanta` | number | - | [0, inf] | yes | the largest quanta per atom at which the linear form is checked against the pulse simulation; beyond it a consumer warns |
| `position_pauli2_per_quantum` | array[15] of number | - | - | no | optional (schema 0.7): change of `pauli2.p` per quantum on the first target alone from the wider spread of the pair distance (L1 `position_sigma_pair_um` with `move_pair_share`); a consumer adds it as `pauli2_per_quantum`, n_a times it and n_b times its mirror. The curvature of the channel in the distance from `position_spread`'s nodes, times the variance one quantum adds |

`CZPositionSpread`: The average over the pair distance in a CZ entry: the atoms' thermal positions along the pair (L1 `position_sigma_um` per atom) spread the distance, quasi-static over a gate, and the entry's probabilities are the weighted mean of the pulse simulated at `spacing_um` (a three-node Gauss-Hermite rule, exact for a channel quadratic in the distance).

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `pair_sigma_um` | number | um | [0, inf] | yes | rms spread of the pair distance of cold atoms (L1 `pair_distance_sigma_um`) |
| `spacing_um` | array of number | um | - | yes | the distances at which the pulse is simulated, the gate spacing and the gate spacing plus and minus sqrt(3) pair_sigma_um |
| `weights` | array of number | - | - | yes | the weights of `spacing_um`, summing to 1 |

`IdleModel`: Idle noise as a function of waiting time t. Consumers evaluate it at t with `oraql.contracts.idle`: amplitude damping (T1) and dephasing twirled, px = py = (1 - exp(-t/t1))/4 and pz = (1 - exp(-t/t2))/2 - px for an echoed wait, with the free-decay dephasing (1 - exp(-(t/t2star)^2))/2 for one that is not, or the honest channel when the record is `honest`; then trap loss.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `t1_us` | number | us | [0, inf] | yes | - |
| `t2_us` | number | us | [0, inf] | yes | dephasing time of an echoed wait (L1 `t2_ground_us`) |
| `loss_rate_per_us` | number | 1/us | [0, inf] | yes | trap lifetime loss, p_loss(t) = 1 - exp(-rate t) |
| `t2star_us` | number | us | [0, inf] | no | optional (schema 0.4): free-decay (Ramsey) dephasing time of a wait with no echo (L1 `t2star_ground_us`), Gaussian decay. Absent: every wait is charged with `t2_us` |
| `echo` | EchoModel | - | - | no | optional (schema 0.4): the echo L2 calibrated, and the wait from which it pays |
| `thermal` | ThermalShift | - | - | no | optional (schema 0.8): how the motional quanta an atom's moves add dephase it while it waits, through the light shift of its trap |

`ThermalShift`: The trap light shift of a moving atom's qubit (L1 `trap_light_shift_ratio`). N added quanta, shared by the two radial axes, add shift^2 ((2 cold_quanta + 1) N + N^2/2) to the variance of its detuning (`oraql.contracts.idle.heat_variance`; the cold atom's own spread is in T2*). A consumer charges it over the stretch of the atom between gates that rotate its Z, with the echo pulses' signs.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `shift_rad_us_per_quantum` | number | rad/us | [0, inf] | yes | shift of the qubit per radial quantum (L1 `trap_shift_rad_us`) |
| `cold_quanta` | number | - | [0, inf] | yes | mean quanta per radial axis of the cold atom (L1 `cold_quanta`) |

`EchoModel`: The dynamical decoupling of a wait, and its crossover. L2 derives the crossover from L1's T2 and T2* and the record's own pulse; a circuit compiler may overrule it (`ProgramDocument.echo_min_us`).

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `sequence` | enum cpmg2 | - | - | yes | `cpmg2`: two pi pulses half the wait apart (at 1/4 and 3/4 of one without moves); the compiler moves them to balance the whole stretch |
| `pulse` | enum rx | - | - | yes | the primitive whose pi rotation is each echo pulse, charged with its own entry |
| `crossover_us` | number | us | [0, inf] | yes | the shortest wait whose unechoed idle error is at least its echoed idle error plus the error of the sequence's pulses (`oraql.contracts.idle.echo_crossover_us`), for an isolated wait of a cold atom: the record cannot see a stretch's other waits, whose static detuning adds to the wait's, or the quanta moves add. A compiler starts from it and chooses per stretch (`EchoPolicy.rule`) |

`ReadoutModel`: Measurement errors.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `p_flip_0to1` | number | - | [0.0, 1.0] | yes | P(report 1 given 0) |
| `p_flip_1to0` | number | - | [0.0, 1.0] | yes | P(report 0 given 1) |
| `p_loss_readout` | number | - | [0.0, 1.0] | yes | loss during imaging |
| `p_leak_reads_one` | number | - | [0.0, 1.0] | no | probability that a leaked atom reads as 1 |
| `duration_us` | number | us | [0, inf] | yes | - |

Invariants:

1. All probabilities are in [0,1]; `px+py+pz <= 1`; the 15 entries of `pauli2.p` sum to at most 1.
2. Two-qubit order is IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ.
3. If `p_loss_corr = [p0,p1,p2]` is present then `p0 + 2*p1 <= 1`.
4. `len(p_loss) == arity`; `p_leak`, when present, has the same length and `p_leak <= p_loss` per target.
5. If `p_out_joint` is present then its sum is at most 1; its cells with both atoms out sum to `p0` of `p_loss_corr`, those with one out to `2*p1`.
6. Pure dephasing reduces to `pz = (1 - exp(-t/t2))/2`, `px = py = 0` (checked in the 03 spec).
7. Every discarded effect appears in `approximations`.

### 5.3 Interface L3 Native gates and movement / L4 Circuit

#### Contract `CircuitLowering`

Producer: L3 compiler. Consumer: L4 users and L3 scheduler. Schema: [circuit_lowering.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/circuit_lowering.json). Status: adapter.

Reuse: input is a `ProgramDocument` (Stim, OpenQASM 3, Qiskit, Cirq or Bloqade squin import); output feeds bloqade-lanes or QMAP when the placement is delegated.

`CircuitLowering`: Result of lowering a circuit to the native set. Produced by the L3 compiler from an L4 circuit.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `circuit_ref` | string | - | - | yes | sha256 of the canonical `ProgramDocument` text |
| `native_target` | string | - | - | yes | native gate set id, for example `gemini_one_zone` |
| `calibration_ref` | string | - | - | yes | - |
| `qubit_map` | array of QubitPlacement | - | - | yes | - |
| `lowered` | array of LoweredOp | - | - | yes | - |
| `scheduler` | enum asap / alap / layered | - | - | yes | - |
| `native_program_ref` | string | - | - | yes | sha256 of the resulting `NativeProgram` |
| `diagnostics` | array of Diagnostic | - | - | yes | - |

`QubitPlacement`: Circuit qubit to atom.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `circuit_qubit` | integer | - | [0, inf] | yes | - |
| `atom_id` | integer | - | [0, inf] | yes | `Site.id` |

`LoweredOp`: Provenance of one circuit statement.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `circuit_op` | integer | - | [0, inf] | yes | statement index |
| `native_ops` | array of integer | - | - | yes | `NativeOpRecord.op_id` list |
| `rule` | string | - | - | yes | rewrite rule id, for example `cx_to_h_cz_h` |
| `exact` | boolean | - | - | yes | equal to the source up to global phase |
| `approx_error` | number | - | [0.0, 1.0] | no | unitary infidelity bound when not exact |
| `feed_forward` | enum none / outcome / loss_flag | - | - | yes | classical condition kept on the lowered ops |

Invariants:

1. `qubit_map` is injective.
2. Every circuit statement index appears in exactly one `LoweredOp`.
3. If `exact` is false then `approx_error` is present.
4. Every `native_ops` id exists in the referenced `NativeProgram`.
5. A statement with `feed_forward != none` keeps its classical condition on every lowered op.

#### Contract `ProgramDocument`

Producer: L4 builder or parser. Consumer: L3 compiler, printer, exporters. Schema: [program_document.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/program_document.json). Status: existing.

Reuse: text dialects `stim` (Stim text, loss rejected), `openqasm3`, `bloqade_squin` import and export; the `nadsl` dialect is Stim-like text extended with loss, rotations and feed-forward.

`ProgramDocument`: Structured form of a DSL program. The builder produces it, the printer renders it, the parser reads it back. Lives at L4.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `format_version` | string | - | - | yes | semver of this schema (`versions.py`, `program_document.json`) |
| `dialect` | enum nadsl / stim / bloqade_squin / openqasm3 | - | - | yes | dialect of `text` |
| `n_qubits` | integer | - | [1, 2048] | yes | - |
| `statements` | array of Statement | - | - | yes | - |
| `text` | string | - | - | yes | canonical printed form, `parse(text)` reproduces `statements` |
| `echo` | boolean | - | - | no | optional (format 0.2): echo long waits; absent means true when the CalibrationRecord has an echo model |
| `echo_min_us` | number | us | [0, inf] | no | optional (format 0.2): the circuit layer's echo crossover, overruling the record's `idle.echo.crossover_us` |

`Statement`: One statement of the program. An `annotation` named `round` with `args` [r] (format 0.2) starts syndrome round r: the compiler tags the ops of the statements after it with `round_index` r.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `kind` | enum gate / noise / loss / measure / reset / feed_forward / detector / observable / tick / repeat / annotation | - | - | yes | - |
| `name` | string | - | - | yes | lower case op name, PPVM or Stim spelling |
| `targets` | array of integer | - | - | yes | circuit qubit ids, or measurement offsets for detectors |
| `args` | array of number | rad for angles, 1 for probabilities | - | no | arguments |
| `condition` | string | - | - | no | feed-forward predicate, for example `rec[-1]` or `lost(3)` |
| `body` | array of integer | - | - | no | statement indices inside a `repeat` |
| `repeat_count` | integer | - | [1, inf] | no | - |

Invariants:

1. Round trip: `parse(print(doc)).statements == doc.statements` for dialect `nadsl`.
2. `n_qubits` bounds every target.
3. A `loss` statement is never exported to dialect `stim`; the exporter raises a `Diagnostic` naming the construct.
4. Feed-forward `condition` is `rec[-k]` or `lost(q)` and refers to an earlier measurement.

### 5.4 Interface L4 Circuit / L5 Logical

#### Contract `LogicalLowering`

Producer: L5 code library. Consumer: L4 circuit builder. Schema: [logical_lowering.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/logical_lowering.json). Status: adapter.

Reuse: emits Stim-compatible `DETECTOR` and `OBSERVABLE_INCLUDE` semantics (Stim, tqec); decoder input is a Stim DEM for PyMatching.

`LogicalLowering`: Logical program expanded to a physical circuit. Produced by L5, consumed by L4.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `blocks` | array of CodeBlock | - | - | yes | - |
| `detectors` | array of Detector | - | - | yes | - |
| `observables` | array of LogicalObservable | - | - | yes | - |
| `loss_policy` | enum erasure_decode / postselect / ignore | - | - | yes | how LOST outcomes are used by the decoder |
| `circuit_ref` | string | - | - | yes | sha256 of the emitted physical `ProgramDocument` |

`CodeBlock`: One code block.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `block_id` | integer | - | [0, inf] | yes | - |
| `code` | enum repetition / css_4_2_2 / bacon_shor / five_qubit / rotated_surface / unrotated_surface / surface_patch / distillation_15to1 / other | - | - | yes | - |
| `distance` | integer | - | [1, inf] | yes | - |
| `data_qubits` | array of integer | - | - | yes | circuit qubit ids |
| `ancilla_qubits` | array of integer | - | - | yes | circuit qubit ids |
| `rounds` | integer | - | [0, inf] | yes | syndrome rounds |
| `stabilizers` | array of string | - | - | yes | Pauli words over `data_qubits` positions, for example `ZZI` |

`Detector`: Parity of measurement records that is deterministic without noise (Stim `DETECTOR`).

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `id` | integer | - | [0, inf] | yes | - |
| `meas_indices` | array of integer | - | - | yes | absolute indices into the measurement record |
| `coords` | array of number | um or round index | - | no | - |

`LogicalObservable`: Logical observable (Stim `OBSERVABLE_INCLUDE`).

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `id` | integer | - | [0, inf] | yes | - |
| `meas_indices` | array of integer | - | - | yes | - |

Invariants:

1. Data and ancilla qubit ids are disjoint within a block and across blocks.
2. `len(stabilizers[i]) == len(data_qubits)`; stabilizers commute.
3. Each detector is deterministic in the noiseless circuit.
4. Repetition code of distance d has d data, d-1 ancilla qubits and 2(d-1) CZ per round with a CZ-based syndrome extraction (counted in 06 spec).
5. `loss_policy=erasure_decode` requires the backend to return `LOST` outcomes (backend GT).

### 5.5 Interface L3 Native gates and movement / PPVM backend

#### Contract `NativeProgram`

Producer: L3 scheduler. Consumer: backend lowering. Schema: [native_program.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/native_program.json). Status: adapter.

Reuse: ops map to bloqade-lanes `.sst` and QMAP `.naviz` schedules for the ideal part; noise attaches in `NoiseChannel`.

`NativeProgram`: Scheduled native ops, each with its noise attached. Produced by L3, consumed by the backend.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `n_atoms` | integer | - | [1, 2048] | yes | PPVM `MAX_N_QUBITS` is 2048 |
| `calibration_ref` | string | - | - | yes | sha256 of the `CalibrationRecord` used |
| `ops` | array of NativeOpRecord | - | - | yes | ordered by start_us, then op_id |
| `total_duration_us` | number | us | [0, inf] | yes | critical path of the schedule |
| `diagnostics` | array of Diagnostic | - | - | no | - |
| `echo` | EchoPolicy | - | - | no | optional (schema 0.2): the echo policy the compiler applied |
| `motion` | string | - | - | no | optional (schema 1.1): the motion compiler that planned the moves, `lane` (the lane-routing motion compiler, which keeps the AOD rules and `r_move_min_um` on the way) or `straight` |

`EchoPolicy`: Which waits were echoed, and who decided.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `enabled` | boolean | - | - | yes | false: no wait was echoed |
| `min_us` | number | us | [0, inf] | no | the crossover; with `rule` `threshold`, waits at least this long were echoed, when `enabled`, except those whose moves leave an echo less to refocus than a balanced one of this length (`oraql.contracts.idle.refocuses`). The pulses of one stretch, between gates that do not commute with Z, are placed to balance it as a whole, and a shorter wait in it can count as echoed for that |
| `source` | enum record / program / none | - | - | yes | `record`: the CalibrationRecord's `idle.echo.crossover_us`; `program`: the ProgramDocument's `echo` or `echo_min_us`; `none`: neither says (a record without an echo model), no echo |
| `rule` | enum threshold / stretch | - | - | no | optional (schema 1.3), when `enabled`: `threshold`, every wait of at least `min_us` (the program's `echo_min_us`); `stretch` (the record's crossover), the threshold's choice is the start of a search over each stretch that keeps the echoed waits the compiler charges least: pulses, each piece's idle (T2 or T2*), the stretch's static detuning and the dephasing of its added quanta (`oraql.native.compile._choose_echoes`). Absent: `threshold` |

`NativeOpRecord`: The native-op-with-noise record.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `op_id` | integer | - | [0, inf] | yes | unique, increasing |
| `name` | enum rz / rx / ry / r / global_r / cz / move / idle / measure / reset | - | - | yes | - |
| `targets` | array of integer | - | - | yes | atom ids |
| `params` | array of number | rad | - | no | rotation angles, or move vector in um for `move` |
| `start_us` | number | us | [0, inf] | yes | - |
| `duration_us` | number | us | [0, inf] | yes | - |
| `zone` | string | - | - | no | zone in which the op acts |
| `parallel_group` | integer | - | [0, inf] | no | ops with equal group run simultaneously |
| `spectators` | array of integer | - | - | no | atoms that idle during this op and receive idle noise; of a CZ, the unpaired atoms in its zone, which its pulse drives alone (their channels follow the targets' in `noise`) |
| `noise` | array of NoiseChannel | - | - | yes | channels applied after the ideal op, in order |
| `source_op` | integer | - | [-1, inf] | yes | index of the circuit statement it came from, -1 if inserted by the scheduler |
| `measure_slot` | integer | - | [0, inf] | no | position in the measurement record, `measure` only |
| `echoed` | boolean | - | - | no | optional (schema 0.2), `idle` and `move`: the wait lies inside an echoed wait, so it is charged with the echoed T2 ; false, with T2*. The static detuning of a whole stretch between gates that do not commute with Z, beyond the T2* its ops carry, is one channel of origin `detuning:static` on its last idle, and the dephasing of its added motional quanta (`IdleModel.thermal`) one of origin `detuning:heat` |
| `site_id` | string | - | - | no | optional (schema 0.2): the trap site of the op's targets when they share one, `<zone>:<k>` (a gate site holds both partners of a CZ) |
| `round_index` | integer | - | [0, inf] | no | optional (schema 0.2): the syndrome round of the statement the op came from, from the program's `round` annotations |
| `added_quanta` | array of number | - | - | no | optional (schema 1.2), `cz`: the mean motional quanta each target carries into the gate, added by its moves since its last recooling (L1 heating per transfer plus each move's own motion); the CZ's pauli2 channel includes the record's `heating` for them |
| `segment` | array of integer | - | - | no | optional (schema 1.1), `move`: [k, n], leg k of the n legs of one atom's routed transfer; the per-move loss and heating are on leg n, the earlier legs carry the idle over their duration |

`NoiseChannel`: One PPVM channel. `p` has a fixed length per kind.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `kind` | enum pauli1 / pauli2 / loss / correlated_loss / asymmetric_loss / reset_loss / amplitude_damping / readout_flip / leak / correlated_leak_loss | - | - | yes | p length: pauli1 3, pauli2 15, loss 1, correlated_loss 3, asymmetric_loss 2, reset_loss 0, amplitude_damping 1, readout_flip 2 ([P(report 1 | 0), P(report 0 | 1)], an X before the Z measurement with that state's probability), leak 2 ([p, p_reads_one]), correlated_leak_loss 11 (the 8 cells of `p_out_joint`, the 2 of `p_out_alone`, p_reads_one) or 14 (then the 3 entries of `p_lone_pauli`), 17 (then the 6 of `p_depart_shape`) or 20 (both). A leaked atom skips later gates like a lost one, a reset returns it to the qubit, and its measurement gives 1 with p_reads_one |
| `targets` | array of integer | - | - | yes | atom ids, 1 or 2 depending on kind |
| `p` | array of number | - | [0.0, 1.0] | yes | probabilities, see kind |
| `origin` | string | - | - | no | optional (schema 0.2): where the channel comes from, for example `record:rx@pi`, `record:cz`, `idle:echoed`, `idle:unechoed`, `move:heating`, `detuning:static`, `detuning:heat`, `imaging`, `spectator:cz`, `readout`. Backends ignore it |

Invariants:

1. Ops with the same `parallel_group` have equal `start_us` and disjoint `targets`.
2. No two ops on the same atom overlap in time: `start_us + duration_us <= next start_us` per atom.
3. `total_duration_us == max(start_us + duration_us)`.
4. `len(NoiseChannel.p)` equals the length stated for its `kind`; every channel is a valid distribution.
5. Every spectator in `spectators` is not a target of any op in the same time slice.
6. `measure` ops carry a unique `measure_slot`.
7. `echoed` is set on every `idle` and `move` op when `echo` is present; an `idle` op is never split across an echoed and an unechoed wait.

#### Contract `BackendRequest`

Producer: driver of L3 or L4. Consumer: backend lowering. Schema: [backend_request.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/backend_request.json). Status: adapter.

Reuse: PPVM Python API; Stim text via `StimProgram.parse` for the restricted subset.

`BackendRequest`: What the backend is asked to compute. Produced by L3 or L4 drivers, consumed by the backend.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `native_program_ref` | string | - | - | yes | sha256 of the `NativeProgram` |
| `backend` | enum GT / GTS / PS / LPS | - | - | yes | PPVM class |
| `emit_mode` | enum python_api / stim_text | - | - | yes | stim_text only if the program has no loss, rotations or feed-forward |
| `shots` | integer | - | [1, inf] | no | sampled backends only |
| `seed` | integer | - | [0, inf] | no | - |
| `observable` | string | - | - | no | Pauli word for PS and LPS, for example `Z0Z1` |
| `truncation` | Truncation | - | - | yes | - |

`Truncation`: PPVM truncation settings.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `min_abs_coeff` | number | - | [0, inf] | yes | drop terms below this magnitude, PPVM default 1e-10 |
| `max_pauli_weight` | integer | - | [1, inf] | no | PS and LPS only |
| `max_loss_weight` | integer | - | [0, inf] | no | LPS only |
| `preserve_strings` | array of string | - | - | no | Pauli words never truncated, PS and LPS only |

Invariants:

1. `backend=PS` or `LPS` requires `observable`; `backend=GT` or `GTS` requires `shots`.
2. `backend=PS` rejects any loss channel in the program; `LPS` is needed.
3. `emit_mode=stim_text` only if no `loss`, `r*` rotation, `u3`, `cz_block` or `feed_forward` statement exists.
4. `max_loss_weight` is set only for `LPS`; `max_pauli_weight` and `preserve_strings` only for `PS` or `LPS`.

#### Contract `BackendResult`

Producer: backend. Consumer: L4 (feed-forward, analysis) and L5 (decoding). Schema: [backend_result.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/backend_result.json). Status: adapter.

Reuse: `outcomes` equals the PPVM `sample_stim(as_numpy=True)` array layout (0 ZERO, 1 ONE, 2 LOST); Stim measurement record layout otherwise.

`BackendResult`: Outcome of a backend run. Produced by the backend, consumed by L4 and L5.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `schema_version` | string | - | - | yes | - |
| `request_ref` | string | - | - | yes | sha256 of the `BackendRequest` |
| `backend` | enum GT / GTS / PS / LPS | - | - | yes | - |
| `outcomes` | array of array of integer | - | [0, 2] | no | shots x measurements, 0 ZERO, 1 ONE, 2 LOST |
| `measure_labels` | array of integer | - | - | no | `measure_slot` of each column |
| `expectation` | number | - | - | no | PS and LPS: overlap with |0..0> |
| `std_error` | number | - | [0, inf] | no | sampled backends: standard error, PS and LPS: 0 |
| `lost_fraction` | array of number | - | [0.0, 1.0] | no | per measured atom |
| `truncation_report` | TruncationReport | - | - | yes | - |
| `diagnostics` | array of Diagnostic | - | - | yes | - |

`TruncationReport`: Effect of truncation.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `n_terms` | integer | - | [0, inf] | no | Pauli terms at the end, PS and LPS |
| `max_weight_seen` | integer | - | [0, inf] | no | - |
| `biased_low` | boolean | - | - | yes | true if any truncation was active, magnitudes are then underestimated |

Invariants:

1. `outcomes` columns equal the number of `measure` ops.
2. `LOST` (2) is never reported as 0 or 1.
3. Exactly one of `outcomes` or `expectation` is present.
4. `truncation_report.biased_low` is true whenever `max_pauli_weight`, `max_loss_weight` or `min_abs_coeff > 0` removed a term.

### 5.6 Shared records

`Diagnostic`: A compile or validation message. Unsupported constructs are never dropped silently.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `code` | string | - | - | yes | stable id, for example `PPVM-UNSUPPORTED-COHERENT` |
| `severity` | enum error / warning / info | - | - | yes | - |
| `construct` | string | - | - | yes | name of the construct, for example `coherent_crosstalk` |
| `layer` | enum L1 / L2 / L3 / L4 / L5 / B | - | - | yes | layer that raised it |
| `message` | string | - | - | yes | - |
| `location` | string | - | - | no | op id, statement index or parameter name |
| `reduction` | string | - | - | no | approximation applied instead, when severity is warning |

`Pauli1Probs`: Single-qubit Pauli channel, PPVM `pauli_error(p=[px,py,pz])`.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `px` | number | - | [0.0, 1.0] | yes | X error probability |
| `py` | number | - | [0.0, 1.0] | yes | Y error probability |
| `pz` | number | - | [0.0, 1.0] | yes | Z error probability |

`Pauli2Probs`: Two-qubit Pauli channel, PPVM `two_qubit_pauli_error(p=[...15])`.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `p` | array[15] of number | - | [0.0, 1.0] | yes | order IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ, identity is 1 minus the sum |

`ApproximationNote`: A recorded reduction of a physical effect to Pauli+loss.

| Field | Type | Unit | Range | Req. | Meaning |
|---|---|---|---|---|---|
| `kind` | enum coherent_error / leakage / leakage_as_loss / amplitude_damping_twirl / crosstalk / motional_heating / readout_flip / state_dependent_loss / other | - | - | yes | - |
| `bound` | number | - | [0.0, 1.0] | no | norm bound on what was discarded, dimensionless |
| `note` | string | - | - | yes | - |


## 6. The DSL form

The DSL has two equivalent surfaces on one data model, `ProgramDocument`.

**Python builder.** Method calls append `Statement`s and validate arguments eagerly.

```python
from nadsl import Program          # package name is a placeholder, defined in 05_circuit.md
p = Program(n_qubits=2)
p.rx(0, 1.5707963267948966)
p.cz(0, 1)
p.loss(0, 2e-3)                    # a first-class statement, PPVM loss_channel
p.measure(0, 1)
text = p.to_text()                 # canonical text, see below
assert Program.parse(text).statements == p.statements
```

**Text form.** Line oriented, Stim-like: one statement per line, `name(args) targets`, `#` comments, `REPEAT n { ... }` blocks, `rec[-k]` measurement references. It extends Stim text with the constructs that Stim cannot express and that the PPVM Stim parser also rejects ([ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md), section 5):

```
rx(1.5707963267948966) 0
cz 0 1
pauli_channel_2(0 0 0.001 0 0 0 0 0 0 0 0 0.001 0 0 0.002) 0 1
loss(0.002) 0
m 0 1
cx_if rec[-1] 2          # feed-forward, also lost(q) conditions
```

**Invariants.** `parse(print(doc)).statements == doc.statements` for the native dialect. Printing is deterministic (fixed number format, one canonical spelling per op). The parser reports line and column in `Diagnostic.location`.

**Interoperability** ([00_survey.md](00_survey.md), section 5):

| Dialect | Import | Export | What is lost on the way |
|---|---|---|---|
| `stim` | yes, all instructions the PPVM parser accepts | yes if no loss, rotation, `u3` or feed-forward | export raises a `Diagnostic` naming the construct |
| `openqasm3` | gates and measurement | gates, measurement, classical conditions | noise and loss annotations are kept as pragmas, not semantics |
| `bloqade_squin` | `bloqade-circuit` squin statements including noise statements | same | none known for Pauli noise, loss mapping is unchecked |
| Qiskit, Cirq | `QuantumCircuit`, `cirq.Circuit` objects | same | Pauli channels only |

The text form is a contract (`ProgramDocument.text`), not documentation: tools exchange it.

## 7. The PPVM backend

The backend implements `BackendRequest -> BackendResult`. Its rules come from [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) and are specified in [07_ppvm_lowering.md](07_ppvm_lowering.md):

| Request | Backend object | Order | Loss | Mid-circuit measurement and feed-forward |
|---|---|---|---|---|
| `GT` sampled | `GeneralizedTableau`, `sample`, forked per shot | forward | yes, `LOST` | yes |
| `GTS` | `GeneralizedTableauSum` | forward | yes, no `asymmetric_loss` | no |
| `PS` | `PauliSum`, `overlap_with_zero()` | reverse | no | no |
| `LPS` | `LossyPauliSum` | reverse | yes, symbol `L` | no |
| `stim_text` | `sample_stim` on `StimProgram` | forward | no | no |

Choice rule: sampled shots, loss flags or feed-forward select `GT`; an exact expectation value with truncation selects `PS` or `LPS`. Truncation always sets `TruncationReport.biased_low`.

## 8. Glossary

| Term | Meaning |
|---|---|
| Atom, site | a trapped neutral atom and its trap position, `Site.id` |
| Blockade radius | distance below which Rydberg excitation of two atoms is suppressed, set by $C_6/r^6$ |
| Native op | an operation the hardware executes directly: `rz`, `rx`, `ry`, `r`, `global_r`, `cz`, `move`, `measure`, `reset` |
| Native-op-with-noise record | `NativeOpRecord`, a native op with its timing, spectators and attached `NoiseChannel`s |
| Pauli channel | probabilistic mixture of Pauli errors; single-qubit $(p_x,p_y,p_z)$, two-qubit 15 probabilities |
| Pauli twirl | averaging a process over Pauli conjugation so that only a Pauli channel remains |
| Loss | the atom leaves the computational subspace (ejected or in another level); a measurement then returns LOST |
| Leakage as loss | treating decay to other levels as irreversible loss |
| Spectator | atom that is idle while a neighbour is operated on |
| Zone | region of the array with a fixed role (storage, entangling, readout) |
| AOD | acousto-optic deflector, moves atoms |
| GT, GTS, PS, LPS | PPVM backends: GeneralizedTableau, GeneralizedTableauSum, PauliSum, LossyPauliSum |
| Truncation | dropping small or heavy Pauli terms, `min_abs_coeff`, `max_pauli_weight`, `max_loss_weight`, `preserve_strings` |
| Detector, observable | parities of measurement outcomes used for error detection and logical readout (Stim semantics) |
| Erasure | an error whose location is known, here the LOST flag |
| Contract | a named schema with a producer, a consumer and invariants, section 5 |
| Diagnostic | structured message for an unsupported or approximated construct |
| ProgramDocument | structured and printed form of a DSL program |
| Lowering | translation from one layer's representation to the next, `CircuitLowering`, `LogicalLowering`, backend lowering |

## 9. Document map

| Document | Status | Layer | Contracts it specifies in detail |
|---|---|---|---|
| [00_survey.md](00_survey.md) | written | all | reuse decisions |
| [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) | written | B | PPVM capabilities used by `BackendRequest`, `NoiseChannel` |
| 01_architecture.md (this file) | written | all | all |
| [02_physical.md](02_physical.md) | written | L1 | `PhysicalParameters` |
| [03_pulse_calibration.md](03_pulse_calibration.md) | written | L2 | `CalibrationUpdate`, `CalibrationRecord` |
| [04_native_gates_movement.md](04_native_gates_movement.md) | written | L3 | `NativeProgram`, `CircuitLowering` (L3 side) |
| [05_circuit.md](05_circuit.md) | written | L4 | `ProgramDocument`, `CircuitLowering` (L4 side) |
| [06_logical.md](06_logical.md) | written | L5 | `LogicalLowering` |
| [07_ppvm_lowering.md](07_ppvm_lowering.md) | written | B | `BackendRequest`, `BackendResult` |

Links to planned files resolve once those documents exist.

## 10. Verification and limits

- [check_contracts.py](../scripts/check_contracts.py) ([log](contracts_check.log)) checks that every table field in this file exists in the schemas of its record, that each schema is valid JSON Schema, that every example validates and satisfies the numeric invariants it can test (probability sums, correlated-loss bound, timing overlap), and that the diagram contains every layer and contract with no node without an edge.
- Invariants that need a simulator (the dephasing check, detector determinism, the repetition-code counts) are stated here and checked in the specs that own them.
- The `nadsl` package name, the exact `Statement.name` vocabulary and the text grammar are provisional until `05_circuit.md`.
- Bloqade squin mapping of loss statements and PyMatching erasure decoding are unchecked (see survey, section 7).
- Contracts carry only Pauli and loss noise. Coherent errors and crosstalk are reduced upstream in L2 and L3 or rejected with a `Diagnostic`; the list is in [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) and the native and lowering specs.
