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
{{index}}

Status: *existing* means the contract is an existing format with a wrapper, *adapter* means the schema is ours but converts losslessly to the named format, *new* means no existing format covers it (survey gap).

{{pair_sections}}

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
