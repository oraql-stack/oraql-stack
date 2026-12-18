# 00. Survey of open-source neutral-atom software and reuse decisions

Read on 2026-10-08. Every repo was shallow-cloned and its last-commit date read with `git log -1 --format=%cs` on the default branch ([survey_probe.py](survey_probe.py) writes [survey_repos.csv](survey_repos.csv)). Licences were read from each repo's LICENSE file or `pyproject.toml`. All 34 URLs returned HTTP 200 ([survey_url_check.txt](survey_url_check.txt)). The target error model is PPVM, specified in [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md).

**Maintenance label.** Active means a commit within 3 months of the read date. Slow means 3 to 12 months. Stale means more than 12 months. This is only a commit-recency measure, not a judgement of quality.

**PPVM compatibility label.**
- *Direct*: the interface already carries Pauli probabilities, 15 two-qubit probabilities or loss probabilities.
- *Via twirl*: the interface carries states, Hamiltonians or Kraus maps, so the calibration layer must Pauli-twirl it first.
- *Via annotation*: the interface carries ideal ops or schedules, and the DSL attaches the Pauli+loss record.
- *None*: not related to error channels.

## 1. Stack layers used in this document

| ID | Layer | Content |
|---|---|---|
| L0 | Physical hardware and atomic data | atoms, traps, array geometry, $C_6$, lifetimes, loss, heating |
| L1 | Pulse and control stack | laser pulses, waveforms, real-time control |
| L2 | Calibration | scans, fits, parameter update, plot reading |
| L3 | Native gates and movement | CZ, rotations, AOD moves, zones, scheduling |
| L4 | Circuit | gates, mid-circuit measurement, transpilation |
| L5 | Logical and QEC | codes, decoders, magic states |
| L6 | Error-model backend | Pauli+loss simulation (PPVM) |

## 2. Starting point: references of QCalEval

[QCalEval, arXiv:2604.25884](https://arxiv.org/abs/2604.25884) is a benchmark of 243 calibration-plot samples across 87 scenario types and 22 experiment families. It covers superconducting qubits and neutral atoms. The neutral-atom families are MOT loading, tweezer array, Rydberg spectroscopy, Rydberg Ramsey, microwave Ramsey and CZ benchmarking. The paper links the evaluation code and data, and cites the open calibration frameworks listed below. The cited work that has a public repo is in the table. Cited work without a repo, or concerned with non-quantum labs, is ignored here.

| QCalEval reference | Repo found | Section 3 row |
|---|---|---|
| Evaluation scripts (paper, Appendix) | nvidia/QCalEval | 25 |
| Dataset, model weights (paper) | [HF dataset](https://huggingface.co/datasets/nvidia/QCalEval), [HF model](https://huggingface.co/nvidia/Ising-Calibration-1-35B-A3B) | 25 (dataset licence unchecked) |
| Wittler et al. 2021, C3 toolset | q-optimize/c3 | 24 |
| Pasquale et al. 2023, Qibocal | qiboteam/qibocal | 22 |
| Kanazawa et al. 2023, Qiskit Experiments | qiskit-community/qiskit-experiments | 23 |
| Lall et al. 2025, metrics review (arXiv:2502.06717) | software, no single repo identified | ignored |
| Cao et al. 2025, agent-based lab framework | not located | ignored |

## 3. Project table

Columns: layer, language, licence (SPDX), last commit, status, IR or data format, decision. The decision text names the interface and the PPVM compatibility. Row numbers are referenced from the matrix in section 5.

| # | Project (repo) | Layer | Language | Licence | Last commit | Status | IR or data format | Decision and reason |
|---|---|---|---|---|---|---|---|---|
| 1 | [bloqade-circuit](https://github.com/QuEraComputing/bloqade-circuit) | L3, L4, L6 | Python | Apache-2.0 | 2026-09-28 | Active | Kirin dialects `squin`, `native.gate`, `stim`, `qasm2`; noise statements `SingleQubitPauliChannel`, `TwoQubitPauliChannel`, `QubitLoss`, `CorrelatedQubitLoss`; Cirq and Stim emitters | **Interoperate.** Python API: `bloqade.cirq_utils.noise.model.GeminiNoiseModelABC` fields (per-category $p_x,p_y,p_z$, `cz_paired_error_probabilities` with the 15 keys IX..ZZ, `*_loss_prob`) are our calibration record in another spelling. Export and import via squin kernels and Stim text. Compatibility: direct for Pauli and loss. Same 15-key order as PPVM. |
| 2 | [bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes) | L3, L6 | Python/Rust | Apache-2.0 | 2026-10-06 | Active, README says early stage, API unstable | Lane-based move bytecode, `.sst` text form and binary; architecture and device specs; `SimpleNoiseModel`; `PPVMSimulatorBackend` | **Interoperate.** Python API `generate_simple_noise_model(GeminiOneZoneNoiseModel)` and `GeminiPhysicalSimulator(backend=PPVMSimulatorBackend())` already run Pauli+loss circuits on PPVM. We use it as the reference lowering and as the move-schedule import format (`.sst`). Compatibility: direct. Early-stage API, so pin a commit. |
| 3 | [kirin](https://github.com/QuEraComputing/kirin) | L4 IR substrate | Python | Apache-2.0 | 2026-10-07 | Active | Python-embedded SSA IR with dialects | **Borrow ideas.** Our DSL is a plain Python builder and text form; depending on Kirin only comes through bloqade-circuit (row 1). Reason: avoids a second IR in the core. Compatibility: none. |
| 4 | [bloqade-analog](https://github.com/QuEraComputing/bloqade-analog) | L1 | Python | Apache-2.0 | 2026-08-05 | Slow | Analog program JSON (lattice, waveforms) for QuEra analog hardware; Rydberg Hamiltonian emulator | **Borrow ideas.** Waveform and lattice schema inform the pulse layer. Not used for gates. Compatibility: via twirl, because it yields states, not channels. |
| 5 | [Pulser](https://github.com/pasqal-io/Pulser) | L1, L0 | Python | Apache-2.0 | 2026-10-07 | Active | `Register`, `Sequence`, channels and waveforms; abstract-representation JSON (`abstract_repr.py`); `NoiseModel` with SPAM, Doppler, amplitude, dephasing, depolarizing, `eff_noise` | **Interoperate.** Python API `pulser.Sequence` and `to_abstract_repr()` JSON for pulse import and export. Pulser-simulation (QuTiP-based) is an optional Lindblad solver for the twirl. Compatibility: via twirl. Its `eff_noise` is a Lindblad term, not a Pauli probability. pulser-core 1.9.1 device specs read on 2026-10-09: `AnalogDevice` (Rb 60S) and `DigitalAnalogDevice` (Rb 70S) C6 agree with ARC to 0.8% and 0.0% ([atomic_data.log](atomic_data.log)). |
| 6 | [Qadence](https://github.com/pasqal-io/qadence) | L4 | Python | Pasqal OSS licence (MIT-derived, from pyproject) | 2025-12-08 | Slow | Variational digital-analog circuit blocks | **Ignore.** Variational algorithm library, no neutral-atom error model. Licence is non-standard. Compatibility: none. |
| 7 | [Cirq](https://github.com/quantumlib/Cirq) | L4 | Python | Apache-2.0 | 2026-10-07 | Active | `cirq.Circuit`, JSON serialisation; `cirq-pasqal` subpackage; noise channels such as `AsymmetricDepolarizingChannel` | **Interoperate.** Python API `cirq.Circuit` import through `bloqade.cirq_utils`. Cirq noise models map to our Pauli probabilities. Cirq has no atom-loss channel, so loss stays in our record. Compatibility: direct for Pauli, none for loss. |
| 8 | [Qiskit](https://github.com/Qiskit/qiskit) | L4 | Python/Rust | Apache-2.0 | 2026-10-08 | Active | `QuantumCircuit`, OpenQASM 2 and 3 import and export | **Interoperate.** Python API `QuantumCircuit` and OpenQASM 3 for circuit import. MQT and Enola both take Qiskit circuits. No native neutral-atom model found. Compatibility: via annotation. |
| 9 | [qiskit-pasqal-provider](https://github.com/qiskit-community/qiskit-pasqal-provider) | L4 to L1 | Python | Apache-2.0 | 2026-09-30 | Active | Qiskit provider that submits to Pasqal backends | **Ignore.** Hardware submission wrapper, adds no error model. Compatibility: none. |
| 10 | [CUDA-Q](https://github.com/NVIDIA/cuda-quantum) | L4, L6 | C++/Python | Apache-2.0 | 2026-10-08 | Active | Quake/MLIR kernels; target files `quera.yml`, `pasqal.yml`, `infleqtion.yml`; Kraus noise models | **Ignore** for the core stack. Neutral-atom targets are hardware submission (QuEra, Pasqal, Infleqtion). Possible later export of a circuit to a CUDA-Q kernel. Compatibility: Kraus noise is not loss. |
| 11 | [MQT QMAP](https://github.com/munich-quantum-toolkit/qmap) | L3 | C++/Python | MIT | 2026-10-06 | Active | Python API `mqt.qmap.na.zoned` (`RoutingAgnosticCompiler`, `RoutingAwareCompiler`, `ZonedNeutralAtomArchitecture.from_json_string`); output `.naviz` instruction text | **Interoperate.** Input is a Qiskit circuit plus an architecture JSON. Output is a zoned schedule that we parse into native-op records. Compatibility: via annotation, since the schedule has no noise. |
| 12 | [MQT Core](https://github.com/munich-quantum-toolkit/core) | L4, L1 | C++/Python | MIT | 2026-10-08 | Active | `QuantumComputation` IR, MLIR dialects, QDMI device interface | **Borrow ideas.** QDMI device-description fields inform the architecture contract. Compatibility: none. |
| 13 | [Enola](https://github.com/UCLA-VAST/Enola) | L3 | Python | BSD-3-Clause | 2025-11-04 | Slow | Qubit interaction graph or QASM in; JSON instruction code out; `Simulator` fidelity estimator | **Borrow ideas.** Stage-wise scheduling and the fidelity-product model inform the scheduler. Research artifact with one commit in the last year. Compatibility: via annotation. Its simulator uses a fidelity product, not channels. |
| 14 | Atomique (arXiv:2311.15123) | L3 | none | n/a | n/a | No public repo found | Paper only | **Ignore.** I searched GitHub and the paper text and found no code link. Excluded from the project count. |
| 15 | [ARC](https://github.com/nikolasibalic/ARC-Alkali-Rydberg-Calculator) | L0 | Python | BSD-3-Clause | 2026-01-21 | Slow | Python API: atom classes (`Rubidium87`), dipole matrix elements, $C_6$, lifetimes | **Adopt.** Python API fills the physical parameter schema (C6, Rydberg lifetimes). Compatibility: none for channels, scalars feed the twirl. Run on 2026-10-09 with ARC 3.10.2 ([atomic_data.py](../packages/oraql-atoms/src/oraql/physical/atomic_data.py), [atomic_data.log](atomic_data.log)): C6 within 9% (Rb 53S) and 12% (Cs 69S) of the measured values; supplies the `computed` Cs lifetimes. |
| 16 | [pairinteraction](https://github.com/pairinteraction/pairinteraction) | L0 | C++/Python | LGPL-3.0-or-later | 2026-10-07 | Active | Python API for pair potentials and Rydberg states | **Borrow ideas.** Optional cross-check of ARC $C_6$ values. Heavier build and LGPL, so not a core dependency. Not run: ARC and Pulser already agree to 1% on Rb 60S and 70S. Compatibility: none. |
| 17 | [QuTiP](https://github.com/qutip/qutip) | L1, L2, L6 | Python/Cython | BSD-3-Clause | 2026-10-08 | Active | `Qobj`, `mesolve` Lindblad solver, `to_chi`, `to_super` | **Adopt.** Python API `qutip.mesolve` runs the Lindblad model of each primitive. Its process matrix is Pauli-twirled into $(p_x,p_y,p_z)$, 15 probabilities and loss probabilities. Compatibility: via twirl. Loss needs an extra level. |
| 18 | [Stim](https://github.com/quantumlib/Stim) | L4, L5, L6 | C++/Python | Apache-2.0 | 2026-09-22 | Active | `.stim` circuit text, detector error model (DEM), `PAULI_CHANNEL_1/2` | **Interoperate.** File format `.stim`. PPVM `sample_stim` accepts a Stim-like program. Use Stim as the reference for Pauli-only circuits. Compatibility: direct for Pauli. No loss, rotations or `u3` in the PPVM Stim parser (see task-1 spec). |
| 19 | [tqec](https://github.com/tqec/tqec) | L5 | Python | Apache-2.0 | 2026-10-08 | Active | Python API building surface-code circuits as Stim circuits | **Interoperate.** Python API output is a Stim circuit, which PPVM accepts if it uses supported instructions. Surface-code patches are an extension, not first release. Compatibility: direct for Pauli. |
| 20 | [PyMatching](https://github.com/oscarhiggott/PyMatching) | L5 | C++/Python | Apache-2.0 | 2026-05-21 | Slow | Reads Stim DEM | **Interoperate.** Python API `pymatching.Matching.from_detector_error_model`. Decoders for Pauli noise. Loss-aware (erasure) decoding is not checked. Compatibility: direct for Pauli. |
| 21 | [OpenQASM](https://github.com/openqasm/openqasm) | L4 | spec (Python tools) | Apache-2.0 | 2026-07-27 | Slow | OpenQASM 3 text | **Interoperate.** File format for circuit import and export, through Qiskit or bloqade-circuit. Compatibility: via annotation. |
| 22 | [Qibocal](https://github.com/qiboteam/qibocal) | L2 | Python/JS | Apache-2.0 | 2026-10-06 | Active | Protocol runcards (YAML), `fitting` and `update` modules | **Borrow ideas.** The protocol, fit and parameter-update loop is the template. It is superconducting-first. Compatibility: none. |
| 23 | [Qiskit Experiments](https://github.com/qiskit-community/qiskit-experiments) | L2 | Python | Apache-2.0 | 2026-09-09 | Active | `BaseExperiment`, `BaseAnalysis`, `Calibrations`, `AnalysisResult` | **Borrow ideas.** Randomized-benchmarking decay maps to a depolarizing probability. We reuse the formula, not the code. Compatibility: via twirl. |
| 24 | [C3](https://github.com/q-optimize/c3) | L1, L2 | Python | Apache-2.0 | 2024-01-25 | Stale | Pulse optimisation with simulated devices | **Ignore.** Superconducting only, no commits since January 2024. Compatibility: none. |
| 25 | [QCalEval](https://github.com/nvidia/QCalEval) | L2 | Python | Apache-2.0 | 2026-07-27 | Slow | Evaluation scripts over an image plus question dataset | **Interoperate.** Python scripts and the HF dataset test automated plot reading, which proposes updates to physical parameters. Compatibility: none. Dataset licence unchecked. |
| 26 | [ARTIQ](https://github.com/m-labs/artiq) | L1 | Python/Rust | LGPL-3.0-or-later | 2026-01-18 | Slow | Python kernels compiled to real-time core timelines; datasets | **Borrow ideas.** Timeline and RTIO semantics inform the duration model. Not a dependency, since hardware-bound. Compatibility: none. |
| 27 | [ndscan](https://github.com/OxfordIonTrapGroup/ndscan) | L2 | Python | LGPL-3.0-or-later | 2026-08-31 | Slow | Parameter handles, scan axes on ARTIQ | **Borrow ideas.** Scan and parameter-handle abstraction. Compatibility: none. |
| 28 | [QCoDeS](https://github.com/QCoDeS/Qcodes) | L2 | Python/JS | MIT | 2026-10-08 | Active | Parameter and dataset schema, SQLite store | **Ignore.** Lab data acquisition for condensed matter, no neutral-atom content. Compatibility: none. |
| 29 | [Qualibrate](https://github.com/qua-platform/qualibrate) | L2 | Python | none declared | 2026-03-18 | Slow | Calibration graph of nodes | **Borrow ideas** only. The repo has no LICENSE file and GitHub reports none, so no code is copied. Tied to Quantum Machines hardware. Compatibility: none. |
| 30 | [PPVM](https://github.com/QuEraComputing/ppvm) | L6 | Rust/Python | Apache-2.0 | 2026-10-08 | Active | Python API: `GeneralizedTableau`, `PauliSum`, `LossyPauliSum`; Stim-text programs | **Adopt.** Target backend, specified in [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md). Compatibility: defines the Pauli+loss record. |

Count: 29 projects with a public repo (rows 1 to 13 and 15 to 30, excluding row 14 which has none). All have a licence entry except Qualibrate, which declares none.

## 4. Findings that change the design

- **QuEra already ships a Pauli+loss path to PPVM.** `bloqade-lanes` runs `GeminiOneZoneNoiseModel` through `generate_simple_noise_model` into `PPVMSimulatorBackend`, using Tsim to produce Stim text. Our calibration record should be convertible to and from `GeminiNoiseModelABC` fields. I did not run this path, so the loss handling inside its Stim-text conversion is unchecked.
- **Pauli keys match.** `bloqade-lanes` `PAIRED_KEYS` lists IX, IY, IZ, XI, ... ZZ, the same order as PPVM's `two_qubit_pauli_error`. The PPVM dictionary helper bug (task 1) still means we build the 15-list ourselves.
- **Nobody publishes the Lindblad-to-Pauli+loss twirl for neutral atoms.** Pulser and Bloqade carry hand-set rates or Hamiltonian noise. Row 17 and 5 give the solver, but not the twirl.
- **Compilers produce schedules without noise.** MQT QMAP and Enola output instruction schedules; the noise must be attached afterwards from durations and spectator sets.
- **Only Bloqade carries loss as an IR statement.** Stim, Cirq and Qiskit have no loss channel.

## 5. Layer-by-reuse matrix

A = adopt, I = interoperate (named interface), B = borrow ideas, X = ignore, G = gap. Row numbers refer to section 3.

| Layer | Adopt | Interoperate (interface) | Borrow | Ignore | Gap the DSL fills |
|---|---|---|---|---|---|
| L0 Physical hardware, atomic data | 15 ARC (Python API) | 5 Pulser `Register` JSON | 16 pairinteraction | none | Parameter schema with units, citations, assumed flags; loss, heating and AOD parameters (no open model) |
| L1 Pulse and control stack | 17 QuTiP (`mesolve`) | 5 Pulser abstract-repr JSON | 4 bloqade-analog, 26 ARTIQ | 24 C3 | Pluggable CZ protocol as a pulse sequence; real-time control is out of scope |
| L2 Calibration | none | 25 QCalEval (HF dataset, Python) | 22 Qibocal, 23 Qiskit Experiments, 27 ndscan, 29 Qualibrate | 28 QCoDeS | Neutral-atom protocol to Pauli+loss parameter update; no existing tool does this |
| L3 Native gates and movement | none | 11 QMAP (Python API, `.naviz`), 2 bloqade-lanes (`.sst`, arch JSON), 1 bloqade-circuit (`native.gate`) | 13 Enola | 14 Atomique (no repo) | Durations, spectator idle noise, move heating as Pauli+loss; the native-op-with-noise record |
| L4 Circuit | none | 8 Qiskit and 21 OpenQASM 3, 7 Cirq (`cirq.Circuit`), 1 bloqade-circuit (squin) | 3 Kirin, 12 MQT Core | 6 Qadence, 9 qiskit-pasqal-provider, 10 CUDA-Q | Text form with noise and loss annotations that prints and parses; loss-flag feed-forward |
| L5 Logical and QEC | none | 18 Stim (`.stim`, DEM), 19 tqec (Stim circuit), 20 PyMatching (DEM) | none | none | Loss-aware (erasure) logical examples; magic-state distillation workflow |
| L6 Error-model backend | 30 PPVM (Python API) | 18 Stim text, 2 `PPVMSimulatorBackend`, 1 noise statements | 17 QuTiP for density-matrix cross-check | none | Lowering with reverse op order, diagnostics for unsupported constructs |

PPVM compatibility of the interoperate entries:

| Interface | Carries | PPVM compatibility |
|---|---|---|
| bloqade-circuit noise statements and `GeminiNoiseModelABC` | $p_x,p_y,p_z$, 15 probabilities, loss | Direct |
| bloqade-lanes `SimpleNoiseModel`, `PPVMSimulatorBackend` | Pauli+loss per op category | Direct |
| Stim `.stim` text, tqec output | Pauli channels | Direct, loss and rotations not parsed |
| Cirq `cirq.Circuit` | ideal ops, Pauli channels | Direct for Pauli, none for loss |
| Qiskit `QuantumCircuit`, OpenQASM 3 | ideal ops | Via annotation |
| MQT QMAP zoned schedule (`.naviz`) | ideal schedule | Via annotation |
| Pulser abstract-repr JSON, QuTiP `mesolve` output | pulses, states | Via twirl |
| PyMatching DEM | Pauli detector model | Direct for Pauli, erasure use unchecked |
| QCalEval dataset | plot images | None, informs parameter updates |

## 6. Gaps the DSL must fill itself

1. **Twirl from Lindblad simulation to Pauli+loss.** Per primitive, produce $(p_x,p_y,p_z)$, 15 two-qubit probabilities and loss probabilities. No surveyed project does this.
2. **Neutral-atom calibration update.** Qibocal and Qiskit Experiments are superconducting-first, QCalEval only reads plots. A loop that turns scan fits into parameter updates is missing.
3. **Physical parameter schema.** Units, citations and assumed flags per parameter, populated from ARC where possible.
4. **Pluggable CZ implementations.** The time-optimal two-pulse protocol first. Pulser can express the pulses but not the channel.
5. **Native-op-with-noise record and scheduler.** Durations, spectator idle noise and move heating reduce to Pauli+loss. QMAP and Enola give schedules without channels.
6. **Loss as a first-class construct end to end.** Stim, Cirq and Qiskit lack it, so the DSL carries it and routes it to PPVM's Python API, not Stim text.
7. **Text form that round-trips.** A printable and parsable form with noise and loss annotations, with import and export for bloqade-circuit, Stim and OpenQASM 3.
8. **Loss-aware logical layer.** Feed-forward on LOST flags, erasure-aware decoding and repetition-code and distillation examples. tqec and PyMatching assume Pauli noise.
9. **Diagnostics for what PPVM cannot represent.** Coherent errors, crosstalk and motional heating either reduce to Pauli+loss with a recorded approximation or raise a diagnostic naming the construct and layer.

## 7. Choices and limits

- **Extra projects beyond the list you gave.** The question about further codebases or teams went unanswered, so I decided. I added bloqade-lanes (it already targets PPVM), pairinteraction, PyMatching, OpenQASM, ndscan, QCoDeS, Qualibrate and the QCalEval repo. I did not include closed-source stacks (Atom Computing, Infleqtion's own stack beyond its CUDA-Q target) because they have no repository to read.
- **Licences.** You set no constraint, so all licences are only recorded. Three entries need attention if that changes: LGPL-3.0-or-later (pairinteraction, ARTIQ, ndscan), the Pasqal MIT-derived licence (Qadence) and Qualibrate (none declared).
- **Dates.** The last-commit date is the committer date of the default-branch head at clone time, not the date of the last release.
- **Unchecked.** At the survey date I did not install or run any surveyed package except through reading its source and docs. Since 2026-10-09 ARC 3.10.2, pulser-core 1.9.1 (device specs) and bloqade-circuit 0.15.3 (default noise channels, [profile_checks.log](profile_checks.log)) are run by the L1 scripts. Statements about what each interface carries come from source files and documentation read on the date above. Whether the Tsim to Stim-text path in bloqade-lanes keeps loss for PPVM is unchecked. The QCalEval dataset licence is unchecked.
