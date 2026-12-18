# 06. Logical layer (L5): repetition code, magic state distillation, surface-code extension

Layer L5 of [01_architecture.md](01_architecture.md). This layer expands logical programs into physical circuits with detectors and observables, and says how loss is used when decoding. The examples run on the PPVM backend, where loss is visible only on the sampled tableau (`GT`).

## 0. Contracts and reuse

| Direction | Contract | Other side | What L5 does with it |
|---|---|---|---|
| Output (down) | `LogicalLowering` | L4 circuit builder | `blocks` (`CodeBlock`), `detectors` (`Detector`), `observables` (`LogicalObservable`), `loss_policy`, and `circuit_ref`, the hash of the emitted physical `ProgramDocument` |
| Output (down) | `ProgramDocument` | L4, then L3 | the physical circuit of the blocks, written with the vocabulary of [05_circuit.md](05_circuit.md) |
| Input (from below) | `BackendResult` | PPVM backend | `outcomes` columns (0 ZERO, 1 ONE, 2 LOST) feed detector evaluation and decoding |

Records used: `CodeBlock`, `Detector`, `LogicalObservable`, `Diagnostic`.

Reuse, from [00_survey.md](00_survey.md):

| Project | Interface | Use |
|---|---|---|
| Stim (row 18) | `DETECTOR`, `OBSERVABLE_INCLUDE`, detector error model (DEM) | `LogicalLowering` carries the same detector semantics. Stim checks determinism of the noiseless detectors |
| tqec (row 19) | Python API, output is a Stim circuit | surface-code patch circuits for the extension of section 5 |
| PyMatching (row 20) | `pymatching.Matching.from_detector_error_model` | decoder for Pauli noise. Erasure-aware use is unchecked |
| PPVM msd example | [msd.py](https://github.com/QuEraComputing/ppvm/blob/115c9f31e2844ea5fa8cb34e153efc6535077d9b/docs/notebooks/msd.py), copied in [ppvm_msd_example.py](../packages/oraql-qec/src/oraql/logical/ref/ppvm_msd_example.py) | magic state distillation circuit on `GeneralizedTableau` and `GeneralizedTableauSum` |

Stim and tqec have no loss channel. Loss enters as the `loss` statements of 05 and as LOST outcomes, and `loss_policy` states how the decoder treats them.

## 1. Repetition code, distance 3

A distance-$d$ Z-basis repetition code stores one bit in $d$ data atoms and checks $d-1$ neighbouring parities with $d-1$ ancilla atoms. This protects against $X$ errors and is the smallest code whose syndrome extraction runs on the native gate set.

**Syndrome extraction with CZ.** The parity $Z_kZ_{k+1}$ is copied to ancilla $a_k$ by the circuit $H_a\,\mathrm{CZ}(d_k,a_k)\,\mathrm{CZ}(d_{k+1},a_k)\,H_a$, because $\mathrm{CX}(d,a)=H_a\,\mathrm{CZ}(d,a)\,H_a$ and the inner Hadamards cancel (identity checked in [transpile_rules.log](transpile_rules.log)). Per round: reset ancillas, $H$, two CZ layers, $H$, measure.

**Counts for $d=3$.**

| Quantity | Formula | $d=3$ |
|---|---|---|
| Data atoms | $d$ | **3** |
| Ancilla atoms | $d-1$ | 2 |
| Total qubits | $2d-1$ | **5** |
| CZ per round | $2(d-1)$ | **4** |
| CZ layers per round (parallel) | 2 | 2 |
| Hadamards per round | $2(d-1)$ | 4 (2 local `ry` layers on the two ancillas) |
| Measurements per round | $d-1$ | 2 |
| Final data readout | $d$ | 3 |
| Detectors for $r$ rounds | $(d-1)(r+1)$ | $2(r+1)$ |
| CZ for $r$ rounds | $2(d-1)\,r$ | $4r$ (12 for $r=3$) |
| Measurements for $r$ rounds | $(d-1)r + d$ | $2r+3$ (9 for $r=3$) |

The invariant of `LogicalLowering` (d data, d-1 ancilla, 2(d-1) CZ per round) is thereby counted. The two CZ layers of a round are $(d_k,a_k)$ for all $k$ and $(d_{k+1},a_k)$ for all $k$. Each layer has disjoint targets, so each is one `parallel_group` of $d-1$ pairs.

**Check.** [logical_counts.py](../packages/oraql-qec/src/oraql/logical/logical_counts.py) builds the Stim circuit ($H$, `CZ`, `M`, `R`, `DETECTOR`, `OBSERVABLE_INCLUDE`), counts its instructions and calls `detector_error_model()`, which raises if a detector is not deterministic without noise ([logical_counts.log](logical_counts.log)):

| $d$ | rounds | qubits | CZ | H | M | detectors | formula CZ |
|---|---|---|---|---|---|---|---|
| 3 | 1 | 5 | 4 | 4 | 5 | 4 | 4 |
| 3 | 3 | 5 | 12 | 12 | 9 | 8 | 12 |
| 5 | 3 | 9 | 24 | 24 | 17 | 16 | 24 |

**Native cost of one $d=3$ round.** Using the durations of the Rb-87 record (04): local `ry` layer 5, one ancilla move 200, CZ layer 0.297, a second move 200, CZ layer 0.297, local `ry` layer 5, measure 500, reset 50:

$$ t_{round} = 5 + 200 + 0.297 + 200 + 0.297 + 5 + 500 + 50 = 960.594\ \mu s. $$

Moves and imaging dominate, the two CZ layers are 0.06% of the round. A data atom idles for the whole round, so its dephasing per round is $p_z = (1-e^{-t_{round}/T_2})/2 = 4.80\times10^{-4}$ with $T_2 = 10^{6}$ us (printed by the script). The layout assumes the ancillas move to the data atoms and are imaged in place. I did not schedule this round with the code of 04, so the 960.594 us is a hand estimate.

**`LogicalLowering` for $d=3$, $r$ rounds.**

| Field | Value |
|---|---|
| `blocks[0].code` | `repetition` |
| `blocks[0].distance` | 3 |
| `data_qubits`, `ancilla_qubits` | `[0,1,2]`, `[3,4]` |
| `stabilizers` | `["ZZI", "IZZ"]` |
| `rounds` | $r$ |
| `detectors` | first round: one per ancilla on its own record; later rounds: ancilla record xor the previous round's; final: last ancilla record xor the two data records it covers |
| `observables` | one, the record of data atom 0 |
| `loss_policy` | `erasure_decode` for loss-aware runs |

## 2. Loss in the repetition code

A lost atom is visible only at imaging, so the two kinds of loss differ.

| Lost atom | When it shows | Effect |
|---|---|---|
| Ancilla $a_k$ | in the round's measurement, as LOST (2) | the detector is undefined in that round and the next. With `erasure_decode` the decoder marks it as an erased detector |
| Data atom $d_k$ | only at the final readout | its CZ gates do nothing from the loss time on, so the neighbouring parity records are random. The detectors flip with probability 1/2 until the loss is seen |

`loss_policy`:

| Value | Rule |
|---|---|
| `ignore` | LOST counts as 0 and the decoder gets no flag |
| `postselect` | a shot with any LOST in an ancilla or data measurement is discarded |
| `erasure_decode` | detectors touching a LOST record are flagged as erased. Needs the backend `GT` (invariant 5 of `LogicalLowering`) |

`PS` cannot represent loss at all, and `LPS` has no measurements, so loss-aware logical runs use `GT`. Erasure-aware decoding with PyMatching is not checked. A weight-based workaround (reweight edges of erased detectors) is a candidate that I have not tried.

## 3. Magic state distillation

**What the PPVM example does.** [msd.py](../packages/oraql-qec/src/oraql/logical/ref/ppvm_msd_example.py) builds 5 code blocks of 17 qubits (85 qubits) and runs them on `GeneralizedTableau` (one forked tableau per shot) and on `GeneralizedTableauSum` with `depolarize1` on every qubit. The example says it is "loosely based on" the Tsim magic state distillation example of Bloqade. Counts, obtained by running its `build_msd` on a recording stub ([logical_counts.log](logical_counts.log)):

| Quantity | Value |
|---|---|
| Blocks | 5 |
| Qubits per block | 17 |
| Total qubits | 85 |
| `t` gates (one per block, on the encoding qubit after `h`) | 5 |
| `cz` per block for encoding | 24 (4 + 4 + 5 + 5 + 6 over five layers) |
| `cz` for encoding, all blocks | 120 |
| `cz` between blocks (6 layers of 17) | 102 |
| `cz` total | **222** |
| One-qubit Clifford calls | `sqrt_y` 199, `sqrt_y_dag` 65, `sqrt_x` 51, `sqrt_x_dag` 102 |

The inter-block part applies single-qubit layers and transversal CZ between blocks 0-1, 2-3, 0-2, 3-4, 0-4 and 1-3. The final step measures all 85 qubits. The example does not state its acceptance rule, so the post-selection on the measured outer syndrome is not specified in the source. L5 defines the hook (detectors over the 85 records) and leaves the rule as an open item. The 17-qubit block is read from the code as the distance-3 rotated surface-code layout (17 qubits), and its 24 CZ match 4(d-1)d for $d=3$ in section 5. That reading is mine and the example does not say it.

**Contract mapping.** `CodeBlock.code = other` for the 5 blocks of 17, `distance = 3`. The `distillation_15to1` value of the contract is for the Bravyi-Kitaev scheme below.

| Item | 15-to-1 ([Bravyi and Kitaev 2005](https://arxiv.org/abs/quant-ph/0403025)) | PPVM example (5 blocks) |
|---|---|---|
| Input T states | 15 | 5 |
| Output | 1 | measured, not post-selected in the source |
| Output error for input error $\epsilon$ | $35\epsilon^3$ | not given in the source |
| Acceptance | about $1-15\epsilon$ | not given in the source |
| Qubit and CZ counts | by the circuit | 85 qubits, 222 CZ, 5 `t` |

The 15-to-1 numbers are the published ones and are not recomputed here.

**Native requirements.** `t` is not a native gate. It is `rz(pi/4)` (a frame change, exact) on the tableau backend and on `PS`. On the sampled tableau, `t` is available directly. The CZ layers of the inter-block part are $17$ disjoint pairs each, so each layer is one `parallel_group` and one Rydberg pulse per zone. Blocks must be moved next to each other, which is an L3 placement job. A scale check of the 85-atom array against `PhysicalParameters` (zone size, AOD passes) is not done.

**Noise.** The example adds `depolarize1` only. With the native layer, each `cz` carries the 15-entry channel and loss of 03, and each `move` carries the dephasing, heating and loss of 04. The `GT` backend then reports LOST outcomes and the distillation decision can use them as a postselection (`loss_policy = postselect`).

## 4. Decoding input

`LogicalLowering` plus `BackendResult` give everything a decoder needs:

1. Evaluate each `Detector` as the xor of its `meas_indices` columns of `outcomes`. Columns equal to 2 mark the detector as erased.
2. For Pauli-noise decoding, build a Stim DEM from the physical circuit (Pauli channels only) and pass it to PyMatching.
3. For `erasure_decode`, a loss-aware DEM is needed. Stim cannot produce it. Producing it from the `loss` statements is future work.

## 5. Extension: surface-code patches

`CodeBlock.code = surface_patch` is in the contract and has no implementation in v0.1. The counts for a rotated patch (from Stim's generator, [logical_counts.log](logical_counts.log)):

| $d$ | Qubits used ($2d^2-1$) | CX per round ($4d(d-1)$) |
|---|---|---|
| 3 | 17 | 24 |
| 5 | 49 | 80 |

Each CX is one CZ plus two Hadamards on the target (rule `cx_to_h_cz_h` of 05). The circuit source is tqec (Stim circuit output). What is missing for a neutral-atom run is the zoned layout, the ancilla movement through the 4 CZ layers of each round, and the loss-aware decoder. Both are listed as open items.

## 6. Diagnostics raised by L5

| Code | Construct | Severity |
|---|---|---|
| `L5-DETECTOR-NONDETERMINISTIC` | a detector whose noiseless value is random | error |
| `L5-LOSS-POLICY-NEEDS-GT` | `erasure_decode` or `postselect` on `PS` or `LPS` | error |
| `L5-CODE-NOT-IMPLEMENTED` | `surface_patch` block requested | error |
| `L5-MSD-ACCEPTANCE-UNDEFINED` | distillation block without an acceptance rule | warning |

## 7. [[4,2,2]] memory with Shor-style extraction

Implemented in [memory_422.py](../packages/oraql-qec/src/oraql/logical/memory_422.py) and run end to end in [08_memory_422.md](08_memory_422.md). `CodeBlock.code = css_4_2_2`, stabilizers `XXXX` and `ZZZZ`, `loss_policy = postselect`. Each stabilizer is measured with a 4-atom cat state and one verifier atom. Detectors and observables are Stim instructions, and decoding uses Stim's measurement-to-detection converter, so a decoder can replace postselection on the same arrays. The decoder-ready noisy circuit is [examples/memory_422_noisy.stim](examples/memory_422_noisy.stim).

## 8. Unchecked

- The repetition-code circuit is checked for determinism and counted. It is not simulated with noise here, and its logical error rate is not computed. The [[4,2,2]] memory of section 7 is simulated with noise (08).
- The 960.594 us round time is a hand estimate from the durations of 04.
- The structure of the 5-block example is read from its code. Its acceptance rule and its output error are not in the source.
- Erasure-aware decoding with PyMatching is untested. The [[4,2,2]] memory postselects on LOST outcomes instead.
