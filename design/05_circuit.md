# 05. Circuit layer (L4): gates, mid-circuit measurement, feed-forward, transpilation

Layer L4 of [01_architecture.md](01_architecture.md). This layer is what the user writes: a Python builder and a text form for the same `ProgramDocument`. It lowers to the native gate set of [04_native_gates_movement.md](04_native_gates_movement.md).

## 0. Contracts and reuse

| Direction | Contract | Other side | What L4 does with it |
|---|---|---|---|
| Output (down) | `ProgramDocument` | L3 compiler, printer, exporters | builds, prints, parses and hands down the program |
| Input (from below) | `CircuitLowering` | L3 compiler | reads `qubit_map`, `LoweredOp` provenance and `diagnostics` back, so a user sees which native ops a statement became |
| Input (from below) | `BackendResult` | PPVM backend | reads `outcomes` (0 ZERO, 1 ONE, 2 LOST) for analysis and for feed-forward in the sampled run |
| Input (from above) | `LogicalLowering` | L5 ([06_logical.md](06_logical.md)) | receives the physical circuit of a code block through `circuit_ref`, which points at a `ProgramDocument` |
| Shared | `Diagnostic`, `Statement` | all | unsupported constructs are reported, never dropped |

Reuse, from [00_survey.md](00_survey.md):

| Project | Interface | Direction | Compatibility with PPVM Pauli+loss |
|---|---|---|---|
| Stim (row 18) | `.stim` text, dialect `stim` | import all instructions the PPVM parser accepts, export when no loss, rotation, `u3` or feed-forward | direct for Pauli channels, loss rejected |
| OpenQASM 3 (row 21), Qiskit (row 8) | `QuantumCircuit`, dialect `openqasm3` | import gates, measurement, classical conditions; export the same | ideal ops only, noise as pragmas |
| Cirq (row 7) | `cirq.Circuit` | import and export | Pauli channels only |
| bloqade-circuit (row 1) | dialect `bloqade_squin` | import and export, noise statements included | direct, loss mapping unchecked |
| Kirin (row 3), MQT Core (row 12) | none | ideas only | not applicable |

## 1. Statement vocabulary

One `Statement` has a `kind` and a `name` (lower case, PPVM or Stim spelling). The builder method has the same name as the statement.

| `kind` | `name` values | `args` | Notes |
|---|---|---|---|
| `gate` | `i x y z h s s_dag sqrt_x sqrt_y t t_dag` | none | one qubit, Clifford and T |
| `gate` | `rx ry rz r u3` | angles in rad | `r(theta, phi)`, `u3(theta, phi, lambda)` |
| `gate` | `cz cx cy swap` | none | two qubits |
| `gate` | `rxx ryy rzz` | angle in rad | two qubits |
| `gate` | `cz_block` | none | PPVM `cz_block`, tableau backend only |
| `noise` | `x_error y_error z_error depolarize1 depolarize2 pauli_channel_1 pauli_channel_2 amplitude_damping` | probabilities | PPVM spellings; `pauli_channel_2` takes 15 numbers in the order IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ |
| `loss` | `loss correlated_loss asymmetric_loss reset_loss` | probabilities | never exported to Stim |
| `measure` | `m` (Z basis) | none | appends one record entry per target, value ZERO, ONE or LOST |
| `reset` | `r` | none | Z basis |
| `feed_forward` | `x_if y_if z_if cx_if cz_if` | none | the `condition` field holds the predicate |
| `detector`, `observable` | `detector observable_include` | coordinates, observable id | targets are `rec[-k]` offsets |
| `tick`, `repeat`, `annotation` | | `repeat_count` | `repeat` has a `body` of statement indices |

Constructs in `Statement.name` outside this table raise a `Diagnostic` with code `L4-UNKNOWN-STATEMENT`. Names are read in any case. The L3 compiler raises on a statement it has no rewrite rule for, since the compiled program would be a different circuit; `compile_program(drop_unknown=True)` drops it with that diagnostic instead. It drops noise statements with a warning, because the native program takes its noise from the `CalibrationRecord`.

## 2. Builder and text form

```python
from nadsl import Program          # provisional package name, see 01_architecture.md section 6
p = Program(n_qubits=3)
p.h(0); p.cx(0, 1)
p.depolarize2(0, 1, p=1e-3)
p.m(0, 1)                          # record entries 0 and 1
p.x_if("rec[-1]", 2)               # feed-forward on outcome
text = p.to_text()
assert Program.parse(text).statements == p.statements   # round trip, dialect nadsl
```

The text form is Stim-like and canonical (fixed number format, one spelling per op). The same program prints as

```
h 0
cx 0 1
depolarize2(0.001) 0 1
m 0 1
x_if rec[-1] 2
```

`n_qubits` bounds every target and the PPVM limit of 2048 applies (invariants of `ProgramDocument`). The parser reports line and column in `Diagnostic.location`.

## 3. Mid-circuit measurement

`m` measures and leaves the atom in the post-measurement state, as PPVM `measure` does on the tableau. The result has three values:

| Value | Code | Meaning |
|---|---|---|
| ZERO | 0 | atom present, read as $|0\rangle$ |
| ONE | 1 | atom present, read as $|1\rangle$ |
| LOST | 2 | atom absent, dark in the image |

Rules:

1. A lost atom is never reported as 0 or 1 (`BackendResult` invariant 2).
2. Measuring a qubit with `m` and continuing to use it is allowed. In the physical layout the L3 compiler inserts moves between the entangling and the readout zone and the idle noise of the waiting data atoms (04, section 5).
3. After `m` the qubit keeps its LOST flag. A later gate on a lost atom has no effect and a later `m` returns LOST again, as in PPVM.
4. Mid-circuit measurement needs a sampled backend (`GT`). `PS` and `LPS` have no measurement, only an observable at the end, so the lowering rejects `m` followed by more ops for them with `L4-MIDCIRCUIT-NEEDS-GT`.

## 4. Feed-forward on outcomes and loss flags

A `feed_forward` statement has a `condition`:

| Predicate | True when |
|---|---|
| `rec[-k]` | the $k$-th most recent record entry is ONE |
| `lost(q)` | the most recent measurement of atom `q` returned LOST |

Both refer to an earlier measurement (`ProgramDocument` invariant 4). `lost(q)` is only informative after a measurement of `q`, because the hardware learns of a loss only at imaging. This is why logical examples measure ancillas every round.

Semantics by backend:

| Backend | Feed-forward |
|---|---|
| `GT` (sampled, forward) | supported, one shot is one trajectory and the condition is evaluated on the shot's own outcomes |
| `GTS` | rejected, `L4-FEEDFORWARD-NEEDS-GT` |
| `PS`, `LPS` | rejected, same code |
| Stim text | rejected, `cx rec[...]` is not parsed by PPVM (see [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md)), the exporter raises a `Diagnostic` |

Feed-forward adds the classical latency of 04 section 6. The lowering keeps the condition on every native op that results from the statement (`LoweredOp.feed_forward` equals `outcome` or `loss_flag`).

A lost-atom policy is stated by the statement author, in the program text, with `lost(q)` conditions. The L5 decoding policy is in 06.

## 5. Transpilation to the native set

The native set is `rz rx ry r global_r cz` plus `measure`, `reset` and the movement of L3. The rewrite rules below produce it. Each has a rule id that goes into `LoweredOp.rule`. `exact` is true for all of them (equal up to global phase).

| Rule id | Source | Native form | Cost in native ops |
|---|---|---|---|
| `x_to_rx`, `y_to_ry`, `z_to_rz` | `x y z` | `rx(pi)`, `ry(pi)`, `rz(pi)` | 1 |
| `s_to_rz`, `t_to_rz` | `s`, `t` | `rz(pi/2)`, `rz(pi/4)` | 1, frame change |
| `h_to_rz_ry` | `h` | `rz(pi)` then `ry(pi/2)` | 1 local pulse plus 1 frame |
| `u3_to_zyz` | `u3(a,b,c)` | `rz`, `ry(a)`, `rz` | 1 local pulse plus 2 frames |
| `cx_to_h_cz_h` | `cx c t` | `h t`, `cz c t`, `h t` | 1 CZ, 2 local pulses |
| `cy_to_s_cx` | `cy c t` | `s_dag t`, `cx c t`, `s t` | 1 CZ, 2 local pulses |
| `swap_to_cx3` | `swap a b` | three alternating `cx` | 3 CZ, 6 local pulses |
| `rzz_to_cx` | `rzz(a) q0 q1` | `cx`, `rz(a)` on the target, `cx` | 2 CZ, 4 local pulses |

[check_transpile_rules.py](../scripts/check_transpile_rules.py) verifies each rewrite as a matrix identity up to a global phase ([transpile_rules.log](transpile_rules.log), 10 of 10 pass). The `h` rule is `rz` first, then `ry(pi/2)`.

Further rules:

- **Merging.** Consecutive one-qubit rotations on one atom merge into one `rz ry rz` (ZYZ form). `rz` is a frame change and costs nothing.
- **Global versus local.** A layer where every atom receives the same rotation becomes one `global_r`. Otherwise local pulses are emitted, see 04 section 1.
- **`swap` by movement.** The compiler may relabel `qubit_map` instead of emitting 3 CZ when a move realises the swap. The rule id is `swap_by_relabel`, still exact.
- **Rotations not in the native set** (`rxx`, `ryy`): `rxx` is conjugated into `rzz` with `h` rotations and then `rzz_to_cx`. The ids are `rxx_to_rzz`, `ryy_to_rzz`.
- **`cz_block`.** A block of CZ gates on disjoint pairs is one `parallel_group` in L3. The tableau accepts it as one call.
- **Noise and loss statements** pass through unchanged and are attached to the following lowered op. When a `CalibrationRecord` is present, the calibrated channels are added by L3 and the user's channels are kept as extra channels. The lowering adds a `Diagnostic` of severity `info`, so that noise is not counted twice by mistake.
- **Approximate rewrites.** A rotation outside the native set that is approximated sets `exact = false` and `approx_error`. No rule in this table needs it.

### Worked lowering

Source (4 statements):

```
h 0
cx 0 1
m 0 1
x_if rec[-1] 2
```

| Statement index | Rule | Native ops | `exact` | `feed_forward` |
|---|---|---|---|---|
| 0 `h 0` | `h_to_rz_ry` | `rz(pi)`, `ry(pi/2)` on atom 0 | true | none |
| 1 `cx 0 1` | `cx_to_h_cz_h` | `ry(pi/2)` on atom 1, `cz 0 1`, `ry(pi/2)` on atom 1, and two frame `rz(pi)` | true | none |
| 2 `m 0 1` | `measure` | two `measure` ops with slots 0 and 1 | true | none |
| 3 `x_if rec[-1] 2` | `x_to_rx` with the condition kept | `rx(pi)` on atom 2 conditioned on slot 1 | true | outcome |

The native CZ count is 1 and the local pulse count is 3. Placement and moves are added by L3, see 04.

## 6. `CircuitLowering` as seen from L4

The record returned to L4 carries:

| Field | Use at L4 |
|---|---|
| `qubit_map` | which atom holds each circuit qubit, injective |
| `lowered` | per statement: native op ids, rule id, `exact`, `approx_error`, `feed_forward` |
| `scheduler` | `asap`, `alap` or `layered` |
| `diagnostics` | unsupported constructs and the reductions applied, shown with the statement index in `location` |

Invariant 2 of `CircuitLowering`: every statement index appears in exactly one `LoweredOp`. A program that fails this is a compiler bug, not a user error.

## 7. Diagnostics raised by L4

| Code | Construct | Severity |
|---|---|---|
| `L4-UNKNOWN-STATEMENT` | name outside the vocabulary | error |
| `L4-NON-CLIFFORD` | `t` or `t_dag`, lowered to `rz(±pi/4)` (a frame change, exact), which a Clifford backend cannot run | warning |
| `L4-MIDCIRCUIT-NEEDS-GT` | measurement followed by gates, on `PS` or `LPS` | error |
| `L4-FEEDFORWARD-NEEDS-GT` | feed-forward on a backend that cannot branch | error |
| `L4-LOSS-NOT-IN-STIM` | export of a loss statement to dialect `stim` | error |
| `L4-ROTATION-NOT-IN-STIM` | export of a rotation or `u3` to dialect `stim` | error |

The same constructs are listed for the backend in [07_ppvm_lowering.md](07_ppvm_lowering.md).

## 8. Unchecked

- The `nadsl` package does not exist yet. Section 2 is the specification of its surface. For the dialect `stim`, Stim is the builder and the parser: [stim_doc.py](../packages/oraql-qec/src/oraql/circuit/stim_doc.py) maps a `stim.Circuit` to a `ProgramDocument` and back, one statement per instruction, and the [[4,2,2]] memory of [08_memory_422.md](08_memory_422.md) goes through it.
- The rewrite rules are checked as matrix identities on one or two qubits. The rules the L3 compiler uses ([transpile.py](../packages/oraql-native/src/oraql/native/transpile.py)) add `cx_to_ry_cz_ry` (one CZ and two local pulses, the GHZ form of 07), `mx_to_ry_measure_ry` and `rx_to_reset_ry`. `MX` ends with `ry(pi/2)` so the atom is left in the X eigenstate that Stim's `MX` leaves. The compiler drops that restore when the atom is reset next or never used again (rule id `mx_to_ry_measure`). The rules are applied to compiled programs in 08, where every statement maps to exactly one `LoweredOp`, and on random Clifford circuits by [check_random_circuits.py](../scripts/check_random_circuits.py), which compares the noiseless compiled program with the source circuit exactly.
- I did not run the importers for Qiskit, Cirq or bloqade-circuit. The interface rows come from the survey, and the loss mapping to bloqade squin statements stays unchecked (as in 01).
