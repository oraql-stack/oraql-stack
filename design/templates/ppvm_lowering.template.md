# 07. PPVM lowering: native ops with noise to GeneralizedTableau, Stim text, PauliSum and LossyPauliSum

Backend side of [01_architecture.md](01_architecture.md). It turns a `NativeProgram` plus a `BackendRequest` into PPVM calls and returns a `BackendResult`. PPVM facts (signatures, per-backend support, the probed Stim-text subset) are in [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) and are not repeated here. Code: [ppvm_lowering.py](../packages/oraql-ppvm/src/oraql/backend/ppvm_lowering.py), prototype [ghz_prototype.py](../scripts/ghz_prototype.py), checks [check_ppvm_lowering.py](../scripts/check_ppvm_lowering.py).

## 0. Contracts and reuse

| Direction | Contract | Fields used |
|---|---|---|
| Input | `NativeProgram` ([04](04_native_gates_movement.md)) | `n_atoms`, `ops` (`name`, `targets`, `params`, `start_us`, `noise`, `measure_slot`), `diagnostics` |
| Input | `BackendRequest` | `backend`, `emit_mode`, `shots`, `seed`, `observable`, `truncation` |
| Output | `BackendResult` | `outcomes` or `expectation`, `std_error`, `lost_fraction`, `truncation_report`, `diagnostics` |
| Diagnostics | `Diagnostic` | `code`, `severity`, `construct`, `layer`, `reduction` |

| Project | Use here | Compatible with Pauli+loss inputs |
|---|---|---|
| PPVM 0.1.0 (`ppvm-python`) | the four backends | yes, it defines them |
| Stim text (survey row 18) | wire format of `emit_mode = stim_text` | Pauli channels yes, loss and rotations no |
| bloqade-lanes `PPVMSimulatorBackend` (row 2) | alternative driver for squin programs, not run here | not checked |
| bloqade-circuit `GeminiNoiseModelABC` (row 1) | field names of the 15-entry list | yes, same order |

## 1. Choosing the backend and the emit mode

| Need | Backend | Why |
|---|---|---|
| shots, `LOST` flags, mid-circuit measurement, reset, feed-forward | `GT`, `emit_mode = python_api` | the only backend with a forward tableau and per-shot loss flags |
| shots of a Clifford program with Pauli noise only | `GT`, `emit_mode = stim_text` | `sample_stim` runs shots in parallel in Rust |
| exact expectation of a Pauli word, Pauli noise, any rotation angle | `PS` | no sampling noise |
| exact expectation with loss | `LPS` | `PS` has no loss channels |
| mixture of non-Clifford branches | `GTS` | forward like `GT`, no `asymmetric_loss`. Not exercised by the prototype |

`emit_mode = auto` (the default of the prototype) picks `stim_text` only when the program has no loss channel and every rotation angle is a multiple of $\pi/2$. Otherwise it picks `python_api`. Switching modes is not a diagnostic. A request that forces `stim_text` on a program that needs `python_api` is one (section 7).

A multiple-of-$\pi/2$ rotation is written as a Clifford gate in Stim text: `rx` as `SQRT_X`, `X`, `SQRT_X_DAG`, `ry` as `SQRT_Y`, `Y`, `SQRT_Y_DAG`, `rz` as `S`, `Z`, `S_DAG`, and `r(phi, theta)` through $R(\phi,\theta) = R_z(\phi)R_x(\theta)R_z(-\phi)$ for $\phi$ a multiple of $\pi/2$.

## 2. Native op to PPVM calls

The ideal part of a native op, then its `noise` list in order (section 3). `measure` is the exception, see section 4.

| Native op | `GT python_api` | `GT stim_text` | `PS`, `LPS` (reverse order) |
|---|---|---|---|
| `rz` $[\theta]$ | `rz(q, theta=θ)` | `S`, `Z`, `S_DAG` if $\theta\in(\pi/2)\mathbb Z$ | `rz(q, theta=θ)` |
| `rx`, `ry` $[\theta]$ | `rx/ry(q, theta=θ)` | `SQRT_X`, `SQRT_Y` family | `rx/ry(q, theta=θ)` |
| `r`, `global_r` $[\theta, \phi=0]$ | one `r(q, phi, theta)` per target atom | Clifford angles only | `r(q, phi, theta)` |
| `cz` | `cz(q0, q1)` | `CZ q0 q1` | `cz(q0, q1)` |
| `move`, `idle` | no ideal action, noise only | noise only | noise only |
| `measure` | `measure(q)` | `M q` | not applied, the observable stands for it |
| `reset` | `reset(q)` | `R q` | diagnostic `reset_on_ps` |

Angles are radians. `global_r` carries one `NoiseChannel` per atom in its `noise` list, so the lowering applies the rotation and the channels per atom with no special case.

## 3. NoiseChannel to PPVM calls

`NoiseChannel.p` has a fixed length per kind, so each record maps to one call. The 15-element list of `pauli2` is passed as is and is never built through `two_qubit_pauli_error_probabilities`, whose key `"IT"` drops `"IY"` ([ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md), section 7). The order is IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ and is checked below.

| `kind` (length of `p`) | `GT python_api` | `GT stim_text` | `PS` | `LPS` |
|---|---|---|---|---|
| `pauli1` (3) | `pauli_error(q, p=[px,py,pz])` | `PAULI_CHANNEL_1(px,py,pz) q` | same call | same call |
| `pauli2` (15) | `two_qubit_pauli_error(q0, q1, p=list15)` | `PAULI_CHANNEL_2(15 values) q0 q1` | same call | same call |
| `loss` (1) | `loss_channel(q, p)` | not expressible | diagnostic `loss_on_pauli_sum` | `loss_channel(q, p)` |
| `correlated_loss` (3) | `correlated_loss_channel(q0, q1, p)` | not expressible | diagnostic | `correlated_loss_channel(q0, q1, p)` |
| `asymmetric_loss` (2) | `asymmetric_loss_channel(q, p0, p1)` | not expressible | diagnostic | `loss_channel(q, (p0+p1)/2)` with a warning |
| `reset_loss` (0) | `reset_loss_channel(q)` | not expressible | diagnostic | `reset_loss_channel(q)` |
| `amplitude_damping` (1) | `pauli_error` with the twirl below, warning | same twirl | `amplitude_damping(q, gamma)` | same call |
| `readout_flip` (2: p01, p10) | equal: `x_error(q, p=p01)`; else the runner flips the measured bit b with p01 (b = 0) or p10 (b = 1) and applies X | `X_ERROR((p01+p10)/2) q`, diagnostic `PPVM-STIM-SYMMETRIC-READOUT` when they differ | `amplitude_damping(q, (p_hi-p_lo)/(1-2 p_lo))` toward the likelier report, then `x_error(q, p_lo)` | same as PS |

The amplitude damping twirl with $\gamma$ the decay probability is $p_x = p_y = \gamma/4$ and $p_z = (2-\gamma-2\sqrt{1-\gamma})/4$. It reproduces the damping of $\langle X\rangle$ and $\langle Y\rangle$ exactly. It drops the non-unital shift, so $\langle Z\rangle$ comes out low by exactly $\gamma$ (checked in section 8).

`correlated_loss`: $p=[p_0,p_1,p_2]$ with $p_0 + 2p_1 \le 1$. GT and LPS give the same survival $1-2p_1-p_0$ (checked).

## 4. Order of operations

**Forward backends (`GT`, `GTS`, Stim text).** Walk `ops` sorted by `(start_us, op_id)`. For every op apply the ideal part, then its channels in list order. For a `measure` op the order is reversed: its channels (imaging `loss`, then `readout_flip`) act first and the Z measurement last, as in [04](04_native_gates_movement.md), section 5. The measurement columns follow the order of emission, and `measure_labels` records the `measure_slot` of each column.

**Backward backends (`PS`, `LPS`).** Build the same forward list, drop the `measure` steps, and apply it in reverse. Every call keeps the name and arguments of the forward call, PPVM applies the adjoint itself. The reversed list starts with the measurement noise, which is the right order for an observable. The start operator is the Z word of the measured atoms in the `observable` field. The result is `overlap_with_zero()`.

Checked against 2x2 matrices: the chain `rx(0.7)`, `r(0.4, 0.9)`, `ry(0.5)`, `rz(0.3)`, `rx(-0.4)` gives the same $\langle Z\rangle$ from the matrices, from the reversed `PauliSum` and from sampled `GT` (section 8). Channels with a direction (the `IY` and `XI` entries, loss) behave the same way.

**Gates on a lost atom.** On `GT` a gate that touches a lost atom acts as the identity on the other atoms (probe: after `loss_channel(1, 1.0)`, `cnot(1, 2)` leaves atom 2 untouched). `LPS` reproduces this, so GHZ correlations through a lost atom vanish in both.

## 5. Outcomes and expectation values

| Quantity | `GT` | `LPS` |
|---|---|---|
| result of `measure` | `ZERO` = 0, `ONE` = 1, `LOST` = 2 | not applicable |
| `BackendResult.outcomes` | shots x measurements, integers 0, 1, 2 | absent |
| `BackendResult.expectation` | absent | `overlap_with_zero()` |
| `lost_fraction` | fraction of shots with 2 in each column | absent |

`LOST` is never reported as 0 or 1 and is never mapped back. `outcomes` has the layout of `sample_stim(as_numpy=True)`.

**Survival weighting.** `LossyPauliSum.overlap_with_zero()` is the expectation inside the all-atoms-survived sector. The identity of the Pauli basis is the identity of the qubit subspace, so a loss on an atom that is not in the observable still scales the result by its survival. The prototype shows it: loss $0.3$ on atom 1 gives $\langle Z_0\rangle = 0.7$. The matching sampled estimator is

$$\hat O = \mathbf 1\{\text{no measured atom is LOST}\}\cdot(-1)^{\sum_{q\in\text{word}} b_q},$$

and an empty word estimates the survival probability of the register. The postselected expectation given survival is $\langle O\rangle_{LPS}/\langle I\rangle_{LPS}$. A driver that wants the unweighted value on a subset has to say so, and the lowering must measure every atom whose loss it wants counted. Before this was understood the `Z0 Z3` rows disagreed by 7 to 22 standard errors, which is why the estimator is part of the contract.

## 6. Truncation settings

| Setting | Backends | Default in the lowering | Note |
|---|---|---|---|
| `min_abs_coeff` | `GT`, `GTS`, `PS`, `LPS`, `sample_stim` | $10^{-10}$, the PPVM default | not counted as truncation |
| `max_pauli_weight` | `PS`, `LPS` | $n$ (nothing cut) | cuts strings above this weight |
| `max_loss_weight` | `LPS` | $n$ | cuts strings with more `L` than this |
| `preserve_strings` | `PS`, `LPS` | empty | strings never cut |
| `truncate=` per call | `PS`, `LPS` | `True` | needed for commuting pairs, call `truncate()` afterwards |

`TruncationReport` is filled from the final operator: `n_terms`, `max_weight_seen` (current maximum weight at the end, not the running maximum) and `biased_low`. `biased_low` is true when `min_abs_coeff` $> 10^{-10}$, `max_pauli_weight` $< n$, `max_loss_weight` $< n$ or `preserve_strings` is set. A truncated result is an underestimate in magnitude and the report says so.

The prototype GHZ program is a Clifford circuit with Pauli noise, so each Heisenberg string stays a single term and truncation never acts. The error against `min_abs_coeff` and `max_pauli_weight` for non-Clifford circuits is not measured here. Section 9 lists it as open.

## 7. Diagnostic policy for constructs PPVM cannot represent

Nothing is dropped silently. Each construct has a stable `code`, the `construct` name and the `layer`. The `layer` is the layer that produced the construct (L2 for a Lindblad effect that was not twirled, L3 for crosstalk found by the scheduler) or `B` when the backend itself is the limit. Constructs from L2 and L3 reach the backend in `NativeProgram.diagnostics`, where the producing layer has already set a severity. The backend re-decides it by its own policy.

**Policy.** `Config.policy` is set per program and takes `warn` (the default), `error` or `ignore`. `Config.overrides` maps a construct name to its own policy. The two apply only to constructs that have a reduction.

| Policy | What happens to a construct with a reduction |
|---|---|
| `warn` (default) | the reduction is applied, a `LoweringWarning` is emitted and a `Diagnostic` with severity `warning` and the `reduction` text is added to `BackendResult.diagnostics` |
| `error` | `LoweringError` is raised, it carries the `Diagnostic` and its message names the code, construct and layer |
| `ignore` | the reduction is applied, the `Diagnostic` is recorded with severity `info`, no warning |

A construct with no reduction (the `hard` column) raises under every policy, because dropping it would change the program. The test log [ppvm_lowering_diagnostics.log](ppvm_lowering_diagnostics.log) runs each construct below under the default policy and, for the reducible ones, under `error` and `ignore`, and shows one per-construct override.

{{UNSUPPORTED_TABLE}}

Coherent crosstalk is the example in the plan. With the default policy a program carrying it runs with the crosstalk absent and one `PPVM-UNSUPPORTED-COHERENT-CROSSTALK` warning for layer L3. With `policy = error` the same program raises:

```
LoweringError: [PPVM-UNSUPPORTED-COHERENT-CROSSTALK] construct=coherent_crosstalk layer=L3: flagged by layer L3: coherent_crosstalk reported by the scheduler
```

With the warn default, a user who never reads warnings gets a result without the effect, and a dropped crosstalk makes the result look better than the hardware. Reports and sweeps should print the diagnostics next to the numbers.

## 8. Prototype: noisy GHZ through both backends

[ghz_prototype.py](../scripts/ghz_prototype.py) builds a 4-atom GHZ `NativeProgram` with the Rb-87 `CalibrationRecord` channels ([example](examples/ghz_native_program.json), validated against [native_program.json](../packages/oraql-contracts/src/oraql/contracts/data/schemas/native_program.json)). The circuit is `ry(pi/2)` on atom 0 and, for each next atom, `ry(-pi/2)`, `cz`, `ry(pi/2)`. The X-basis variant adds a global $R_y(-\pi/2)$ before the measurement, so the Z parity of the outcomes is the GHZ $X^{\otimes4}$ parity. Each `measure` op carries `loss` and `readout_flip`, and idle ops carry dephasing and loss. "Noise x 10" scales every probability of the record by 10 so that a wrong channel order would show.

It lowers the program to `GT stim_text` (Pauli noise only), `GT python_api` (1e5 forked shots, one tableau per shot) and `PS` or `LPS`, and compares them. Full table, from [ghz_comparison.md](ghz_comparison.md) and [ghz_comparison.json](ghz_comparison.json):

{{GHZ_TABLE}}

{{GHZ_SUMMARY}}

Other checks ([ppvm_lowering_check.log](ppvm_lowering_check.log), all pass):

| Check | Result |
|---|---|
| two-qubit order | entries 1 (`IY`) and 3 (`XI`) flip $Z_1$ and $Z_0$ with $\langle Z\rangle = 0.8$ for $p=0.1$, from `PS` exactly and from `GT` sampled |
| rotation chain | matrices, reversed `PS` and `GT` agree |
| amplitude damping twirl | X-type readout identical to $10^{-12}$, Z readout low by exactly $\gamma$ |
| correlated loss | GT survival within 1 SE of $1-2p_1-p_0$ |
| noiseless GHZ | parity exactly 1 for both bases |
| Stim text emit mode | `ry(pi/2)` becomes `SQRT_Y`, losses and non-Clifford angles switch to `python_api` |
| diagnostics | every entry of `ppvm_lowering.UNSUPPORTED` has a test |

Sampling cost: the whole comparison (12 sampled runs of 1e5 shots, the exact runs and the schema checks) takes about 35 s. One `GT python_api` run of the 4-atom program is about 100 PPVM calls per shot and takes a few seconds for 1e5 shots.

Contract files written by the prototype and validated against their schemas: [BackendRequest](examples/ghz_backend_request.json), [BackendResult GT](examples/ghz_backend_result_GT.json) (2000 shots), [BackendResult LPS](examples/ghz_backend_result_LPS.json).

Install used: `pip install ./ppvm-python bloqade-circuit "kirin-toolchain~=0.22.2" stim --target /workspace/pkgs/ppvm_env` from a clone of github.com/QuEraComputing/ppvm, then `PYTHONPATH=/workspace/pkgs/ppvm_env`. Run from `/workspace/files`: `python -m scripts.ghz_prototype` and `python -m scripts.check_ppvm_lowering`.

## 9. Open items

- Not exercised: `GTS`, feed-forward on `GT` (only the statement-level diagnostic exists), `cz_block`, `reset_loss`, `asymmetric_loss` on `GT`, and a `NativeProgram` with zone-level `move` geometry beyond what the noise records carry.
- The GHZ test is Clifford, so each Heisenberg string stays one term. Truncation error for non-Clifford programs is the subject of the next validation.
- The comparison is between two PPVM backends. Both could share a convention error (for example if both read the 15-entry order the same wrong way). The analytic checks of section 8 cover the order and the rotation signs, but an independent density-matrix reference is not part of this prototype.
- The default `warn` policy needs a decision on where warnings are surfaced to the user.
