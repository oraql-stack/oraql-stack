# PPVM target error model

What the DSL back end must be able to emit. Verified against PPVM 0.1.0 (installed from
`github.com/QuEraComputing/ppvm`, `ppvm-python`), the [API reference](https://queracomputing.github.io/ppvm/api)
and the installed source. Exercised by [ppvm_smoke.py](../../../../../scripts/ppvm_smoke.py), log in [ppvm_smoke.log](../../../../../design/ppvm_smoke.log).

Backends: **GT** = `GeneralizedTableau`, **GTS** = `GeneralizedTableauSum` (`ppvm.generalized_tableau_sum`),
**PS** = `PauliSum`, **LPS** = `LossyPauliSum` (subclass of PS, adds symbol `L`).
Import: `from ppvm import GeneralizedTableau, PauliSum, LossyPauliSum, StimProgram, sample_stim, MeasurementResult`.

## 1. Backend differences

| | GT / GTS | PS / LPS |
|---|---|---|
| Picture | Schrödinger, state evolves **forward** in circuit order | Heisenberg, observable evolves; apply gates and channels in **reverse** circuit order |
| Output | sampled shots (`measure`, `sample`, `sample_stim`), plus `expectation(word)` | exact sum of Pauli terms; scalar via `overlap_with_zero()` ($\langle 0|O|0\rangle$), `overlap(other)`, `trace(pattern)` |
| Noise | stochastic Pauli trajectories, one per shot | exact channel on the observable |
| Cost driver | number of non-Clifford ops (coefficients grow as $2^{k}$), `min_abs_coeff` | number of Pauli terms, controlled by truncation kwargs |
| Truncation | only `min_abs_coeff` (constructor, `sample`, `sample_stim`) | `min_abs_coeff`, `max_pauli_weight`, `max_loss_weight`, `preserve_strings`, per-gate `truncate=` |
| Loss | per-qubit flag, outcome `LOST` | extra Pauli symbol `L` (LPS only); no coherences between qubit space and leaked state |
| Qubit limit | `MAX_N_QUBITS = 2048` | set by interface width (bytes of $n/8$) |

Rules that matter for the compiler:

- **PS/LPS reverse order.** For circuit `U1; N1; U2; M`, emit `ps = PauliSum.new(n, "Z0Z1"); <U2†-side first>`: call methods for `U2`, then `N1`, then `U1`. The noise channel sits between its gates, so the whole op list (gates and channels) is reversed. `reset_loss_channel` on LPS is applied "at the end of the circuit", i.e. first in the reversed call list.
- **Measurement on PS** is not a gate. The measured observable is the initial `PauliSum`; the result is `overlap_with_zero()` (initial state $|0\ldots0\rangle$).
- **GT forward**, mutating, with an internal RNG (`seed=`). For multi-shot, use `sample`/`sample_stim` (fresh tableau per shot, parallel); `fork(seed)` gives independent branches of one state.
- **`sample_stim(prog, n_qubits=None, min_abs_coeff=1e-10, num_shots=1, seed=None, as_numpy=False)`** takes a `StimProgram` (`StimProgram.parse(text)` or `.from_file(path)`). Shape `(num_shots, n_measurements)`, values 0/1/2 = ZERO/ONE/LOST (int8 with `as_numpy=True`).
- **Targets** broadcast: `x(0,1,2)` or `x([0,1,2])`. Single-qubit gates apply per index, two-qubit gates consume consecutive pairs. Trailing parameter (`theta`, `p`) may be the last positional argument or keyword. `measure` never broadcasts.
- Truncating variants add `truncate: bool = True` to every gate and channel on PS/LPS. `truncate=False` defers cutting (needed for commuting pairs such as `rxx`+`ryy` on one edge); call `ps.truncate()` afterwards.

## 2. Gates

| Name | Signature | GT | GTS | PS | LPS |
|---|---|---|---|---|---|
| `x, y, z, h, s` | `(*targets)` | yes | yes | yes | yes |
| `cnot` (alias `cx`, `zcx`) | `(*targets)` pairs | yes | yes | yes | yes |
| `cz` (alias `zcz`) | `(*targets)` pairs | yes | yes | yes | yes |
| `s_dag, sqrt_x, sqrt_x_dag, sqrt_y, sqrt_y_dag` | `(*targets)` | yes | yes | yes | yes |
| `cy` (alias `zcy`) | `(*targets)` pairs | yes | yes | yes | yes |
| `rx, ry, rz` | `(*targets, theta)` | yes | yes | yes | yes |
| `rxx, ryy, rzz` | `(*targets, theta)` pairs | yes | yes | yes | yes |
| `r` | `(addr0, axis_angle, theta)`, $R=e^{-i\theta/2(\cos\phi X+\sin\phi Y)}$ | yes | yes | yes | yes |
| `t`, `t_dag` | `(*targets)` | yes | yes | **no** | **no** |
| `u3` | `(addr0, theta, phi, lam)` | yes | yes | **no** | **no** |
| `cz_block` | `(control_base, target_base, count)`, CZ on $(c+i, t+i)$ | yes | **no** | **no** | **no** |

Notes: angles in radians. On PS/LPS, express T as `rz(theta=pi/4)` (equal up to global phase) and U3 as an `rz/ry/rz` decomposition, `cz_block` as a loop of `cz`. Not available anywhere: SWAP, iSWAP, `sqrt_xx`, `h_xy` (the Stim parser rejects them), so the transpiler must decompose SWAP into 3 CNOT/CZ+H.

## 3. Pauli noise

| Name | Signature | GT | GTS | PS | LPS |
|---|---|---|---|---|---|
| `x_error, y_error, z_error` | `(*targets, p)` | yes | yes | yes | yes |
| `depolarize1` | `(*targets, p)` total error prob., X/Y/Z each $p/3$ | yes | yes | yes | yes |
| `depolarize2` | `(*targets, p)` pairs, 15 terms each $p/15$ | yes | yes | yes | yes |
| `pauli_error` | `(*targets, p=[px, py, pz])`, identity $=1-\sum p$ | yes | yes | yes | yes |
| `two_qubit_pauli_error` | `(*targets, p=[15 floats])` pairs | yes | yes | yes | yes |
| `two_qubit_pauli_error_probabilities` | `(dict[str,float]) -> list[15]` (static) | yes | yes | yes | yes |
| `amplitude_damping` | `(addr0, gamma, *, truncate=True)`; $Z\to(1-\gamma)Z+\gamma I$, X/Y scaled by $\sqrt{1-\gamma}$ | **no** | **no** | yes | yes |

- 15-element order of `two_qubit_pauli_error`: `IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ`.
- **Bug in 0.1.0:** `two_qubit_pauli_error_probabilities` has the key `"IT"` where `"IY"` belongs, so a dict entry `"IY"` is silently dropped (the smoke script records this). The DSL must build the 15-list itself and not use the dict helper.
- Amplitude damping exists only on PS/LPS. For GT, the DSL must either twirl it to `pauli_error` (see section 6) or refuse with a diagnostic.
- On the tableau, noise is applied as sampled Pauli trajectories, so only Pauli channels are exact.

## 4. Loss

| Name | Signature | GT | GTS | PS | LPS |
|---|---|---|---|---|---|
| `loss_channel` | `(addr0, p)` | yes | yes | **no** | yes |
| `correlated_loss_channel` | `(addr0, addr1, p=[p0, p1, p2])` | yes | yes | **no** | yes |
| `reset_loss_channel` | `(addr0)` GT/GTS, `(addr0, truncate=True)` LPS | yes | yes | **no** | yes |
| `asymmetric_loss_channel` | `(addr0, p0, p1)` loss from $|0\rangle$ / $|1\rangle$ | yes | **no** | **no** | **no** |
| `is_lost(addr0)`, `loss_values()` | query flags | yes | no | no | no |

`correlated_loss_channel` probabilities: `p0` both lost (both in subspace), `p1` a *named* qubit lost (so exactly one lost is $2p_1$, survival $1-2p_1-p_0$), `p2` remaining qubit lost given the partner is already lost. Physical iff $p_0,p_1\ge0$, $p_0+2p_1\le1$, $0\le p_2\le1$.

Caveats: `asymmetric_loss_channel` is a trajectory approximation, with no survival back-action for $p_0\ne p_1$ (PPVM issue 39), so surviving states are unchanged. LPS `reset_loss_channel` branches exponentially in `I`/`Z`, so set `max_loss_weight`. Loss is not available in the Stim text (no loss instruction parses), so any program with loss must be driven through the Python API on a `GeneralizedTableau` object, forked per shot.

## 5. Measurement and reset

| Name | Signature | Backend |
|---|---|---|
| `measure` | `(addr0) -> MeasurementResult` (ZERO, ONE, LOST) | GT; GTS returns `dict[outcome, prob]` |
| `measure_many` | `(*targets) -> list[MeasurementResult]` | GT |
| `current_measurement_record` | `() -> list[MeasurementResult]` | GT |
| `reset`, `reset_z`, `reset_x`, `reset_y` | `(*targets)` | GT (`reset` also GTS) |
| `expectation` | `(word: str) -> float`, dense word e.g. `"ZZ"` | GT |
| `trace` | `(pattern: str) -> float`, e.g. `"Z?{2}"`, `"Z0Z1"`, no `X*` | GT, PS, LPS |
| `overlap_with_zero`, `overlap(other)` | `() -> float` | PS, LPS |
| `coefficients`, `num_coefficients` | `()` | GT |
| `run` (alias `do`) | `(StimProgram) -> list[MeasurementResult]`, mutates | GT |
| `sample` (classmethod), `sample_stim` | see section 1 | GT |
| `sampler()` -> `TableauSumSampler` with `sample`, `sample_shots(n)`, `raw_sample`, `raw_shots(n)` | | GTS |

Measurement is Z basis. A lost qubit returns `LOST` (2), never 0 or 1. Mid-circuit measurement and feed-forward exist only on GT. Readout error is not a built-in. Emit `x_error(p=p_flip)` before `measure`, and a loss channel before measure for loss-on-readout. Stim-text measure forms accepted: `M MX MY MZ MR MRX R RX RY RZ MPP`, `M(p)` noisy form, `DETECTOR`, `OBSERVABLE_INCLUDE`, `TICK`, `REPEAT`, `QUBIT_COORDS`. Feed-forward `CX rec[-1] q` is rejected by the parser, so classically controlled gates need the Python API.

### Stim-text instruction subset (probed on 0.1.0)

Accepted: `H S S_DAG X Y Z I SQRT_X SQRT_X_DAG SQRT_Y(_DAG) CX CY CZ T T_DAG`, `DEPOLARIZE1/2`, `PAULI_CHANNEL_1(px,py,pz)`, `PAULI_CHANNEL_2(15 p)`, `X_ERROR Y_ERROR Z_ERROR`, plus the measure/reset forms above.
Rejected: `SWAP ISWAP SQRT_XX H_XY HERALD`, rotations (`R_X`, `RZZ`, `U3`), all loss and amplitude-damping names, `CX rec[...]`, and Pauli-error `E(...)`. Rotation gates and loss are therefore **Python-API only** on GT.

## 6. Truncation (PS / LPS constructor, `PauliSum.new`)

```python
PauliSum.new(n_qubits, terms, min_abs_coeff=1e-10, max_pauli_weight=None,
             max_loss_weight=None, preserve_strings=None)
```

| kwarg | meaning | GT |
|---|---|---|
| `min_abs_coeff` | drop terms with $|c|<$ value | yes (constructor and `sample`) |
| `max_pauli_weight` | max non-identity Paulis per term | no |
| `max_loss_weight` | max number of `L` per term (LPS only, keep small) | no |
| `preserve_strings` | list of length-$n$ Pauli strings never dropped | no |

`terms`: `"IX"`, compact `"X1"`, or `(str, coeff)`, or a list of these. Inspect with `ps.terms`, `weights()`, `current_max_weight()`, `copy()`, `truncate()`. The DSL exposes all four kwargs and must warn that truncation makes results biased low in magnitude.

## 7. What PPVM cannot represent natively

Everything is a Pauli channel plus loss (and amplitude damping on PS). The DSL must reduce the following before emission, or raise a diagnostic naming the construct and layer.

| Physical effect | Reduction | Information lost |
|---|---|---|
| Coherent errors (over/under-rotation, residual ZZ phase, detuning offsets) | Pauli twirl: $p_P$ = diagonal of the process matrix in Pauli basis | coherent accumulation $\propto N$ becomes incoherent $\propto N^{1/2}$ in amplitude; error-rate scaling is wrong for repeated gates. Alternative: emit as an actual small `rx/rz/rzz` gate (PPVM can simulate this, at non-Clifford cost). |
| Crosstalk (spectator phase, Rydberg blockade leakage to neighbours) | per-spectator `z_error` / `two_qubit_pauli_error` on the affected pair, or correlated loss | coherence between spectators |
| Motional heating, Debye-Waller dephasing during moves | effective `z_error`/`depolarize1` per move, plus `loss_channel` from trap-depth escape | motional state, gate-fidelity dependence on phonon number |
| $T_1$ decay | `amplitude_damping` (PS only) or twirl to `pauli_error` with $p_x=p_y=\tfrac{1-e^{-t/T_1}}{4}$, $p_z=\tfrac{1-e^{-t/T_2}}{2}-p_x$ | non-unital part on GT |
| $T_2$ dephasing | `z_error(p=(1-e^{-t/T_2})/2)` | none for pure dephasing (exact) |
| Leakage to Rydberg state, decay to other hyperfine levels | `loss_channel` (qubit leaves subspace) | re-entry and state-dependent return population |
| State-dependent loss | `asymmetric_loss_channel` (GT, approximate) | survival back-action |
| Non-Markovian or correlated-in-time noise (laser phase noise with finite correlation time) | effective Markov Pauli rate per op | temporal correlations |
| Qudit/leakage dynamics, partial loss superposition | none (only `L` projector, no coherence with qubit space) | coherences |
| Continuous time, pulse shapes | none; gates are instantaneous, only durations feed idle-noise rates | pulse-level dynamics |
| Readout error | `x_error` before `measure`; classical misassignment asymmetry needs two-branch emulation | asymmetry (0 to 1 vs 1 to 0) not directly |
| Classical feed-forward in Stim text, SWAP, `cz_block` on PS | Python API on GT / decompose / loop | none |

## 8. Emission checklist for the compiler

1. Choose backend per query: sampled shots with mid-circuit measurement and feed-forward need GT, an exact observable with truncation needs PS/LPS, loss on PS requires LPS.
2. Replace unsupported gates (`t`, `u3`, SWAP, `cz_block`, `asymmetric_loss`) as in sections 2 to 4.
3. For PS/LPS, reverse the full ordered op list (gates plus channels) before emitting.
4. Always give explicit `p` as list floats in $[0,1]$; check $\sum p\le1$ and the correlated-loss conditions.
5. Emit the truncation kwargs, and report them in the compile result.
6. Raise a diagnostic (construct, layer) for anything in section 7 with no reduction.
