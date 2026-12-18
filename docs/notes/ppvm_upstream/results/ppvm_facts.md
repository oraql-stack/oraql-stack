# PPVM fast path and loss: facts from source, tests and probes

**Commit.** `864fd4786d5df347fb8d9a429387403ed2dd2b72` (2026-10-16, "chore(deps): bump pymongo ... (#244)"), clone at `/workspace/ppvm`, built from source with maturin (Rust 1.98.0), `pip install -e ppvm-python`. The PyPI `ppvm 0.1.0` wheel is pure Python and has no Rust core, so it was not used. Stim 1.16.0 from pip is the reference sampler.
Paths below are relative to the repo root. Behavioural claims marked **probe** were run by [ppvm_probe.py](../src/ppvm_probe.py), output in [ppvm_probe.txt](ppvm_probe.txt).

## Headline correction

The brief (section 2, section 5) says the Stim parser rejects loss, so loss programs can only run through the slow Python API. **At this commit that is false.** `StimProgram.parse` uses the *extended* dialect (`ppvm-python-native/src/stim_program.rs:20-21`, `parse_extended`), which promotes three tagged `I_ERROR` forms to first-class instructions that the Rust sampler executes:

```
I_ERROR[loss](p) q ...                       -> tab.loss_channel
I_ERROR[correlated_loss](p0,p1,p2) a b ...   -> tab.correlated_loss_channel   (1 arg => [p,0,0])
I_ERROR[leakage](p0,p1) q ...                -> tab.leakage_channel          (pinned |0> / |1>)
```

AST variants `Loss`, `CorrelatedLoss`, `Leakage`: `crates/stim-parser/src/ast/extended.rs:43-58`. Lowering: `crates/stim-parser/src/pipeline/lower.rs:291` (loss), `:307` (correlated_loss, 1 or 3 args, even target count), `:339` (leakage, 2 args). Executor: `crates/ppvm-stim/src/executor.rs:731-748`. Validation passes them through: `crates/ppvm-stim/src/validate.rs:107-115`. Tests: `crates/ppvm-stim/tests/executor.rs:98-130` and `:330-345`; `ppvm-python/test/generalized_tableau/test_stim.py:148-170`.

What the fast path still **cannot** express for the brief's `track` model is listed in the last section.

## Brief claims, checked

| # | Brief claim (section 2/5) | Verdict | Source |
|---|---|---|---|
| 1 | Stim parser rejects all loss instruction names | **Corrected.** `I_ERROR[loss]`, `I_ERROR[correlated_loss]` and a new `I_ERROR[leakage]` are accepted and sampled. Untagged `I_ERROR` or an unknown tag is rejected | `lower.rs:291,307,339`; untagged/other tags `lower.rs:356-367`; `validate.rs:107-115`; probe |
| 2 | ...and amplitude-damping names | **Confirmed.** No such instruction exists in the grammar (`unknown instruction 'AMPLITUDE_DAMPING'`). A state-dependent loss exists only on the Python/Rust API (`asymmetric_loss_channel`, `noise.rs:251`) | `crates/stim-parser/src/instructions/mod.rs:66-90` (NoiseName), probe |
| 3 | ...rotations | **Corrected.** Accepted: `T`, `T_DAG`, `I[R_X(theta=...)]`-style rotations, `U3` | `extended.rs:22-42`; `validate.rs:102-106`; probe |
| 4 | ...`HERALD...` | **Confirmed.** `HERALDED_ERASE`, `HERALDED_PAULI_CHANNEL_1` rejected | `validate.rs:227-232` |
| 5 | ...`E(...)` errors | **Confirmed.** `CORRELATED_ERROR`/`ELSE_CORRELATED_ERROR` rejected (also `E` is an unknown name and Pauli targets such as `X0` do not tokenize). `MXX/MYY/MZZ` also rejected; `MPP` accepted | `validate.rs:227-232, 240-243` |
| 6 | ...`CX rec[...]` | **Corrected.** Accepted as the control of `CX/CY/CZ` when `k` does not exceed the measurement count so far. Rejected only for out-of-range lookback or a record target. A lost qubit's measurement reads as 0 for feed-forward | `validate.rs:143-195`; `executor.rs:55-68` (`record_bit`); probe |
| 7 | Any program with loss can only run through the slow Python API | **Corrected.** Loss and leakage run in the Rust parallel sampler; measured cost is 2 to 13 percent over the loss-free program (see [baseline_speed.csv](baseline_speed.csv)) | `executor.rs:731-748`; benchmark |
| 8 | `sample`/`sample_stim`: Rust, fresh tableau per shot, parallel over cores, takes a `StimProgram` | **Confirmed.** `into_par_iter` over shots, one `make_tableau(i)` each; serial below about 4 shots per thread; GIL released; `RAYON_NUM_THREADS` controls the pool; per-shot seed derived from `seed` and shot index | `executor.rs:469-515`; `ppvm-python-native/src/interface_tableau.rs:354-395`; `generalized_tableau.py:436-512` |
| 9 | Per-qubit flag, later gates skip a lost qubit | **Confirmed, with an extension.** The flag is a 3-valued `QubitStatus {Live, Leaked, Lost}`. Gates skip any non-Live qubit. Two-qubit gates are dropped whole if either qubit is inactive | `crates/ppvm-tableau/src/qubit_status.rs:18-29`; pair filter `gates/clifford.rs:826-838` |
| 10 | Outcome `LOST` = 2 | **Confirmed.** Rust returns `Option<bool>`, `None` becomes 2 in the numpy output. A leaked qubit returns its pinned bit, not 2 | `interface_tableau.rs:11-17`; `generalized_tableau.py:44-55` |
| 11 | `loss_channel(q,p)`: lose with p, collapse, qubit unusable | **Confirmed.** Draws p, measures the qubit, flips to |0> if 1, sets `Lost`, drops the internal record entry. Overwrites a leaked status | `crates/ppvm-tableau/src/noise.rs:176-198` |
| 12 | `correlated_loss_channel(a,b,[p0,p1,p2])`: p0 both, p1 named qubit alone (exactly one is 2·p1, survival 1-2p1-p0), p2 remaining qubit given partner lost | **Confirmed**, normative text in `crates/ppvm-traits/src/traits/noise.rs:112-145`; implementation `noise.rs:309-368`; probe gives P(both)=0.203, P(only q0)=0.100, P(only q1)=0.100 for (0.2,0.1,0.5). **Correction to the runner description in section 3:** the p2 path is taken only when the partner is **Lost**. A **leaked** partner still takes the both-present (p0,p1) branch (`noise.rs:327-330`, called "the current approximation"; probe: leaked q0 with (0,0.5,1) loses q0 with probability 0.51, q1 0.49) | as listed |
| 13 | `reset_loss_channel(a)` returns a lost qubit to active | **Confirmed, narrower than implied.** It only flips `Lost` to `Live`. The qubit was collapsed to |0> when it was lost, so it comes back in |0>. It does not clear `Leaked` (probe). Not available as a Stim-text instruction (`I_ERROR[reset_loss]` is rejected) | `noise.rs:374-378`; probe |
| 14 | `reset_loss_channel` on LPS "branches exponentially" | **Confirmed.** Every `I` or `Z` term keeps itself and gains an `L` copy, `X`/`Y` terms are dropped, so the term count doubles per call on a qubit | `crates/ppvm-pauli-sum/src/sum/noise.rs:271-295`; `sum/data.rs:199-202` (`map_insert` keeps the original) |
| 15 | GT row of the table lists no leakage primitive | **Corrected (omission).** `leakage_channel(q,p0,p1)` and `reset_leakage_channel(q)` exist on the Rust trait, the Python API and as `I_ERROR[leakage]` in text | `ppvm-traits/src/traits/noise.rs:173,183`; `noise.rs:403-442, 467-475`; `generalized_tableau.py:349-375` |

Not checked: the PS/LPS rows of the brief's table (expectation values, truncation) and the claim that LPS has "no coherence with the qubit space". They do not bear on sampling.

## How loss and leakage are represented

- **State.** `qubit_status: Vec<QubitStatus>` on `GeneralizedTableau`. The stabilizer tableau and coefficient vector stay on all n qubits, a lost or leaked qubit is simply frozen (it is collapsed to a basis state before the flag is set, so it is disentangled).
- **Loss.** `Lost`, measurement `None` (code 2). `reset` gate and every other gate skip it. Loss overwrites leakage.
- **Leakage.** `Leaked`, pinned to the computational bit chosen *at leak time* (|0> with p0, |1> with p1). `measure` returns that bit every time (probe: repeated `M` gives `1 1 1`). Gates skip it. The `R` gate skips it (`crates/ppvm-tableau/src/gates/reset.rs:45-51`), so Stim-text `R` does **not** repump (probe: leak pinned 1, `R`, `M` gives 1 with probability 1).
- **Repump.** Only `reset_leakage_channel` (leaked to Live, then `reset` to |0>) and `reset_loss_channel` (Lost to Live). Both exist on the API and neither has a text form.
- **Gate semantics next to a dark atom.** CZ or CX with a leaked or lost partner is skipped entirely (probe: leaked control, partner |+>, CZ gives P(1)=0). This equals the brief's "dark atom acts as control |0>" for the partner map, and it adds no partner Pauli error (the 0.7-1.8e-3 the brief says is omitted).

## What the Rust parallel sampler would need to add for the `track` model

Everything runs in Rust already for independent loss, correlated loss and pinned leakage. For the brief's section 3 semantics the gaps are:

1. **Repump in text.** An instruction for `reset_leakage_channel` and `reset_loss_channel` (for example `I_ERROR[reset_leakage]` and `[reset_loss]`, or make `R`/`MR` call `reset_leakage_channel` on a leaked qubit). Today the lowering rejects any other `I_ERROR` tag (`lower.rs:356-367`), and the executor has no variant for them (`extended.rs:12-71`). This is the item that blocks `track` on ancillas.
2. **Joint leak/loss cell table.** A channel over the 8 cells (qk, ql, kq, kk, kl, lq, lk, ll) plus the two `p_out_alone` values. `leakage_channel` is per qubit and independent, `correlated_loss_channel` has loss only. The independent product cannot reproduce the table in general (the brief's kk entry 1.8e-7 is not the product of the marginals). This is new executor and lowering code, built from the existing `leakage_channel` and `loss_channel`.
3. **Leaked partner in `correlated_loss_channel`.** Use `p2`-like "alone" rates when the partner is Leaked, as the brief's runner does, rather than the both-present rates (`noise.rs:327-330`).
4. **Readout of a leaked atom.** The brief draws `Bernoulli(leak_reads_one = 2/3)` at each readout; PPVM fixes the bit at leak time. For a data atom measured once the distribution is the same. For an ancilla measured every round it differs, because the pinned bit repeats. Matching it needs a leaked state that is "unpinned" and samples at `measure`, or a readout-time rule.
5. **No change needed** for the 0/1/2 output encoding, the `rec[-k]` feed-forward, or parallelism.

Items 1 and 2 are the smallest additions. They live in `stim-parser` (`ast/extended.rs`, `pipeline/lower.rs`, `instructions/mod.rs`), `ppvm-stim` (`validate.rs`, `executor.rs`) and one new method on the tableau noise trait (`ppvm-tableau/src/noise.rs`).

## Speed (details in [baseline_speed.csv](baseline_speed.csv))

Same circuits on every back end: GHZ chain n = 10, and a distance-5 and distance-9 repetition-code memory, 4 rounds, CX syndrome extraction, `MR` ancillas, final `M` of data ([baseline_circuits.py](../src/baseline_circuits.py), [baseline_bench.py](../src/baseline_bench.py)). Loss added after every CX: loss 8.1e-4 per atom plus leakage 4.47e-4 per atom (the brief's CZ numbers; independent per atom, so this is a timing circuit and not the brief's joint table). Sandbox has 4 cores. Stim is single threaded.

| Circuit | Stim loss-free | PPVM fast, loss-free (4 thr / 1 thr) | PPVM fast + loss + leakage (4 / 1) | PPVM Python API + loss + leakage |
|---|---|---|---|---|
| GHZ-10 | 1.2e7 | 1.9e6 / 5.4e5 | 1.8e6 / 5.0e5 | 7.1e4 |
| rep d=5, 4 rounds | 9.8e6 | 9.7e5 / 2.6e5 | 8.6e5 / 2.3e5 | 2.2e4 |
| rep d=9, 4 rounds | 6.0e6 | 3.3e5 / 8.7e4 | 3.1e5 / 7.9e4 | 1.1e4 |

Gap factors (shots per second ratio):
- **Fast path over Python API with loss and leakage:** 26 to 40 times with 4 threads, 7 to 10 times single threaded.
- **Stim over Python API with loss:** 150 to 570 times.
- **Stim over PPVM fast path:** 6 to 18 times with 4 threads, 21 to 68 times single threaded.
- **Cost of loss and leakage inside the fast path:** 2 to 13 percent slower than loss-free.
