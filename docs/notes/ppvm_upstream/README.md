# PPVM leakage and loss patch

The joint leak/loss channel `I_ERROR[leak_loss_joint]` for [QuEraComputing/ppvm](https://github.com/QuEraComputing/ppvm), with the validation code and its results. Since 2026-12-01 `patches/` holds one commit, `leak_loss_joint` rebased onto upstream v0.2.0 (`57c9b135`, which already has the repump tags, upstream #280); `scripts/install_ppvm.sh --with-patches` applies it. The validation below was run on the original commits for `864fd4786d5df347fb8d9a429387403ed2dd2b72`, which are in the history of the private development repository. Background and results: [docs/ppvm_upstream.md](../../ppvm_upstream.md) and [docs/ppvm_leakage_report.md](../../ppvm_leakage_report.md).

## Contents

| path | what |
|---|---|
| `patches/0001-*.patch` | `I_ERROR[leak_loss_joint]` and the tableau method `leak_loss_joint_channel` (trait, impl, parser, printer, validator, executor, tests) |
| `src/`, `results/` | Reference models, density-matrix reference, validation scripts and their outputs. They need a patched PPVM wheel and are not run by this repository's tests or lint |
| `results/ppvm_facts.md` | Source-level facts about PPVM at `864fd47` |

## Checks

On the patched tree: `cargo test -p stim-parser -p ppvm-stim -p ppvm-tableau -p ppvm-traits` (737 passed at `864fd47`) and `cargo clippy` with `-D warnings` (clean).

Physics check (needs a wheel from the patched tree: `cd ppvm-python && maturin build --release`, then `pip install` it plus `kirin-toolchain==0.22.21 bloqade-circuit==0.15.3`):

```
cd docs/notes/ppvm_upstream   # the directory holding src/ and results/
python -m src.m4_joint_native 2e7
```

Expected: native joint program within $|z|\le 1.9$ of the exact density matrix on GHZ-4, GHZ-6 and the reset case at 30x leak and loss (independent per-atom channels: $|z|$ = 59, 71, 274). Speed of the joint channel: 0.997 to 1.03 times independent channels, 0.89 to 1.00 times loss-free. See `results/m4_joint_check.csv`, `results/m4_joint_native.log`, `results/m4_joint_speed.csv`.

## Optional items, not implemented

These were found while checking the brief against the source. They are independent of the two requests and are best opened as separate PRs. Both sketches are untested.

### A. Leaked partner in `correlated_loss_channel`

- **Issue.** `crates/ppvm-tableau/src/noise.rs` (about lines 327-330) takes the $p_2$ branch only when the partner is `Lost`. A `Leaked` partner takes the both-present $(p_0,p_1)$ branch, noted in the code as "the current approximation".
- **Measured.** Leaked partner, `I_ERROR[correlated_loss](0,0.5,1)`: $P(b\ \text{lost})=0.50$ against 1.00 for a lost partner (`results/m4_features.csv`).
- **Sketch.** Treat `Leaked` like `Lost` in the two guard conditions, using `is_inactive` instead of `== QubitStatus::Lost`, so the live atom takes `loss_channel(live, p[2])`. Check what happens when one atom is `Lost` and the other `Leaked`: the existing code calls `loss_channel` on the leaked atom, which overwrites the leak with a loss. Keep that behaviour and say so in the doc comment.
- **Tests.** The measured case above gives exactly 1.0 with `p2 = 1`. Add a leaked-partner case to `crates/ppvm-stim/tests/executor.rs`. Check that no existing test relied on the old behaviour (`cargo test` will tell).
- **Decision for QuEra.** This changes the meaning of existing programs that combine leakage and correlated loss. They may prefer a flag or a new tag.

### B. Per-readout bit for a leaked atom

- **Issue.** `leakage_channel` fixes the bit at leak time, so an ancilla that is read every round returns the same bit each time. For a data atom read once the distribution is identical.
- **Measured.** Leak probability 0.3, same atom read twice: $\langle s_1s_2\rangle=1.00$ against 0.733 expected with a fresh draw per read. At the Raman leak rate at 30x ($4.5\times10^{-3}$) the gap is 1.000 against 0.996 (`results/m4_features.csv`).
- **Sketch.** Add a status `LeakedFree` (or a flag on `Leaked`) meaning "unpinned". `measure` for such an atom draws `Bernoulli(p_one)` per call (`crates/ppvm-tableau/src/gates/measure.rs`, about line 109) and stores `p_one` per qubit. Expose it as a third argument or a tag option on `I_ERROR[leakage]` and on `leak_loss_joint` (where `p_one` already exists).
- **Cost.** One extra draw per measurement of a leaked atom, no change for live atoms.
- **Open question.** Whether the draw should consume the shot RNG or a separate stream, so that seeded outputs of existing programs stay unchanged. Existing programs must not change.

### C. $|R'\rangle$ blockade on a later gate

Needs a gate skipped on a second qubit's status. Bounded at $4.9\times10^{-5}$ per CZ and atom, analytic bound on a Z-product below $10^{-3}$ at physical rates. Not requested.

## Limits to keep in mind

- Speed numbers come from a 4-core sandbox on GHZ and repetition-code circuits, not on the requester's codes.
- The effect sizes (repump $2.6\times10^{-2}$, joint table up to $1.05\times10^{-2}$) were measured at 30x leak and loss. At physical rates they are smaller. They were not measured at 1x, and no logical error rate was computed.
- The impossibility proof covers programs of single losses and `correlated_loss` on the pairs $(a,b)$, $(a,f_a)$, $(b,f_b)$. It does not cover other pairs or helper constructions.
