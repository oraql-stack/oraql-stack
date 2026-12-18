# Upstream PPVM requests: repump and a joint leak/loss channel

**Update 2026-12-01:** the submodule is pinned to upstream v0.2.0 (`57c9b135`), which has the repump tags (upstream #280). The joint channel is the one patch left, rebased onto v0.2.0 ([patches/](notes/ppvm_upstream/patches/), built by `scripts/install_ppvm.sh --with-patches`); #275 stays closed until QuEra asks. The two patches for `864fd47` described below are in git history before that date.

Status 2026-10-21: requests written, prototyped and validated (report: [ppvm_leakage_report.md](ppvm_leakage_report.md)); the patches existed only locally. Upstream later took the repump tags (#280); the joint channel was proposed upstream as PR #275.

The requests are for [QuEraComputing/ppvm](https://github.com/QuEraComputing/ppvm) at commit `864fd4786d5df347fb8d9a429387403ed2dd2b72`. They come from the second leakage spike, which followed [leakage_spike.md](leakage_spike.md).

## What is asked

1. **Repump tags** `I_ERROR[reset_leakage]` and `I_ERROR[reset_loss]`, no arguments. They call the tableau's existing `reset_leakage_channel` and `reset_loss_channel`. `R` and `MR` stay unchanged. Parser, validator and executor only.
2. **Joint channel** `I_ERROR[leak_loss_joint]` with 13 arguments (`c_qk, c_ql, c_kq, c_kk, c_kl, c_lq, c_lk, c_ll, a_leak, a_loss, b_leak, b_loss, p_one`) on pairs `a b ...`: one draw picks the fate of both atoms of a CZ from an eight-cell table, with separate "alone" rates when the partner is already gone. One new tableau method, built from `leakage_channel` and `loss_channel` refactored onto RNG-free helpers.

Why: at 30x leak and loss, against an exact density matrix, leaving out the repump shifts ⟨Z₀Z₁⟩ by −2.6e-2 (GHZ-3 with a reset), and replacing the joint table by independent channels shifts a full-parity Z-product by up to −1.05e-2 (GHZ-4/6, GHZ-3 with reset). The exact workaround with helper qubits is 10 to 52 times slower than the native fast path.

Not measured: the effects at 1x, or on a logical error rate. Do not quote them as such.

## Files

All in [notes/ppvm_upstream/](notes/ppvm_upstream/), imported from the patch bundle of 2026-10-19. Its own [README](notes/ppvm_upstream/README.md) says how to apply the patches.

| Path | Use |
|---|---|
| [patches/](notes/ppvm_upstream/patches/) | Since 2026-12-01 one commit for PPVM v0.2.0: `leak_loss_joint`. The two original commits for `864fd47` (repump tags, `leak_loss_joint`) are in git history. |
| [results/ppvm_facts.md](notes/ppvm_upstream/results/ppvm_facts.md) | Source-level facts about PPVM at that commit, with the brief's claims checked. |
| `results/`, `src/` | Data, logs and the scripts that made them (reference models, density-matrix reference, validation). They need a patched PPVM wheel and are not run by this repository's tests or lint. |

Measured on the prototype, 30x leak and loss, 2e7 shots, against the exact density matrix: the native joint program has max |z| of 1.21 (GHZ-4), 1.85 (GHZ-6) and 1.10 (reset case), against 59, 71 and 274 for independent channels. Speed is 0.997 to 1.03 times the independent-channel program and 0.89 to 1.00 times loss-free. 737 Rust tests pass in the four touched crates. Still not measured: the effects at 1x, or on a logical error rate.

## Review of the patches (2026-10-19)

Verdict: sound, approve after the fixes below. Reviewed from the diffs and the bundle's logs, not built.

1. **Equal pair targets.** `leak_loss_joint ... 3 3` is not rejected, and the kl cell then leaks the atom and loses it. Reject `a == b` in lowering and test it.
2. **The kernel test is weak on tiny cells.** It uses 4e5 shots (the spec said 4e6), so the `kk` and `ll` cells expect about 2 and 1 counts and the `+3` slack hides errors there. The `p_one = 2/3` pin bit is only tested at 0 and 1. Add a larger run on those cells and a pin-bit check; check the test's runtime.
3. **Confirm `leakage_channel(addr, 1, 0)` and `(0, 1)`, and `loss_channel(addr, 1)`, are deterministic** in the source at `864fd47`. The tests suggest it; the reviewer could not read that code.
4. **Test gaps.** The empty-target test only asserts an error. Add the Bell-pair case. `cargo test --workspace` has not been run (the `ppvm-python-native` test binary did not link in the sandbox).
5. **Still open from the bundle's README:** Python wrapper, docs page, changelog, Python tests, `prek`, licence headers, author identity (the patches carry `proto <p@x>`), and the `CONTRIBUTING.md` sign-off or CLA.

## How much it matters at physical rates (2026-10-21)

`python -m scripts.repump_importance` gives exact density-matrix values (`design/repump_importance.json`) for the compiled record's channels on GHZ-3 with the middle atom reset and reused. ⟨Z₀Z₁⟩ shifts from the full model, and the shots a sampler needs to see the shift at 3 sigma:

| Reuses | Scale | No repump (`R`) | Independent channels, no joint table | Both |
|---|---|---|---|---|
| 1 | 1x | −1.0e-3 (9e6 shots) | −3.3e-4 (8e7) | −1.5e-3 (4e6) |
| 2 | 1x | −2.0e-3 (2e6) | −4.4e-4 (5e7) | −2.8e-3 (1e6) |
| 1 | 30x | −2.3e-2 | −5.6e-3 | −3.0e-2 |

So at 1x the repump shift is about 30 times smaller than at 30x and grows with each reuse, and the joint table is smaller still and needs tens of millions of shots to see. It is not yet known what either does to a logical error rate; both are a few parts in 10³ on a Z-product after one or two reuses. The 30x repump value agrees with the bundle's −2.6e-2, which used a different noise model. This density matrix, with the new `reset`, agrees with `run_gt_presampled` within 2 sigma.

## Doing it on top of PPVM (built)

With the pin at `864fd47`, `Config(emit_mode="stim_extended")` in `oraql.backend.ppvm_lowering` writes loss, correlated loss and leakage as extended Stim text and runs on the Rust sampler (`run_gt_stim`).
- **Repump:** a reset gives the atom a fresh tableau qubit in |0⟩ and never touches the old one again, which is the partial trace a reset is. `I_ERROR[correlated_loss]` with arguments `0, 0, 1` on `old new` copies a loss onto the new qubit, so a lost atom stays lost; a live or leaked old atom takes the both-present branch, which has p0 = p1 = 0. Each reuse adds a qubit, so the tableau grows by one per reset.
- **Joint table:** not expressible. It becomes independent leak and loss per atom with the table's marginals, and a `PPVM-STIM-NO-JOINT-LEAK` warning says so.
- **Checked:** with independent channels and two reuses at 30x, 2e6 shots agree with the density matrix (|z| ≤ 1.7); the same data without the repump is off by |z| ≈ 108 (`tests/test_leakage.py`, `-m ppvm`). A lost atom stays lost across a reset and a leaked one reads 0 after it. Speed: 2.6e6 shots/s, against 5.3e4 for `run_gt_presampled`.
- A leaked atom's pinned bit is fixed at the leak. With a fresh qubit per round an ancilla is read once, so that matches the tracked model.

Because the on-top path is exact for the repump, the upstream repump tag would save the growing tableau and the extra qubits, not make anything more accurate.

## Consequences for this repository

- **The submodule pin moved to `864fd47`** (2026-10-21; it was `115c9f3`, which accepted only `I_ERROR[loss]` and `[correlated_loss]`). `-m ppvm` passes (28) and the regenerated outputs changed only in the last floating-point digit.
- **Still stale against `864fd47`:** `ppvm_target.md`, and the `feed_forward_in_stim_text` diagnostic in `ppvm_lowering.py` still say the Stim parser rejects loss and `CX rec[...]`. [ppvm.md](ppvm.md) is corrected. `ppvm_target.md` and the diagnostic should be updated when feed-forward in Stim text is wired up.
- **What `oraql` would do with the tags once they exist** (not started): emit them from `oraql.backend.ppvm_lowering` for the `full` level, which would put loss and leakage on the parallel sampler, and register GHZ-3 with a reset in `scripts/full_dm.py` as the exact check ([CLAUDE.md](../CLAUDE.md)).
