# oraql-stack v0.2.0: round 5 addendum

**Date:** 2026-12-11
**For:** the collaborators and the paper-writing agent (for `paper2_v7/`). It stands on its own.
**Code state:**
- **The v0.2.0 release includes this round 5 pass** (decided 2026-12-11). The tag `v0.2.0` is on the merge commit of the copyright PR, the last PR before the release (`git rev-parse 'v0.2.0^{commit}'`). It used to be on `f832056d0b4104124ded2c0eae68ca1424c04cf9`, the commit the round 5 audit reviewed. The tag is local only and has not been pushed.
- On top of `f832056`, the release adds provenance tooling, two diagnostic scripts, three new receipt files and this note (PR [#100](https://github.com/oraql-stack/oraql-stack/pull/100) and the docs PR [#101](https://github.com/oraql-stack/oraql-stack/pull/101)).
- It also adds the copyright notice: `Copyright 2026 Jacob M. Taylor` in the Apache 2.0 appendix of `LICENSE`, a `NOTICE` file shipped in every package (with PPVM's notice in `oraql-qec`, which ships a copy of a PPVM example), the authors in the package metadata and `CITATION.cff`, and a two-line SPDX header at the top of every source file. `tests/test_packages.py` checks all of these.
- It changes no physics, and it reruns none of the committed results under `design/`. Every committed `design/*.json` from v0.2.0 is byte-identical to `f832056`. `oraql.pulse.twirl` and the compiler (`oraql.native`) differ from `f832056` only by the two-line license header at the top of each file, which `git diff f832056 v0.2.0 -- packages/oraql-atoms/src/oraql/pulse/twirl.py packages/oraql-native/src` shows.

**Sources:** the round 5 package (`oraql_feedback/round5/unpacked/unified-handoff/`) and its coding handoff (`oraql_feedback/round5/coding_agent_handoff_round5.md`). Every number below comes from one of the committed files named next to it.

This addendum adds to `docs/review_2026-11_round4/v020_changes_report.md` and does not replace it. That report's "all merged" (A.2) refers to the pull requests, not to the review findings.

---

## 1. Status after round 5

The round 5 audit lists **47 issues**:
- **16** are verified on evidence;
- **3** are verified by withdrawal;
- **28** are **partial**;
- **0** are unresolved.

"Partial" means the code or a record answers part of the finding and the rest is scoped. Do not call these resolved. MC-01 remains the one inherited open P0, and the paper handles it by scoping the claim.

This pass closes four requests:
- the provenance gaps (ACT-35, OQ-03, G4-T14), section 2;
- the bounded warning diagnostic (ACT-39, NQ-07, G4-T13), section 3;
- the repository-side distance check for the three added codes (OQ-04, G5-Q07, G4-T09), section 4.

Everything in section 5 is deferred to v0.3 or later.

## 2. Provenance (ACT-35, OQ-03, G4-T14)

### 2.1 The committed results: four receipt epochs

`design/regenerate_receipt.json` has **80 jobs**. They were made in four epochs; the table and the count come from `design/env_receipt_v020.json`, `historical_receipt`.

| Commit | Tree at run time | Jobs | Which |
|---|---|---:|---|
| `aeecba98aac5babd74722bb17406c17b6c7c5fce` (2026-12-04, #98 branch) | dirty | 77 | every default regeneration job |
| `42f143e5252bda05df8e2a2950f4cd7d7b31ccea` (merge of #98) | clean | 1 | `memory five_qubit_flags` (#99) |
| `2a86ac12333c546ffb0181179d29d16e98aaf5e3` (merge of #89) | dirty | 1 | `hardware_rabi` (an experimental hardware model, not in this repository) |
| `db4823a9e184be39d072dba5531bcbbca920ae36` (merge of #93) | clean | 1 | `paper2_supplements timings` (wall-clock sidecar) |

"Dirty" means the library or the scripts held uncommitted changes when the job ran. Those receipts predate the diff digest, so what the uncommitted changes were cannot be recovered from the receipt.

The receipt names its PPVM build by source, not by binary bytes. All 80 jobs name upstream `57c9b135ae94a572d53d0f3902242aad7242db0f` plus the joint-channel patch, with sha256 `de552f1035b907827b84f1e61ccd26b4f8bc28d28ca9033b1a9cd2dd8d81bfb0`.

### 2.2 The v0.2.0 environment receipt

`design/env_receipt_v020.json` was written by `python -m scripts.env_receipt` from the clean commit `8b957a3235cc45d2b6736802c9e9eadb9b0bd2b9`. It records the following:

- **PPVM binary:** `ppvm/_core.abi3.so`, 25,573,184 bytes, sha256 `ffaec1acc91601675e439c64950889dd42f57cb9c19eb5f2d9ed9961b8911112`. This is the module `import ppvm` actually loads, and its digest equals the one the install wrote in the wheel's `RECORD`.
- **PPVM source:**
  - The build stamp names commit `57c9b135…`, which equals the submodule pin.
  - The stamp also names the joint patch with sha256 `de552f10…`. That digest equals the file deposited at `docs/notes/ppvm_upstream/patches/0001-feat-stim-I_ERROR-leak_loss_joint-joint-leak-loss-channel.patch`.
  - The stamp's build time is 2026-12-01T12:01:45Z.
- **Runtime:**
  - Python 3.12.11 (CPython), Darwin 27.0.0, arm64;
  - NumPy 2.2.6 and SciPy 1.18.1, with BLAS and LAPACK from Accelerate;
  - no thread-count variable set (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `RAYON_NUM_THREADS`).
- **Against the historical identities** (`identity_vs_historical`), for the 78-job identity (`cc7b423b3351df06`, which holds the 77 `aeecba98` jobs and the #99 job):
  - Equal: the PPVM source, every package version, `uv.lock` and the pydantic override.
  - Different: the library source (this commit's provenance changes) and the binary digest, which that receipt did not record.

**What this receipt does not show.** It identifies today's binary. It does not authenticate the binary the 80 historical jobs ran with, because no one recorded those bytes at the time. The build stamp predates the #98 regeneration, and no rebuild is stamped since. That is consistent with one binary throughout, but it is not proof.

### 2.3 What future runs record

`scripts.regenerate` now writes the following into each receipt entry:
- **`diff_sha256`**, for a dirty tree: the sha256 of `git diff --binary HEAD` over `packages/` and `scripts/`.
- **`ppvm_binary` in the identity:** the extension's sha256 and size.
- **`runtime`:** the machine block above, stored once under `runtimes`.

Older entries keep their old form and still read. `--strict-clean` refuses to run, and so to stamp a receipt, when `packages/` or `scripts/` differ from HEAD, untracked files included. Tests: `tests/test_regenerate.py`, `tests/test_ppvm_env.py`.

## 3. The twirl.py matmul warnings (NQ-07, ACT-39, G4-T13)

**Record:** `design/twirl_warning_diagnostic.json`, from `python -m scripts.diagnose_twirl_warnings` at `8b957a3`. That commit's `twirl.py` is identical to `f832056`'s. The environment is the one in 2.2.

**What it ran.**
- **Sites:** the six `@` products of the round 4 excerpt. At `8b957a3` they sit at lines 57, 398, 438, 471 and 524, unchanged, and at line 733, which was round 4's 729 (`lone_ptm`). From the release on, the license header puts each two lines lower (59 to 735); the script's table follows.
- **Drivers:** for each of the three L1 profiles, the CalibrationRecord build (plain, `state_dependent`, `honest`, `recalibrate`), `cz_spread_record`, and `cz_partner_channel` for partner levels 2 and 3. The pulse layer's caches were emptied before each, so every driver computed its channels afresh.
- **Pass 1:** under `np.errstate(all="call")`, which counts every floating-point flag, not only the first warning per line. At sampled executions it compared `@` (BLAS) with an `np.einsum` reference: the first 20 per site, then one in 500.
- **Pass 2:** the same drivers under `np.errstate(all="raise")`.

**What it found.**
- **1,085,436** executions of the six matmuls, with **0** floating-point flags.
- **0** `FloatingPointError` under `errstate(raise)`.
- The largest difference between BLAS and the einsum reference was **8.9e-16** (absolute and relative).
- The sampled operands are complex128, with shapes from 25×25 to 625×625. They contain **no subnormal and no non-finite entries**. The smallest nonzero magnitude is 1.1e-16, at line 438.
- Separately, a full run of the fast test suite with every `RuntimeWarning` shown raised none.

**Conclusion.**
- There is **no defect to fix** on the v0.2.0 code paths. On this environment the six matmuls raise no floating-point flag, and they agree with a reference that does not use BLAS.
- The **round 4 observation is not reproduced, and its cause remains unexplained.** It came from a reviewer's script (`lone_fields_over_nodes`) at `027277a`, which is not in the repository. The operands that script built may differ from those of the record builds checked here.
- No warning is suppressed in library code.
- Suggested wording for the paper: *"A diagnostic of the six matmul sites (10⁶ executions across all profiles and record variants) raised no floating-point flag and matched an einsum reference to 10⁻¹⁵; the warnings seen in an earlier reviewer run were not reproduced and their cause is not established."* Do not call the warnings harmless.

## 4. Circuit distance and heating of the three added codes (OQ-04, G5-Q07, G4-T09)

**Record:** `design/extra_codes_distance_v020.json`, from `python -m scripts.extra_codes_distance`. It is deterministic and takes under a minute.

**Circuits.** They are the v6 circuits, copied unchanged from `paper2_v6/scripts/run_extra_codes_v6.py`:
- bare-ancilla Steane `[[7,1,3]]` and HGP `[[27,4,3]]`, both with greedy edge-coloured CZ layers;
- the registered rotated surface code `[[9,1,3]]`.

The script fails if the one-round durations differ from G5-Q01's values or from those in `paper2_v6/data/extra_codes_v6.json`. They match: **21,613.834 µs** (Steane) and **21,870.220 µs** (surface).

**Two detector error models of each r = 3 memory, both undecomposed** (one term per distinct fault effect):
- **uniform:** the circuit under uniform test noise (`oraql.testing.checks.circuit_distance`), the model of G5-Q07;
- **nominal:** the compiled hardware noise without loss, as the decoders see it.

**What the counts mean.**
- `w1` counts single faults that flip an observable and fire no detector.
- `w2` counts pairs of distinct DEM terms that fire the same detectors and differ on the observables.

| Code | Basis | d (uniform) | w1 | w2 uniform | w2 nominal | 1 round (ms) | r = 3 (ms) | Min CZ gap (µs) | Peak heating at r = 3 (quanta) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steane [[7,1,3]] | Z | **2** (exact) | 0 | **12** | 12 | 21.61 | 65.50 | 885.6 | 2.50 ⚠ |
| Steane [[7,1,3]] | X | **2** (exact) | 0 | **12** | 12 | 21.62 | 65.51 | 885.6 | 2.50 ⚠ |
| Rotated surface [[9,1,3]] | Z | 3 (exact) | 0 | 0 | 0 | 21.87 | 64.38 | 629.0 | 2.10 ⚠ |
| Rotated surface [[9,1,3]] | X | 3 (exact) | 0 | 0 | 0 | 21.88 | 64.39 | 629.0 | 2.10 ⚠ |
| HGP [[27,4,3]] | Z | 3 (exact) | 0 | 0 | 0 | 72.79 | 236.53 | 785.3 | 3.11 ⚠ |
| HGP [[27,4,3]] | X | 3 (exact) | 0 | 0 | 0 | 72.80 | 236.54 | 785.3 | 3.11 ⚠ |

⚠ means L3's `L3-HEATING-RANGE` warning fired: the mean added quanta exceed 1 between resets, so the linear heating model is out of range. For HGP it fires already at one round (1.10 quanta).

The minimum CZ gaps equal v6's (`extra_codes_v6.json`, r = 2).

**What changes for G5-Q07 and OQ-04.**
- **Steane:** Reviewer A's r = 3 Z result reproduces in the repository: exact distance 2, no weight-1 logical, 12 weight-2 pairs (12 detector sets, one pair each).
  - It holds in **X** as well.
  - It holds under the **nominal hardware DEM** as well.
  - The stored witness is a hook fault on the ancilla during a CZ plus one data fault. This agrees with reviewer B's coupling-order argument (`evidence/g3_steane_algebra.log`).
- **Surface and HGP:** no logical of weight 1 or 2 in **both bases and both DEMs**. Stim's search finds a weight-3 logical, so the circuit distance under uniform test noise is **exactly 3** at r = 3. This is the second, independent repository-side check that OQ-04 asked for.
- **Scope:**
  - r = 3 only;
  - the nominal DEM is loss-free and its probabilities use Stim's `approximate_disjoint_errors`;
  - Stim merges faults with an identical effect, so a "pair" is a pair of distinct effects, not of circuit locations.
- **Table IX** should keep "distance 3" as the *code* distance, and note that the bare Steane schedule has circuit distance 2.

## 5. Deferred to v0.3 or later

These were not implemented or rerun for v0.2.0 (handoff section 3). `paper2_v7/` scopes them in its claims.

- **OQ-05 / ACT-41:** a masked-flag common-trajectory control, or a pre-registered flag crossover bracket.
- **OQ-06:** a fixed-N rerun of the 48-point Fig. 6(a) adaptive flag sweep.
- **OQ-07:** a matched-fidelity CZ calibration rerun. `×1.369` is relabelled as a class-cz Pauli sensitivity multiplier (G5-Q04).
- **OQ-08:** a self-consistent (T, σ, T2\*) L1 sensitivity for 10 µK and 20 ms. These are labelled synthetic one-field overrides.
- **ACT-44 to ACT-50:**
  - the exact-native against approximate-disjoint likelihood comparison;
  - matched-draw echo covariance;
  - a certified all-input CZ pair domain;
  - high-occupation transport and recooling;
  - hardware thermometry.
- **A full regeneration of `design/*.json`:** the committed results are those of `f832056`, unchanged in the release, so every v7 table and figure is bound to one verified epoch.
- **Still open from round 4** (`v020_changes_report.md` A.5): C10, C11, C18, C22–C25; the per-stretch echo proxy's [[4,2,2]] leftover (0.5% and 0.8%).

## 6. For the writing system

| What | Where |
|---|---|
| Commits of this pass | `8b957a3235cc45d2b6736802c9e9eadb9b0bd2b9` (code), `7a6be2e` (records and this note), merged as `299aab6` (#100) |
| Environment and binary receipt | `design/env_receipt_v020.json` |
| Distance and heating of the three codes | `design/extra_codes_distance_v020.json` |
| Matmul diagnostic | `design/twirl_warning_diagnostic.json` |
| Historical receipt (unchanged) | `design/regenerate_receipt.json` |
| Release tag (local) | `v0.2.0` → the merge of the copyright PR after #101; cite it as `v0.2.0` with its commit. The committed results are byte-identical to the audited `f832056` |
| Audited commit | `f832056` (round 5 audit of v0.2.0 as first tagged) |
