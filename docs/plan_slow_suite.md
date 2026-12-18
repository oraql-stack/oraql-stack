# Plan: a slow suite that is not so slow

2026-11-26. **Steps 1 to 3 are done (commit 39c4338) and step 4 is implemented, both on the branch `claude/slow-suite-1-3`; steps 5 to 7 are for review.** Step 4 was approved on 2026-11-27 as written below, with pytest-xdist added to the dev group. Step 4 is committed (e7cfb89), with `check_operations --quick`
for the check tier (bfd743b; running the cases in a pool was tried and gave nothing, as the Cs CZ simulations are memory-bound).
Measured 2026-11-27: the check tier in 49 minutes, the regeneration in 2 h 07 min. Its acceptance run on unchanged physics was
not empty, and both causes were stale comparisons in the committed files: `full_dm memory_422` and `hardware_rabi` read files
that another study rewrites (`design/memory_422.json`, `design/laser_noise.json`), and had been run before or beside it. The
regeneration now orders them (`Job.after`, and `hardware_rabi` after `laser_noise_sweep`). The rerun also drops fields from
`design/operations/*.json` that only kappa produced: partial reruns of `check_operations` had merged them forward.

## Where the time goes

`uv run pytest -m slow` took **3 h 41 min** on 2026-11-26: 59 tests, one at a time, on a 10-core machine. The suite prints no durations. The times below are rebuilt from when each test wrote its output files (`stat` on `design/`), so they are good to a minute or two.

| Test (what it runs) | Minutes | Share |
|---|---|---|
| `check_operations --parts slow,sweep`: the independent QuTiP model of every case, one case at a time | ~57 | 26% |
| `check_honest`: cutting-plane fits, 8 configurations × 2 records | ~43 | 19% |
| `check_twirl`: nine `cz_record` calls and their checks | ~31 | 14% |
| `memory css_4_2_2 1000000`, `bacon_shor 200000`, `five_qubit 200000`: the three production studies, from scratch | ~23 | 10% |
| `check_operations --parts ppvm`, three profiles one after another | ~20 | 9% |
| `halo_check 100000` | ~9 | 4% |
| `test_reproducible` and `test_research_template` (a clean environment) | ~9 | 4% |
| the 32 non-pipeline tests (`test_lab`, `test_leakage`, `test_honest`, …) | ~8 | 4% |
| `rus`, `check_pauli_order` and the rest of the PPVM scripts | ~15 | 7% |
| `check_circuits --parts ppvm` | ~6 | 3% |

**What the table shows:**
- **Three scripts are 59% of the time:** `check_operations`' slow level, `check_honest` and `check_twirl`.
- **Results are not reused.** Nothing is cached between runs, and the memory studies don't get the cache they already support (`--cache`).
- **Work isn't spread over the cores.** The pytest process sits at 0% CPU while one child runs. `check_operations` runs its cases and its profiles one after another, and only its input sweep uses workers.

**Two structural causes:**
- **One run does two jobs.** `tests/test_pipeline.py`'s slow and PPVM tests rerun production studies at production size *and* overwrite the committed results. So the suite is both a test and the regeneration of `design/`. After every run, someone has to sort the real recomputations from the float noise and `git restore` the rest. Today that meant `halo_check`, `overnight/B8` and the validation table.
- **The suites overlap.** `-m slow` contains every `-m ppvm` test, since the PPVM tests carry both marks. Running both, as CLAUDE.md suggests after a backend change, spends the 72 PPVM minutes twice. That happened today.

## Plan

In order of payoff per effort. Steps 1 to 3 are small and independent of each other. Step 4 is the structural one. Steps 5 to 7 speed up the three scripts that dominate.

### 1. Measure every run (small; done)

- Run the slow suite with `--durations=0`, as CI does for the fast shards.
- Keep the per-test times in a sidecar, `tests/slow_durations.json`, which holds no results. It is gitignored: the times are the machine's, and every run rewrites them.
- Have the slow tests print the script's own timing lines.

The table above then comes from a file, not from file times, and each later step can be checked against it.

### 2. Stop running the PPVM tests twice (small; done)

- **Docs.** CLAUDE.md and handoff section 5 should say that `-m slow` includes `-m ppvm`. Run `-m ppvm` alone after a backend change, and `-m slow` alone for everything.
- **Optional.** Add a marker expression `slow and not ppvm` for the rest.

**Saving:** 72 minutes whenever both were run.

### 3. Give the slow scripts the workers and caches they already have (small; done)

**Workers, from `os.cpu_count()`:**
- `check_operations` already takes `--workers`, but only its sweep uses it.
- `memory` takes `--workers` and `--cache`; the tests pass neither.
- `check_random_circuits` takes `--workers`.

**The memory studies' cache.** Point it at a gitignored `.cache/oraql/memory/<study>` keyed as the script keys points. A rerun with unchanged physics is then only the check that every point is a hit. The study rewrites its JSON from the cached points, which `test_reproducible` already shows to be byte-identical.

**Expected:** the memory studies go from ~23 to under 10 minutes cold, and about 1 minute warm.

### 4. Separate checking from regenerating (medium; the structural fix; done)

Today a slow test is "run the production script, require exit code 0", and the script writes into `design/`. Split it into two jobs.

**a. A check tier (`-m slow`)** runs every script on a small configuration and writes into a temporary directory. It answers "does the code still work and pass its own checks".
- **Output directory.** `oraql.paths` gains an override for where scripts *write*, an environment variable `ORAQL_OUT`. Scripts that read their own earlier output (`check_operations` merges into its stored file) read it from the same place.
- **Size.** Each script gains a `--quick` size. For the memory studies that's the existing shot argument at about 1% and a subset of points. For `check_operations` it's one profile and the slow level on a few cases. For `check_honest` it's one configuration. For `check_twirl`, lower quadrature orders where a check allows it.
- **What still covers byte-for-byte reproducibility:** `test_reproducible`, on small studies, as now.

**b. A regeneration job (`scripts/regenerate.py`)** reruns the production studies into `design/` when the physics changes. Today's rerun was done by hand with a three-lane shell script; this makes it a documented command.
- It knows each study's committed size. Today the [[4,2,2]] study was first rerun at the script's default 200,000 shots instead of its committed 1,000,000; reading the size from the committed file would have prevented that.
- It knows which files a change does not touch (`halo_check`, the overnight studies), so it never rewrites them by accident.
- It runs independent studies in parallel lanes that write disjoint files.
- It reruns the document builders and the viewer export at the end, in order.

**Then:**
- **Parallel tests.** Since the check tier writes only to temporary directories, it can run under `pytest-xdist` in one checkout. CLAUDE.md now forbids that because tests rewrite the same tracked files.
- **No more restoring.** "Run the suite, then `git restore` what it should not have changed" goes away. The fast suite's check that generated documents are current stays.

**Expected:** the check tier at about 15–25 minutes on 10 cores. Regeneration after a physics change at about 1–1.5 hours, against about 5 hours by hand today. Both are measured by step 1.

### 5. `check_operations`' slow level: parallel cases and a cache (medium)

- **Parallel cases.** Each case's independent model (QuTiP) is a separate process job: 25 cases × 3 profiles in a `ProcessPoolExecutor`. Today they run serially inside one profile, and the profiles run serially too.
- **A cache.** Each case's slow-level result is cached by the hash of its inputs: the case, the profile's `physical_ref` and a `CACHE_SCHEMA` constant, as `full_dm` does. A profile whose physics did not change costs nothing.

**Expected:** 57 → under 10 minutes cold, near 0 warm.

### 6. `check_honest`: parallel configurations and a cache (medium)

- **Parallel configurations.** The 8 configurations × 2 records are independent fits; run them in a process pool.
- **A cache.** Cache each fit by the record's hash and the fit's settings.

**Expected:** 43 → under 10 minutes cold.

### 7. A shared, content-addressed cache for `twirl.cz_record` (medium)

`cz_record` is the expensive call behind `check_twirl`, `check_profiles`, `laser_noise_sweep`, `check_honest`, `build_calibration`, `build_gate_response`, `hot_atom_sizing` and the operation checks, and the same arguments recur across them. A disk cache would help all of them at once:
- keyed by the sha of its arguments (parameters, protocol, quadrature orders) and a version constant bumped when the twirl's physics changes;
- held in a gitignored `.cache/oraql/cz`;
- with an escape hatch, `ORAQL_NO_CACHE=1`.

**Risk:** a stale cache after a physics edit that forgets the version bump. Two guards:
1. a test that the key changes when `oraql.pulse.twirl`'s source changes, by hashing the source into the key;
2. the regeneration job of step 4b runs with the cache off.

**Expected:** `check_twirl` 31 → about 10 minutes cold, and the record's dependants mostly warm.

## What not to do

- **Don't drop the production-size runs from every workflow.** They are what caught today's real problems:
  - the spectator honesty check, which passed at 10 µK only through quadrature rounding;
  - the stale `calibration_demo` and `leakage_spike` Q3.

  Step 4 keeps them as the regeneration job, run on every physics change.
- **Don't cache inside the check tier's byte-identity test** (`test_reproducible`). It must compute.

## Order and checks

- **Order:** 1 and 2 first (a day), then 3. Then 4, which needs a decision (below). Then 5 to 7 in order of the measured time.
- **After each step:** the full slow suite and its new duration file. Each step must leave every committed result byte-identical when regenerated (`git diff design/` empty after `scripts/regenerate.py` on unchanged physics).

## Decision needed

Step 4 changes what "`-m slow` passed" means. The check tier proves the code works on small sizes, and the production numbers are proven by the regeneration job. CLAUDE.md's rule, "run the full suite, `-m slow` included, after any dependency change", would then mean the check tier. A physics change would need the regeneration job as well.
