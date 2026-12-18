# Physics tests for leakage in PPVM and the patches

**Status:** plan, 2026-10-21. Nothing here has been run yet unless a row says *done*. It tests two things: the leakage model the stack uses, and the PPVM changes that carry it ([ppvm_upstream.md](ppvm_upstream.md)). Cleaning up the patch code is a separate, later step.

## What we are asking

A neutral atom can end a gate in one of three ways: still a qubit (**q**), dropped into a level that is not |0⟩ or |1⟩ but still in the trap (**leaked, k**), or gone from the trap (**lost, l**). A leaked atom ignores later gates, but it can be pumped back (**repump**). The simulator uses a short list of rules for this. Each test below asks one plain question: *is this rule true, and how wrong is it if not?*

Every test needs an **oracle**: an answer we trust more than the thing being tested. The oracles, strongest first:
1. **Arithmetic.** A case with one possible answer, such as an event with probability 1.
2. **The exact density matrix** (`oraql.backend.dm_reference`): four levels per atom, no sampling noise. It is independent of PPVM.
3. **The untwirled physical model** (`oraql.lab.full_dm` in its Lindblad modes): the actual atom dynamics, before the Pauli approximation.
4. **A second implementation** of the same rules (the Python tracked runner, the Rust fast path), when two should agree.

The rule for a pass: the difference from the oracle is within 4 standard errors, **and** the same test fails when we break the rule on purpose (a *negative control*). A test that cannot fail proves nothing. The earlier GHZ runs had controls; the kernel test did not for its smallest cells.

## What the earlier evidence did not cover

All of it was at 30x leak and loss, on GHZ chains and one reset case. There was no mid-circuit measurement, no feed-forward, no syndrome rounds, the pinned bit was tested only at probabilities 0 and 1, the smallest cells of the joint table (about 1e-6 of shots) were too rare to test, and the dark-atom rule was assumed, not measured.

## A. The channels, one at a time (oracle: arithmetic, exact kernel)

| ID | Plain question | Method | Pass |
|---|---|---|---|
| A1 | Does `leak_loss_joint` give each of the nine output pairs the right share, from each of the nine starting pairs? | Random tables, not only one. Include rates large enough that the rarest cell fires thousands of times (the tiny real cells are tested by running the same code at amplified rates). Chi-square over all outputs. | p-value above 1e-3 on every start; control: halve one rate, must fail |
| A2 | Does a leaked atom read 1 exactly `p_one` of the time, on every path that leaks it? | Paths: `leakage`, joint k cells, alone-leak. `p_one` in {0, 1/3, 2/3, 1}. | within 4 sigma; control: swap 1/3 and 2/3 |
| A3 | When a leaked atom was entangled, is its partner left correct? | Bell pair, leak one half. The partner must read 0 or 1 at random, uncorrelated with the pinned bit. | correlation 0 within error; this is a rule of the model, written down in the test |
| A4 | Does a lost atom stay lost through a repump, and a leaked one come back in |0⟩? | Every start status times every reset path (`reset_leakage`, fresh-qubit, `R`). | exact |
| A5 | Does the channel draw random numbers in the documented order, and do seeded runs repeat across thread counts? | Same seed, 1 and 4 threads; twin run with and without a no-op channel. | identical outputs |
| A6 | Edge inputs: probability 0 and 1, cells that sum to exactly 1, equal pair targets, pairs overlapping across a list. | Table-driven. | a clear error or the documented result, never a panic |

## B. Whole circuits against the exact answer (oracle: density matrix, extended to measurements)

| ID | Plain question | Method | Pass |
|---|---|---|---|
| B1 | Do the three implementations agree on random circuits? | Random Clifford circuits with random leak, loss, reset and joint channels. Compare DM, Python runner, fast path (stim_extended), patched tags. Every Z-product. | every product within 4.5 sigma, and each failure shrunk to a minimal circuit |
| B2 | Does an ancilla that is read, repumped and read again behave right? | **Needs new code:** a density matrix that branches on mid-circuit outcomes. Three-atom repetition code (two data, one ancilla), 1 to 4 rounds, ancilla reused. Compare the whole distribution of outcome records, not a few averages. | total-variation distance within sampling error; control: no repump |
| B3 | Does feed-forward (an X chosen by an earlier result) work with a leaked or lost control? | A leaked ancilla gives a bit; a lost one gives 2, which feed-forward reads as 0. | exact on both |
| B4 | The earlier 30x results again at 1x and 10x. | Rates scaled down, more shots. | agrees; records how the shift scales |

## C. Is the model true for a real atom? (oracle: the untwirled physical model)

These ask whether the rules describe atoms, not whether the code follows the rules. A failure here changes the physics, not the code.

| ID | Plain question | Method | Pass |
|---|---|---|---|
| C1 | When one atom is dark, does the partner really see *nothing*? The simulator skips the gate. A real Rydberg pulse may still give a lone atom a phase (to be checked, not assumed). | Run the compiled CZ pulse on the Lindblad model with atom A in a dark level and B in a superposition. Compare B's state to "untouched". | phase error below 1e-3 rad, or we add the correction to the lowering |
| C2 | Does it matter that leak and loss are state-independent in the simulator? Rydberg decay starts from |1⟩ only. | Same circuits with `asymmetric_loss` at the physical ratio in the density matrix. | shift reported; if above shot noise, add a state-dependent leak |
| C3 | Does the twirl lose anything for leakage? | **Needs new code:** `full_dm` with a leaked level (it refuses leak channels today). Compare the tracked-twirled model with the untwirled one on 3 to 6 atom circuits. | difference reported per observable |
| C4 | Is putting the leak at the *end* of the gate good enough? | Quantum-jump runs of the pulse with the leak at a random time; compare partner errors with the table's kl and lk cells. | within error of the table |
| C5 | Is a leaked atom's readout drawn once or each time? | Two reads of one leaked atom (fixed bit vs fresh draw) in a syndrome circuit. | shift reported; matters only for an atom read more than once |
| C6 | Does an atom stuck in a Rydberg state block a later gate? | Check the 4.9e-5 per CZ and atom bound on the compiled schedule. | bound holds |

## D. Robustness (oracle: arithmetic, invariants)

| ID | Plain question | Method |
|---|---|---|
| D1 | Can any valid program crash the sampler? | Fuzz the executor with random valid programs (the parser already has round-trip property tests). Invariants: a status moves only q→k, q→l, k→q (repump), k→l; a measurement is 2 only for a lost atom; no NaN. |
| D2 | Does the tableau stay valid after many collapses? | Long random programs, check the stabilizer invariants. |
| D3 | Is the speed claim real? | Re-time joint vs independent vs loss-free on GHZ-10/20 and a repetition code, with confidence intervals and the fast-path vs Python-runner ratio. |

## E. Does it change an answer anyone cares about? (oracle: B and C passing)

| ID | Question | Method |
|---|---|---|
| E1 | Logical error rate of a small code at 1x, five ways: as_loss, tracked, tracked plus no repump, tracked plus no joint table, tracked plus both missing. | [[4,2,2]] and a distance-3 repetition memory, 1 to 4 rounds, enough shots for 5% error bars. Report the five numbers and their differences. |
| E2 | Do the fast path and the Python runner agree on E1? | Same program, both runners; the Rust path is the one we want to use. |

## Results so far (2026-10-21, patched build `leak-loss` at `ba786772`)

`python -m scripts.leakage_validation all` writes `design/leakage_validation.json`. Pass means every p-value is above 1e-5 and the negative control rejects.

| ID | Result | Detail |
|---|---|---|
| A1 | **pass** | 81 table-and-start combinations (8 random tables and the real table at 100x, 4e6 shots), smallest p-value 0.14. Controls (halve a loss rate, halve the kl cell) are both rejected at p below 1e-300. |
| A2 | **pass** | 42 tests, smallest p-value 0.22, on four paths that leak an atom, four values of `p_one`, and both initial states. The control (read 1 with the wrong probability) is rejected. The two atoms of a kk cell read independently. |
| A3 | **pass** | Leaking one half of a Bell pair leaves the partner at 50/50 and uncorrelated with the pinned bit (p = 0.37 and 0.84). The un-leaked Bell pair is perfectly correlated, so the test can fail. |
| A4 | **pass** | All nine start-and-reset combinations give the predicted reads. |
| B1 | **pass, with a finding** | 60 random circuits, 120 runs, 960 comparisons, worst |z| = 4.2. With the repump switched off in the reference, 113 of 120 runs are flagged, so the test has power. |

**Finding from B1.** The first run failed (|z| up to 18) on all three Rust Stim-text paths, including the fresh-qubit path that uses no patch, while the Python runner and the exact density matrix agreed. A probe shows why: **PPVM's `PAULI_CHANNEL_2` skips the whole channel when either atom is lost or leaked**, so the live atom loses its share of the pair's Pauli error. The Python runner and the reference apply that share. This is in unpatched PPVM, not in the patches. Which rule is physically right is the open "partner's Pauli error after a leak" question (handoff, item 3). The reference now takes `pauli2_gone="marginal" | "skip"`; each path is compared with the rule it implements. At amplified rates the two rules differ by up to 8.5e-3 on a Z-product, and the test tells them apart in 33 of 72 Stim-path runs. At physical rates the gap is far smaller, but this is the next thing to measure (C-group).

| B2 | **pass** | Repetition code (data atoms 0 and 2, ancilla 1 reused for 3 rounds, CX and CZ-based, leakage tracked) at 30x and 5x leak and loss. The exact distribution of the whole 5-readout record (135 possible records) comes from a new density matrix that branches on each outcome (`dm_reference.run_branching`). Python runner (3e5 shots), fresh-qubit path and native tags (3e6 shots each), with and without the joint table: smallest p-value 0.018 over ten comparisons, total-variation distance 4e-4 to 3.6e-3 (sampling noise). Controls, each rejected at p below 1e-300: repump switched off in the reference (distance 0.011 to 0.054), and leakage counted as loss (0.032 to 0.16). |

**C5: a leaked atom read more than once (done, 2026-10-21).** The ancilla of the repetition code is read every round and never reset, so a leaked ancilla is read four times. Two models: *fresh* (the Python runner and the reference draw the bit anew at each read, with probability `p_one` of 1) and *pinned* (PPVM fixes the bit when the atom leaks, so every read gives the same bit). The pinned model needed a five-level density matrix (`DM(pinned=True)`: the leaked level splits into "pinned to 0" and "pinned to 1").

| Scale | Distance between the two exact record distributions (total variation) | Python runner vs fresh, vs pinned | Native tags vs pinned, vs fresh |
|---|---|---|---|
| 1x | 2.4e-3 | not sampled | not sampled |
| 5x | 1.2e-2 | p = 1.00, p < 1e-300 | p = 0.57, p < 1e-300 |
| 30x | 5.8e-2 | p = 0.23, p < 1e-300 | p = 0.96, p < 1e-300 |

So each implementation does exactly what its model says, and the two differ. **At physical rates 0.24% of the records differ when an ancilla is read four times without a reset**, which a sampler sees with about 2e5 shots. With a reset between reads (all current programs, B2) the two agree, because a repumped atom is read once per leak. Which model is right is a question about the atom, not the code. A leaked atom sits in one sublevel, so a non-destructive readout would give the same answer each time (pinned). A destructive readout (pushout) would give a bit once and then a lost atom, a third model that neither implements. So the bundle's optional request to make PPVM redraw at each read (to match the Python runner) should **not** be sent; the Python runner is the one to change if a no-reset code needs it, and the readout scheme should be fixed first.

**C-Pauli: which rule for the pair's Pauli error when one atom is gone? (done, 2026-10-21)** `python -m scripts.leakage_validation c_pauli` compares three rules with the untwirled Lindblad channel (`twirl.cz_partner_channel`, the partner of a dark atom), which is taken as the truth. At physical rates, for a CZ whose partner is dark:

| Rule | Pauli error on the live atom (X, Y, Z) | Total |
|---|---|---|
| Lindblad (truth) | 5.2e-5, 5.2e-5, 1.66e-3 | 1.77e-3 |
| marginal (the stack's runners) | 3.6e-5, 3.6e-5, 1.00e-3 | 1.08e-3 |
| skip (PPVM's `PAULI_CHANNEL_2`) | 0 | 0 |

Both rules under-count; marginal is about 2.6 times closer. On an X-type memory (ancilla reset and reused for 1, 2 and 4 rounds, exact density matrix, `design/leakage_validation.json`), the effect on the readout is far below anything a sampler can see:

| Observable, 4 rounds | marginal minus truth | skip minus truth | shots to see skip at 3 sigma |
|---|---|---|---|
| data parity, 1x | +1.7e-7 | +5.4e-7 | 3e13 |
| ancilla X, 1x | -6.2e-6 | -1.6e-5 | 4e10 |
| ancilla X, 30x | -1.3e-4 | -3.2e-4 | 9e7 |

For scale, counting leakage as loss instead of tracking it moves the same ancilla readout by about 9e-3 at 1x. **Decision: the Pauli rule does not matter at physical rates; keep the marginal rule in the stack, do not ask QuEra to change `PAULI_CHANNEL_2`, and record the difference as a known approximation.** Not covered: an atom left in |r>, whose partner gets a Z error of 0.19 (cell kl, probability 8e-5 per CZ, so about 1.5e-5 per CZ, and larger than the dark-partner gap), syndrome records (needs B2), and codes with more CZs per leaked atom than this three-atom circuit. E1 (the logical error rate) is the place to confirm it.

**Limits.** B1 uses final readout only; B2 adds mid-circuit readout, but no feed-forward (B3). B2 never reads a leaked atom twice (the ancilla is repumped between reads), so the fresh-versus-pinned difference is not exercised there; C5 covers it. Rates are amplified so rare events occur. The random circuits are three atoms with Clifford gates. The Python runner's worst |z| of 4.2 over 960 comparisons is within chance (about 3%), not a sign of a problem, but is worth a rerun with other seeds.

## Order and cost

1. **B1 and A1 to A4 first** (hours): they test the build we just installed and need no new physics code.
2. **B2 and C1** next (a day each): the first needs the branching density matrix, the second needs the pulse model. C1 is the one most likely to change the physics.
3. **C2, C3, E1** (days): these say whether the missing features matter.
4. **D and C4 to C6** last.

## Where results go

`scripts/leakage_validation.py <id>` writes `design/leakage_validation.json`; the table in this document is rebuilt from it, so every number comes from a script. A failed test is a finding, not a delay: it goes in the table with the circuit that shows it.

The results so far, and what they mean, are written up in [ppvm_leakage_report.md](ppvm_leakage_report.md).
