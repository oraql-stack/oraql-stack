# Spike: does leakage that spreads across gates matter, and is the model right?

**Status:** proposed 2026-10-17. Timebox: 5 working days of agent time, then a go/no-go report. Builds on [leakage.md](leakage.md) (the `track` model, still uncommitted on branch `leakage` when this was written).

**Why now.** Leakage that spreads across gates is the first thing a referee will ask about, and the pilot partners (QuEra, MIT) will ask too. The `track` model gives a first-order answer. This spike decides whether that answer is good enough for the paper and 1.0, or what has to change.

## 0. Before starting

1. Commit the `leakage` branch as it stands. Run `uv run pytest`, `uv run pytest -m ppvm` and `uv run lint-imports` first, and merge through a PR. The spike builds on it and must not mix with it.
2. Read [leakage.md](leakage.md), [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) (rows on loss and leakage) and `_Leaks` in [ppvm_lowering.py](../packages/oraql-ppvm/src/oraql/backend/ppvm_lowering.py).
3. Work on a new branch `leakage-spike`. Follow CLAUDE.md: library code in `packages/`, runnable code in `scripts/`, every number in a document comes from a script.

## 1. What we know

**PPVM.** PPVM has one kind of missing atom: a per-qubit loss flag with outcome `LOST`, and no coherence between the qubit and anything outside it. It has no leaked state. A leaked atom cannot return to the qubit through PPVM itself, and its readout is not a classical bit with a chosen bias. Our runner (`_Leaks`) works around this per shot. It marks a leaked atom as lost in the tableau, so later gates skip it, and remembers it classically for reset and readout. This works only on the two GT runners. Stim text drops leakage (`loss_in_stim_text`) and `PS`/`LPS` refuse it (`leakage_on_pauli_sum`), so level `fast` has no leakage at all.

**The model (`track`).** Leakage happens at the end of a gate. A leaked atom is dark: a CZ with a leaked partner acts on the partner as if the leaked atom were absent, which is the same as a CZ with control |0>. A reset repumps it. It reads as 1 with probability `leak_reads_one`, and decoders cannot see it. Population left in |r> at the end of a gate counts as lost, because the tweezer ejects it.

**First numbers** ([design/leakage.md](../design/leakage.md), [[4,2,2]], 20,000 shots per row). Tracking leakage changes P_L at 4 rounds by factors between 0.32 and 1.36, with |z| at most 2.3. Acceptance goes up, because leaked atoms are no longer discarded as lost. **This settles nothing.** [[4,2,2]] is a distance-2 code read by postselection. The effect Jandura, Pecorari and Pupillo (arXiv:2405.16621) describe is a loss of *effective distance under correction*: about ⌈d/4⌉ Rydberg-decay events can cause a logical failure. That needs a code with d ≥ 3, a correcting decoder, and enough shots to measure the fault order.

## 2. Questions, in priority order

### Q1. Does it change the fault order of a correcting code? (2 days, the core question)

[[16,1,4]] Bacon-Shor has d = 4, so ⌈d/4⌉ = 1: a single leakage event could cause a logical failure, where ordinary faults need two. That makes it the sharpest test we have.

- Run `bacon_shor` and `five_qubit` at level `full` with `loss=True`, decoded by their correcting decoders (not postselection), `leakage` = `track` and `as_loss`, for both pulses (`time_optimal_two_pulse`, `smooth_phase_sinusoid`), 2 and 4 rounds.
- Sweep the noise scale (`scale` in 0.3, 0.5, 1, 2) and fit log P_L against log scale with `fit_scaling`. Report the slope (fault order) per configuration with its SE.
- Add a noise class `leak`, separate from `loss` (`oraql.lab.programs`), so `classes` can scale leakage alone. Then run a sweep with only leakage scaled, which isolates its fault order.
- Shots: enough for z ≥ 3 on the track/as_loss difference at scale 1, or an upper bound. Use `target_rse` = 0.1.

**Signal that leakage matters:** with `track`, the slope for the leakage class is near 1 where `as_loss` gives about 2, or the difference in P_L at scale 1 is above 3σ.

### Q2. Is "a dark atom acts like control |0>" right for this pulse? (1 day)

The backend skips a CZ on a leaked atom and applies the correlated-loss p2 to its partner. Check that against L2.

- In `twirl.py`, run the CZ Lindblad model with one atom starting in the leak level (level 3, dark to the laser), and separately with one atom starting in |r> (level 2). Twirl the partner's map into a Pauli + loss channel.
- Compare it with what the backend applies today: identity plus `p_out_alone` for the dark case. Do this for both pulses and the `rb87_evered2023` and `cs133_radnaev2024` profiles.
- Deliverable: a table of the partner's channel (Pauli probabilities, loss, leak) for each case, next to the current assumption, with the difference.

### Q3. Can an atom left in |r> blockade the next gate? (0.5 day)

The model counts population left in |r> as lost, assuming the tweezer ejects it before anything else happens. If the next CZ on a neighbour comes before ejection, that atom blockades it. That is the Jandura–Pupillo mechanism in its strongest form.

- From the compiled schedules of the three codes, read the time from the end of each CZ to the next Rydberg pulse that reaches within the blockade radius of each atom. Plot the distribution.
- Compare it with the ejection or decay time of an atom in |r> in a tweezer. No profile has this parameter yet. Find a value in the cited papers or add it as `assumed`, with its source.
- If the times overlap, add the option `rydberg_leak = "blockade"`. An atom left in |r> blockades CZs within the blockade radius until it decays or is ejected, implemented as a third state in `_Leaks`. Then rerun Q1 with it.

### Q4. An exact check with leakage (1 day)

`full_dm` refuses `leak` channels, so nothing exact checks the `track` model at code level. `dm_reference` already has a fourth level per atom, but it has only been run on three-atom programs.

- Run `dm_reference` (4 levels per atom) on compiled programs of up to 6 atoms that use `track` leakage: the compiled GHZ, and a cut-down one-round parity check if [[4,2,2]] (9 atoms) does not fit. 4⁶ = 4096 levels is about 270 MB for the density matrix.
- Check every Z-product against both GT runners within 3σ, as `validate_ppvm` does.
- Add it to `tests/test_leakage.py` as a `ppvm` test.

### Q5. What would detecting leakage buy? (0.5 day)

Today a decoder cannot see a leaked atom. Ancillas are repumped at each reset, but data atoms are not.

- Measure how long a leaked data atom stays leaked, in rounds, from the `_Leaks` record. Show it as a histogram per code.
- Add a runner option, `leak_visible="round_end"`, that reports a leaked data atom as LOST at the end of each round. This is an idealized loss-detection unit (Perrin, Jandura, Pecorari and Pupillo, arXiv:2412.07841), so the erasure decoders can use it. It is an upper bound on what real detection gives.
- Rerun the Q1 headline configurations with it.

### Q6. What should PPVM support natively? (0.5 day; this produces a draft, not a filing)

QuEra is a pilot partner and wrote PPVM. Draft a short issue for them in `docs/notes/ppvm_leakage_issue.md`: what our runner has to do outside PPVM, what it costs (GT only, one tableau per shot, no `PS`/`LPS`, no Stim text), and the smallest native feature that would remove the workaround. That feature is a second missing-atom kind that later gates skip, that a reset can return to the qubit, and whose readout gives a biased classical bit.

## 3. Out of scope

- Coherent leakage dynamics, readout that depends on the sublevel, and leakage that re-enters through Rydberg decay back to the qubit.
- Leakage at level `fast`. Stim cannot carry it; the model notes already say so.
- Changing any default. The compiler stays at `as_loss` and the lab at `track` until the report decides.

## 4. Outputs

- `scripts/leakage_spike.py`, writing `design/leakage_spike.json` and `design/leakage_spike.md`. Every number in the report comes from these.
- Tests for the new options and the exact check, in `tests/test_leakage.py`.
- `docs/leakage_spike_report.md`, at most two pages, giving:
  1. the answer to each question, with numbers and SEs
  2. a recommendation, one of:
     - **A.** The `track` model is enough for the paper and 1.0: state its limits, keep the model note.
     - **B.** Add `rydberg_leak="blockade"`, the corrected partner channel from Q2, or both, before the paper.
     - **C.** The effect is large and needs native PPVM support: send the Q6 issue to QuEra and plan the work with them.
  3. what the paper's limitations section should say, in two or three sentences.

## 5. Rules for this spike

- Run `uv run pytest -m ppvm` after any change to `oraql.backend`, and `uv run pytest -m slow` before the PR.
- Use disjoint seeds per point, as the sweep runner does.
- Mark every new physical parameter `assumed` or cite it, as in the profiles.
- If a question runs over its time, stop. Write down what is known and what is left, and move on. The report is the deliverable, not complete answers.
