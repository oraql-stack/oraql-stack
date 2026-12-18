# Leakage across gates

**Status:** done 2026-10-17, step 4 of [mcp.md](mcp.md). It closes the gap that [workflows.md](workflows.md) found: Jandura, Pecorari and Pupillo (arXiv:2405.16621) show that a leaked atom spreads errors to its neighbours in later gates, so a pulse with the best gate fidelity can give a worse logical error. Until this step L2 counted every leaked atom as lost at the end of its gate, and the decoders saw it as an erasure. Numbers for the reference codes are in [design/leakage.md](../design/leakage.md), written by `python -m scripts.leakage_study`.

## Model

Each atom ends a gate in one of three states: in the qubit (q), leaked (k) or lost (l).

- **L1.** Four entries per profile:
  - `leak_trapped_fraction`: the fraction of decays to ground sublevels outside the qubit that leave the atom trapped there. This covers radiative Rydberg decay, intermediate-state scattering and Raman scattering. It is 1 by default, because these decays land in ground sublevels.
  - `leak_reads_one`: the probability that a leaked atom reads as 1. The default assumes a leaked atom is spread evenly over the non-qubit sublevels, read by pushout: 4/6 for Rb-87 and 8/14 for Cs-133.
  - `rydberg_branch_bbr_fraction` (added 2026-10-18): the share of the Rydberg decay outside the qubit (`rydberg_branch_loss`) that is black-body transfer to other Rydberg states. Evered et al. (Ext. Data Fig. 3a) split their lifetime into radiative decay (170 µs) and black-body transfer (128 µs), count the latter as atom loss, and spread radiative decay evenly over the ground manifold. So 0.57 of the 0.894 is black-body transfer, 0.638 of the branch (cited). For Cs-133 69S, ARC gives 0.661 (computed).
  - `rydberg_ejection_us` (added 2026-10-18): the time for the tweezer to eject an atom left in the Rydberg manifold after a gate. The default 0 means at once, which is Evered et al.'s assumption. Their traps are off only during the gate and back on within about 3 µs, and the free-electron ponderomotive hill rolls an atom off in a few µs to about 15 µs. It is `assumed`, for sweeps.

  `leak_trapped_fraction`, `leak_reads_one` and `rydberg_ejection_us` are `assumed`. Documents written before these entries existed get them from the profile of the same species (`physical.ADDED`).
- **L2** (`twirl`, five levels per atom). The Lindblad run collects radiative decays to ground sublevels outside the qubit in level 3. Black-body transfer goes to level 4, $|R'\rangle$: other Rydberg states, not driven by the laser, which still blockade a partner in $|r\rangle$ (assumed at least as strongly as $|r\rangle|r\rangle$, since the nS–nP interaction is a resonant dipole-dipole one). The superoperator is computed on its invariant subspace (`live_indices`), so five levels cost less than the old four. `twirl.departures` then splits the populations at the end of the gate:
  - a fraction `leak_trapped_fraction` of level 3 is leaked, and the rest is lost
  - population left in $|r\rangle$ or $|R'\rangle$ follows `twirl.rydberg_fate`. Tweezer ejection (lost) competes with radiative decay of the manifold at the measured rate minus its black-body part. That decay lands in the qubit with the to_0 and to_1 share, otherwise in another ground sublevel (leaked with `leak_trapped_fraction`). With `rydberg_ejection_us` = 0 everything is lost. Nothing drives $|r\rangle \leftrightarrow |1\rangle$ between gates, so no coherence carries over. An atom that decays back to the qubit arrives with a random state; after the twirl that is full depolarization of that atom, folded into `pauli2`. Whether an atom left in the manifold can still blockade a later gate is checked from the compiled schedules in [leakage_spike.md](leakage_spike.md) (Q3 and section R).

  The record keeps the total loss as before (`p_loss`, `p_loss_corr`) and adds:
  - `p_leak` per target
  - for the CZ, `p_out_joint`: the joint outcomes of the pair, cells qk ql kq kk kl lq lk ll
  - `p_out_alone`: [leaked, lost] for an atom whose partner is already gone

  The joint table matters. In the time-optimal CZ, one atom often decays to a dark state and its partner, no longer blockaded, is re-excited by the rest of the pulse and left in $|r\rangle$. That is cell kl or lk, and it is of the same order as a single leak (document 03, section 7).

  **Honest records** (`build_record(honest=True)`, lab compile option `honest`; [honest_twirl.md](honest_twirl.md)). The default record is the Pauli twirl of each gate, which for some pure inputs claims a better fidelity to the ideal output than the gate has (Setiawan et al., arXiv 2311.09305, Eq. 13; a departure counts as an error). With `honest`, `oraql.pulse.honest` fits every one- and two-qubit channel to its actual Lindblad map, for whatever profile, protocol and parameters are in use. The fit finds the closest record (Haar mean of 1 - sqrt F to the actual output) that is honest for every pure input (cutting planes). Its variables are the Pauli probabilities and one factor on the twirl's departures, kept to the channel kinds and lengths PPVM lowers. It covers:
  - the CZ pair;
  - a CZ's live atom whose partner is gone (departures only, or with `p_lone_pauli`);
  - the four one-qubit pulses.

  The idle and the transport use the closed form `honest_idle` (twice the twirl's bit flip), and the readout uses the larger of its two flips. The record says `honest`, and `noise_for` reads it for the idle and the readout. `recalibrate=True` is a separate switch that changes the actual gate: the CZ's conditional phase is set to pi on the noisy pulse.

  Honesty is per gate. In circuits, errors that add coherently over gates and the survivors' bias are not bounded by it; `scripts/check_honest.py` reports the circuits next to the gate-level check over every profile and perturbed parameters. `honest` does not combine with the lab's `scale`, which would scale a fitted record away from the gates it was fitted to.
- **L3** (`noise_for(..., leakage=)`).
  - `"as_loss"` emits loss channels from `p_loss` exactly as before, and stays the compiler's default, so the reference studies remain checkable against `full_dm`.
  - `"track"` emits a `leak` channel for single-atom primitives (`p = [p_leak, leak_reads_one]`), and for the CZ a `correlated_leak_loss` channel (11 entries: `p_out_joint`, `p_out_alone`, `leak_reads_one`). Without `corr_loss` it emits independent `loss` and `leak` per atom.
- **Backend** (`ppvm_lowering._Leaks`). PPVM has one kind of missing atom, so a leaked atom is a lost atom in the tableau, and the runner remembers which ones leaked:
  - Later gates skip a leaked atom. Its CZ partner sees no blockade, which is the same as a CZ with control $|0\rangle$ (Jandura, Pecorari and Pupillo note that any dark state acts like $|0\rangle$ for blockade). A `correlated_loss` on the pair applies its p2 to the partner, which is that partner's single-atom pulse.
  - A reset returns a leaked atom to the qubit (`reset_loss_channel`, then the reset), as optical pumping does.
  - A later loss channel makes it lost for good.
  - Its measurement gives 1 with `leak_reads_one`, not LOST. A decoder therefore cannot see a leaked atom. Only lost atoms are erasures.

  Both GT runners do this: `run_gt_api`, and `run_gt_presampled`, which the lab's sampler uses. Stim text, `PS` and `LPS` cannot carry leakage. Stim text drops it with the `loss_in_stim_text` diagnostic, and `PS`/`LPS` refuse it (`leakage_on_pauli_sum`).
  - Two options for studies (leakage spike Q5). `Config(leak_visible=True)` makes a leaked atom read LOST, an ideal leakage detector. A `leak_log` list passed to either runner collects each leak as (atom, measurements before it, measurements before its end, how it ended).
- **Lab.** `oraql.lab` defaults to `compile={"leakage": "track"}` (`sinter_ppvm.DEFAULT_COMPILE`). Leakage is sampled only where loss is, with `loss=True` at level `full`. The model notes say which case a result is in. The old warning remains only for `leakage="as_loss"`.

## What it leaves out

- The leak is placed at the end of the gate. What the partner does after a decay in the middle of the gate enters only through the joint table, and its Pauli error is the one given that both atoms survive.
- An atom left in the Rydberg manifold is resolved at the end of its gate (`rydberg_fate`). It is not carried as a state that blockades later gates, which is valid when the next laser pulse within its blockade radius comes much later than the manifold's lifetime, or than its ejection (spike Q3).
- During the gate, an atom in $|R'\rangle$ is a perfect blockader at the gate's own V; its actual nS–nP interaction is not computed.
- A leaked atom keeps one readout probability. It does not depend on which sublevel it is in, and the readout flip does not act on it.
- `full_dm` keeps leakage as loss (rejected shots) and refuses `leak` channels. Exact checks therefore use `leakage="as_loss"`.

## Validation

`tests/test_leakage.py`:
- the record's joint table adds up to `p_loss_corr`; with `leak_trapped_fraction = 0` all leakage becomes loss
- `"as_loss"` reproduces the earlier channels exactly
- scaling keeps the conditional entries
- old documents still load
- the lab defaults and notes are as described above

The backend checks run against `dm_reference`, which has a fourth level per atom for a leaked atom. Every Z-product of a three-atom program with leak, joint and loss channels agrees within 4.5 standard errors for both GT runners. A hand case checks that a leaked atom reads as a bit, that a reset repumps it, and that a loss ends it. A lab run checks that tracking leakage keeps more shots under postselection than counting it as loss. A compiled 4-atom GHZ chain with leakage tracked and leak and loss scaled up agrees with `dm_reference` for both runners (leakage spike Q4; the 6-atom chain is in `design/leakage_spike.md`). A hand case checks `leak_visible` and the leak log.

Whether leakage matters, and the checks of this model, are in [leakage_spike.md](leakage_spike.md), with results in [design/leakage_spike.md](../design/leakage_spike.md) and appendix A of the architecture note.
