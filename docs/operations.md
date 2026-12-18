# Operation checks: physics unit tests at four levels

**Status:** 2026-11-11, step 2 of the technical-note plan (goals 1 and 2: single-qubit and two-qubit operations). Results:
[design/operations.md](../design/operations.md) and `design/operations/<profile>.json`, written by `python -m scripts.check_operations`.
Code: `oraql.lab.operations` (cases, levels, verdicts) and `oraql.lab.independent` (the independent QuTiP models).

## The idea

Each check is a physicist's unit test: a fixed request the stack must answer the same way every time, whose answer a person can read
and compare when a physical parameter or a pulse changes. So the checks are a fixed suite, not an open-ended API. They run with fixed
seeds and shots, and their results are committed, so a physics change shows up as a diff a person reviews. Numbers are stored to 4
significant digits, so float noise from a rebuild does not change the files; there are no wall-clock fields.

## Cases

| Goal | Cases | Simulation behind level 2 |
|---|---|---|
| 1 | rotation x at π/2, π, −π/2; y at π/2; global at π/2 | `twirl.single_record`, against `independent.pulse` |
| 1 | rz at π/2 | none, stated: L1's `local_rz_*` (Cs, a physical light-shift rotation), else a virtual frame change |
| 1 | wait 1, 100, 1000 µs, echoed (T2) and free decay (T2*) | `contracts.idle`, against `independent.wait` |
| 1 | reset | none, stated: pumping that leaves `reset_error` in \|1⟩ is exactly the record's channel |
| 1 | measure | none, stated: L1's flips in both directions and its imaging loss |
| 1 | move to a CZ partner, fixed and distance-timed | `contracts.transport` (the trap carried as a forced oscillator, quanta per move), against `independent.transport`; stated: L1's assumed heating per transfer and its loss |
| 2 | CZ, Doppler per atom (default) and common | `twirl.cz_record`, against `independent.cz` (slow part) |
| 2 | CZ after moves heated its atoms: added quanta (1, 0), (0, 2), (2, 2), (5, 5) | `twirl.cz_record(added_quanta)` against the record's linear Doppler `heating` and `independent.cz` at the quanta (slow part); L3's quanta per CZ against a recount |
| 2 | CZ averaged over the pair distance: the atoms' position spread, cold and with added quanta (1, 0), (5, 5) | `twirl.cz_record(spacing_um)` over a five-node rule against the record's three-node `position_spread` and its position slope, and `independent.cz_spread` over the cold spread (slow part) |
| 2 | CZ with a spectator, SLM atoms at the site pitch and at r_min | `full_dm`: the spectator's one-atom map and its blockade with the pair |
| 2 | two pairs at the site pitch and at the smallest allowed pitch | `full_dm.crosstalk_error`, which no channel carries |
| 2 | one parallel move pass | feasibility only, stated: no physics for passing atoms |

The list is `oraql.lab.operations.CASES`; each case names the L1 entries it reads (`inputs_of`).

## Each result

1. **Inputs:** the L1 entries the case reads, with value, unit, source and reference; which are assumed.
2. **Simulation:** what L2 computes (error, loss, leak, the coherent part the twirl drops; for the CZ the model against
   `cz_fidelity_measured`), and the independent model's result with the difference.
3. **Channel:** the twirled and honest channels as the compiled op carries them, with `origin`; whether every compiled op of that kind
   equals the record's channel; how many pure inputs the twirled channel overclaims for (`honest.assess`).
4. **Sampling:** PPVM's GT Python runner and its extended Stim text (patched tags) against `dm_reference`, the channel scaled up to
   about 10% total error, |z| and the ×1.2 control's |z|.

Each result also carries the approximations in force and a verdict per level in the audit's words: **right**, **approximate** (with
its size), **missing**, **wrong**. Reset and measure have no simulation and need none: their error is L1's value, **measured** (cited)
or **assumed**, and a model of the pumping or the imaging would only derive it from more assumed values. A layout the compiler refuses, compiled on purpose to size what its rule prevents (a spectator inside r_min), is **refused**. Verdicts are derived from the stored numbers (`operations.judge`), so they change only when the
numbers do.

## Expectations (the asserts)

- Level 2 agrees with the independent QuTiP model: to 1e-4 of the error for one-qubit pulses, 1e-6 for echoed waits, and to floating-point precision for the CZ (1e-13 here). Agreements at that level are stored as the bound 1e-9 (1e-12 for absolute differences), and numbers below 1e-12 as 0: floating-point noise differs between macOS and Linux, and a stored file must change only when the physics does.
  A free-decay wait differs by T1's share of the coherence at most: L1's T2* is a measured Ramsey decay, T1 inside it; the
  independent model puts T1 on top.
- Level 3 equals what `compile_program` attaches to the op (for rotations no Stim gate compiles to, the record's entry at the angle).
- **Inputs are honest** (the sweep). Each L1 entry is changed in turn and the record rebuilt: raised by 10%, a zero entry raised to 1%
  of its `valid_hi` (`SWEEP_ZERO`; a 10% change of zero is none), a flag (`physical.FLAGS`) toggled. Every entry the case lists must
  change its channel and no other entry may, apart from a short allowlist (`SWEEP_ALLOW`: layout entries a distance-timed move reads).
  This also catches constants hard-coded in L2 or L3, including one that shadows a zero entry or a flag (round 4, C12). An entry
  whose change the stack refuses is reported (`transport_available` 0 refuses every move). The flags act on circuits more than on
  single operations, so the circuit checks toggle them too (below).
- **Level 4:** |z| < 4.5 on both samplers, and the control's |z| > 4.5. A check that cannot fail proves nothing, so the control's |z|
  is stored, and a weakening shows in the diff.
- **Level 4, structural controls** (round 4, C13). A x1.2 rescale is caught by construction; it cannot stand for a wrong channel of
  the right size. `operations.perturb(noise, kind)` makes three such channels from the one sampled: `zi_iz_swap` (the two-qubit
  Pauli with its atoms exchanged, the wrong side of the mirrored order), `kl_independent` (the CZ's joint leak and loss table
  replaced by the product of its marginals) and `xz_swap` (X and Z exchanged in each single-qubit Pauli). The draws already made are
  scored against each wrong program's exact distribution, so they cost no shots, and each must be caught (|z| > 4.5) wherever it is
  resolvable: where exact draws would score at least `RESOLVE` = 9, so a chance miss is below 1e-5. The expectation says so where
  it is not: unchanged by symmetry of the channel (the cold CZ's Pauli is the same with its atoms exchanged; `ry` has px = pz), or of
  the observable (the CZ's lone-atom Pauli acts only when the partner is gone before the gate, which no probe prepares), or below what
  the shots resolve. The cold CZ is symmetric up to the little heat its moved atom carries, so the partner swap is checked on the
  `cz_heated` case, which samples the CZ's Pauli channel with the record's range of quanta on its first atom only (5 and 0).
- Everything a person should judge but no test can (the CZ's model-to-measured ratio, the overclaiming count, a spectator's blockade
  against its channel) is reported, not asserted. A change in it still shows in the diff.

## Running

```bash
uv run python -m scripts.check_operations                     # everything, all profiles (about an hour)
uv run python -m scripts.check_operations --parts fast        # levels 1 to 3 (minutes)
uv run python -m scripts.check_operations cs133_radnaev2024 --parts slow,sweep
```

| Part | What | Tier |
|---|---|---|
| `fast` | levels 1 to 3 | `tests/test_pipeline.py` FAST |
| `slow` | the independent CZ, the CZ's honesty test, the honest channels (a convex fit whose last digits depend on the platform) | SLOW |
| `sweep` | inputs are honest; `scripts.check_circuits --parts sweep`, the flags toggled on the circuits | SLOW |
| `ppvm` | level 4 (needs the patched PPVM build) | PPVM |

`--quick` (the SLOW tier passes it) runs the slow part's independent CZ at two of the `cz_heated` quanta and over two `cz_spread`
nodes instead of four and five, the costly part on Cs (about 200 s per pulse); every other check is unchanged. `scripts.regenerate`
never passes it, so the committed results are always the full check.

`python -m scripts.build_test_report` turns the stored results into one page for collaborators,
[design/inspector/physics_tests.html](../design/inspector/physics_tests.html): every check's verdict per level and profile, the asserts with their
thresholds (from this module's constants), and every verdict that is not right with its size. It runs in FAST after both checks
(in CI's shards, separate checkouts, it reads the committed results, which each shard's generated-files check keeps current); with
`--fragment PATH` it also writes the page body for publishing as a claude.ai artifact. The page carries `results_ref`, the sha256 of the
documents it reads, so it is byte-identical on a rerun.

A part that is not run keeps its stored values, so the fast part alone refreshes levels 1 to 3. A part that is run replaces its own entries whole (`operations.merge`): an entry it no longer produces, such as a channel class a recompiled program lost, is dropped.

**MCP.** `check_operations(profile | overrides | physical, pulse, params, cases, levels)` runs the same cases on a lab's own parameters or
pulse and returns the same documents with pass or fail: the way to ask "do my numbers still pass?". The sweep is not offered there.
`check_circuits(profile | overrides | physical, circuits, levels, shots)` does the same for the small circuits of goal 3. Both seed
each case as the scripts do, so on a reference profile they return the committed numbers (`scripts/note_acceptance.py` checks this).

## Decided by this framing

- **Sampling:** the channel scaled up to about 10% total error, with fixed seed and shots, as in the audit. It is cheap and reliably
  detects a channel that is 20% off. The CZ is sampled on a Bell pair in Z and X with every other channel removed; its controls raise
  the Pauli part and the departures by 20% separately.
- **Two pairs** (2026-11-14): both pairs' CZ channels, fired together in the compiled two-pair Bell circuit, with every other channel
  removed, at the CZ's shots (at 100,000 the Python runner's control is barely seen). This checks that two CZs in one layer lower and
  sample as the exact density matrix says. The crosstalk between the pairs is in no channel, so there is nothing of it to sample;
  the channel verdict carries its size.
- **Cs global readout** is a property of a circuit, not of one operation, so it belongs in the circuit checks; the measure case states it.
  A mid-circuit readout of some atoms is outside the physical envelope: no channel carries what imaging does to the others, so the
  compiler refuses it (`L3-GLOBAL-READOUT`, one of `oraql.native.compile.ENVELOPE`). The circuit checks compile it anyway
  (`allow={"global_readout"}`) and `design/circuits.md` names those circuits in its "Outside the physical envelope" column.

## Same pattern for goals 3 and 4

- **Circuits:** a fixed set (GHZ-3, a ZZ check with an informative observable, the spectator graph, one syndrome round of [[4,2,2]] and
  the repetition code) per profile: the ledger summary, the atom paths, exact twirled against Lindblad, and PPVM against exact
  (`scripts/check_circuits.py`). Its fast part (all but PPVM) is in `tests/test_pipeline.py` FAST, one test per profile, so CI reruns
  every circuit's atom paths and exact runs on every profile and fails if a committed number moves; `ppvm` is in PPVM.
  The PPVM part scores its draws against the structural controls too (`circuits.structural`, the rule above). At the circuits'
  own noise and 400,000 shots the axis swap is resolved; the partner swap and the independent departures move acceptance and
  logical error too little to resolve, and the expectations say so: the operation checks are where those two are caught.
  The `sweep` part (SLOW) toggles each L1 flag and compiles every circuit again (`circuits.flag_sweep`): the program must change
  exactly where the circuit reads the flag (`circuits.declared_flags`: `readout_scope_local` where a readout images fewer than all
  atoms, `transport_available` where an atom moves, `reset_recools_motion` where an atom is reset between a move and a later CZ).
- **Viewer:** the single-operation and small-circuit pages read these committed files, one switch per profile, so what a person sees is
  what the tests checked.
- **The note:** it cites the committed results, and reruns them through the MCP only where it changes a parameter.
