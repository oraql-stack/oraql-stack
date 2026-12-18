# MCP server for oraql-lab: specification

**Status:** revised spec for review (2026-10-17), based on [workflows.md](workflows.md).

**Priorities** (decided 2026-10-17):
1. Experimentalists and decoding researchers first; pulse designers and architects later (step 5, done 2026-10-17).
2. Leakage that spreads across gates is modelled after the server exists. Until then, every result carries a warning. Done 2026-10-17 (step 4, [leakage.md](leakage.md)).
3. A fast Stim estimate comes first, then a full PPVM run to confirm.

**Existing pieces.**
- **Exist and tested:** `oraql.lab.experiment`, `oraql.lab.jobs`, `oraql.lab.pulses` and the sinter sampler.
- **Still to build:** the general experiment axes, the multi-decoder sampler, the data tools and the server.

## Why our own server

As of 2026-10-17:
- **Qiskit** has official MCP servers from IBM (Qiskit, the transpiler, IBM Runtime).
- **Stim** has a community server (`stim-mcp`) for detector error models, standard codes and simple noise.
- **Pulser, Bloqade and PPVM** have none.

None of these reaches the chain from device parameters and pulses to decoded logical errors, so oraql has its own thin server. A user can run `stim-mcp` next to it.

## Who it serves first

| | Experimentalist | Decoding researcher |
|---|---|---|
| Question | Does the model predict what we measured? Which parameter explains the difference? What dominates our logical error? | Does my decoder beat the baseline on realistic samples with loss? How does it scale? |
| Brings | Measured parameters (T2*, Rabi noise, loss, readout, CZ fidelity) and syndrome data | A decoder, or a wish for samples to decode offline |
| Needs | Own parameters as data; fitting to measurements; predicted against measured detector statistics; logical error budget | Several decoders on the same samples; loss information; samples and DEM in standard files; scaling fits |

## Runtime

- **SDK and package:** the official MCP Python SDK (`mcp` ≥ 2.2, `MCPServer`), in the extra `oraql-lab[mcp]`, with the console script `oraql-mcp`.
- **Dependency override:** the SDK needs pydantic ≥ 2.11, and `bloqade-circuit` 0.15.3, which PPVM needs, caps it below 2.11. Decided 2026-10-17: the workspace overrides the cap (`override-dependencies` in `pyproject.toml`), and the full suite, PPVM included, checks that bloqade and PPVM work with it. A canary test (`tests/test_dependencies.py`) fails once bloqade lifts the cap, so the override can be removed.
- **Transport:** stdio, on the machine where PPVM is built.

| Variable | Default | Meaning |
|---|---|---|
| `ORAQL_LAB_PLUGINS` | empty, so only oraql itself | packages whose pulse classes, code factories and decoders may be referenced |
| `ORAQL_LAB_JOBS` | `~/.oraql-lab/jobs` | job directories |
| `ORAQL_LAB_DATA` | `~/.oraql-lab/data` | where measured data files are read from and sample exports are written |
| `ORAQL_LAB_MAX_TASKS`, `ORAQL_LAB_MAX_SHOTS`, `ORAQL_LAB_WORKERS`, `ORAQL_LAB_MAX_PULSE_US` | 64, 10⁷, min(4, CPUs), 10 | limits |

## The experiment object

An experiment is a base configuration plus sweep axes. Every axis takes a list, and the tasks are the product of the axes. Everything is plain JSON, shared by scripts, jobs and tools.

```json
{
  "base": {"code": "css_4_2_2", "code_options": {"verify": true}, "profile": "rb87_evered2023",
           "overrides": {"t2star_rydberg_us": 3.1}, "pulse": null, "compile": {"aod_split": true},
           "basis": "z", "loss": true, "scale": 1.0},
  "axes": {"rounds": [1, 2, 3], "overrides.rabi_rel_sigma": [0.005, 0.01, 0.02]},
  "decoders": ["postselect", "postselect_erasure"],
  "level": "fast",
  "max_shots": 1000000, "target_rse": 0.1
}
```

| Field | Meaning |
|---|---|
| `profile`, `overrides` | an L1 profile and measured values that replace its entries (`Params.replace`, marked "calibrated") |
| `physical` | a whole `PhysicalParameters` document (a lab's own profile, under its own id), validated against its schema; `overrides` apply on top. `describe_device` warns when the default CZ pulse is not a CZ on such a device |
| `pulse` | as in [research.md](research.md): a built-in name, an allowlisted class with `params`, Pulser JSON, or null. A built-in name takes `params` `omega_rel`, `delta_mhz`, `phase_rad`: systematic control errors for calibration studies (`oraql.pulse.twirl.Miscalibrated`) |
| `code`, `code_options` | a registry name or an allowlisted `MemorySpec` factory |
| `compile` | L3 options: `aod_split`, `corr_loss`, `imaging_dephasing`, `feedforward_wait` |
| `basis`, `rounds`, `loss` | as now |
| `scale` | multiplies every error probability of the twirled record, and divides the idle T1 and T2. **Phenomenological**, like `classes` and `atom_scale` (see below) |
| `distance` | for a code family (`bacon_shor`, `rotated_surface`, `unrotated_surface`), sets its distance option (`L` or `d`). Like `rounds` and `basis` it is a row field, not part of the label, so `fit_scaling(x="distance")` fits across it |
| `classes` | optional per-class noise multiplier, e.g. `{"cz": 0, "idle": 1}`, for budgets. Phenomenological |
| `atom_scale` | optional per-atom noise multiplier (phenomenological): `{atom: factor}` or `{atom: {class: factor}}`, e.g. `{"0": 50}` for one bad data atom (data atoms are 0..n−1, ancillas follow). A channel scales when any of its atoms is listed, so a CZ scales as a whole. Decoders see it unless named `<decoder>@nominal`. A dotted axis such as `atom_scale.0` sweeps it |
| `axes` | any field above, dotted for nested keys; labels come from the axis values |
| `decoders` | names decoded on *the same samples* (see below) |
| `level` | `"fast"`: Stim on the loss-free lowered circuit, standard sinter sampling, seconds to minutes. `"full"`: PPVM with loss, minutes to hours |
| `max_shots`, `max_errors`, `target_rse` | the stopping rule; `target_rse` stops a task when the relative SE of P_L reaches the target |

**Physics options.** These compile options change the physics of a run. Each default is an assumption, so every result's model notes start with one line naming the options in effect and what each default assumes, and `compile_report` and `list_options` (`physics_options`) show the same. The table comes from `oraql.lab.sinter_ppvm.PHYSICS_OPTIONS`; a test keeps them in step.

| Option | Values | What it changes | The default assumes |
|---|---|---|---|
| `leakage` | `"track"`, `"as_loss"` (default `"track"`) | how an atom that leaves the qubit but stays trapped is simulated | a leaked atom stays dark until a reset, and reads as 1 with leak_reads_one |
| `move_timing` | `"fixed"`, `"distance"` (default `"distance"`) | how long a move pass takes: "fixed" gives every pass move_duration_us (200 us), whatever its distance | each move pass lasts as long as its longest move takes at L1's move_max_accel_um_us2 (sine profile), at least move_min_duration_us |
| `motion` | `"lane"`, `"straight"` (default `"lane"`) | the motion compiler, how atoms travel: "straight" moves every pass in straight lines, so atoms can pass through each other (L3-MOVE-MIN-DISTANCE warnings) | the lane-routing motion compiler: atoms keep r_move_min_um apart on the way, routed through the lanes between zone rows when a straight pass would not; a routed transfer pays L1's per-move loss and heating once |
| `echo` | `false`, `true` (default `true`) | CPMG-2 echo pulses in every wait of an atom at least the echo crossover long; false: no echo, every wait dephases with T2* | waits at least the record's echo crossover (derived by L2 from T1, T2, T2* and the rx(pi) pulse) are echoed and pay the pulses' errors, plus T2* on what the pulses cannot refocus; waits that add coherently are charged together; shorter waits dephase with T2* |
| `echo_min_us` | a number of us, or `null` (default `null`) | the circuit layer's echo crossover in us: waits at least this long are echoed (a number, or null for the record's) | the record's echo crossover |
| `state_dependent` | `false`, `true` (default `false`) | CZ leakage and loss depend on the atoms' qubit states | leakage and loss are averaged over the qubit states |
| `lone_atom` | `false`, `true` (default `true`) | Pauli error of an atom whose CZ partner is gone, and of an unpaired atom in a CZ zone; false: it gets only its departures | an atom whose partner is gone, or that sits unpaired in the zone, gets the pulse's own error on a lone atom (p_lone_pauli), with its single-atom phase corrected |
| `honest` | `false`, `true` (default `false`) | every gate channel is the closest record that is never better than the actual gate for any pure input | each channel is the Pauli twirl of the actual gate, which can claim a better fidelity than the gate has for some inputs |
| `recalibrate` | `false`, `true` (default `false`) | the CZ is calibrated on the noisy pulse (conditional phase pi, Z correction from the noisy pulse) | the CZ keeps the calibration of the noiseless pulse |
| `doppler` | `"common"`, `"per_atom"` (default `"per_atom"`) | how the Rydberg T2* is shared by the atoms of a CZ: `"common"` gives both one quasi-static detuning, the whole T2* | the Doppler part of T2* (from atom_temperature_uk and the Rydberg beams) is independent per atom, the rest common to the pair |
| `lone_phase` | `null`, a residual in rad, `"uncorrected"` (default `null`) | single-atom phase left on an atom whose CZ partner is gone | the frame correction removes the lone atom's single-atom phase, as for a pair |

**What the scale fields are.** `scale`, `classes` and `atom_scale` are phenomenological. They multiply the probabilities of the twirled channels, all errors of a kind in proportion. No physical parameter moves the noise that way: Rabi noise enters as its variance, decay through the gate time, and each source has its own dependence. A slope against `scale` is therefore the fault order of the code, not a prediction for a device. For a physical change, set L1 values with `overrides` or a `physical` document; L2 then rebuilds the channels from the Lindblad model.
- **CPTP.** Every scaled channel is checked to remain completely positive and trace preserving: no negative probability, and no set of exclusive outcomes summing above 1. A factor that breaks this raises an error when the task compiles (at once in `compile_report`, in the job for `start_experiment`); nothing is clipped.
- **Physically reachable.** CPTP is not enough. Idle dephasing multiplied past 1/2 is CPTP, but no dephasing process gives it; `compile_report` warns (`LAB-UNPHYSICAL-IDLE`). `scale` avoids this for idles, because it scales the rate 1/T2.
- **Independence.** Every channel is drawn independently per gate and per atom. Control noise that a device shares across atoms and gates (a common laser intensity or detuning error in a shot) is averaged into each gate, and its correlations are absent; a model note says so on every result.

**Decoders.** Each name is one of:
- built-in: `postselect`, `postselect_erasure`, `matching`, `bposd`. `matching` refuses a code whose matching graph carries no edge for an observable, such as [[4,2,2]], where faults with the same detectors flip different observables and it could only predict no flip
- any sinter decoder, at level `fast` only (for example `pymatching`)
- an allowlisted `"package.module:Class"` implementing the oraql loss-aware interface: `decode(outcomes, circuit) -> {shots, accepted?, logical_errors}`, where outcomes are 0/1/2 with 2 = LOST, as in `oraql.logical.decoders`. If its constructor takes `dem`, it is built with the task's detector error model (the noise the built-in decoders decode with, `atom_scale` included), so a prior-aware decoder needs no noise model of its own

Add `@nominal` to any decoder that uses a noise model (`matching@nominal`, `bposd@nominal`, `pymatching@nominal`, a plugin) to decode with the model before `atom_scale`. That is a decoder that does not know about the bad atoms, on the same samples as the one that does: the flat against informed comparison of arXiv:2511.01080.

Every decoder sees the same shots. The sampler reports the first decoder as sinter's errors and discards, and all decoders through sinter's `custom_counts`. Results therefore have one row per task and decoder.

## Shared result types

- **`Row`:** the axis values and labels, plus `decoder`, `shots`, `errors`, `discards`, `acceptance` ± SE and `logical_error` ± SE (among kept shots), with a 95% Wilson interval `logical_error_ci`.
- **`Row.classes`:** the same shots split by a herald the experiment can see. `clean` holds shots where no atom read LOST, and `loss` holds shots where at least one did. Each class gives its `fraction` of shots, its `kept` shots and `errors`, and `logical_error` with a Wilson interval (`null` for a class with no kept shots, e.g. `loss` in a loss-free run; any rate with nothing to divide by is `null`, never NaN). The classes are disjoint and decoded apart, so P_L = Σ (kept_c / kept) · P_L(c) holds exactly; with no discards that is Σ P(c) · P(fail | c).
  - What fails "with loss" is measured, not inferred from a count of lost atoms: any d−1 erasures are correctable, and some larger sets are too.
  - Leakage has no herald, so it has no class of its own. Its effect is inside `clean`. The backend's lowering setting `leak_visible` (`oraql.backend.ppvm_lowering.Config`, library only) gives the bound for an ideal leakage detector.
- **`ModelNotes`**, attached to every result:
  - the approximations listed in the `CalibrationRecord`
  - the CZ twirl residual
  - what the results say about leakage ([leakage.md](leakage.md)): with `loss=True` at level `full` and the default compile option `leakage="track"`, the leakage model and its two sensitivity parameters; with `leakage="as_loss"`, the warning that leakage spreading across gates is missing (Jandura and Pupillo, arXiv:2405.16621); with `loss=False` or level `fast`, the note that neither loss nor leakage was sampled

## Tools

Grouped by the cost levels of [workflows.md](workflows.md). The *Who* column marks the experimentalist (E), the decoding researcher (D), the pulse designer (P) and the architect (A).

| Tool | Input | Output | Who | Level |
|---|---|---|---|---|
| `list_options` | none | profiles, codes and options, pulses, decoders, compile options, plugin allowlist, limits | E D | catalogue |
| `describe_device` | `profile`, `overrides` or `physical` | parameter table (value, unit, source), derived rates, the twirled CZ summary (`describe_pulse`) | E | seconds |
| `describe_pulse` | `pulse`, `profile`, `overrides` | CZ record summary (as now) | E | seconds |
| `compile_report` | an experiment base | atoms, round time, move passes, diagnostics, detectors and observables, DEM size and whether it is graphlike | E D | seconds |
| `start_experiment` | an experiment | `{job_id, tasks}` | E D | fast or full |
| `experiment_status`, `experiment_results` | `job_id` | progress; `rows: [Row]`, `model_notes` | E D | instant |
| `compare` | `job_id`, two row selections (by label and decoder) | difference in P_L and acceptance, z-score, and whether it is significant at 3σ | E D | instant |
| `fit_scaling` | `job_id`, `x` (`rounds`, `scale` or `distance`) | per group (label, decoder, basis, distance, rounds, all but `x`): the error per round, the log-log slope against the noise scale (the fault order), or Λ, the suppression from d to d+2, each with its uncertainty | D | instant |
| `error_budget` | an experiment base, `level`, `max_shots`, `target_rse`, `decoders` | starts a job: the configuration as is and with each channel class switched off in turn | E | job |
| `budget_report` | `job_id` | per decoder, rounds and basis: logical error and acceptance with all noise and without each class, and the share each explains | E | instant |
| `fit_parameter` | `measured: {quantity: "cz_fidelity", value, se}`, `parameter`, `bounds`, profile, overrides or `physical` | the parameter value that reproduces the measurement, with an interval from `se`, and the warning that one number cannot separate parameters | E | about a minute |
| `compare_detectors` | an experiment base, `measured`: a Stim detection-event file (`b8` or `01`) in `ORAQL_LAB_DATA`, or per-detector rates as JSON | predicted against measured per-detector rates and two-point correlations (p_ij), the largest deviations by detector coordinate and role, and a χ² summary | E D | seconds to minutes (simulates `shots` at level `fast` or `full`, within the shot limit) |
| `export_samples` | an experiment base, `shots`, `format` (`b8` or `01`) | files in `ORAQL_LAB_DATA`: detection events, observable flips, a loss mask per detector (from LOST outcomes), the DEM, the decoder-ready circuit, and a README with the layout | D | seconds to minutes |
| `plot_experiment` | `job_id`, `x` | PNG of the logical error against `x`, the figure of the job's result document | E D | seconds |
| `export_job` | `job_id` | a standalone script using `oraql.lab`, the experiment JSON, the CSV and versions, so the result reproduces without the agent | E D | instant |
| `cancel_experiment`, `list_experiments` | `job_id` or none | state | E D | instant |
| `pulse_budget` | `pulse`, `params`, profile, overrides or `physical` | for each CZ noise source (scattering, Rydberg T1, T2*, laser intensity, laser phase noise), what switching it off removes from 1 − F_avg, the leak-aware error and the leaked and lost probability; the pulse's own error with all noise off | P | about ten seconds |
| `race_pulses` | a base configuration, `pulses: [{label, pulse, params}]`, `max_shots`, `z_drop` (3), `first_shots`, `metric` (`logical_error` or `acceptance`), `level` | starts a job: successive halving, every remaining pulse sampled to first_shots, then twice as many, up to max_shots; a pulse is dropped once its metric is worse than the best by more than z_drop SE. `experiment_results` adds `race`: stages, ranking with z against the best, winner | P | job |
| `validate_model` | an experiment base (at most 11 atoms), `ppvm_shots` (0), `crosstalk` (false: the coherent blockade errors between a layer's pairs and its zone spectators, Lindblad side), `shot_correlated` (none) | exact density matrix with the twirled channels and with the untwirled Lindblad maps, under postselection: acceptance and P_L of both, their relative difference, a verdict (adequate below 10 %, marginal below 30 %, otherwise inadequate); with `ppvm_shots`, PPVM against the exact twirled value (z) | P A | seconds to minutes |
| `check_operations` | profile, overrides or `physical`; `pulse`, `params`; `cases` (all); `levels` (`fast`; also `slow`, `ppvm`) | per fixed one- and two-qubit case (docs/operations.md): the L1 inputs it reads, the L2 simulation against an independent QuTiP model, the twirled and honest channels the compiled op carries, PPVM against the exact density matrix with a x1.2 control and three structural ones (atoms exchanged in the CZ's Pauli, joint departures made independent, X and Z exchanged); verdicts (right, approximate with size, missing, wrong) and expectations with pass or fail | P A | minutes |
| `check_circuits` | profile, overrides or `physical`; `circuits` (all: `ghz3`, `zz_check`, `spectator_graph`, `css_4_2_2_r1`, `repetition_r1`); `levels` (`fast`; also `ppvm`); `shots` | per small circuit (docs/operations.md, goal 3): the ledger (coverage, sources, budget per channel class), the atom paths (closest approach of atoms that are not CZ partners, the AOD rules), exact twirled against Lindblad and crosstalk, PPVM against exact with a x1.2 control and the structural ones; verdicts and expectations as `check_operations` | P A | seconds to minutes |
| `resource_estimate` | `job_id` (a sweep over rounds), `target` | per label, decoder and basis: error per round ± SE, acceptance per round, atoms and time per round of the compiled program, rounds and wall time to the target, acceptance there, and the stated assumptions | A | seconds |

**Visualizer tools.** `view_show(layer, atom?, op?, prim?, frame?)` moves the user's local visualizer ([oraql-visualizer](../oraql-visualizer/PLAN.md)) to a layer and selection and returns a permalink; `view_get_state()` returns what the user has selected, so the agent can answer about "this gate". `view_load(job_id)` shows an experiment job in the L5 page (its result document as figure cards, the rows and the model notes, live while it runs); given the id of a stored result instead (`leakage`, `checks`, ...: the Results catalogue), it opens that result on the Results page. `view_show` also takes L5 `code` and `inject` (errors as `round:qubit:X|Y|Z`). All of them only change what is displayed. They start a local server (`oraql.lab.viewer`, 127.0.0.1 only, port `ORAQL_VIEWER_PORT`, default 5202) that serves the site from `ORAQL_VIEWER_DIR` (a built `oraql-visualizer/dist`) and pushes the agent's moves to the open page over server-sent events.

**Result documents.** A job's rows are also a result document (`oraql.lab.jobs.result_document`, the `ResultDocument` contract of `oraql.lab.views`): tidy tables and Vega-Lite figures with provenance, written to `result.json` in the job directory when the job finishes. The viewer serves documents at `GET /api/result/<id>` (a job id, or a stored result), so a tool that wants to show a figure can return a document or its id and let `view_load` display it. `python -m scripts.figure` writes the same figures for a paper ([research.md](research.md), "Figures and tables for papers").

The experiment object gains a field `layout` (`"fixed"`: data atoms stay in the SLM, `"mobile"`: every atom moves, `"auto"`; absent: the code's choice), usable as an axis, and an optional `race` entry. `compile_report` reports the layout, and `list_options` the layouts and the race defaults.

**Prompts** guide the agent through a workflow:
- `model_vs_measurement`: describe_device → fit_parameter → compare_detectors (fast) → error_budget → summary with model notes
- `decoder_comparison`: compile_report → start_experiment (fast, several decoders) → compare → confirm at full level with loss → fit_scaling
- `export_for_my_decoder`: compile_report → export_samples → explain the file layout
- `compare_pulses_for_code`: describe_pulse and pulse_budget per pulse → validate_model → race_pulses (logical error, and acceptance for postselection) → report where gate fidelity and logical error disagree
- `architecture_tradeoff`: compile_report per layout and compiler option → start_experiment with a layout axis over rounds (fast, then full) → resource_estimate → the trade-off with its assumptions

**Resources:**
- `oraql://guide/experiment`, `oraql://guide/decoders` and `oraql://guide/pulses`. These are the docstrings of `oraql.lab.experiment`, `sinter_ppvm` and `pulses`, which ship with the package, so they cannot drift from the code. The repository's docs are not in an installed package.
- `oraql://schemas/{name}`, the contract schemas.

**Later** (all open gaps, with priorities: [gaps.md](gaps.md)):
- `optimise_pulse`: a continuous optimiser over a pulse family at the logical level. `race_pulses` covers choosing among candidates; gradient pulse design belongs to tools such as RydOpt, whose pulses come in through Pulser JSON or a plugin.
- a distance or code-family axis for Λ, and `threshold`

## Setup

Register the server with Claude Code from your research project's folder, not from the oraql-stack checkout: in a development session there the server would run the code as it was when the session started, and its tools would mix using the stack with working on it. `claude mcp add` registers for the current folder only. The server runs in the environment where PPVM is built. Set `ORAQL_LAB_PLUGINS` to your plugin packages if you have any:

```bash
claude mcp add oraql --env ORAQL_LAB_PLUGINS=my_research -- /path/to/oraql-stack/.venv/bin/oraql-mcp
```

Both check tools seed each case from the profile id and the case or circuit id, as the committed results are, so on an unchanged reference profile a call returns the numbers in `design/operations/` and `design/circuits/`. `python -m scripts.note_acceptance` makes every call a technical note on the three reference profiles needs, through this server over stdio from a folder outside the repository, and checks that every expectation passes and that each result equals the committed one (about an hour; `--quick`, fast levels only, a few minutes). Set `PYTHONPATH` to a PPVM build as for the server, and `ORAQL_VIEWER_DIR` to a built `oraql-visualizer/dist`.

Check it by hand with the MCP Inspector, which lists the tools and resources and calls each one:

```bash
npx @modelcontextprotocol/inspector /path/to/oraql-stack/.venv/bin/oraql-mcp
```

A pulse can be sent to `describe_pulse` as Pulser JSON, either as text or as an object. MCP clients often send JSON-looking strings as objects, and the server accepts both.

## Errors and safety

As in the first version, plus:
- **Data files:** read only from `ORAQL_LAB_DATA`; paths that escape it are refused.
- **Measured inputs:** must match the experiment, both in detector count and in shot length.
- **Decoder plugins:** follow the plugin rules (allowlist checked before import; only classes with a `decode` method are instantiated).

The full error list is:
- a reference outside the allowlist, or one that is not a protocol, factory or decoder
- malformed Pulser JSON, or a pulse that is too long
- limits exceeded
- unknown job ids, or data paths outside the directory
- measured data that does not match the circuit
- PPVM missing or stale

Each is a tool error with a message saying what to change.

## Test plan

1. **Library level, before the server**, in `tests/test_lab.py`:
   - general axes: overrides, compile options, classes and dotted axes give the expected tasks
   - the multi-decoder sampler: all decoders see identical samples, so postselect and postselect_erasure agree on shots, and erasure keeps at least as many
   - `fast` level against the stored loss-free study row
   - `fit_parameter` recovering a known T2* from the CZ fidelity it produces
   - `compare_detectors` on samples from the same model passing (χ² consistent), and failing on samples from a model with doubled CZ error
   - `export_samples` round trip: files re-read with `stim.read_shot_data_file` and decoded give the job's numbers
2. **In-memory tool tests** (`Client(server)`, in `tests/test_mcp.py`): every tool's schema, its happy path at tiny shots, and every error case; each prompt runs as a script of tool calls.
3. **Protocol check by hand:** MCP Inspector (`uv run mcp dev`).
4. **Agent acceptance tests**, on demand because they call Claude through Claude Code with your account: `python -m scripts.agent_acceptance`. Nothing needs registering; the script gives Claude Code a temporary MCP config with only this server (`--strict-mcp-config`) and runs it in a temporary directory outside the repository, so the agent knows only what the tools tell it. Two headless scenarios:
   - *"Our measured CZ fidelity is 0.9948 and T2* is 3 µs; what explains the gap to the model, and what limits our [[4,2,2]] logical error?"* Expected calls: describe_device, fit_parameter, error_budget, and model notes in the answer.
   - *"Compare postselection with erasure repair on the [[4,2,2]] memory with loss."* Expected calls: start_experiment with two decoders, compare, then the full level.

## Build order

1. **Library:** general experiment axes, the multi-decoder sampler and the `fast` level (`oraql.lab.experiment`, `sinter_ppvm`). Done 2026-10-17. A full `physical` document in place of `overrides` is deferred to step 3: it needs L1 to accept profiles that are not built in.
2. **Server, core tools:** catalogue, describe, compile report, experiments, compare, fit, plot, export_job; with in-memory tests and the Inspector check. Done 2026-10-17 (`oraql.lab.mcp_server`, `tests/test_mcp.py`): 13 tools, the guides and schemas as resources, and a stdio subprocess test. The Inspector check is left to a person (see Setup).
3. **Data tools:** `fit_parameter`, `compare_detectors`, `export_samples`, `error_budget`; with the prompts and the agent acceptance tests. Done 2026-10-17 (`oraql.lab.data`), with `budget_report`, `physical` documents and the three prompts. The agent acceptance tests are `python -m scripts.agent_acceptance`, run by hand because they call Claude through Claude Code.
4. **Leakage propagation:** L2 splits loss into leaked and lost atoms, L3 emits leakage channels (compile option `leakage`, default `track` in oraql-lab), and the PPVM runners keep a leaked atom dark until a reset. Done 2026-10-17 ([leakage.md](leakage.md), `tests/test_leakage.py`); the warning now appears only for `leakage="as_loss"`.
5. **Pulse-designer and architect tools:** `pulse_budget` (`twirl.cz_budget`, shared with `check_twirl`), `race_pulses` (`experiment.run_race`, jobs with `race`), `validate_model` (`oraql.lab.validate` over `oraql.lab.full_dm`, moved from the reference into oraql-lab with the extra `validate`), the `layout` field and `resource_estimate`, with the prompts `compare_pulses_for_code` and `architecture_tradeoff`. Done 2026-10-17 (`tests/test_design_tools.py`, `tests/test_mcp.py`): 22 tools.
6. **Later:** `optimise_pulse` and `threshold`. The code-family axis with Λ is done (2026-10-21): the `distance` field, the surface codes and `fit_scaling(x="distance")`.
