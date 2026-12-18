# How scientists will use the stack: research and brainstorm

**Purpose:** input for revising [mcp.md](mcp.md). The current spec serves one workflow, sweeping a few pulses over rounds and reading P_L. Published neutral-atom QEC work shows a wider set of questions, and several of them need things that the lab API and the MCP spec do not expose yet. Research done 2026-10-17; sources at the end.

## 1. What the field does with simulations like ours

**Pulse to logical, and the result is not what physical fidelity predicts.** Jandura and Pupillo find that the time-optimal CZ, which has the best physical fidelity under Rydberg decay, gives a *worse* logical error rate. The cause is that a Rydberg-decay leakage error spreads to neighbouring qubits during later stabilizer gates. Such errors are correlated, so already about ⌈d/4⌉ decay events can cause a logical failure. Their conclusion is that pulses should be chosen to stop leakage from spreading, not to maximise gate fidelity.

This is exactly our flagship question, and it shows a limit of the stack. The L2 twirl maps each gate to an independent Pauli and loss channel, and leakage counts as loss at the end of the gate (the `leakage_as_loss` approximation). Leakage that spreads across gates is outside the model. (Closed 2026-10-17: leaked atoms are now tracked across gates, [leakage.md](leakage.md).)

**Error models from first principles, checked against experiment.** The Caltech group (Finkel, Mendes et al.) builds an ab initio CZ error model that matches the measured 0.9971 fidelity. It includes a linear-response treatment of non-Markovian laser noise, which predicts how other pulse shapes would perform. Our L2 has quasi-static noise plus white phase noise, not a laser-noise spectrum.

**Pulse design tools exist.** RydOpt (Locher et al., PRX Quantum 2026, MIT licence, JAX) optimises CZ and CCZ pulses with decay included. A researcher's pulses are likely to come from RydOpt, Pulser or their own optimiser, not from our code.

**Atom loss is a large share of errors.** One estimate puts it at over 40 % of physical errors in recent experiments. The active topics are:
- loss detection units with adaptive decoders (Perrin, Jandura, Pupillo), which bring nearly three orders of magnitude lower logical error than a naive decoder
- delayed-erasure decoding from state-selective readout
- bounding loss by Pauli envelopes to design syndrome circuits

The common pattern is the same samples decoded with several decoders and compared. Loss and depolarising noise are swept jointly, giving a threshold line in the (p_loss, p_depol) plane.

**Codes co-designed with movement.**
- **Xu, Bluvstein et al.:** high-rate qLDPC codes, whose nonlocal syndrome extraction is done by moving atoms. They beat the surface code from a few hundred qubits.
- **QuEra, Harvard and MIT (2026 preprint, secondary reports):** codes aligned with AOD row and column limits.
- **Compilers** (FPQA-C, RL compilers) search over movement schedules.

Here the code, the schedule and the hardware constraints are varied together, and the outputs are round time, qubit count and logical error per round.

**From lab data back to the model.** Detector error models can be learned from experimental syndromes without a decoder: from Google's Willow data, with two-point correlations for bare-ancilla extraction, and for coherent noise. Logical data can also calibrate gates. An experimentalist wants to compare measured detector statistics with the model's, and to fit model parameters to data.

**Agents for simulation.** El Agente Cuántico (Aspuru-Guzik group) turns natural-language goals into validated simulations across several frameworks, including error correction and resource estimation. The pattern that works there is plan → run → *validate* → report, with the agent reading the documentation.

## 2. Who uses it

| Persona | Typical question | Brings |
|---|---|---|
| Pulse or AMO physicist | Is my new CZ pulse better for the code, not just for gate fidelity? | Pulses (Pulser, RydOpt, own code), measured parameters |
| QEC theorist | How does my code or gadget scale on this hardware: slope, threshold, Λ? | A `MemorySpec` or Stim circuit, a decoder |
| Architecture or compiler researcher | What do layout, movement and zones cost per round, in time and in errors? | Layout and schedule choices, AOD rules |
| Experimentalist | Does the model predict what we measured, and which parameter explains the difference? | Measured fidelities, syndrome data |
| Decoder developer | Does my loss-aware decoder beat postselection on realistic samples? | A decoder (sinter-style) |
| Roadmap lead | What error budget gets us to P_L = 10⁻⁶, and which improvement matters most? | Targets, candidate improvements |

## 3. Workflows

Each entry lists what we have and what is missing.

1. **Pulse → logical.** Compare pulses on a code over rounds.
   - Have: pulses (Pulser, plugins), `describe_pulse`, sweeps.
   - Missing: a check of whether the per-gate twirl is adequate for this pulse. The twirl residual is reported, but nothing flags correlated leakage, and there is no logical-level comparison of twirled and Lindblad noise outside the exact density-matrix tool, `full_dm`, which handles at most 11 atoms.
2. **Error budget and sensitivity.** Which physical parameter dominates P_L, and what if T2* doubles?
   - Have: `Params.replace` in L1; channel-class ablations in the reference sweep (`keep`, `class_scale`).
   - Missing in `oraql-lab`: overrides of physical parameters, and channel-class scaling. Neither is a task option.
3. **Scaling and threshold.** P_L against noise strength and distance, with fitted slope, Λ and crossing.
   - Have: noise `scale`, Bacon–Shor `L`, slopes in `oraql.testing.analysis`.
   - Missing: a distance or family axis as a first-class sweep, fits with uncertainties, and loss and depolarising noise swept as separate axes.
4. **Code, gadget and schedule comparison** on fixed hardware.
   - Have: registry codes and options, compiler options in L3 (`aod_split`, `corr_loss`, `imaging_dephasing`, `feedforward_wait`).
   - Missing: compiler options are not task options, and the compile-only outputs (round time, move passes, diagnostics) are not reported.
5. **Decoder comparison on the same samples:** postselection, erasure repair, matching, BP+OSD, or the user's own decoder.
   - Have: the decoders, and sinter's decoder plugin API.
   - Missing: the decoder is fixed by the code spec, and there is no way to decode the same samples twice. Loss information has to reach a sinter-style decoder.
6. **Device comparison:** Rb against Cs profiles, or a profile with the researcher's measured values.
   - Have: the `profile` axis.
   - Missing: a researcher's own profile or measured overrides as data (a `PhysicalParameters` document in).
7. **Model against experiment.**
   - Have: `infer_from_cz_benchmark` (fit one parameter to a measured CZ fidelity); detector error models (`check_dem`).
   - Missing: experimental data in (fidelities, syndrome statistics), comparison of predicted and measured detector rates, and fitting a profile to data.
8. **Is the approximation good enough?**
   - Have: `full_dm` with twirled and Lindblad modes; the PPVM-against-Stim cross-check.
   - Missing: these as an on-demand validation step for a user's own small experiment, with a plain verdict.
9. **Resource estimation.** Atoms, round time, the logical error per round reached, extrapolated.
   - Have: round time, atom count, slopes.
   - Missing: a report tool, and an explicit extrapolation that states its assumptions.
10. **Optimisation loop.** Tune pulse parameters for logical error, not gate fidelity (the Jandura–Pupillo lesson).
    - Have: cheap `describe_pulse`, sampling.
    - Missing: batched evaluation with a shot budget, early stopping when two candidates differ significantly, and a cache of records per pulse.
11. **Publication and handoff.** Figures, provenance, a script a colleague can rerun.
    - Have: the sinter CSV, the template, provenance fields.
    - Missing: exporting a job as a standalone script, and a results bundle (spec, CSV, versions, PPVM build).

## 4. What this means for the design

**Cost levels.** Every question should be answered at the cheapest adequate level, and the agent needs a way to choose:

| Level | What | Cost |
|---|---|---|
| 0. Catalogue | Profiles, codes, pulses, decoders, options | instant |
| 1. Physics report | Twirled CZ (`describe_pulse`), the record, the error budget | seconds |
| 2. Compile report | Native program: atoms, round time, move passes, diagnostics; circuit and DEM summary | seconds |
| 3. Fast estimate | Loss-free Stim sampling of the same lowered circuit | seconds to minutes |
| 4. Full prediction | PPVM with loss, the code's decoder or a chosen one | minutes to hours |
| 5. Validation | Exact density matrix, twirled against Lindblad (at most 11 atoms) | minutes |

**One experiment object with general axes.** An experiment is a base configuration plus sweep axes, each taking a list:
- pulse, and physical overrides (`Params.replace`)
- profile, code and its options, compiler options
- decoder
- rounds, basis, loss, noise scale and channel-class scales

Labels come from the axes. The axes stay plain data, so the same object works for scripts, jobs and MCP.

**Analysis as first-class tools.** Scientists ask comparative questions: is A better than B, what is the slope, where is the threshold. These need fits with uncertainties and significance tests. Reading P_L rows is not enough.

**Validation is part of every answer.** Results carry their approximations (the record already lists them) and a flag when the twirl residual or leakage is large for the question asked. Small cases are checked against `full_dm` on request.

**Data in, not only data out.** Measured parameters as a `PhysicalParameters` document, or as overrides. Measured detector statistics, for comparison.

**Exportable.** Every job can be exported as a script that uses `oraql.lab` directly, so a result found through an agent can be reproduced and published without the agent.

**Model gaps found by this research.** These are the stack's to fix, not the MCP's (the full, current list is [gaps.md](gaps.md)):
- leakage that spreads across gates (Jandura–Pupillo); closed 2026-10-17, [leakage.md](leakage.md)
- laser noise with a spectrum, not only white plus quasi-static (Caltech)
- three-qubit Rydberg gates (RydOpt's CCZ)

The first matters most, because it is the effect behind the headline result that physical and logical optima differ.

## 5. Brainstorm: the MCP organised by workflow

Tools grouped by the cost levels above. The ones marked *existing* exist in [mcp.md](mcp.md):
- **Catalogue:** `list_options`. Existing; extended with decoders and compiler options.
- **Inspect:** `describe_pulse` (existing), plus:
  - `error_budget(pulse, profile)`: switch off one CZ noise source at a time (from `check_twirl`'s budget)
  - `compile_report(code, options, profile, pulse)`: atoms, round time, move passes, diagnostics, DEM size
  - `show_circuit(...)`: a Stim diagram or the detector list
- **Predict:** `start_experiment(experiment)` with general axes and a `level` of `"fast"` (Stim) or `"full"` (PPVM), plus a `target_se` that sets shots and stops early. Existing tools: `experiment_status` and `experiment_results`.
- **Analyse:**
  - `compare(job_id, a, b)`: the difference with its z-score
  - `fit_scaling(job_id, x)`: slope or Λ with standard errors
  - `threshold(job_id)`
  - `plot_experiment` (existing)
- **Validate:**
  - `validate_model(small experiment)`: twirled against Lindblad, and PPVM against the exact density matrix, with a verdict
  - `approximations(job_id)`
- **Calibrate:**
  - `fit_parameter(measured CZ fidelity, parameter)`: wraps `infer_from_cz_benchmark`
  - `compare_to_data(job_id, detector statistics)`
- **Share:** `export_job(job_id)` (a script, the spec and the CSV), `list_experiments` and `cancel_experiment` (existing).
- **MCP prompts for the common workflows:** "compare pulses for a code", "error budget to a target", "check my measured fidelity against the model". Each guides the agent through inspect → predict → analyse → validate.

## 6. Questions for you

1. Which personas and workflows come first? Decided 2026-10-17: experimentalists and decoding researchers, then pulse designers and architects.
2. Should the leakage-propagation gap be closed before the MCP? Decided: after, with a warning on every result until then. Closed 2026-10-17 ([leakage.md](leakage.md)).
3. Fast Stim estimate first, PPVM to confirm? Decided: yes.

## Sources

- Jandura and Pupillo, [Surface code stabilizer measurements for Rydberg atoms](https://arxiv.org/abs/2405.16621) (arXiv:2405.16621); [DAMOP 2024 abstract](https://meetings-archive.aps.org/damop/2024/j05/6)
- Finkel, Mendes et al., [linear-response noise model of a Rydberg CZ](https://arxiv.org/abs/2407.20184) (arXiv:2407.20184)
- Locher et al., [Multiqubit Rydberg gates for QEC](https://arxiv.org/abs/2512.00843) (arXiv:2512.00843); [RydOpt](https://rydopt.readthedocs.io)
- Perrin, Jandura, Pupillo, [QEC resilient against atom loss](https://arxiv.org/abs/2412.07841) (arXiv:2412.07841); [Leveraging atom loss errors in fault-tolerant algorithms](https://arxiv.org/abs/2502.20558) (arXiv:2502.20558); [Pauli envelope](https://quics.umd.edu/publications/achieving-optimal-distance-atom-loss-correction-pauli-envelope) (UMD)
- Xu, Bluvstein et al., constant-overhead qLDPC on atom arrays (Nature Physics 2024), via [NSF PAR](https://par.nsf.gov/servlets/purl/10512796); [QuEra, Harvard and MIT 2:1 ratio report](https://quantumcomputingreport.com/quera-harvard-and-mit-demonstrate-21-physical-to-logical-qubit-ratio/) (secondary); [FPQA-C](https://ar5iv.labs.arxiv.org/html/2311.15123); [RL compiler for atom arrays](https://arxiv.org/abs/2506.05536)
- DEMs from syndrome data: [logical error estimation from surface-code experiments](https://arxiv.org/abs/2606.11496); [efficient learning of logical noise](https://arxiv.org/abs/2601.22286); [coherent errors with DEMs](https://arxiv.org/abs/2510.23797); [Brown lab note](https://brownlab.pratt.duke.edu/news/estimating-dems-syndrome-information)
- Gustin, Aspuru-Guzik et al., [El Agente Cuántico](https://arxiv.org/abs/2512.18847) (arXiv:2512.18847)
