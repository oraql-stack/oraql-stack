# Research with oraql from another repository

A typical question: *how does this new CZ pulse change the logical error of this code?* The researcher brings the pulse and the code choices from their own repository, and uses oraql as a fixed tool: L2 builds the pulse's channels, L3 compiles the code's memory circuit, PPVM samples it, and the code's decoder decodes it.

oraql writes as little of this as possible. Two mature projects that are already dependencies do most of the work:

| Need | Provided by |
|---|---|
| Sweeps, a process pool, resumable results, plots | [sinter](https://github.com/quantumlib/Stim/tree/main/glue/sample) (Stim). `sinter.collect` runs `sinter.Task`s and saves a CSV of statistics keyed by a hash of each task; `sinter plot` draws them. |
| A pulse format that pulse-design tools already export | [Pulser](https://github.com/pasqal-io/Pulser) (Pasqal). A `Sequence` in its JSON abstract representation. |
| Plugins from the researcher's repository | Python import strings, `"package.module:Name"`. |

oraql's own part is the package `oraql-lab`. It is the only package that joins the others: the layer packages may not import it, and it may not import the unreleased reference (`oraql.testing`, `oraql.paths`).

## Workflow

1. **Install.** In your project, depend on `oraql-lab[pulser]` and build PPVM from source ([ppvm.md](ppvm.md)). [examples/research-template](../examples/research-template) is a working project to copy. Inside the oraql-stack checkout, install it with `uv sync` (not `uv pip install`, which applies the template's `[tool.uv.sources]` to direct dependencies only), then build PPVM into that environment.
2. **Describe the pulse** in one of these forms:
   - a built-in protocol name, such as `"time_optimal_two_pulse"`
   - a `CZProtocol` subclass in your package, referenced as `"my_research.pulses:ScaledDetuningCZ"`, with constructor arguments in `pulse_params`
   - a Pulser sequence file, `"pulses/my_cz.json"`
   - `None`, for the profile's default

   A `CZProtocol` returns piecewise-constant segments `(duration_us, Ω, phase, Δ)`; see the technical note, section 3.
3. **Choose the code:** a registered name (`css_4_2_2`, `bacon_shor`, `five_qubit`, with options as in `oraql.logical.registry`) or a `MemorySpec` factory of your own, referenced the same way.
4. **Make tasks and run them with sinter:**

   ```python
   from oraql.lab.sinter_ppvm import PPVMSampler, task
   tasks = [task(code="css_4_2_2", pulse=p, rounds=r) for p in pulses for r in (1, 2, 3)]
   sinter.collect(num_workers=4, tasks=tasks, custom_decoders={"ppvm": PPVMSampler()},
                  max_shots=10**6, save_resume_filepath="stats.csv")
   ```

   `task(...)` stores every choice in the task's JSON metadata: profile, pulse and its parameters, code and options, rounds, basis, loss, and a noise scale (a phenomenological multiplier on every error probability, not a physical parameter: [mcp.md](mcp.md), "What the scale fields are"). For each task, `PPVMSampler` builds the `CalibrationRecord` of the pulse (`twirl.build_record`), compiles the circuit (`oraql.lab.pipeline`), lowers it to PPVM, and decodes each batch with the code's decoder. sinter counts logical errors among kept shots; discards are shots rejected by postselection (fired detectors or a lost atom).
5. **Plot:**

   ```bash
   sinter plot --in stats.csv --x_func "m.rounds" --xaxis "rounds" --group_func "m.label" --out pl.png
   ```

## Figures and tables for papers

A result can also be a **result document** (`oraql.lab.views`, extra `viz`; schema `result_document.json` in `oraql-contracts`). It holds:
- tidy tables, one unit per column, with the standard error of column `x` in column `x_se`;
- figures, each a plain [Vega-Lite](https://vega.github.io/vega-lite/) spec that draws one table;
- the provenance: the script that wrote the numbers and the `*_ref` hash of each source file.

The visualizer shows the same document, and MCP tools can return it. Python renders it without a browser (vl-convert), in the `paper` theme (one journal column, colour-blind-safe Okabe–Ito colours) or the `screen` theme:

```python
import sinter
from oraql.lab import views as V

rows = V.summary_rows(sinter.read_stats_from_csv_files("stats.csv"))
doc = V.from_stats(rows, "pulses", "Two CZ pulses", "Does the smoother pulse lower P_L?", "my_sweep.py",
                   [V.source("stats.csv", rows)], x="rounds", group="label")
open("pl.pdf", "wb").write(V.to_pdf(doc, "logical_error"))     # also to_svg, to_png(scale=4)
open("pl.csv", "w").write(V.to_csv(doc, "points"))             # provenance and units as # lines
open("pl.tex", "w").write(V.to_latex(doc, "points"))           # booktabs, values as 2.24(12)\times10^{-4}
```

In this repository, `python -m scripts.figure` does the same for the results under `design/`. Each result has an adapter in `scripts/result_views.py`, which reshapes the file and computes nothing new.
- With no arguments, it lists the results with their figures and tables.
- `python -m scripts.figure leakage logical_error points --fmt pdf,csv,tex` writes one figure and one table to `figures/`, which is not tracked, and the CSV records the git commit.
- `python -m scripts.figure --stats stats.csv --x rounds --group label` makes a document from any sinter CSV.
- A background job (`oraql.lab.jobs`, the MCP tools) writes its document to `result.json` when it finishes; `python -m scripts.figure ~/.oraql-lab/jobs/<id>/result.json` renders it. The first whole document stays, and a `result.json` that is cut short or invalid is rebuilt (`oraql.lab.publish`, which also names the file systems this needs). Its `provenance.build` names the PPVM build and the package versions (`oraql.lab.provenance`).
- Failure probabilities are named by estimand (`oraql.contracts.estimands`): `p_fail_any_observable` (at least one logical observable wrong, among accepted shots; the runners' `logical_error`) and `p_fail_per_observable` (each observable's own error; the runners' `logical_error_per_observable`). A result document never has a `p_L` or `p_l` column.

## Pulser convention

Pulser drives the ground–Rydberg basis with `Ω/2 (cos φ σx − sin φ σy) − δ n_r`, which equals `Ω/2 (e^{iφ}|r⟩⟨g| + h.c.) − δ|r⟩⟨r|`. That is oraql's drive Hamiltonian with `|g⟩ → |1⟩` and `Δ = δ`. Pulser samples on a 1 ns grid, and `oraql.lab.pulses.from_pulser` merges equal samples into segments.

`tests/test_lab.py` checks the convention in two ways:
- The time-optimal gate written as a Pulser sequence is a CZ, with the noisy fidelity of the built-in protocol within 2e-4.
- With the detuning sign flipped, it is not a CZ.

The sign of the phase cannot be tested this way: conjugating every phase conjugates the gate, which is still a CZ.

## Reproducibility

- **Task identity:** sinter keys each result row by a hash of the task's circuit, decoder and metadata, so a rerun resumes and never mixes different experiments.
- **Code versions:** record them in your project's lockfile, or with `pip freeze`. All oraql packages share one version.
- **PPVM build:** `python -m oraql.backend.ppvm_env` reports the commit PPVM was built from.
- **Seeds:** the sampler draws a fresh seed for each batch, so reruns agree within statistical error rather than bit for bit. The reference studies in this repository use fixed seeds for byte-identical results; research sweeps use sinter's model.

## Checks

| Check | How |
|---|---|
| A pulse object and its built-in name give the same `CalibrationRecord` | `tests/test_lab.py` |
| sinter with PPVM reproduces a stored study point | [[4,2,2]] round 1: acceptance z = +0.11 and P_L z = +0.84 against `design/memory_422.json`, at 2M shots |
| Loss, postselection and a correcting decoder work through sinter | `tests/test_lab.py`, slow |
| The template runs from a clean environment | `tests/test_research_template.py`, slow |

## Shared API, background jobs and plugin safety

`oraql.lab.experiment` has the functions the template, scripts and the MCP server share. `tasks_for(experiment)` builds sinter tasks from an experiment object: a base configuration, sweep axes over any field (including measured `overrides` of L1 values, L3 `compile` options and per-class noise `classes`), variants, several `decoders` decoded on the same samples, and a `level` of `fast` (Stim, no loss) or `full` (PPVM; with `loss=True` it also tracks leaked atoms, [leakage.md](leakage.md)); see [mcp.md](mcp.md). `tasks(pulses, code, ...)` is the shorter pulse-list form, `summarize(stats)` turns sinter's statistics into result rows, and `describe_pulse(pulse)` reports the twirled CZ of a pulse without sampling. `oraql.lab.jobs` runs an experiment as a background job: `python -m oraql.lab.jobs start spec.json`, then `status`, `results` and `cancel`.

**Echo.** Waits are echoed by default: L2 derives the shortest wait at which a CPMG-2 echo pays from L1's $T_1$, $T_2$ and $T_2^*$ and the record's `rx`($\pi$) pulse, and publishes it as `idle.echo.crossover_us` (Rb Evered 480 us, Rb Bluvstein 787 us, Cs 1.27 ms; [03](../design/03_pulse_calibration.md)). The two pulses go half the wait apart, in the times the atom is not moving, and then move to balance the whole stretch between gates that do not commute with Z; what a static detuning still does over the stretch is charged with $T_2^*$ (origin `detuning:static`), and an echo that would refocus too little to pay is left out. The compile options `echo` (false: no echo, every wait pays $T_2^*$) and `echo_min_us` (the circuit layer's own crossover) are written into the ProgramDocument, which L3 reads over the record. The NativeProgram says what was applied (`echo`) and marks each idle and move `echoed`; every channel names its `origin` (`record:rx@pi`, `idle:unechoed`, `move:echoed+heating`, `imaging`, ...), and ops carry `site_id` and `round_index`.

A plugin reference never runs arbitrary code. Only a `CZProtocol` subclass is called, and a code factory must return a `MemorySpec`. With an allowlist (`ORAQL_LAB_PLUGINS=my_research`), a reference outside it is refused before its module is imported.

## Calibration and closed-loop studies

These are the pieces for studies such as in-situ calibration during QEC (arXiv:2511.01080).
- **A miscalibrated gate.** A built-in pulse with `params` `omega_rel`, `delta_mhz` or `phase_rad` (`oraql.pulse.twirl.Miscalibrated`). The record twirls this coherent error, so check the offsets and round counts you use with `validate_model`. On [[4,2,2]] a 0.15 rad phase-jump error is adequate for 1 round and gives 2.8× the twirled logical error at 4 rounds ([twirl_offsets.json](../design/twirl_offsets.json), `python -m scripts.twirl_offsets`).
- **A bad atom.** `atom_scale` scales the noise of single atoms. The DEM decoders know about it; `<decoder>@nominal` decodes the same samples without it.
- **Your own decoder with priors.** A plugin decoder whose constructor takes `dem` gets the task's detector error model, bad atoms included.
- **The closed loop stays in your package.** sinter batches shots across processes, so it has no shot order and no shared state. At each step, build the configuration for the current control error with `oraql.lab.sinter_ppvm.task(...)` and `build(task.json_metadata)`. That gives the lowered program, a sampler (`run`) and `models` (the noisy decoder-ready circuit per decoder). Sample a small batch, decode it and update the estimate. L2 records are cached per pulse, so put the offsets on a grid rather than recompiling for every new float.
- **Units.** `compile_report` gives `round_time_us`. Use it to turn a tracking rate in rad per round into rad/s before comparing with a measured drift. With gain γ, the loop follows changes slower than about γ / round_time; faster noise is a floor that no loop removes.

## Next: an MCP server

`oraql-mcp` (extra `oraql-lab[mcp]`) is a local MCP server over these functions; [mcp.md](mcp.md) specifies its tools, errors, safety rules, job lifecycle, setup and test plan. It is built with the official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) and runs on the machine where PPVM is built.

A hosted Claude connector needs more: a machine with PPVM built, a job queue for runs that take minutes to hours, storage for result files, and authentication. Those come after the local server has been used.
