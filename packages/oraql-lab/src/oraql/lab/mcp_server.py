# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""MCP server for oraql-lab (docs/mcp.md): device and pulse reports, compile reports, experiments as background jobs,
comparisons, scaling fits, plots and reproducible exports, over stdio.

Run: oraql-mcp   (or python -m oraql.lab.mcp_server). Configuration through environment variables (docs/mcp.md); the
plugin allowlist ORAQL_LAB_PLUGINS defaults to empty here, so only oraql's own pulses, codes and decoders resolve.
Every tool is a thin wrapper over oraql.lab.experiment, oraql.lab.jobs and oraql.lab.analysis; a failure is a tool
error whose message says what to change.
"""
from __future__ import annotations

import functools
import inspect
import os
from typing import Any

os.environ.setdefault("ORAQL_LAB_PLUGINS", "")       # the server always runs with an allowlist (inherited by its jobs)

from mcp.server import MCPServer  # noqa: E402
from mcp.server.mcpserver import Image  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from oraql.lab import analysis as A  # noqa: E402
from oraql.lab import data as D  # noqa: E402
from oraql.lab import experiment as X  # noqa: E402
from oraql.lab import jobs as J  # noqa: E402
from oraql.lab import pulses as PU  # noqa: E402
from oraql.lab import sinter_ppvm as SP  # noqa: E402

INSTRUCTIONS = """oraql simulates quantum error correction on a zoned neutral-atom processor: a pulse-level L2 model of each
native gate, Pauli-twirled to Pauli and loss channels, an L3 compiler with atom moves, and sampling with Stim or PPVM.
Work from cheap to expensive: list_options, then describe_device / describe_pulse / compile_report (seconds, no sampling),
then start_experiment at level "fast" (Stim, loss and leakage dropped), then confirm at level "full" with loss=True
(PPVM: loss, and leaked atoms that stay dark across later gates until a reset). Poll experiment_status; read
experiment_results, which include model_notes: always pass the model notes on, in particular what they say about loss
and leakage. Use compare for "is A better than B" (z-scores) and fit_scaling for error per round or fault order.
export_job writes a script that reproduces a result without the agent. For measured data: describe_device takes measured overrides or a whole PhysicalParameters document; fit_parameter finds
the value of one parameter that reproduces a measured CZ fidelity; compare_detectors tests predicted detection-event
statistics against a measured Stim file; error_budget and budget_report show what each noise class contributes;
export_samples writes samples, the DEM and the circuits for a decoder. The prompts model_vs_measurement,
decoder_comparison and export_for_my_decoder walk through the common workflows. For pulse designers: pulse_budget
(what limits a CZ), race_pulses (pulses ranked by logical error with early stopping), validate_model (is the twirl
adequate, exact for at most 11 atoms). For architects: the experiment field "layout" ("fixed", "mobile", "auto") and
resource_estimate (rounds, time and acceptance to a target logical error); prompts compare_pulses_for_code and
architecture_tradeoff.
Read the resources oraql://guide/experiment, oraql://guide/decoders and oraql://guide/pulses for the input formats."""

server = MCPServer("oraql-lab", instructions=INSTRUCTIONS)


def _tool(fn):
    """Register `fn` as a structured-output tool; any failure becomes a tool error carrying its message."""
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except ToolError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"{type(e).__name__}: {e}") from e
    return server.tool(structured_output=fn.__annotations__.get("return") != "Image")(wrapped)


def _ppvm_or_fail(level: str):
    if level == "full":
        from oraql.backend import ppvm_env
        ok, msg = ppvm_env.status()
        if not ok:
            raise ToolError(f"level 'full' needs PPVM: {msg} Use level 'fast' (Stim, no loss) meanwhile.")


@_tool
def list_options() -> dict[str, Any]:
    """What can be referenced. `physics_options`: the compile options that change the physics, each with its values and
    what its default assumes (every result repeats the ones in effect). Then L1 profiles, codes with their options (default
    and type), the option the `distance` field
    sets, and their description, built-in pulses (which take the params omega_rel, delta_mhz, phase_rad), decoders, L3
    compile options, channel classes, levels, the plugin allowlist and the limits."""
    import sinter
    from oraql.logical import registry as R
    from oraql.native.compile import compile_program
    from oraql.physical import physical as ph
    from oraql.pulse import twirl as T
    sig = inspect.signature(compile_program).parameters
    return dict(
        profiles=[dict(id=k, title=m.TITLE, default=k == ph.DEFAULT) for k, m in ph.PROFILES.items()],
        codes=[dict(name=k, options={p: dict(default=v.default, type=str(v.annotation)) for p, v in inspect.signature(f).parameters.items()},
                    distance_option=R.DISTANCE_OPTION.get(k), doc=" ".join((f.__doc__ or "").split()))
               for k, f in R.REGISTRY.items()],
        pulses=sorted(T.PROTOCOLS), decoders=dict(oraql=list(SP.ORAQL_DECODERS), sinter=sorted(sinter.BUILT_IN_DECODERS)),
        compile_options={k: SP.DEFAULT_COMPILE.get(k, SP.PHYSICS_OPTIONS[k]["default"] if k in SP.PHYSICS_OPTIONS else sig[k].default)
                         for k in SP.COMPILE_OPTIONS},
        physics_options=SP.PHYSICS_OPTIONS, channel_classes=list(SP.CLASSES), levels=list(SP.LEVELS),
        plugins=sorted(PU.allowed_packages() or []), limits=dict(J.limits(), max_pulse_us=PU.MAX_PULSE_US),
        data_dir=str(D.data_root()), shot_formats=list(D.FORMATS), fit_quantities=list(D.FIT_QUANTITIES),
        layouts=list(SP.LAYOUTS), race_defaults=dict(X.RACE_DEFAULTS))


@_tool
def describe_device(profile: str | None = None, overrides: dict[str, float] | None = None,
                    physical: dict[str, Any] | None = None) -> dict[str, Any]:
    """The L1 parameters of a profile, or of a PhysicalParameters document (`physical`, e.g. a lab's measured values),
    with measured overrides applied: every entry (value, unit, source, reference), the derived rates the L2 model uses,
    the twirled CZ of the default pulse, and warnings (e.g. when the default pulse is not a CZ on this device).
    Seconds; no sampling."""
    return X.describe_device(profile, overrides, physical)


@_tool
def describe_pulse(pulse: str | dict[str, Any] | None = None, params: dict[str, Any] | None = None,
                   profile: str | None = None, overrides: dict[str, float] | None = None,
                   physical: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the L2 twirl makes of a CZ pulse: duration, average fidelity, the 15 Pauli probabilities and the largest,
    loss and correlated loss, the twirl residual and the noiseless infidelity. `pulse`: null (profile default), a
    built-in name, an allowlisted 'package.module:Class' with `params`, or a Pulser sequence (its JSON abstract
    representation, as an object or as text). A built-in name takes the `params` omega_rel (Rabi frequency error,
    relative), delta_mhz (detuning offset) and phase_rad (error of the phase jump): a miscalibrated gate."""
    import json
    if isinstance(pulse, dict):                      # MCP clients may send the Pulser JSON as an object
        pulse = json.dumps(pulse)
    return X.describe_pulse(pulse, params, profile, overrides=overrides, physical=physical)


@_tool
def compile_report(config: dict[str, Any]) -> dict[str, Any]:
    """What the L3 compiler makes of one configuration (an experiment base: code, code_options, rounds, basis,
    profile, overrides, pulse, compile, ...): atoms, duration and time per round, native ops, move passes, compiler
    diagnostics, detectors, observables and the detector error model's size. Seconds; no sampling."""
    return X.compile_report(config)


@_tool
def start_experiment(experiment: dict[str, Any]) -> dict[str, Any]:
    """Start an experiment as a background job and return its job_id. The experiment object has `base` (one
    configuration), `axes` ({field: [values]}, dotted fields such as "overrides.rabi_rel_sigma"; "distance" sweeps a
    code family such as rotated_surface), `variants`
    ([{label, ...partial configuration}]), `decoders` (decoded on the same samples; "<name>@nominal" decodes without the
    base's per-atom noise `atom_scale`, {atom: factor}), `level` ("fast" or "full") and a
    stopping rule (`max_shots`, `max_errors`, `target_rse`). See oraql://guide/experiment. `scale`, `classes` and
    `atom_scale` are phenomenological multipliers on channel probabilities; use `overrides` for a physical change.
    Every task is built before this returns, so invalid fields fail here. A factor that makes a channel non-CPTP fails
    when its task compiles, in the job; compile_report on the configuration shows it at once."""
    _ppvm_or_fail(experiment.get("level", "full"))
    return J.start(experiment)


@_tool
def experiment_status(job_id: str) -> dict[str, Any]:
    """State (running, done, failed, cancelled) and per-task progress (shots, errors, discards) of a job."""
    return J.status(job_id)


@_tool
def experiment_results(job_id: str) -> dict[str, Any]:
    """Result rows (one per task and decoder: acceptance and logical error among kept shots, with standard errors)
    and the model notes, which must be reported with any conclusion. Rows so far while the job runs."""
    return J.results(job_id)


@_tool
def compare(job_id: str, a: dict[str, Any], b: dict[str, Any], sigma: float = 3.0) -> dict[str, Any]:
    """Compare two result rows of a job. `a` and `b` select one row each by its fields, e.g. {"label": "x", "decoder":
    "postselect", "rounds": 2}. Returns differences in logical error and acceptance with z-scores and whether either
    reaches `sigma`."""
    return A.compare(J.stats(job_id), a, b, sigma)


@_tool
def fit_scaling(job_id: str, x: str = "rounds") -> dict[str, Any]:
    """Per group (label, decoder, basis, distance, rounds; all but x): x="rounds" fits the logical error per round
    (weighted linear fit); x="scale" fits the log-log slope against the noise scale (the fault order); x="distance"
    fits ln P_L against the code distance at fixed rounds and returns lambda, the suppression from d to d + 2."""
    return dict(job_id=job_id, fits=A.fit_scaling(J.stats(job_id), x))


@_tool
def plot_experiment(job_id: str, x: str = "rounds") -> Image:
    """A PNG of the logical error against `x` (rounds, scale or distance), one curve per label, one panel per decoder:
    the job's result document (the same figure the visualizer and `scripts.figure` draw)."""
    from oraql.lab import views as V
    return Image(data=V.to_png(J.result_document(job_id, x), "logical_error", scale=1.5), format="png")


@_tool
def export_job(job_id: str) -> dict[str, Any]:
    """Write reproduce.py and versions.json into the job directory, so the result can be rerun and cited without the
    agent; returns the paths and the script."""
    return J.export(job_id)


@_tool
def fit_parameter(measured: dict[str, Any], parameter: str, bounds: list[float], profile: str | None = None,
                  overrides: dict[str, float] | None = None, physical: dict[str, Any] | None = None) -> dict[str, Any]:
    """The value of one L1 parameter that makes the model reproduce a measurement, all others fixed, with an interval
    from the measurement's standard error. `measured`: {"quantity": "cz_fidelity", "value": 0.9948, "se": 0.0002};
    `bounds`: [low, high] for the parameter. About a minute (repeated L2 simulations). One number cannot separate
    parameters: report the warning with the result."""
    return D.fit_parameter(measured, parameter, tuple(bounds), profile, overrides, physical)


@_tool
def compare_detectors(config: dict[str, Any], measured: dict[str, Any], shots: int = 200_000, level: str = "fast") -> dict[str, Any]:
    """Test the model against measured syndrome data: per-detector detection-event rates (z-scores, chi-square and a
    p-value) and two-point correlations p_ij. `config`: an experiment base for the measured circuit. `measured`: a Stim
    detection-event file under ORAQL_LAB_DATA, {"path": "run1/dets.b8", "format": "b8" or "01"}, or {"rates": [...],
    "shots": N}. The number of detectors must match the circuit (see compile_report)."""
    _ppvm_or_fail(level)
    return D.compare_detectors(config, measured, shots, level)


@_tool
def export_samples(config: dict[str, Any], shots: int = 100_000, format: str = "b8", level: str = "fast") -> dict[str, Any]:
    """Write samples of one configuration for a decoder: detection events, observable flips, erased detectors and lost
    measurements in Stim's shot-data format, the detector error model, the noisy and ideal circuits, metadata and a
    README, in a new directory under ORAQL_LAB_DATA/exports. Returns the paths, shapes and the postselection summary."""
    _ppvm_or_fail(level)
    limit = J.limits()["max_shots"]
    if shots > limit:
        raise ToolError(f"shots {shots} exceed the limit {limit} (ORAQL_LAB_MAX_SHOTS)")
    return D.export_samples(config, shots, format, level)


@_tool
def error_budget(config: dict[str, Any], level: str = "fast", max_shots: int = 1_000_000, target_rse: float = 0.1,
                 decoders: list[str] | None = None) -> dict[str, Any]:
    """Start a job that runs the configuration as is and once with each noise class switched off (cz, 1q, move, idle,
    reset, readout, and loss at level "full"). Read it with budget_report when experiment_status says done."""
    _ppvm_or_fail(level)
    return J.start(D.error_budget(config, level, max_shots, target_rse, decoders))


@_tool
def budget_report(job_id: str) -> dict[str, Any]:
    """The logical error budget of an error_budget job: per decoder, rounds and basis, the logical error with all
    noise and for each noise class the value without it and the share it explains (shares need not add to 1)."""
    return dict(job_id=job_id, state=J.status(job_id)["state"], budget=D.budget(J.stats(job_id)),
                model_notes=J.results(job_id)["model_notes"])


@_tool
def pulse_budget(pulse: str | dict[str, Any] | None = None, params: dict[str, Any] | None = None,
                 profile: str | None = None, overrides: dict[str, float] | None = None,
                 physical: dict[str, Any] | None = None) -> dict[str, Any]:
    """The CZ error budget of a pulse: for each noise source (scattering, Rydberg T1, Rydberg T2*, laser intensity,
    laser phase noise) what switching it off removes from 1 - F_avg, from the leak-aware error and from the leaked and
    lost probability per atom, plus the pulse's own error with every source off (finite blockade). Sources interact,
    so the parts need not add up. About ten seconds per pulse (six L2 simulations)."""
    import json
    from oraql.pulse import twirl as T
    if isinstance(pulse, dict):
        pulse = json.dumps(pulse)
    pr = X._params(profile, overrides, physical)
    proto = PU.protocol(pulse, **(params or {})) or T.PROTOCOLS[T.default_protocol(pr)]
    return dict(name=proto.name, profile=pr.profile_id, **T.cz_budget(proto, params=pr))


@_tool
def race_pulses(base: dict[str, Any], pulses: list[dict[str, Any]], max_shots: int = 1_000_000, z_drop: float = 3.0,
                first_shots: int = 10_000, decoders: list[str] | None = None, level: str = "full",
                metric: str = "logical_error") -> dict[str, Any]:
    """Start a job that races CZ pulses on one configuration (`base`: code, rounds, basis, loss, ...): every pulse is
    sampled to first_shots, then twice as many, up to max_shots, and a pulse is dropped once its `metric` (first
    decoder: "logical_error" among kept shots, or "acceptance") is worse than the best by more than z_drop standard
    errors. Under postselection a worse gate mostly lowers acceptance: race on "acceptance" there, or run both.
    `pulses`: [{label, pulse, params}]. Read the stages and the ranking with experiment_results (its "race" entry) when
    experiment_status says done."""
    _ppvm_or_fail(level)
    spec = dict(base=base, variants=[dict(label=p.get("label") or str(p.get("pulse")), pulse=p.get("pulse"),
                                          params=p.get("params") or {}) for p in pulses],
                level=level, max_shots=max_shots, race=dict(z_drop=z_drop, first_shots=first_shots, metric=metric))
    if decoders:
        spec["decoders"] = decoders
    return J.start(spec)


@_tool
def validate_model(config: dict[str, Any], ppvm_shots: int = 0, crosstalk: bool = False,
                   shot_correlated: dict[str, Any] | None = None) -> dict[str, Any]:
    """Is the per-gate twirl good enough for this configuration (at most 11 atoms)? Runs the exact density matrix with
    the twirled channels PPVM samples and with the untwirled Lindblad maps, under postselection, and gives a verdict
    (adequate below 10% difference in logical error, marginal below 30%, otherwise inadequate). With ppvm_shots > 0,
    PPVM samples the same program and is compared with the exact value (z-score). `crosstalk` adds to the Lindblad side
    the coherent blockade errors between a layer's pairs and its zone spectators; `shot_correlated` ({"rabi": true},
    {"ground_detuning": s}) holds noise for a shot. Seconds to minutes."""
    if ppvm_shots:
        _ppvm_or_fail("full")
    try:
        from oraql.lab import validate as V
        import cirq, qutip  # noqa: F401,E401
    except ImportError as e:
        raise ToolError(f"validate_model needs the extra oraql-lab[validate] (Cirq, QuTiP): {e}") from e
    return V.validate_model(config, ppvm_shots, crosstalk=crosstalk, shot_correlated=shot_correlated)


@_tool
def check_operations(profile: str | None = None, overrides: dict[str, float] | None = None, physical: dict[str, Any] | None = None,
                     pulse: str | dict[str, Any] | None = None, params: dict[str, Any] | None = None, cases: list[str] | None = None,
                     levels: list[str] | None = None) -> dict[str, Any]:
    """Do my numbers still pass? The operation checks (docs/operations.md) on this device: fixed one- and two-qubit cases
    (rotations, rz, waits, reset, measure, moves, the CZ, a spectator, two pairs, a parallel move), each at four levels: the
    L1 inputs it reads, the L2 simulation against an independent QuTiP model, the channel the compiled op carries (twirled
    and honest, what the twirl drops), and PPVM sampling against the exact density matrix with a x1.2 control and three
    structural ones (the CZ's atoms exchanged in its Pauli, its joint departures made independent, X and Z exchanged). Each case
    returns verdicts (right / approximate with size / missing / wrong) and its expectations (asserts) with pass or fail.
    `levels`: "fast" (levels 1 to 3, a few minutes, the default), "slow" (adds the independent CZ and the CZ honesty test,
    5 to 15 minutes), "ppvm" (level 4, needs PPVM). `cases`: ids (default all; list_options has none: see
    oraql.lab.operations.CASES, e.g. "rx_pi2", "cz_per_atom"). `pulse` and `params` choose the CZ pulse as in describe_pulse.
    Each case is seeded from the profile id and the case id, as the committed results for the reference profiles
    (design/operations/<profile>.json) are, so an unchanged profile reproduces them."""
    from oraql.lab import operations as O
    parts = levels or ["fast"]
    bad = set(parts) - {"fast", "slow", "ppvm"}
    if bad:
        raise ToolError(f"unknown levels {sorted(bad)}: use fast, slow, ppvm")
    if "ppvm" in parts:
        _ppvm_or_fail("full")
    try:
        import qutip  # noqa: F401
    except ImportError as e:
        raise ToolError(f"check_operations needs the extra oraql-lab[validate] (QuTiP): {e}") from e
    ids = cases or [c["id"] for c in O.CASES]
    unknown = [c for c in ids if c not in O.BY_ID]
    if unknown:
        raise ToolError(f"unknown cases {unknown}: one of {[c['id'] for c in O.CASES]}")
    import json
    pr = X._params(profile, overrides, physical)
    proto = PU.protocol(json.dumps(pulse) if isinstance(pulse, dict) else pulse, **(params or {}))
    docs = {cid: O.judge(O.rounded(O.report(cid, pr, parts, seed=O.seed_of(pr.profile_id, cid), protocol=proto))) for cid in ids}
    failed = [f"{cid}: {e['name']}" for cid, d in docs.items() for e in d["expectations"] if not e["passed"]]
    return dict(profile=pr.profile_id, levels=parts, passed=not failed, failed=failed, cases=docs)


@_tool
def check_circuits(profile: str | None = None, overrides: dict[str, float] | None = None, physical: dict[str, Any] | None = None,
                   circuits: list[str] | None = None, levels: list[str] | None = None, shots: int = 400_000) -> dict[str, Any]:
    """Is every atom and channel of a small circuit accounted for, and does sampling match exact? The circuit checks
    (docs/operations.md, goal 3) on this device: GHZ-3, a ZZ check of a Bell pair, the spectator graph, one syndrome round
    of [[4,2,2]] and of the distance-3 repetition code, each compiled with the profile's defaults (lane-routing moves).
    Each circuit returns the ledger (every atom's timeline covered by ops, every channel sourced, a first-order budget per
    channel class), the atom paths (no two atoms that are not CZ partners pass closer than r_move_min_um, the AOD rules
    hold), the exact density matrix with the twirled channels PPVM samples, with the untwirled Lindblad maps and with
    blockade crosstalk, and with level "ppvm" PPVM against the exact twirled values (|z|, a x1.2 control and the structural
    ones of check_operations); verdicts and
    expectations (asserts) as check_operations gives them. `levels`: "fast" (ledger, paths, exact; seconds to minutes, the
    default) and "ppvm" (`shots` PPVM shots; minutes, needs PPVM). `circuits`: ids (default all: ghz3, zz_check,
    spectator_graph, css_4_2_2_r1, repetition_r1). Seeded as the committed results (design/circuits/<profile>.json) are."""
    from oraql.lab import circuits as C
    from oraql.lab import operations as O
    parts = levels or ["fast"]
    bad = set(parts) - {"fast", "ppvm"}
    if bad:
        raise ToolError(f"unknown levels {sorted(bad)}: use fast, ppvm")
    if "ppvm" in parts:
        _ppvm_or_fail("full")
    limit = J.limits()["max_shots"]
    if not 1_000 <= shots <= limit:
        raise ToolError(f"shots {shots} out of range: use 1000 to {limit} (ORAQL_LAB_MAX_SHOTS)")
    try:
        import qutip  # noqa: F401
    except ImportError as e:
        raise ToolError(f"check_circuits needs the extra oraql-lab[validate] (QuTiP): {e}") from e
    ids = circuits or list(C.CIRCUITS)
    unknown = [c for c in ids if c not in C.CIRCUITS]
    if unknown:
        raise ToolError(f"unknown circuits {unknown}: one of {list(C.CIRCUITS)}")
    pr = X._params(profile, overrides, physical)
    docs = {cid: C.judge(O.rounded(C.report(cid, pr, parts, seed=O.seed_of(pr.profile_id, cid), shots=shots))) for cid in ids}
    failed = [f"{cid}: {e['name']}" for cid, d in docs.items() for e in d["expectations"] if not e["passed"]]
    return dict(profile=pr.profile_id, levels=parts, passed=not failed, failed=failed, circuits=docs)


@_tool
def resource_estimate(job_id: str, target: float) -> dict[str, Any]:
    """From a job swept over rounds: per label, decoder and basis, the error per round (with SE), acceptance per
    round, atoms and time per round of the compiled program, and the rounds and wall time until the logical error
    reaches `target`, with the acceptance there. The extrapolation's assumptions are returned and must be reported."""
    return dict(job_id=job_id, estimates=X.resource_estimate(J.stats(job_id), target), assumptions=X.RESOURCE_ASSUMPTIONS,
                model_notes=J.results(job_id)["model_notes"])


@_tool
def cancel_experiment(job_id: str) -> dict[str, Any]:
    """Stop a running job and its workers; its results so far stay readable."""
    return J.cancel(job_id)


@_tool
def list_experiments() -> dict[str, Any]:
    """All jobs, newest first, with their state."""
    return dict(jobs=J.list_jobs())


@server.resource("oraql://guide/experiment")
def guide_experiment() -> str:
    """The experiment object: fields, axes, variants, decoders, levels and the stopping rule."""
    return X.__doc__


@server.resource("oraql://guide/decoders")
def guide_decoders() -> str:
    """Levels and decoders, including the plugin decoder interface."""
    return SP.__doc__


@server.resource("oraql://guide/pulses")
def guide_pulses() -> str:
    """Pulse references, the Pulser convention and the plugin rules."""
    return PU.__doc__


@server.resource("oraql://schemas/{name}")
def schema(name: str) -> str:
    """A contract schema (JSON Schema 2020-12), e.g. calibration_record.json."""
    import json
    from oraql.contracts import resources
    s = resources.schemas()
    if name not in s:
        raise ValueError(f"no schema {name!r}; known: {sorted(s)}")
    return json.dumps(s[name], indent=1)


@server.prompt()
def model_vs_measurement(measured_summary: str = "") -> str:
    """Check measured device numbers and syndrome data against the model and find what limits the logical error."""
    return f"""Compare the oraql model with these measurements: {measured_summary or "(ask the user for them)"}
1. describe_device with the measured values as overrides (or the lab's PhysicalParameters document); note any warnings.
2. For a measured CZ fidelity, fit_parameter on the parameters the user suspects (for example t2star_rydberg_us,
   rydberg_lifetime_us, rabi_rel_sigma), one at a time; say that one number cannot separate them.
3. If there are measured detection events, compile_report to check the detector count, then compare_detectors at
   level "fast"; report the chi-square p-value and the largest deviations with their detector roles.
4. error_budget on the measured configuration, then budget_report: which noise class explains most logical error.
5. Summarise with the numbers and their uncertainties, and include the model notes (what they say about loss and leakage in particular)."""


@server.prompt()
def decoder_comparison(code: str = "css_4_2_2", decoders: str = "postselect,postselect_erasure") -> str:
    """Compare decoders on the same simulated samples, first fast, then with loss."""
    return f"""Compare the decoders {decoders} on the {code} memory.
1. compile_report for {code} to see the detectors and whether the DEM is graphlike.
2. start_experiment at level "fast" with axes rounds [1, 2, 3] and decoders [{decoders}]; wait with experiment_status.
3. compare the decoders at each round (same samples), and fit_scaling for the error per round.
4. Repeat at level "full" with loss true (PPVM), since loss-aware decoders differ only when atoms are lost.
5. Report acceptance and logical error per decoder with z-scores, and the model notes."""


@server.prompt()
def export_for_my_decoder(code: str = "css_4_2_2", rounds: int = 2) -> str:
    """Export realistic samples, with loss information, for a decoder developed outside oraql."""
    return f"""Prepare samples of the {code} memory with {rounds} round(s) for an external decoder.
1. compile_report to show the detectors, observables and DEM size.
2. export_samples at level "full" (with loss) or "fast", in format b8.
3. Explain the files from the export's README: detection events, observable flips, erased detectors, lost
   measurements, the DEM and the circuits, and how to read them with stim.read_shot_data_file."""


@server.prompt()
def compare_pulses_for_code(code: str = "css_4_2_2", pulses: str = "time_optimal_two_pulse,smooth_phase_sinusoid") -> str:
    """Decide which CZ pulse is better for a code, at the logical level and not only by gate fidelity."""
    return f"""Compare the CZ pulses {pulses} on the {code} memory.
1. describe_pulse and pulse_budget for each pulse: gate error, leak and loss per atom, which noise source dominates.
2. validate_model on {code} with 1 round for each pulse (if it has at most 11 atoms): is the twirl adequate?
3. race_pulses with base {{"code": "{code}", "rounds": 3, "loss": true}} and the pulses, on metric "logical_error"
   and, for a postselection decoder, also on "acceptance"; wait with experiment_status.
4. Report the race ranking with z-scores, and say where gate fidelity and logical error disagree (leakage that
   spreads across gates is the usual reason; see the model notes)."""


@server.prompt()
def architecture_tradeoff(code: str = "bacon_shor", target: float = 1e-3) -> str:
    """What layout and compiler choices cost per round, in time and in logical error, and the resources to a target."""
    return f"""Assess layout and schedule choices for the {code} memory, towards a logical error of {target}.
1. compile_report for each layout ("fixed", "mobile") and compile option of interest (aod_split, feedforward_wait):
   atoms, time per round, move passes, diagnostics. Drop choices with error diagnostics and say why.
2. start_experiment with axes {{"layout": [...], "rounds": [1, 2, 3, 4]}} at level "fast", then confirm the best
   at level "full" with loss.
3. resource_estimate on the job with target {target}: rounds, wall time and acceptance per choice.
4. Report the trade-off (time per round against error per round) with uncertainties and the stated assumptions."""


@server.prompt()
def guide_technical_note(profile: str = "rb87_evered2023") -> str:
    """Which tool call answers which point of a technical note on single operations, two-qubit operations and small circuits."""
    return f"""Write up what the stack shows for {profile}. Every number cites the tool call that gave it (tool, arguments, field).
The checks are seeded, so the same call gives the same numbers; the PPVM levels take minutes, so call each once and reuse it.
0. The inputs: describe_device(profile="{profile}") gives every L1 value with its source (cited, derived or assumed);
   describe_pulse(profile="{profile}") the CZ pulse, its error budget and the twirl.
1. Single-qubit operations (rotations, rz, waits, reset, measure, moves): check_operations(profile="{profile}",
   levels=["fast", "slow", "ppvm"]), the cases of goal 1. Each case has four levels: the L1 inputs and their sources; the L2
   simulation against an independent QuTiP model; the twirled and honest channels the compiled op carries; PPVM against the
   exact density matrix with a x1.2 control. Quote each level's verdict word and its size, and the expectations it passed.
2. Two-qubit operations: the goal 2 cases of the same call (cz_per_atom, cz_common, spectator_pitch, spectator_close,
   pairs_pitch, pairs_min, parallel_move). State the CZ's model_over_measured: the model explains that fraction of the measured
   error, and the rest is stated, not fitted.
3. Small circuits, syndrome extraction included: check_circuits(profile="{profile}", levels=["fast", "ppvm"]): the ledger
   (coverage, sources, budget per class), the atom paths (trajectory: passes, moves, closest approach of atoms that are not
   partners), exact twirled against Lindblad and crosstalk, PPVM against exact.
4. Pictures: view_show(layer="O", profile="{profile}", check=<case id>) and view_show(layer="C", profile="{profile}",
   check=<circuit id>) open the viewer on a case; give the reader the permalink it returns.
5. To check a changed parameter or pulse, call check_operations or check_circuits with overrides (or physical, or pulse),
   levels ["fast"], and the cases or circuits you need. Never quote a number that no tool call gave you.
6. Carry over each result's approximations and every verdict that is approximate, missing or wrong, with its size."""


@_tool
def view_show(layer: str, atom: str | None = None, op: int | None = None, prim: str | None = None, frame: int = 0,
              code: str | None = None, inject: str | None = None, profile: str | None = None, check: str | None = None) -> dict[str, Any]:
    """Move the user's visualizer (a local web page, oraql-visualizer) to a layer and selection: layer is one of
    home, L1 (physical), L2 (pulse), L3 (native schedule), L4 (circuit), L5 (logical), B (backend lowering),
    O (the operation checks: one operation at four levels) or C (the circuit checks); for O and C, profile is a profile id
    (rb87_evered2023, rb87_bluvstein2024, cs133_radnaev2024) and check a case id (rx_pi2, cz_per_atom, ...) or circuit id
    (ghz3, css_4_2_2_r1, ...); atom is an atom id ("4"), op an L3
    native op id, prim an L2 primitive name ("cz"), frame an L1/L3 move step; for L5, code is css_4_2_2, bacon_shor or
    five_qubit and inject lists errors as "round:qubit:X|Y|Z" separated by commas, e.g. "1:2:X,2:0:Z".
    The page follows live if it is open; the result has the permalink to give the user. It only changes what is displayed."""
    from oraql.lab import viewer as V
    v = V.get_viewer()
    state = v.show({"layer": layer, "atom": atom, "op": op, "prim": prim, "frame": frame, "code": code, "inject": inject, "job": None,
                    "result": None, "figure": None, "profile": profile, "check": check})
    return {"state": state, "url": V.permalink(state, v.base), "site_configured": v.site is not None}


@_tool
def view_load(job_id: str) -> dict[str, Any]:
    """Show a result in the user's visualizer. An experiment job's id (from start_experiment, error_budget, ...): the L5
    page gets a panel with the job's result document (logical error and acceptance against the job's axes, per decoder)
    and its model notes, following the job while it runs. The id of a stored result (leakage, honest_twirl, checks, ...;
    the visualizer's Results catalogue): the Results page opens it. Use it to hand the user a result you just produced or
    found. It reads results, it never starts a job."""
    from oraql.lab import viewer as V
    v = V.get_viewer()
    blank = {"atom": None, "op": None, "prim": None, "frame": 0, "code": None, "inject": None,
             "profile": None, "check": None}
    try:
        J.status(job_id)
    except KeyError:
        site = v.site and v.site / "data" / "results" / f"{job_id}.json"
        if not (V.ID.fullmatch(job_id) and (site is None or site.exists())):
            raise KeyError(f"no job or stored result {job_id!r}") from None
        state = v.show({"layer": "R", **blank, "job": None, "result": job_id, "figure": None})
    else:
        state = v.show({"layer": "L5", **blank, "job": job_id, "result": None, "figure": None})
    return {"state": state, "url": V.permalink(state, v.base), "site_configured": v.site is not None}


@_tool
def view_get_state() -> dict[str, Any]:
    """What the user is looking at in the visualizer right now: layer, selected atom, native op, primitive and move
    step, plus the L5 code, injected errors and loaded job, as the page last reported them. Use it to answer questions about "this gate" or "the selected atom"."""
    from oraql.lab import viewer as V
    v = V.get_viewer()
    return {"state": dict(v.state), "pages_connected": len(v.clients), "url": V.permalink(v.state, v.base)}


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
