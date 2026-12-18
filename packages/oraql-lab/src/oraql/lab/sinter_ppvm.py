# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Run oraql memory experiments with sinter (Stim's sweep runner), sampled by PPVM or, at the fast level, by Stim.

`task(...)` makes a `sinter.Task` whose JSON metadata names everything needed to rebuild the program: the L1 profile and
measured overrides, the CZ pulse (a reference, see oraql.lab.pulses), the code and its options, L3 compiler options,
per-class and per-atom noise scales, rounds, basis, loss, a noise scale, the decoders and the level. `PPVMSampler` is a custom sinter
sampler. For each task it builds the CalibrationRecord (L2), compiles the memory circuit (L3) and lowers it; each batch
is sampled once and decoded by every decoder of the task:

    stats = sinter.collect(num_workers=4, tasks=[task(pulse="mypkg.pulses:MyCZ", rounds=r) for r in (1, 2, 3)],
                           custom_decoders={"ppvm": PPVMSampler()}, max_shots=10**6, save_resume_filepath="stats.csv")

Levels: "full" samples the lowered program with PPVM; with loss=True it includes loss and leakage (leaked atoms skip
later gates until a reset and read as a classical bit, compile option `leakage`, default "track"). "fast" samples the
loss-free lowered program with Stim (loss and leakage channels are dropped, which the model notes say).

Decoders: "postselect", "postselect_erasure", "matching", "bposd" (oraql.logical.decoders); any name in
sinter.BUILT_IN_DECODERS (e.g. "pymatching"), on loss-free samples; an allowlisted 'package.module:Class' that is either a
sinter.Decoder or has decode(outcomes, circuit) -> {"shots", "accepted"?, "logical_errors"} on outcomes 0/1/2 (2 LOST),
built with dem=<stim.DetectorErrorModel of the task's noise> when its constructor takes `dem`;
None is the code's own decoder. A name with the suffix "@nominal" (e.g. "matching@nominal") decodes the same samples
with the noise model before `atom_scale`, a decoder that does not know about the bad atoms. sinter's errors and discards are those of the first decoder; every decoder's counts are in
custom_counts as "errors:<name>" and "discards:<name>". Errors are logical errors among kept shots; discards are shots
rejected by postselection (detectors or a lost atom). Shots are split into two heralded classes, with and without a LOST
outcome, and decoded apart: "shots:clean" and "shots:loss" count them, and "errors:<name>:loss" and "discards:<name>:loss"
the class with loss (the class without is the rest), so P_L = sum over the classes of P(class) P(fail | class),
exactly. sinter drops zero counts, so a missing count is zero once either "shots:" count is present.
"""
from __future__ import annotations

import collections
import dataclasses
import inspect
import time
import warnings

import numpy as np
import sinter
import stim

from oraql.backend import ppvm_lowering as L
from oraql.lab import pipeline as P
from oraql.lab import pulses
from oraql.lab.programs import CLASSES, by_slot, cptp_violations, decoder_ready_text, keep_classes, scale_atoms, scale_classes
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import motion as MOTION
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import calibration as CAL
from oraql.pulse import twirl as T

DECODER = "ppvm"            # the name to pass as the task's decoder and as the key in sinter's custom_decoders
LEVELS = ("fast", "full")
NOMINAL = "@nominal"        # decoder suffix: decode with the noise model before atom_scale
ORAQL_DECODERS = ("postselect", "postselect_erasure", "matching", "bposd")
# Compile options that change the physics of a run. Each says what its default assumes; every result repeats the
# options in effect (experiment.physics_note), and list_options, compile_report and docs/mcp.md show this table.
PHYSICS_OPTIONS = {
    "leakage": dict(default="track", values=list(NZ.LEAKAGE),
                    meaning="how an atom that leaves the qubit but stays trapped is simulated",
                    default_assumes="a leaked atom stays dark until a reset, and reads as 1 with leak_reads_one"),
    "move_timing": dict(default="distance", values=list(NZ.MOVE_TIMING),
                        meaning="how long a move pass takes: \"fixed\" gives every pass move_duration_us (200 us), whatever its distance",
                        default_assumes="each move pass lasts as long as its longest move takes at L1's move_max_accel_um_us2 (sine profile), at least move_min_duration_us"),
    "motion": dict(default=MOTION.DEFAULT, values=list(MOTION.MOTION),
                   meaning="the motion compiler, how atoms travel: \"straight\" moves every pass in straight lines, so atoms can pass through each other (L3-MOVE-MIN-DISTANCE warnings)",
                   default_assumes="the lane-routing motion compiler: atoms keep r_move_min_um apart on the way, routed through the lanes between zone rows when a straight pass would not; a routed transfer pays L1's per-move loss and heating once"),
    "echo": dict(default=True, values=[False, True],
                 meaning="CPMG-2 echo pulses in every wait of an atom at least the echo crossover long; false: no echo, every wait dephases with T2*",
                 default_assumes="waits at least the record's echo crossover (derived by L2 from T1, T2, T2* and the rx(pi) pulse) are echoed and pay the pulses' errors, plus T2* on what the pulses cannot refocus; waits that add coherently are charged together; shorter waits dephase with T2*"),
    "echo_min_us": dict(default=None, values=None,
                        meaning="the circuit layer's echo crossover in us: waits at least this long are echoed (a number, or null for the record's)",
                        default_assumes="the record's echo crossover"),
    "state_dependent": dict(default=False, values=[False, True],
                            meaning="CZ leakage and loss depend on the atoms' qubit states",
                            default_assumes="leakage and loss are averaged over the qubit states"),
    "lone_atom": dict(default=True, values=[False, True],
                      meaning="Pauli error of an atom whose CZ partner is gone, and of an unpaired atom in a CZ zone; false: it gets only its departures",
                      default_assumes="an atom whose partner is gone, or that sits unpaired in the zone, gets the pulse's own error on a lone atom (p_lone_pauli), with its single-atom phase corrected"),
    "honest": dict(default=False, values=[False, True],
                   meaning="every gate channel is the closest record that is never better than the actual gate for any pure input",
                   default_assumes="each channel is the Pauli twirl of the actual gate, which can claim a better fidelity than the gate has for some inputs"),
    "recalibrate": dict(default=False, values=[False, True],
                        meaning="the CZ is calibrated on the noisy pulse (conditional phase pi, Z correction from the noisy pulse)",
                        default_assumes="the CZ keeps the calibration of the noiseless pulse"),
    "doppler": dict(default="per_atom", values=list(T.DOPPLER),
                    meaning="how the Rydberg T2* is shared by the atoms of a CZ: \"common\" gives both one quasi-static detuning, the whole T2*",
                    default_assumes="the Doppler part of T2* (from atom_temperature_uk and the Rydberg beams) is independent per atom, the rest common to the pair"),
    "lone_phase": dict(default=None, values=[None, "a residual in rad", "uncorrected"],
                       meaning="single-atom phase left on an atom whose CZ partner is gone",
                       default_assumes="the frame correction removes the lone atom's single-atom phase, as for a pair"),
}
RECORD_OPTIONS = {k: PHYSICS_OPTIONS[k]["default"] for k in ("state_dependent", "lone_atom", "honest", "recalibrate", "doppler", "lone_phase")}   # of the record, not the compiler
COMPILE_OPTIONS = ("aod_split", "corr_loss", "imaging_dephasing", "feedforward_wait", "allow", *PHYSICS_OPTIONS)   # allow: envelope diagnostics to compile anyway (oraql.native.compile.ENVELOPE)
DEFAULT_COMPILE = {"leakage": PHYSICS_OPTIONS["leakage"]["default"]}
LAYOUTS = ("auto", "fixed", "mobile")        # leaked atoms stay dark until a reset (oraql.native.noise.noise_for)


def code_spec(code: str, options: dict | None = None, allowed=None) -> MM.MemorySpec:
    """A registered code name (oraql.logical.registry) or a 'package.module:factory' reference, called with `options`.
    A reference is checked against the plugin allowlist (oraql.lab.pulses.allowed_packages) before it is imported."""
    if code in R.REGISTRY:
        factory = R.REGISTRY[code]
    else:
        factory = pulses.resolve(code, allowed)
        if not callable(factory):
            raise TypeError(f"{code} is a {type(factory).__name__}, not a MemorySpec factory")
    spec = factory(**(options or {}))
    if not isinstance(spec, MM.MemorySpec):
        raise TypeError(f"{code} returned a {type(spec).__name__}, not a MemorySpec")
    return spec


def default_decoder(spec: MM.MemorySpec) -> str:
    return spec.decoder_name if spec.decoder_name in ("matching", "bposd") else "postselect"


def physical_params(physical: dict | None = None, profile: str | None = None, overrides: dict | None = None) -> ph.Params:
    """L1 parameters: a PhysicalParameters document (validated against its schema) or a built-in profile, with the
    measured overrides applied (marked "calibrated")."""
    if physical is not None:
        from oraql.contracts import schema
        errs = schema.errors(physical, "physical_parameters.json")
        if errs:
            msgs = [f"{'/'.join(map(str, getattr(e, 'absolute_path', []))) or '(top)'}: {getattr(e, 'message', e)}" for e in errs[:3]]
            raise ValueError(f"the PhysicalParameters document does not match its schema: {msgs}")
        pr = ph.from_document(physical)
    else:
        pr = ph.load(profile)
    return pr.replace(source="calibrated", **overrides) if overrides else pr


def params_of(meta: dict) -> ph.Params:
    """The L1 parameters of a task (`physical_params` of its metadata)."""
    return physical_params(meta.get("physical"), meta["profile"], meta["overrides"])


def task(*, code: str = "css_4_2_2", code_options: dict | None = None, pulse: str | None = None,
         pulse_params: dict | None = None, profile: str | None = None, overrides: dict | None = None, physical: dict | None = None,
         compile: dict | None = None, classes: dict | None = None, rounds: int = 1, basis: str = "z", loss: bool = False,
         scale: float = 1.0, decoders: list | None = None, level: str = "full", label: str | None = None,
         layout: str | None = None, atom_scale: dict | None = None) -> sinter.Task:
    """A sinter task for one memory experiment. Every argument must be JSON-able: it is stored in the task's metadata,
    which sinter hashes, writes to its CSV and passes back to the sampler. Invalid choices fail here, not in a worker.
    `compile` defaults to DEFAULT_COMPILE: leakage is tracked (sampled with loss=True at level 'full'). `layout`
    overrides the code's atom layout: "fixed" (data atoms stay in the SLM, ancillas move), "mobile" (every atom moves)
    or "auto" (fixed when every layer pairs all data atoms); None keeps the code's own choice. `atom_scale` scales the
    noise of single atoms ({atom: factor} or {atom: {class: factor}}, oraql.lab.programs.scale_atoms); decoders see it
    unless their name ends in "@nominal"."""
    if level not in LEVELS:
        raise ValueError(f"level {level!r}: use one of {LEVELS}")
    if layout is not None and layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: use one of {LAYOUTS}")
    bad = set(compile or {}) - set(COMPILE_OPTIONS)
    if bad:
        raise ValueError(f"unknown compile options {sorted(bad)}; known: {list(COMPILE_OPTIONS)}")
    compile = {**DEFAULT_COMPILE, **(compile or {})}
    for k in ("leakage", "move_timing", "motion", "echo", "state_dependent", "lone_atom", "honest", "recalibrate", "doppler"):     # options with a finite set of values
        if k in compile and compile[k] not in PHYSICS_OPTIONS[k]["values"]:
            raise ValueError(f"compile option {k} must be one of {PHYSICS_OPTIONS[k]['values']}, not {compile[k]!r}")
    v = compile.get("echo_min_us")
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
        raise ValueError(f"compile option echo_min_us must be a number of us at least 0, or null, not {v!r}")
    if compile.get("honest") and scale != 1.0:
        raise ValueError("an honest record is fitted to the actual gates, and scaling its probabilities would not keep it honest: change "
                         "the L1 parameters (overrides) instead of scale")
    bad = set(classes or {}) - set(CLASSES)
    if bad:
        raise ValueError(f"unknown channel classes {sorted(bad)}; known: {list(CLASSES)}")
    spec = code_spec(code, code_options)
    decoders = list(decoders or [default_decoder(spec)])
    if len(set(decoders)) != len(decoders):
        raise ValueError(f"decoders must be distinct: {decoders}")
    for name in decoders:
        d = name.removesuffix(NOMINAL)
        if d != name and d in ("postselect", "postselect_erasure"):
            raise ValueError(f"{name}: postselection uses no noise model, so it has no nominal variant")
        if d not in ORAQL_DECODERS and d not in sinter.BUILT_IN_DECODERS and ":" not in d:
            raise ValueError(f"unknown decoder {d!r}: use {list(ORAQL_DECODERS)}, a sinter decoder "
                             f"({sorted(sinter.BUILT_IN_DECODERS)}) or an allowlisted 'package.module:Class'")
        if d in sinter.BUILT_IN_DECODERS and loss and level == "full":
            raise ValueError(f"sinter decoder {d!r} cannot see loss: use level 'fast' or loss=False")
    meta = dict(code=code, code_options=code_options or {}, pulse=pulse, pulse_params=pulse_params or {},
                profile=(physical or {}).get("profile_id") or profile or ph.DEFAULT, overrides=overrides or {},
                compile=compile, classes=classes or {},
                rounds=rounds, basis=basis, loss=loss, scale=scale, decoders=decoders, level=level,
                label=label or (pulse or "default"))
    if physical is not None:
        meta["physical"] = physical
    if layout is not None:
        meta["layout"] = layout                      # absent when not set, so earlier tasks keep their metadata
    params_of(meta)                                  # an invalid document or unknown override names fail now
    circuit = MM.memory_circuit(spec, rounds, basis)
    if atom_scale:
        bad = [a for a in atom_scale if not str(a).isdigit() or int(a) >= circuit.num_qubits]
        if bad:
            raise ValueError(f"atom_scale names atoms {bad}; this circuit has atoms 0..{circuit.num_qubits - 1} "
                             f"(data 0..{spec.code.n - 1})")
        meta["atom_scale"] = {str(a): v for a, v in sorted(atom_scale.items(), key=lambda kv: int(kv[0]))}
    return sinter.Task(circuit=circuit, decoder=DECODER, json_metadata=meta)


class _SinterDecoder:
    """A sinter.Decoder on detection events of the decoder-ready circuit (loss-free samples only)."""

    def __init__(self, decoder: sinter.Decoder, circuit: stim.Circuit, noisy_text: str):
        self.circuit = circuit
        dem = stim.Circuit(noisy_text).detector_error_model(decompose_errors=True, approximate_disjoint_errors=True,
                                                            ignore_decomposition_failures=True)
        self.compiled = decoder.compile_decoder_for_dem(dem=dem)
        self.n_obs = circuit.num_observables

    def decode(self, outcomes: np.ndarray) -> dict:
        dets, obs, lost = DEC.detection_events(outcomes, self.circuit)
        if lost.any():
            raise ValueError("a sinter decoder got LOST outcomes; use level 'fast' or loss=False")
        pred = self.compiled.decode_shots_bit_packed(bit_packed_detection_event_data=np.packbits(dets, axis=1, bitorder="little"))
        pred = np.unpackbits(pred, axis=1, bitorder="little", count=self.n_obs).astype(bool)
        return {"shots": len(outcomes), "logical_errors": int((pred != obs).any(axis=1).sum())}


class _PluginDecoder:
    def __init__(self, obj, circuit: stim.Circuit):
        self.obj, self.circuit = obj, circuit

    def decode(self, outcomes: np.ndarray) -> dict:
        return self.obj.decode(outcomes, self.circuit)


def make_decoder(name: str, spec: MM.MemorySpec, circuit: stim.Circuit, noisy_text: str, seed: int = 0):
    n = spec.code.n
    if name in ("postselect", "postselect_erasure"):
        return DEC.Postselect(circuit, MM.detector_roles(spec, circuit), n, erasure=name == "postselect_erasure")
    if name in ("matching", "bposd"):
        cls = DEC.Matching if name == "matching" else DEC.BpOsd
        return cls(circuit, noisy_text, n, seed=seed, data_rule=spec.erase_data)
    if name in sinter.BUILT_IN_DECODERS:
        return _SinterDecoder(sinter.BUILT_IN_DECODERS[name], circuit, noisy_text)
    obj = pulses.resolve(name)
    if isinstance(obj, type) and issubclass(obj, sinter.Decoder):
        return _SinterDecoder(obj(), circuit, noisy_text)
    if isinstance(obj, type) and callable(getattr(obj, "decode", None)):
        if "dem" in inspect.signature(obj).parameters:          # the noise model, as the built-in decoders use it
            dem = stim.Circuit(noisy_text).detector_error_model(approximate_disjoint_errors=True)
            return _PluginDecoder(obj(dem=dem), circuit)
        return _PluginDecoder(obj(), circuit)
    raise TypeError(f"{name} is a {type(obj).__name__}, not a sinter.Decoder or a class with decode(outcomes, circuit)")


def lower(prog: dict, backend: str = "GT", cfg=None):
    """`ppvm_lowering.lower` with its diagnostics kept as data (`.diagnostics`, reported by compile_report) instead of
    printed as warnings in every worker."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", L.LoweringWarning)
        return L.lower(prog, backend, cfg)


def build(meta: dict, decoder_seed: int = 0) -> dict:
    """Record, experiment documents, the sampled native program (`program`: after `classes` and `atom_scale`), lowered
    program, sampler and decoders of a task's metadata, and `models`: per
    decoder, the text of the decoder-ready noisy circuit it decodes with. `decoder_seed` starts the stream that fills LOST
    bits; all decoders of the build share it, so they compare on the same fill."""
    pr = params_of(meta)
    proto = pulses.protocol(meta["pulse"], **meta["pulse_params"])
    compile_options = dict(meta["compile"])
    d = RECORD_OPTIONS                                                      # record options, not compiler options
    state_dependent = compile_options.pop("state_dependent", d["state_dependent"])
    lone_phase = compile_options.pop("lone_phase", d["lone_phase"])        # None, a residual in rad, or "uncorrected"
    lone_atom = compile_options.pop("lone_atom", d["lone_atom"]) or lone_phase is not None
    honest = compile_options.pop("honest", d["honest"])
    recalibrate = compile_options.pop("recalibrate", d["recalibrate"])
    doppler = compile_options.pop("doppler", PHYSICS_OPTIONS["doppler"]["default"])
    rec, _ = T.build_record(proto, phys_hash=ph.doc_hash(ph.to_document(params=pr))[:16], generated_at="sinter", params=pr,
                            state_dependent=state_dependent, lone_atom=lone_atom, honest=honest, recalibrate=recalibrate, doppler=doppler)
    if meta["scale"] != 1.0:
        rec = CAL.scale_record(rec, meta["scale"])
    if lone_phase is not None:                                              # a phase, not an error rate: not scaled with the noise
        rec = CAL.with_lone_phase_residual(rec, lone_phase)
    spec = code_spec(meta["code"], meta["code_options"])
    if meta.get("layout"):
        spec = dataclasses.replace(spec, layout=meta["layout"])
    e = P.memory_experiment(spec, meta["rounds"], meta["basis"], rec, physical=ph.to_document(params=pr), **compile_options)
    prog = e["native_program"]
    if meta["classes"]:
        prog = scale_classes(prog, meta["classes"])
    c = e["circuit"]
    nominal_text = None
    if meta.get("atom_scale"):
        nominal_text = decoder_ready_text(lower(keep_classes(prog, set(CLASSES) - {"loss"})), c)
        prog = scale_atoms(prog, meta["atom_scale"])
    bad = cptp_violations(prog)                      # the record's scale is checked here too
    if bad:
        raise ValueError(f"the noise of this task is not CPTP ({len(bad)} channels), e.g. {bad[0]}")
    loss_free = keep_classes(prog, set(CLASSES) - {"loss"})
    noisy_text = decoder_ready_text(lower(loss_free), c)
    models = {d: nominal_text if d.endswith(NOMINAL) and nominal_text else noisy_text for d in meta["decoders"]}
    decs = {d: make_decoder(d.removesuffix(NOMINAL), spec, c, models[d], decoder_seed) for d in meta["decoders"]}
    if meta["level"] == "fast":
        low = lower(loss_free)
        text = low.stim_text
        run = lambda lw, shots, seed: stim.Circuit(text).compile_sampler(seed=seed).sample(shots).astype(np.int8)
    elif meta["loss"]:
        low, run = lower(prog, "GT", L.Config(emit_mode="python_api")), L.run_gt_presampled
    else:
        low, run = lower(loss_free), L.run_gt_stim
    return dict(record=rec, experiment=e, program=prog, low=low, run=run, decoders=decs, models=models)


class _Compiled(sinter.CompiledSampler):
    def __init__(self, meta: dict):
        self.meta = meta
        self.rng = np.random.default_rng()      # independent seeds per worker and batch (sinter merges the batches)
        self.b = build(meta, decoder_seed=int(self.rng.integers(2 ** 62)))      # else every worker fills LOST bits alike

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        t = time.monotonic()
        shots = max(1, int(suggested_shots))
        raw = by_slot(self.b["run"](self.b["low"], shots, int(self.rng.integers(2 ** 62))), self.b["low"])
        lossy = (raw == 2).any(axis=1)                  # heralded class: some atom read LOST
        counts = collections.Counter({"shots:loss": int(lossy.sum()), "shots:clean": int((~lossy).sum())})
        first = None
        for name, dec in self.b["decoders"].items():
            errors = discards = 0
            for cls, rows in (("clean", ~lossy), ("loss", lossy)):    # decoded apart, so each class has its own counts
                n = int(rows.sum())
                if not n:
                    continue
                r = dec.decode(raw[rows])
                e, d = int(r["logical_errors"]), n - int(r.get("accepted", n))
                if cls == "loss":
                    counts[f"errors:{name}:loss"] += e
                    counts[f"discards:{name}:loss"] += d
                errors, discards = errors + e, discards + d
            counts[f"errors:{name}"] += errors
            counts[f"discards:{name}"] += discards
            first = first or (errors, discards)
        return sinter.AnonTaskStats(shots=shots, errors=first[0], discards=first[1], seconds=time.monotonic() - t,
                                    custom_counts=counts)


class PPVMSampler(sinter.Sampler):
    """sinter sampler for tasks made by `task`."""

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        return _Compiled(task.json_metadata)
