# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Memory-experiment points: one frozen `Point` per run, hashed seeds, documents built from the registry spec, samplers
and decoders chosen by the spec. The process pool and the on-disk cache are in scripts/sweep.py.

A point's result depends only on its parameters: its seed is derived from a hash of them (the backend turns it into
per-shot seeds with SeedSequence), so no two points share random streams. The registry name is the option `code`
(default css_4_2_2, which keeps the keys, and so the seeds, of the points run before the registry existed). Factory
arguments come from the point: `verify` from its field, others (`cat`, `L`) from options of the same name.

Samplers per point (`samplers`):
  ppvm       loss-free: PPVM sample_stim on the lowered Stim text; with loss: PPVM GeneralizedTableau with presampled
             channels (run_gt_presampled, the same distribution as run_gt_api: scripts/check_presampled.py)
  stim       Stim on the same lowered text (independent cross-check, loss-free only)
  api        PPVM GeneralizedTableau (run_gt_api) on the loss-free program (checks the Python-API path and its slot order)
  stim_hs    Stim, 50x shots in chunks of 1e6, decoded per chunk and pooled (low-noise statistics)
Decoder by the spec (`decoder_name`): postselect -> decoders.Postselect (option `erasure` adds the single-erasure repair
on the same shots); matching or bposd -> decoders.Matching or decoders.BpOsd on the decoder-ready circuit of the
loss-free program.
`bare=True` adds the unencoded two-atom baseline over the same duration.

Options that rebuild the CalibrationRecord (`make_record`) from L1 instead of loading the packaged one:
  params           sorted (name, value) pairs: `Params.replace` overrides of the point's profile; the record is rebuilt with
                   `twirl.build_record` (the packaged record's stamp and default protocol), and L3 reads the same overridden
                   PhysicalParameters document, so every layer sees one set of L1 values
  state_dependent  True: the record carries `p_depart_shape`, the CZ departures' dependence on the qubit state. Only PPVM's
                   GeneralizedTableau samples it, so the point needs `loss=True` and `samplers=("ppvm",)` (loss-free sampling
                   drops every departure, and the Stim text has no state dependence: PPVM-STIM-NO-STATE-DEPENDENCE)
Option `adaptive` = (target relative SE, most shots): the point samples batches (the first of `shots`, salts `batch<i>`),
pooled, until the main sampler's logical error reaches the target relative SE or the shots reach the cap (`sample_adaptive`).
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import pathlib

import numpy as np
import stim

from oraql.backend import ppvm_lowering as L
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import record as RC
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.pulse.calibration import scale_record
from oraql.lab import pipeline as P
from oraql.testing.analysis import main_sampler
from oraql.lab.programs import (CLASSES, annotations, by_slot, channel_class, decoder_ready,  # noqa: F401
                                decoder_ready_text, keep_classes, scale_classes)

DEFAULTS = "2026-10-15"        # compiler and record defaults the results depend on; part of every cache key
DEFAULT_CODE = "css_4_2_2"


@dataclasses.dataclass(frozen=True)
class Point:
    experiment: str
    rounds: int
    basis: str = "z"
    verify: bool = True
    loss: bool = False
    shots: int = 200_000
    scale: float = 1.0
    keep: tuple | None = None              # channel classes kept (None: all)
    samplers: tuple = ("ppvm",)
    bare: bool = False
    options: tuple = ()                    # sorted (key, value) pairs, values JSON-able

    def key(self) -> str:
        return hashlib.sha256(json.dumps([DEFAULTS, dataclasses.asdict(self)], sort_keys=True).encode()).hexdigest()[:16]

    def seed(self, salt: str = "") -> int:   # from key(), not from the program, so seeds stay those of earlier runs
        return int(hashlib.sha256((self.key() + salt).encode()).hexdigest()[:15], 16)  # 60 bits

    def opt(self, name, default=None):
        return dict(self.options).get(name, default)


def program_ref(prog: dict) -> str:
    """16 hex digits of sha256 of a NativeProgram's sorted-key JSON. The program holds every channel and time the samplers
    use, its `calibration_ref` (the record, which names its L1 document) and its schema version, so a cached result is
    keyed by what it was computed from: `Point.key` alone did not change when the physics did (the review's D14)."""
    return hashlib.sha256(json.dumps(prog, sort_keys=True).encode()).hexdigest()[:16]


def spec_of(pt: Point) -> MM.MemorySpec:
    factory = R.REGISTRY[pt.opt("code", DEFAULT_CODE)]
    kw = {}
    for name in inspect.signature(factory).parameters:
        if name == "verify":
            kw[name] = pt.verify
        elif pt.opt(name) is not None:
            kw[name] = pt.opt(name)
    return factory(**kw)


# ------------------------------------------------------------------ records and channel filters
REBUILD = ("params", "state_dependent")       # options whose record is rebuilt from L1 (module docstring)


def point_params(pt: Point) -> ph.Params:
    """The point's L1 values: its profile (option `profile`) with the overrides of option `params`."""
    pr = ph.load(pt.opt("profile", ph.DEFAULT))
    over = dict(pt.opt("params") or ())
    return pr.replace(**over) if over else pr


def rebuilds(pt: Point) -> bool:
    return any(pt.opt(k) for k in REBUILD)


@functools.lru_cache(maxsize=16)
def _built_record(params: ph.Params, state_dependent: bool) -> str:
    stamp = RC.load()["generated_at"]                     # the packaged record's, never the clock (results stay byte-identical)
    rec, _ = T.build_record(phys_hash=ph.doc_hash(ph.to_document(params=params))[:16], generated_at=stamp, params=params,
                            state_dependent=state_dependent)
    return json.dumps(rec, default=float)                 # numpy floats as the packaged JSON holds them; a string, so callers get copies


def built_record(params: ph.Params, state_dependent: bool = False) -> dict:
    """The CalibrationRecord `scripts.build_calibration` would build from `params` (its default protocol and options), with
    `state_dependent` departures if asked. Cached per process; each call returns a fresh copy."""
    return json.loads(_built_record(params, bool(state_dependent)))


def record_file(path: str) -> pathlib.Path:
    """The file of a `record` option: an absolute path, or one relative to the output root (`oraql.paths.OUT`). Relative
    paths keep a point's key, and so its seed, the same wherever the checkout is."""
    p = pathlib.Path(path)
    if p.is_absolute():
        return p
    from oraql.paths import OUT
    return OUT / p


def make_record(pt: Point) -> dict:
    if rebuilds(pt):
        if pt.opt("record") is not None:
            raise ValueError("option record loads a record file; options params and state_dependent rebuild it from L1: use one")
        rec = built_record(point_params(pt), bool(pt.opt("state_dependent")))
    else:
        rec = RC.load() if pt.opt("record") is None else RC.load(record_file(pt.opt("record")))
    if pt.scale != 1.0:
        rec = scale_record(rec, pt.scale)
    over = pt.opt("durations")
    t2 = pt.opt("t2_us")
    if over or t2:
        rec = copy.deepcopy(rec)
        if t2:
            rec["idle"]["t2_us"] = t2
        for name, d in dict(over or {}).items():
            if name == "measure":
                rec["readout"]["duration_us"] = d
                continue
            prim = next(p for p in rec["primitives"] if p["primitive"] == name)
            prim["duration_us"] = d
            if name == "move":       # move noise is the idle twirl over the move time (03), plus heating added by L3
                t1, t2_ = rec["idle"]["t1_us"], rec["idle"]["t2_us"]
                px = (1 - math.exp(-d / t1)) / 4
                prim["pauli1"] = {"px": px, "py": px, "pz": (1 - math.exp(-d / t2_)) / 2 - px}
    return rec


def with_duration(pt: Point, primitive: str, duration_us: float) -> Point:
    """`pt` with the duration of one primitive (or `measure`) overridden: option `durations`, merged with any it has."""
    opts = dict(pt.options)
    dur = dict(opts.get("durations") or ())
    dur[primitive] = duration_us
    opts["durations"] = tuple(sorted(dur.items()))
    return dataclasses.replace(pt, options=tuple(sorted(opts.items())))


def with_cap(pt: Point, max_shots: int) -> Point:
    """An adaptive point (option `adaptive`) with its shot cap replaced; other points unchanged."""
    if not pt.opt("adaptive"):
        return pt
    opts = dict(pt.options)
    opts["adaptive"] = (opts["adaptive"][0], int(max_shots))
    return dataclasses.replace(pt, options=tuple(sorted(opts.items())))


def padded(pt: Point, target_us: float, primitive: str = "reset", tol_us: float = 1e-4, iterations: int = 8) -> Point:
    """`pt` with every `primitive` op lengthened by one common amount, so its compiled program lasts `target_us` (within
    `tol_us`): a duration-padded arm. The other atoms wait through the extra time, charged by the compiler's own idle, echo and
    detuning model; the primitive's own channel is the record's, unchanged. Solved by secant steps on the program's total
    duration, which grows piecewise linearly with the primitive's; raises if the target is shorter than the program or is
    not reached. The duration is rounded to 1e-6 us, so the point (and its seeds) does not depend on the last digits."""
    rec = make_record(pt)
    d0 = rec["readout"]["duration_us"] if primitive == "measure" else next(p["duration_us"] for p in rec["primitives"] if p["primitive"] == primitive)
    total = lambda d: build(with_duration(pt, primitive, d))[2]["total_duration_us"]
    t0 = build(pt)[2]["total_duration_us"]
    if target_us < t0 - tol_us:
        raise ValueError(f"target {target_us} us is shorter than the program ({t0} us)")
    x0, f0, x1 = d0, t0 - target_us, d0 + 10.0
    for _ in range(iterations):
        f1 = total(x1) - target_us
        if abs(f1) <= tol_us:
            return with_duration(pt, primitive, x1)
        if f1 == f0:
            break
        x0, f0, x1 = x1, f1, round(x1 - f1 * (x1 - x0) / (f1 - f0), 6)
    raise ValueError(f"padding {primitive} did not reach {target_us} us (last {x1} us of {primitive}, off by {f1:+.3g} us)")


def build(pt: Point):
    """Record, experiment documents and (filtered) NativeProgram of a point. L3 reads gate spacing, r_min and move
    heating from the PhysicalParameters document of the point's profile (option `profile`)."""
    if pt.opt("state_dependent") and not (pt.loss and tuple(pt.samplers) == ("ppvm",)):
        raise ValueError("state_dependent changes only the departures, which only PPVM's GeneralizedTableau samples: the point "
                         "needs loss=True and samplers=('ppvm',)")
    rec = make_record(pt)
    kw = dict(corr_loss=pt.opt("corr_loss", True), aod_split=pt.opt("aod_split", True),
              imaging_dephasing=pt.opt("imaging_dephasing", True), physical=ph.to_document(params=point_params(pt)),
              allow=tuple(pt.opt("allow", ())))       # envelope diagnostics to compile anyway (oraql.native.compile.ENVELOPE)
    for k in ("echo", "echo_min_us"):                # the circuit layer's echo choice (ProgramDocument); absent: the record's
        if pt.opt(k) is not None:
            kw[k] = pt.opt(k)
    e = P.memory_experiment(spec_of(pt), pt.rounds, pt.basis, rec, **kw)
    prog = e["native_program"]
    if pt.keep is not None:
        prog = keep_classes(prog, set(pt.keep))
    if pt.opt("class_scale"):
        prog = scale_classes(prog, dict(pt.opt("class_scale")))
    return rec, e, prog


# ------------------------------------------------------------------ decoder-ready circuit
# ------------------------------------------------------------------ sampling
def decoders(pt: Point, spec: MM.MemorySpec | None, circuit: stim.Circuit, loss_free: dict) -> dict:
    """{result name suffix: decoder} for the point; `spec` None is the bare baseline (postselection, no detectors)."""
    n_data = spec.code.n if spec else circuit.num_qubits
    if spec is not None and spec.decoder_name in ("matching", "bposd"):
        low = L.lower(loss_free, "GT")
        cls = DEC.Matching if spec.decoder_name == "matching" else DEC.BpOsd
        return {"": cls(circuit, decoder_ready_text(low, circuit), n_data, seed=pt.seed("dec"), data_rule=spec.erase_data)}
    roles = MM.detector_roles(spec, circuit) if spec else ["stab"] * circuit.num_detectors
    out = {}
    if spec is not None and pt.opt("erasure"):
        out["_erasure"] = DEC.Postselect(circuit, roles, n_data, erasure=True)
    out[""] = DEC.Postselect(circuit, roles, n_data)
    return out


def raw(s: str, pt: Point, prog: dict, loss_free: dict, salt: str = "") -> np.ndarray:
    """Outcomes (shots x measurements, Stim measurement order, 0/1/2 LOST) of sampler `s` (module docstring) on one point's
    program; `stim_hs` is batched by `sample`, so it is not a sampler here."""
    if s == "ppvm" and pt.loss:
        low = L.lower(prog, "GT", L.Config(emit_mode="python_api"))
        return by_slot(L.run_gt_presampled(low, pt.shots, pt.seed(salt + "api")), low)
    if s == "ppvm":
        low = L.lower(loss_free, "GT")
        return by_slot(L.run_gt_stim(low, pt.shots, pt.seed(salt + "ss")), low)
    if s == "api":
        low = L.lower(loss_free, "GT", L.Config(emit_mode="python_api"))
        return by_slot(L.run_gt_api(low, pt.shots, pt.seed(salt + "api0")), low)
    if s == "stim":
        low = L.lower(loss_free, "GT")
        return by_slot(stim.Circuit(low.stim_text).compile_sampler(seed=pt.seed(salt + "stim")).sample(pt.shots).astype(np.int8), low)
    raise ValueError(s)


RESULT = {"ppvm": "ppvm_sample_stim", "api": "ppvm_gt_api_lossfree", "stim": "stim"}     # result name of a loss-free sampler


def sample(pt: Point, prog: dict, circuit: stim.Circuit, spec: MM.MemorySpec | None, salt: str = "") -> dict:
    res = {}
    loss_free = keep_classes(prog, set(CLASSES) - {"loss"})
    decs = decoders(pt, spec, circuit, loss_free)
    main = decs[""]

    def put(name, outcomes):
        for suffix, d in decs.items():
            res[name + suffix] = d.decode(outcomes)

    for s in pt.samplers:
        if s == "ppvm" and pt.loss:
            put("ppvm_gt_api", raw(s, pt, prog, loss_free, salt))
        elif s == "stim_hs":
            low = L.lower(loss_free, "GT")
            sampler = stim.Circuit(low.stim_text).compile_sampler(seed=pt.seed(salt + "hs"))
            parts, done = [], 0
            while done < 50 * pt.shots:
                n = min(1_000_000, 50 * pt.shots - done)
                parts.append(main.decode(by_slot(sampler.sample(n).astype(np.int8), low)))
                done += n
            res["stim_high_stat"] = main.pool(parts)
        elif s in RESULT:
            res[RESULT[s]] = main.decode(raw(s, pt, prog, loss_free, salt))
        else:
            raise ValueError(s)
    return res


BATCH_MAX = 1_000_000          # largest adaptive batch (the outcomes of a batch are held in memory)


def sample_adaptive(pt: Point, prog: dict, circuit: stim.Circuit, spec: MM.MemorySpec | None) -> tuple[dict, dict]:
    """`sample` in batches until the main sampler's logical error has relative SE at most the target of option `adaptive`
    (target, most shots), or the cap is reached. Batch i is the point with `shots` n_i and salt `batch<i>`; the first has the
    point's shots, each next one the shots the current rate says the target needs (at least the first's, at most
    BATCH_MAX and the cap). Returns the pooled results (the decoder's `pool`) and {target_rel_se, max_shots, batches, shots,
    stopped: "target" or "cap"}. Every choice depends only on seeded outcomes, so a rerun repeats it exactly."""
    target, cap = pt.opt("adaptive")
    cap = int(cap)
    parts, done, n = [], 0, min(pt.shots, cap)
    while True:
        parts.append(sample(dataclasses.replace(pt, shots=n), prog, circuit, spec, salt=f"batch{len(parts)}"))
        done += n
        pool = (DEC.Postselect.pool if spec is None or spec.decoder_name == "postselect" else DEC.Correcting.pool)
        pooled = {k: (pool([p[k] for p in parts]) if len(parts) > 1 else parts[0][k]) for k in parts[0]}
        m = main_sampler({"samplers": pooled})
        p, se = m["logical_error"], m["logical_error_se"]
        rel = se / p if p and p > 0 else math.inf
        stopped = "target" if rel <= target else "cap" if done >= cap else None
        if stopped:
            return pooled, dict(target_rel_se=target, max_shots=cap, batches=len(parts), shots=done, stopped=stopped)
        need = 4 * done if math.isinf(rel) else math.ceil(done * (rel / target) ** 2)
        n = int(min(max(need - done, pt.shots), BATCH_MAX, cap - done))


def run_point(pt: Point) -> dict:
    rec, e, prog = build(pt)
    spec = spec_of(pt)
    if pt.opt("adaptive"):
        res, adaptive = sample_adaptive(pt, prog, e["circuit"], spec)
    else:
        res, adaptive = sample(pt, prog, e["circuit"], spec), None
    row = dict(dataclasses.asdict(pt), key=pt.key(), program_ref=program_ref(prog), total_duration_us=prog["total_duration_us"],
               samplers=res)
    if adaptive:
        row["adaptive"] = adaptive
    row["noise_scale"] = pt.scale
    row["classes"] = sorted(pt.keep) if pt.keep else "all"
    if pt.bare:
        bc, bp = P.bare_memory(prog["total_duration_us"], pt.basis, rec)
        bare_pt = dataclasses.replace(pt, samplers=("ppvm",), options=tuple(o for o in pt.options if o[0] not in ("erasure", "code")))
        row["bare"] = sample(bare_pt, bp, bc, None, salt="bare")
    return row
