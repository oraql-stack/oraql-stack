# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Data in and out for experimentalists and decoder developers (docs/mcp.md, step 3).

  fit_parameter      which value of one L1 parameter reproduces a measured CZ fidelity
  compare_detectors  predicted against measured detection-event rates and two-point correlations (p_ij)
  export_samples     simulated samples in Stim's shot-data formats, with the DEM, the circuits and a README
  error_budget       an experiment that switches off one channel class at a time; budget() reads its results

Files are read from and written to ORAQL_LAB_DATA (default ~/.oraql-lab/data); a path outside it is refused.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib

import numpy as np
import stim

from oraql.lab import experiment as X
from oraql.lab.programs import CLASSES, by_slot, decoder_ready
from oraql.lab.sinter_ppvm import build, code_spec, lower, physical_params
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM

FORMATS = ("b8", "01")
FIT_QUANTITIES = ("cz_fidelity",)


def data_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("ORAQL_LAB_DATA", pathlib.Path.home() / ".oraql-lab" / "data")).resolve()


def _inside(path: str) -> pathlib.Path:
    root = data_root()
    p = (root / path).resolve()
    if root not in p.parents and p != root:
        raise PermissionError(f"{path!r} is outside the data directory {root} (ORAQL_LAB_DATA)")
    return p


# ------------------------------------------------------------------ fit a parameter to a measurement
def fit_parameter(measured: dict, parameter: str, bounds: tuple[float, float], profile: str | None = None,
                  overrides: dict | None = None, physical: dict | None = None) -> dict:
    """The value of `parameter` that makes the model's CZ average fidelity equal `measured["value"]`, all other
    parameters fixed, and the values at value -/+ se. One number cannot separate parameters: the result says what this
    one parameter would have to be, not that it is the cause."""
    from oraql.pulse import calibration as CAL
    from oraql.pulse import twirl as T
    q = measured.get("quantity", "cz_fidelity")
    if q not in FIT_QUANTITIES:
        raise ValueError(f"quantity {q!r}: supported {list(FIT_QUANTITIES)}")
    pr = physical_params(physical, profile, overrides)
    current = pr.get(parameter)
    lo, hi = float(bounds[0]), float(bounds[1])
    f_model = T.cz_record(params=pr)[1]["F_avg"]

    def solve(f):
        try:
            return float(CAL.infer_from_cz_benchmark(parameter, f, lo, hi, params=pr))
        except ValueError:
            return None
    v, se = float(measured["value"]), float(measured.get("se", 0.0))
    best = solve(v)
    if best is None:
        ends = [T.cz_record(params=pr.replace(**{parameter: b}))[1]["F_avg"] for b in (lo, hi)]
        raise ValueError(f"no {parameter} in [{lo:g}, {hi:g}] gives F_avg = {v:g}: the model spans {min(ends):.5f} to "
                         f"{max(ends):.5f} over those bounds; widen them or fit another parameter")
    a, b = (solve(v - se), solve(v + se)) if se > 0 else (best, best)
    return dict(quantity=q, measured=v, measured_se=se, parameter=parameter, current_value=current, model_value_at_current=f_model,
                fitted_value=best, interval=sorted(x for x in (a, b) if x is not None),
                warning="One measured number fixes one parameter only if all others are right: this is the value "
                        f"{parameter} would need, not a measurement of it. Several parameters can explain the same CZ fidelity.")


# ------------------------------------------------------------------ simulated samples
def _meta(config: dict, level: str) -> dict:
    return X.tasks_for({"base": config, "level": level})[0].json_metadata


def simulate(config: dict, shots: int, level: str = "fast", seed: int = 0) -> dict:
    """Outcomes (Stim measurement order, 0/1/2 LOST), detection events, observable flips and the lost mask of
    `shots` shots of one configuration, with the build (record, experiment, lowered program)."""
    meta = _meta(config, level)
    b = build(meta)
    raw = by_slot(b["run"](b["low"], int(shots), int(seed)), b["low"])
    c = b["experiment"]["circuit"]
    dets, obs, lost = DEC.detection_events(raw, c, np.random.default_rng(seed))
    return dict(meta=meta, build=b, circuit=c, outcomes=raw, dets=dets, obs=obs, lost=lost)


def two_point(dets: np.ndarray) -> np.ndarray:
    """p_ij from detection events: the probability of an independent error flipping exactly detectors i and j,
    p_ij = 1/2 - 1/2 sqrt(1 - 4 (<x_i x_j> - <x_i><x_j>) / (1 - 2<x_i> - 2<x_j> + 4<x_i x_j>))."""
    x = dets.astype(np.float64)
    n = len(x)
    m = x.mean(axis=0)
    xx = (x.T @ x) / n
    num = 4 * (xx - np.outer(m, m))
    den = 1 - 2 * m[:, None] - 2 * m[None, :] + 4 * xx
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 0.5 - 0.5 * np.sqrt(np.clip(1 - num / den, 0, None))
    np.fill_diagonal(p, 0.0)
    return np.nan_to_num(p)


def _read_measured(measured: dict, n_det: int) -> dict:
    if "rates" in measured:
        rates = np.asarray(measured["rates"], float)
        if len(rates) != n_det:
            raise ValueError(f"{len(rates)} measured rates for {n_det} detectors")
        return dict(rates=rates, shots=int(measured["shots"]), dets=None)
    fmt = measured.get("format", "b8")
    if fmt not in FORMATS:
        raise ValueError(f"format {fmt!r}: use {list(FORMATS)}")
    path = _inside(measured["path"])
    if not path.exists():
        raise FileNotFoundError(f"{measured['path']!r} not found under {data_root()}")
    try:
        dets = stim.read_shot_data_file(path=str(path), format=fmt, num_detectors=n_det)
    except ValueError as e:
        raise ValueError(f"{measured['path']!r} does not hold {n_det}-detector shots in format {fmt}: {e}") from e
    return dict(rates=dets.mean(axis=0), shots=len(dets), dets=dets.astype(bool))


def compare_detectors(config: dict, measured: dict, shots: int = 200_000, level: str = "fast", seed: int = 1,
                      top: int = 10) -> dict:
    """Predicted against measured detection-event rates (per detector, with z-scores and a chi-square test) and, when
    measured shots are given, two-point correlations p_ij. `measured`: {"path": file under ORAQL_LAB_DATA, "format":
    "b8" or "01"} with detection events of this circuit, or {"rates": [...], "shots": N}."""
    from scipy import stats as st
    sim = simulate(config, shots, level, seed)
    c = sim["circuit"]
    n_det = c.num_detectors
    meas = _read_measured(measured, n_det)
    p_sim, n_sim = sim["dets"].mean(axis=0), len(sim["dets"])
    p_meas, n_meas = meas["rates"], meas["shots"]
    var = p_sim * (1 - p_sim) / n_sim + p_meas * (1 - p_meas) / n_meas
    z = np.where(var > 0, (p_meas - p_sim) / np.sqrt(np.where(var > 0, var, 1)), 0.0)
    chi2 = float((z ** 2).sum())
    pval = float(st.chi2.sf(chi2, n_det))
    spec = code_spec(sim["meta"]["code"], sim["meta"]["code_options"])
    roles = MM.detector_roles(spec, c)
    coords = c.get_detector_coordinates()
    rows = [dict(detector=i, coords=list(coords.get(i, [])), role=roles[i], predicted=float(p_sim[i]),
                 measured=float(p_meas[i]), z=float(z[i])) for i in range(n_det)]
    out = dict(config=sim["meta"], level=level, simulated_shots=n_sim, measured_shots=n_meas, detectors=n_det,
               chi2=chi2, dof=n_det, p_value=pval, consistent=pval > 0.01,
               largest_deviations=sorted(rows, key=lambda r: -abs(r["z"]))[:top])
    if meas["dets"] is not None:
        pa, pb = two_point(sim["dets"]), two_point(meas["dets"])
        iu = np.triu_indices(n_det, 1)
        d = np.abs(pb - pa)[iu]
        order = np.argsort(-d)[:top]
        out["two_point"] = dict(max_abs_difference=float(d.max(initial=0.0)),
                                largest=[dict(i=int(iu[0][k]), j=int(iu[1][k]), predicted=float(pa[iu][k]),
                                              measured=float(pb[iu][k])) for k in order],
                                note="p_ij differences have no standard error here; compare them with the predicted "
                                     "values and with the per-detector z-scores")
    out["model_notes"] = X.model_notes({"base": config, "level": level})
    return out


# ------------------------------------------------------------------ export samples for a decoder
README = """# Samples exported by oraql-lab

{shots} shots of {code}, {rounds} round(s), basis {basis}, level {level} ({sampler}). Created {created}.

| File | Shape (shots x bits) | Content |
|---|---|---|
| detection_events.{fmt} | {shots} x {D} | detector values (a LOST measurement is replaced by a random bit) |
| observable_flips.{fmt} | {shots} x {O} | logical observable flips |
| erased_detectors.{fmt} | {shots} x {D} | 1 where a measurement of the detector was LOST (an erasure) |
| measurements_lost.{fmt} | {shots} x {M} | 1 where a measurement was LOST, in Stim measurement order |
| model.dem | | detector error model of the loss-free noisy circuit |
| circuit_noisy.stim | | the lowered noisy circuit with the detectors and observables (loss-free) |
| circuit_ideal.stim | | the noiseless memory circuit (detector and observable definitions) |
| metadata.json | | configuration, detector coordinates and roles, the postselection summary |

Read them with Stim, for example:

    import stim
    dets = stim.read_shot_data_file(path="detection_events.{fmt}", format="{fmt}", num_detectors={D})
    obs = stim.read_shot_data_file(path="observable_flips.{fmt}", format="{fmt}", num_observables={O})
    erased = stim.read_shot_data_file(path="erased_detectors.{fmt}", format="{fmt}", num_detectors={D})

Postselection on these samples (reject a shot with any fired detector or any LOST measurement) keeps {kept} shots
with {errors} logical errors: acceptance {acc:.5f}, logical error {pl:.3e}.
"""


def _write(path: pathlib.Path, bits: np.ndarray, fmt: str, kind: str):
    kw = {"num_detectors": bits.shape[1]} if kind == "d" else {"num_observables": bits.shape[1]} if kind == "o" else \
        {"num_measurements": bits.shape[1]}
    stim.write_shot_data_file(data=bits.astype(bool), path=str(path), format=fmt, **kw)


def postselect_summary(dets: np.ndarray, obs: np.ndarray, lost: np.ndarray) -> dict:
    keep = ~dets.any(axis=1) & ~lost.any(axis=1)
    kept, errors = int(keep.sum()), int(obs[keep].any(axis=1).sum())
    return dict(shots=len(dets), kept=kept, errors=errors, acceptance=kept / len(dets) if len(dets) else float("nan"),
                logical_error=errors / kept if kept else float("nan"))


def export_samples(config: dict, shots: int = 100_000, fmt: str = "b8", level: str = "fast", seed: int = 2) -> dict:
    """Write samples of one configuration to a new directory under ORAQL_LAB_DATA/exports (README.md explains the
    files). Returns the directory, the files and their shapes, and the postselection summary of the same samples."""
    if fmt not in FORMATS:
        raise ValueError(f"format {fmt!r}: use {list(FORMATS)}")
    sim = simulate(config, shots, level, seed)
    c, m = sim["circuit"], sim["meta"]
    lost = sim["lost"]
    det_meas = [idx for idx, _ in MM.records(c)[0]]
    erased = np.stack([lost[:, idx].any(axis=1) if len(idx) else np.zeros(len(lost), bool) for idx in det_meas], axis=1) \
        if det_meas else np.zeros((len(lost), 0), bool)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    eid = f"{stamp}-{hashlib.sha256(json.dumps([m, shots, seed], sort_keys=True).encode()).hexdigest()[:8]}"
    d = data_root() / "exports" / eid
    d.mkdir(parents=True)
    _write(d / f"detection_events.{fmt}", sim["dets"], fmt, "d")
    _write(d / f"observable_flips.{fmt}", sim["obs"], fmt, "o")
    _write(d / f"erased_detectors.{fmt}", erased, fmt, "d")
    _write(d / f"measurements_lost.{fmt}", lost, fmt, "m")
    from oraql.lab.programs import keep_classes
    noisy = decoder_ready(lower(keep_classes(sim["build"]["experiment"]["native_program"], set(CLASSES) - {"loss"}), "GT"), c)
    (d / "model.dem").write_text(str(noisy.detector_error_model(approximate_disjoint_errors=True)))
    (d / "circuit_noisy.stim").write_text(str(noisy))
    (d / "circuit_ideal.stim").write_text(str(c))
    summ = postselect_summary(sim["dets"], sim["obs"], lost)
    spec = code_spec(m["code"], m["code_options"])
    coords = c.get_detector_coordinates()
    (d / "metadata.json").write_text(json.dumps(dict(config=m, shots=shots, seed=seed, format=fmt, detectors=c.num_detectors,
                                                     observables=c.num_observables, measurements=lost.shape[1],
                                                     detector_coords={str(k): v for k, v in coords.items()},
                                                     detector_roles=MM.detector_roles(spec, c), postselection=summ),
                                                indent=1))
    (d / "README.md").write_text(README.format(shots=shots, code=m["code"], rounds=m["rounds"], basis=m["basis"], level=level,
                                              sampler="Stim, loss-free" if level == "fast" else "PPVM, with loss",
                                              created=stamp, fmt=fmt, D=c.num_detectors, O=c.num_observables,
                                              M=lost.shape[1], kept=summ["kept"], errors=summ["errors"],
                                              acc=summ["acceptance"], pl=summ["logical_error"]))
    files = sorted(p.name for p in d.iterdir())
    return dict(export_id=eid, dir=str(d), files=files, shots=shots, format=fmt, detectors=c.num_detectors,
                observables=c.num_observables, measurements=lost.shape[1], postselection=summ)


# ------------------------------------------------------------------ logical error budget
def error_budget(config: dict, level: str = "fast", max_shots: int = 10 ** 6, target_rse: float | None = 0.1,
                 decoders: list | None = None) -> dict:
    """The experiment object of a logical error budget: the configuration as is, and once with each channel class
    switched off (classes {c: 0}). Run it with oraql.lab.jobs.start; read it with `budget`."""
    if level == "fast":
        classes = [c for c in CLASSES if c != "loss"]                  # loss is not sampled at level fast
    else:
        classes = list(CLASSES)
    variants = [dict(label="all")] + [dict(label=f"no {c}", classes={c: 0.0}) for c in classes]
    exp = dict(base=config, variants=variants, level=level, max_shots=max_shots, decoders=decoders)
    if target_rse:
        exp["target_rse"] = target_rse
    return exp


def budget(stats) -> list[dict]:
    """Per decoder, rounds and basis: the logical error and acceptance with all noise, and for each channel class the
    values without it, the change, and the share of the logical error it explains, (P_all - P_without) / P_all.
    Shares need not add to 1: the classes interact (a removed error can unmask or mask another)."""
    rows = X.summarize(stats)
    out = []
    keys = sorted({(r["decoder"], r["rounds"], r["basis"]) for r in rows})
    for dec, rd, b in keys:
        g = {r["label"]: r for r in rows if (r["decoder"], r["rounds"], r["basis"]) == (dec, rd, b)}
        if "all" not in g:
            continue
        a = g["all"]
        items = []
        for lab, r in sorted(g.items()):
            if lab == "all":
                continue
            # None (summarize's rule) when either value is missing, or P_all = 0 leaves nothing to share
            known = a["logical_error"] and r["logical_error"] is not None
            share = (a["logical_error"] - r["logical_error"]) / a["logical_error"] if known else None
            items.append(dict(cls=lab.removeprefix("no "), logical_error=r["logical_error"], logical_error_se=r["logical_error_se"],
                              acceptance=r["acceptance"], share_of_logical_error=share,
                              acceptance_gain=None if r["acceptance"] is None or a["acceptance"] is None else r["acceptance"] - a["acceptance"]))
        items.sort(key=lambda x: -(x["share_of_logical_error"] if x["share_of_logical_error"] is not None else -1))
        out.append(dict(decoder=dec, rounds=rd, basis=b, logical_error=a["logical_error"], logical_error_se=a["logical_error_se"],
                        acceptance=a["acceptance"], classes=items,
                        note="share = (P_all - P_without) / P_all; shares need not add to 1"))
    return out
