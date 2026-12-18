"""Run the per-shot reference and the twirled Stim route on the memory circuits and count P_L.

Decoders (the same for both routes):
  422   postselection: accept a shot only if no readout is LOST and every detector is 0;
        failure = logical Z (Z0 Z1) flipped.
  rep3  postselect on no LOST readout, then minimum-weight matching (pymatching) on the detectors,
        with the matching graph taken from the twirled circuit's detector error model at that scale
        (loss removed). failure = matched correction disagrees with the observed logical.
P_L is conditional on acceptance. The discard fraction is also reported.
"""
import time
import numpy as np
import pymatching
import multiprocessing as mp
from .m3_circuits import code_422, code_rep
from .m3_ref import Runner, scaled_params
from .m3_stim import build

CODES = {"422": code_422, "rep3": lambda: code_rep(3),
         "422x": lambda: dict(code_422(x_order=(0, 2, 1, 3)), name="422x")}


def _matcher(circ, scale, hook):
    sc, _ = build(circ, scale, loss=False, hook=False)
    dem = sc.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


def decode_fail(circ, name, matcher, det, obs, accepted):
    """det, obs: boolean arrays over shots, accepted: boolean mask. Returns number of failures among accepted."""
    if name in ("422", "422x"):
        ok = accepted & ~det.any(axis=1)
        return int(obs[ok].sum()), int(accepted.sum())
    pred = matcher.decode_batch(det[accepted].astype(np.uint8))[:, 0].astype(bool)
    return int((pred ^ obs[accepted]).sum()), int(accepted.sum())


def rec_to_det(circ, rec):
    D = np.stack([rec[:, d].sum(1) % 2 for d in circ["detectors"]], axis=1).astype(bool)
    obs = (rec[:, circ["observable"]].sum(1) % 2).astype(bool)
    return D, obs


# ---------------- reference
def _ablated(circ, scale, abl):
    """Reference with one `track` feature changed, to measure how much a twirl term can move P_L.
    abl keys: p_one_data, p_one_anc (leaked readout probability of 1), alone_zero (no extra leak/loss of a
    partner of a gone atom)."""
    prm = scaled_params(scale)
    if abl and abl.get("alone_zero"): prm.alone = (0.0, 0.0)
    po = {}
    if abl:
        for q in circ["data"]:
            if "p_one_data" in abl: po[q] = abl["p_one_data"]
        for q in circ["ancillas"]:
            if "p_one_anc" in abl: po[q] = abl["p_one_anc"]
    return Runner(circ, prm, p_one_atom=po)


def _ref_worker(args):
    name, scale, shots, seed, hook = args[:5]
    abl = args[5] if len(args) > 5 else None
    circ = CODES[name]()
    r = _ablated(circ, scale, abl)
    recs, nf = r.sample_conditional(shots, seed)
    D, obs = rec_to_det(circ, recs)
    acc = ~(recs == 2).any(1)
    matcher = _matcher(circ, scale, hook) if name not in ("422", "422x") else None
    fails, n_acc_f = decode_fail(circ, name, matcher, D, obs, acc)
    return fails, shots - nf + n_acc_f, shots


def run_reference(name, scale, shots, seed=1, workers=4, chunk=None, abl=None):
    chunk = chunk or min(2_000_000, -(-shots // 16))
    jobs = []; left = shots; k = 0
    while left > 0:
        n = min(chunk, left); jobs.append((name, scale, n, seed * 100003 + k, False, abl)); left -= n; k += 1
    t = time.time()
    with mp.Pool(workers) as pool:
        res = pool.map(_ref_worker, jobs, chunksize=1)
    fails = sum(r[0] for r in res); acc = sum(r[1] for r in res); tot = sum(r[2] for r in res)
    return dict(fails=fails, accepted=acc, shots=tot, seconds=time.time() - t)


# ---------------- Stim route
def _stim_worker(args):
    name, scale, shots, seed, hook = args[:5]
    frozen = args[5] if len(args) > 5 else None
    circ = CODES[name]()
    sc, h = build(circ, scale, hook=hook, frozen=frozen)
    matcher = _matcher(circ, scale, hook) if name not in ("422", "422x") else None
    sampler = sc.compile_detector_sampler(seed=seed)
    fails = acc = 0; left = shots
    while left > 0:
        n = min(500_000, left); left -= n
        det, obs = sampler.sample(n, separate_observables=True)
        obs = obs[:, 0]
        accepted = ~det[:, :h].any(axis=1)
        f, a = decode_fail(circ, name, matcher, det[:, h:], obs, accepted)
        fails += f; acc += a
    return fails, acc, shots


def run_stim(name, scale, shots, seed=1, hook=False, workers=4, frozen=None):
    per = max(shots // workers, 1)
    jobs = [(name, scale, per, seed * 7919 + k, hook, frozen) for k in range(workers)]
    t = time.time()
    with mp.Pool(workers) as pool:
        res = pool.map(_stim_worker, jobs)
    fails = sum(r[0] for r in res); acc = sum(r[1] for r in res); tot = sum(r[2] for r in res)
    return dict(fails=fails, accepted=acc, shots=tot, seconds=time.time() - t)
