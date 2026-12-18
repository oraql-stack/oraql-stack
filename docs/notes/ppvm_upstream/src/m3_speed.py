"""Shots per second: Python per-shot reference vs the twirled Stim route (same circuits, scale 1).
Run on an idle machine. Rows: single core and 4 workers; Stim sampling alone and with decoding."""
import time, csv
import numpy as np
import multiprocessing as mp
from .m3_circuits import code_422, code_rep
from .m3_ref import Runner, scaled_params
from .m3_stim import build
from .m3_run import CODES, _matcher, decode_fail

def _ref(args):
    name, n, seed = args
    r = Runner(CODES[name](), scaled_params(1.0)); t = time.time(); r.sample(n, seed); return time.time() - t

def _stim(args):
    name, n, seed, dec = args
    circ = CODES[name](); sc, h = build(circ, 1.0)
    m = _matcher(circ, 1.0, False) if (dec and name != "422") else None
    s = sc.compile_detector_sampler(seed=seed); t = time.time(); left = n
    while left > 0:
        k = min(500_000, left); left -= k
        det, obs = s.sample(k, separate_observables=True)
        if dec: decode_fail(circ, name, m, det[:, h:], obs[:, 0], ~det[:, :h].any(axis=1))
    return time.time() - t

def main():
    rows = []
    for name in ("422", "rep3"):
        for workers in (1, 4):
            n_ref = 3000 * workers; n_stim = 20_000_000 * workers
            with mp.Pool(workers) as p:
                t = time.time(); p.map(_ref, [(name, 3000, k) for k in range(workers)]); dt_ref = time.time() - t
                t = time.time(); p.map(_stim, [(name, 20_000_000, k, True) for k in range(workers)]); dt_stim = time.time() - t
                t = time.time(); p.map(_stim, [(name, 20_000_000, k, False) for k in range(workers)]); dt_raw = time.time() - t
            rows.append(dict(code=name, workers=workers, python_ref_shots_per_s=n_ref / dt_ref,
                             stim_shots_per_s_with_decode=n_stim / dt_stim, stim_shots_per_s_sampling_only=n_stim / dt_raw,
                             speedup_with_decode=(n_stim / dt_stim) / (n_ref / dt_ref),
                             speedup_sampling_only=(n_stim / dt_raw) / (n_ref / dt_ref)))
            print(rows[-1], flush=True)
    with open("results/m3_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
