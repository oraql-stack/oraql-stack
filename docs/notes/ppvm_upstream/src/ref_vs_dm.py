"""Compare the per-shot reference with the density-matrix reference.
Usage: python -m src.ref_vs_dm [shots]   (run from /workspace/files)
Writes results/ref_vs_dm.csv; z = (mc - dm)/sigma with sigma the per-shot standard error."""
import sys, csv, time
import numpy as np
from multiprocessing import Pool
from .leak_model import TrackParams, ghz_chain, reset_case
from .leak_ref import estimate
from .leak_dm import run_dm, zproducts

CASES = {"ghz4": ghz_chain(4), "ghz6": ghz_chain(6), "reset3": reset_case()}


def _job(args):
    name, shots, seed, scale = args
    n, ops = CASES[name]
    return estimate(n, ops, TrackParams(scale=scale), shots, seed)


def main(shots=400_000, scale=30.0, workers=4, out="results/ref_vs_dm.csv"):
    jobs = [(name, shots // workers, 1000 * i + k, scale)
            for k, name in enumerate(CASES) for i in range(workers)]
    t0 = time.time()
    with Pool(workers) as p:
        res = p.map(_job, jobs)
    rows = []
    for k, name in enumerate(CASES):
        n, ops = CASES[name]
        prm = TrackParams(scale=scale)
        dm = zproducts(run_dm(n, ops, prm), n, prm)
        parts = res[k * workers:(k + 1) * workers]
        for sub in dm:
            m = np.mean([r[sub][0] for r in parts])
            se = np.sqrt(sum(r[sub][1] ** 2 for r in parts)) / workers
            z = (m - dm[sub]) / se if se > 0 else 0.0
            rows.append(dict(case=name, atoms=n, subset="".join(map(str, sub)), scale=scale,
                             shots=shots, dm=dm[sub], pershot=m, sigma=se, z=z))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for name in CASES:
        zs = [abs(r["z"]) for r in rows if r["case"] == name]
        print(name, "n_comp", len(zs), "max|z| %.2f" % max(zs), "rms z %.2f" % np.sqrt(np.mean(np.square(zs))))
    print("time %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400_000)
