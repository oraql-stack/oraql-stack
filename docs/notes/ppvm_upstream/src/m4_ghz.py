"""Shadow-flag encoding on PPVM's Rust sampler vs the per-shot reference and the exact density matrix.
Usage: python -m src.m4_ghz [shots]
Writes results/m4_ghz.csv (the encoding) and results/m4_ablate.csv (one missing feature removed at a time).
z_ref = (ppvm - per-shot ref) / sqrt(sigma_ppvm^2 + sigma_ref^2), z_dm = (ppvm - dm) / sigma_ppvm."""
import csv, sys, time
import numpy as np
import pandas as pd
from .leak_model import TrackParams, ghz_chain, reset_case
from .leak_dm import run_dm, zproducts
from .m4_ppvm import run_flags, cz_encoder_independent
from .m4_status import cz_noise_exact

CASES = {"ghz4": ghz_chain(4), "ghz6": ghz_chain(6), "reset3": reset_case()}
SCALE = 30.0


def rows_for(tag, case, shots, ref, seed, **kw):
    n, ops = CASES[case]
    prm = TrackParams(scale=SCALE)
    t0 = time.time()
    res, text, nq = run_flags(n, ops, prm, shots, seed=seed, **kw)
    dm = zproducts(run_dm(n, ops, prm), n, prm)
    rows = []
    for sub, (m, se) in res.items():
        key = "".join(map(str, sub))
        r = ref[(case, key)]
        rows.append(dict(encoding=tag, case=case, atoms=n, tableau_qubits=nq, subset=key, scale=SCALE, shots=shots,
                         dm=dm[sub], pershot_ref=r["pershot"], sigma_ref=r["sigma"], ppvm=m, sigma_ppvm=se,
                         z_ref=(m - r["pershot"]) / np.hypot(se, r["sigma"]), z_dm=(m - dm[sub]) / se,
                         delta_vs_dm=m - dm[sub]))
    print(f"{tag:14s} {case:7s} qubits {nq:4d} max|z_ref| {max(abs(r['z_ref']) for r in rows):5.2f} "
          f"max|z_dm| {max(abs(r['z_dm']) for r in rows):6.2f}  {time.time()-t0:.0f}s", flush=True)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def main(shots=20_000_000):
    d = pd.read_csv("results/ref_vs_dm.csv")
    ref = {(r.case, str(r.subset)): dict(pershot=r.pershot, sigma=r.sigma) for r in d.itertuples()}
    # subset strings in the csv lose leading zeros only for pandas ints, so re-read as str
    d = pd.read_csv("results/ref_vs_dm.csv", dtype={"subset": str})
    ref = {(r.case, r.subset): dict(pershot=r.pershot, sigma=r.sigma) for r in d.itertuples()}
    main_rows = []
    for k, case in enumerate(CASES):
        main_rows += rows_for("flags_exact", case, shots, ref, seed=100 + 10 * k)
    write("results/m4_ghz.csv", main_rows)
    ab = []
    for k, case in enumerate(CASES):
        ab += rows_for("indep_marginals", case, shots, ref, seed=500 + 10 * k, cz_encoder=cz_encoder_independent)
    ab += rows_for("no_repump", "reset3", shots, ref, seed=900, reset_mode="plain")
    write("results/m4_ablate.csv", ab)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000_000)
