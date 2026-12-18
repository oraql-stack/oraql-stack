"""Run the encoded CZ noise of m4_status on PPVM's Rust sampler for all nine input statuses and compare the
nine output-cell frequencies with the exact kernel (and so with the section 3 table).
Usage: python -m src.m4_ppvm_cz [shots_per_input]      writes results/m4_cz_ppvm.csv"""
import csv, itertools, sys
import numpy as np
from ppvm import StimProgram, sample_stim
from .leak_model import TrackParams
from .m4_status import Program, cz_noise_exact, spec_cz_kernel, Q, K, L
from .m4_ppvm import ops_to_text, cz_encoder_independent

ST = (Q, K, L)


def run(shots=4_000_000, scale=30.0, encoder=cz_noise_exact, tag="exact", seed=7):
    prm = TrackParams(scale=scale)
    prog = Program(4); encoder(prog, 0, 1, 2, 3, prm)
    rows = []
    for sa, sb in itertools.product(ST, repeat=2):
        pre = []
        for st, a, f in ((sa, 0, 1), (sb, 2, 3)):
            if st in (K, L): pre.append(f"I_ERROR[loss](1.0) {a}")
            if st == L: pre.append(f"I_ERROR[loss](1.0) {f}")
        text = "\n".join(pre + ops_to_text(prog.ops) + ["M 0 1 2 3"]) + "\n"
        codes = sample_stim(StimProgram.parse(text), num_shots=shots, as_numpy=True, seed=seed)
        def stat(a, f): return np.where(a != 2, 0, np.where(f == 2, 2, 1))  # 0 q, 1 k, 2 l
        A = stat(codes[:, 0], codes[:, 1]); B = stat(codes[:, 2], codes[:, 3])
        want = spec_cz_kernel(sa, sb, prm)
        for ia, ib in itertools.product(range(3), repeat=2):
            cell = (ST[ia], ST[ib])
            p = want.get(cell, 0.0)
            freq = np.mean((A == ia) & (B == ib))
            sig = np.sqrt(max(p * (1 - p), 1e-300) / shots)
            rows.append(dict(encoding=tag, scale=scale, input=sa + sb, cell="".join(cell), expected=p, ppvm=freq,
                             sigma=sig, z=(freq - p) / sig if p > 0 or freq > 0 else 0.0))
    return rows


if __name__ == "__main__":
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000_000
    rows = run(shots) + run(shots, encoder=cz_encoder_independent, tag="independent_marginals")
    with open("results/m4_cz_ppvm.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for tag in ("exact", "independent_marginals"):
        zs = [abs(r["z"]) for r in rows if r["encoding"] == tag]
        print(tag, "cells", len(zs), "max|z| %.2f" % max(zs))
