"""Shots-per-second baseline: Stim, PPVM fast path, PPVM Python API with loss.

Usage: python -m src.baseline_bench [--threads N] [--out results/baseline_speed.csv]
Run from /workspace/files. RAYON_NUM_THREADS is set before ppvm is imported.
"""
import argparse, csv, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--out", default="results/baseline_speed.csv")
ap.add_argument("--api-shots", type=int, default=300)
args = ap.parse_args()
os.environ["RAYON_NUM_THREADS"] = str(args.threads)

import numpy as np
import stim
import ppvm
from ppvm import GeneralizedTableau, StimProgram, sample_stim
from src.baseline_circuits import (ghz_ops, repcode_ops, to_stim,
                                   P_LOSS_CZ, P_LEAK_CZ)

CIRCUITS = {
    "ghz10": (ghz_ops(10), 10),
    "repcode_d5_r4": (repcode_ops(5, 4), 9),
    "repcode_d9_r4": (repcode_ops(9, 4), 17),
}


def best_rate(fn, shots, repeats=3):
    fn(min(shots, 50))  # warm up
    best = 0.0
    for _ in range(repeats):
        t = time.perf_counter(); fn(shots); dt = time.perf_counter() - t
        best = max(best, shots / dt)
    return best


def api_runner(ops, n, with_loss, with_leak, rng):
    """One shot via the Python API, one call per op. Mirrors the brief's per-shot runner."""
    def one_shot():
        tab = GeneralizedTableau(n)
        out = []
        for name, t in ops:
            if name == "H":
                tab.h(*t)
            elif name == "CX":
                tab.cnot(*t)
                if with_loss:
                    for q in t:
                        tab.loss_channel(q, P_LOSS_CZ)
                if with_leak:
                    for q in t:
                        tab.leakage_channel(q, P_LEAK_CZ / 3, 2 * P_LEAK_CZ / 3)
            elif name == "M":
                out += [int(tab.measure(q)) for q in t]
            elif name == "MR":
                for q in t:
                    out.append(int(tab.measure(q)))
                    tab.reset(q)
        return out
    return one_shot


def main():
    rows = []
    def add(circ, backend, shots, rate, note=""):
        rows.append(dict(circuit=circ, backend=backend, threads=args.threads if "ppvm_fast" in backend else 1,
                         shots_timed=shots, shots_per_s=f"{rate:.4g}", note=note))
        print(rows[-1], flush=True)

    for name, (ops, n) in CIRCUITS.items():
        txt0 = to_stim(ops)
        # Stim, loss-free (compile_sampler: bit-parallel reference-frame sampler)
        sc = stim.Circuit(txt0)
        sampler = sc.compile_sampler()
        add(name, "stim_loss_free", 200000, best_rate(lambda s: sampler.sample(s), 200000))
        # PPVM fast path, loss-free (StimProgram + sample_stim, Rust, rayon)
        p0 = StimProgram.parse(txt0)
        add(name, "ppvm_fast_loss_free", 20000,
            best_rate(lambda s: sample_stim(p0, n_qubits=n, num_shots=s, seed=1, as_numpy=True), 20000))
        # PPVM fast path WITH loss / leakage via I_ERROR[...] extended instructions
        p1 = StimProgram.parse(to_stim(ops, with_loss=True))
        add(name, "ppvm_fast_with_loss", 20000,
            best_rate(lambda s: sample_stim(p1, n_qubits=n, num_shots=s, seed=1, as_numpy=True), 20000),
            "I_ERROR[loss] after every CX")
        p2 = StimProgram.parse(to_stim(ops, with_loss=True, with_leak=True))
        add(name, "ppvm_fast_with_loss_leak", 20000,
            best_rate(lambda s: sample_stim(p2, n_qubits=n, num_shots=s, seed=1, as_numpy=True), 20000),
            "I_ERROR[loss] + I_ERROR[leakage] after every CX")
        # PPVM Python API, per-shot, loss channels
        rng = np.random.default_rng(0)
        shot = api_runner(ops, n, True, True, rng)
        add(name, "ppvm_python_api_with_loss_leak", args.api_shots,
            best_rate(lambda s: [shot() for _ in range(s)], args.api_shots, repeats=2),
            "loss_channel + leakage_channel after every CX, one call per op")
        shot0 = api_runner(ops, n, False, False, rng)
        add(name, "ppvm_python_api_loss_free", args.api_shots,
            best_rate(lambda s: [shot0() for _ in range(s)], args.api_shots, repeats=2),
            "same loop, no channels")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

main()
