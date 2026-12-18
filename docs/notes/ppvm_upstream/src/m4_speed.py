"""Shots per second of the shadow-flag encoding on PPVM's Rust sampler vs a loss-free program and a
native-leakage best-effort program (independent per-atom channels), plus the per-shot Python reference.
Usage: python -m src.m4_speed        writes results/m4_speed.csv   (4 cores, all rayon threads)"""
import csv, time
import numpy as np
from ppvm import StimProgram, sample_stim
from .leak_model import TrackParams, ghz_chain, reset_case
from .leak_ref import run_shot
from .m4_ppvm import compile_flags, _fmt
from .m4_native import native_text


def rate(text, shots, reps=3):
    prog = StimProgram.parse(text)
    sample_stim(prog, num_shots=min(shots, 20000), as_numpy=True, seed=1)      # warm-up
    best = 0.0
    for r in range(reps):
        t = time.perf_counter(); sample_stim(prog, num_shots=shots, as_numpy=True, seed=2 + r)
        best = max(best, shots / (time.perf_counter() - t))
    return best


def lossfree_text(n, ops):
    lines = []
    for op in ops:
        if op[0] == "H": lines.append(f"H {op[1]}")
        elif op[0] == "CZ": lines.append(f"CZ {op[1]} {op[2]}")
        elif op[0] == "RESET": lines.append(f"R {op[1]}")
    lines.append("M " + " ".join(map(str, range(n))))
    return "\n".join(lines) + "\n"


def native_best_effort(n, ops, prm):
    """native instructions only: leakage after H, per atom leakage + loss after CZ, R skips leaked atoms."""
    p = prm.s_leak1(); pk = 4.47e-4 * prm.scale; pl = 8.15e-4 * prm.scale
    lines = []
    for op in ops:
        if op[0] == "H": lines += [f"H {op[1]}", f"I_ERROR[leakage]({_fmt(p/3)},{_fmt(2*p/3)}) {op[1]}"]
        elif op[0] == "CZ":
            lines += [f"CZ {op[1]} {op[2]}"]
            for q in op[1:]:
                lines += [f"I_ERROR[leakage]({_fmt(pk/3)},{_fmt(2*pk/3)}) {q}", f"I_ERROR[loss]({_fmt(pl)}) {q}"]
        elif op[0] == "RESET": lines.append(f"R {op[1]}")
    lines.append("M " + " ".join(map(str, range(n))))
    return "\n".join(lines) + "\n"


def python_reference_rate(n, ops, prm, shots=3000):
    rng = np.random.default_rng(0); t = time.perf_counter()
    for _ in range(shots): run_shot(n, ops, prm, rng)
    return shots / (time.perf_counter() - t)


def main():
    prm = TrackParams(scale=30.0)
    cases = {"ghz4": ghz_chain(4), "ghz6": ghz_chain(6), "ghz10": ghz_chain(10), "ghz20": ghz_chain(20), "reset3": reset_case()}
    rows = []
    for name, (n, ops) in cases.items():
        ncz = sum(1 for o in ops if o[0] == "CZ"); nrs = sum(1 for o in ops if o[0] == "RESET")
        flags, nq = compile_flags(n, ops, prm)
        r = dict(case=name, atoms=n, cz=ncz, resets=nrs, tableau_qubits_flags=nq,
                 lossfree=rate(lossfree_text(n, ops), 1_000_000),
                 native_best_effort=rate(native_best_effort(n, ops, prm), 1_000_000),
                 flags_exact=rate(flags, 300_000 if n >= 10 else 1_000_000),
                 python_per_shot=python_reference_rate(n, ops, prm, 1500 if n >= 10 else 3000))
        r["flags_over_python"] = r["flags_exact"] / r["python_per_shot"]
        r["flags_over_lossfree"] = r["flags_exact"] / r["lossfree"]
        r["native_over_flags"] = r["native_best_effort"] / r["flags_exact"]
        rows.append(r); print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open("results/m4_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
