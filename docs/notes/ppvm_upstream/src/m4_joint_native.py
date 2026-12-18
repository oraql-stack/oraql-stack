"""Prototype check of the proposed PPVM instructions on branch `leak-loss-prototype`
(I_ERROR[leak_loss_joint], I_ERROR[reset_leakage]). Needs the wheel built from that branch.
  correctness: GHZ-4, GHZ-6 and the reset case at 30x, native program vs the exact density matrix
  negative control: same circuits with independent per-atom channels (today's best effort)
  speed: native joint vs independent channels vs loss-free
Usage: python -m src.m4_joint_native [shots]    writes results/m4_joint_check.csv, results/m4_joint_speed.csv"""
import csv, sys, time
import numpy as np
from ppvm import StimProgram, sample_stim
from .leak_model import TrackParams, ghz_chain, reset_case, CELLS
from .leak_dm import run_dm, zproducts
from .m4_ppvm import _fmt, Accum
from .m4_speed import lossfree_text, rate

SCALE = 30.0


def program(n, ops, prm, mode):
    """mode: 'joint' (new channel + repump tag) or 'indep' (today: independent per-atom channels, R skips leaked)."""
    p = prm.s_leak1(); pauli2 = ",".join(_fmt(x) for x in prm.pauli2)
    cells = [x * prm.scale for x in prm.cells]; al = [x * prm.scale for x in prm.alone]
    lines = []
    for op in ops:
        if op[0] == "H":
            lines += [f"H {op[1]}", f"I_ERROR[leakage]({_fmt(p/3)},{_fmt(2*p/3)}) {op[1]}"]
        elif op[0] == "RESET":
            if mode == "joint": lines.append(f"I_ERROR[reset_leakage] {op[1]}")
            lines.append(f"R {op[1]}")
        elif op[0] == "CZ":
            a, b = op[1], op[2]
            lines += [f"CZ {a} {b}", f"PAULI_CHANNEL_2({pauli2}) {a} {b}"]
            if mode == "joint":
                args = cells + al + al + [prm.p_one]
                lines.append("I_ERROR[leak_loss_joint](" + ",".join(_fmt(x) for x in args) + f") {a} {b}")
            else:
                # marginals of the table: leak 4.47e-4, loss 8.15e-4 per atom, independent
                for q in (a, b):
                    lines += [f"I_ERROR[leakage]({_fmt(4.47e-4*prm.scale/3)},{_fmt(2*4.47e-4*prm.scale/3)}) {q}",
                              f"I_ERROR[loss]({_fmt(8.15e-4*prm.scale)}) {q}"]
    lines += [f"M({_fmt(prm.readout_flip)}) {q}" for q in range(n)]
    return "\n".join(lines) + "\n"


def sample_s(text, n, shots, seed0, chunk=500_000):
    prog = StimProgram.parse(text); acc = Accum(n); done = k = 0
    while done < shots:
        m = min(chunk, shots - done)
        c = sample_stim(prog, num_shots=m, as_numpy=True, seed=seed0 + k).astype(float)
        acc.add(np.where(c >= 2, 0.0, 1.0 - 2.0 * c)); done += m; k += 1
    return acc.result()


def main():
    shots = int(float(sys.argv[1])) if len(sys.argv) > 1 else 20_000_000
    prm = TrackParams(scale=SCALE, readout_loss=0.0)
    cases = {"ghz4": ghz_chain(4), "ghz6": ghz_chain(6), "reset3": reset_case()}
    rows = []
    for name, (n, ops) in cases.items():
        dm = zproducts(run_dm(n, ops, prm), n, prm)
        for mode in ("joint", "indep"):
            res = sample_s(program(n, ops, prm, mode), n, shots, 100)
            z = []
            for sub, (m, se) in res.items():
                z.append((m - dm[sub]) / se)
                rows.append(dict(case=name, mode=mode, subset="".join(map(str, sub)), shots=shots, dm=dm[sub], mean=m,
                                 sigma=se, z=(m - dm[sub]) / se, delta=m - dm[sub]))
            print(f"{name} {mode:5s}: max|z| = {max(map(abs, z)):7.2f} over {len(z)} Z-products", flush=True)
    with open("results/m4_joint_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    speed = []
    cases.update({"ghz10": ghz_chain(10), "ghz20": ghz_chain(20)})
    for name, (n, ops) in cases.items():
        r = dict(case=name, atoms=n)
        r["lossfree"] = rate(lossfree_text(n, ops), 1_000_000)
        r["indep"] = rate(program(n, ops, prm, "indep"), 1_000_000)
        r["joint"] = rate(program(n, ops, prm, "joint"), 1_000_000)
        r["joint_over_indep"] = r["joint"] / r["indep"]; r["joint_over_lossfree"] = r["joint"] / r["lossfree"]
        speed.append(r); print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open("results/m4_joint_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=speed[0].keys()); w.writeheader(); w.writerows(speed)


if __name__ == "__main__":
    main()
