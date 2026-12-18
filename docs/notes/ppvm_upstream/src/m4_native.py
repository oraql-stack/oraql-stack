"""What PPVM's native `I_ERROR[leakage]` (pinned bit) already gives, and where it differs from `track`.
  1. covered part: Raman-type leak after H, gates skip, single readout, Pauli noise skipping a leaked partner
     (GHZ chains, no CZ leak/loss, no resets) vs the exact density matrix
  2. one micro-case per missing feature, native vs shadow flags vs the section 3 semantics (analytic)
Usage: python -m src.m4_native [shots]       writes results/m4_native.csv and results/m4_features.csv"""
import csv, sys
import numpy as np
from ppvm import StimProgram, sample_stim
from .leak_model import TrackParams, ghz_chain
from .leak_dm import run_dm, zproducts
from .m4_ppvm import _fmt, Accum, to_s, sample_codes

SCALE = 30.0


def native_text(n, ops, prm):
    p = prm.s_leak1()
    pauli2 = ",".join(_fmt(x) for x in prm.pauli2)
    lines = []
    for op in ops:
        if op[0] == "H":
            lines += [f"H {op[1]}", f"I_ERROR[leakage]({_fmt(p / 3)},{_fmt(2 * p / 3)}) {op[1]}"]
        elif op[0] == "CZ":
            lines += [f"CZ {op[1]} {op[2]}", f"PAULI_CHANNEL_2({pauli2}) {op[1]} {op[2]}"]
    lines += [f"M({_fmt(prm.readout_flip)}) {q}" for q in range(n)]
    return "\n".join(lines) + "\n"


def covered(shots):
    rows = []
    prm = TrackParams(scale=SCALE, cells=(0.0,) * 8, alone=(0.0, 0.0), readout_loss=0.0)
    for name, n in (("ghz4", 4), ("ghz6", 6)):
        _, ops = ghz_chain(n)
        text = native_text(n, ops, prm)
        acc = Accum(n); done = 0; k = 0
        while done < shots:
            m = min(500_000, shots - done)
            codes = sample_codes(text, m, 40 + k)
            acc.add(1.0 - 2.0 * codes.astype(float)); done += m; k += 1
        res = acc.result(); dm = zproducts(run_dm(n, ops, prm), n, prm)
        for sub, (mean, se) in res.items():
            rows.append(dict(case=name, subset="".join(map(str, sub)), shots=shots, dm=dm[sub], native=mean,
                             sigma=se, z_dm=(mean - dm[sub]) / se, delta=mean - dm[sub]))
        print(name, "covered part, native leakage vs DM: max|z| %.2f" % max(abs(r["z_dm"]) for r in rows if r["case"] == name))
    return rows


def run_text(text, shots, seed=3):
    return sample_stim(StimProgram.parse(text), num_shots=shots, as_numpy=True, seed=seed)


def features(shots):
    out = []
    rng = np.random.default_rng(5)

    def add(feature, case, observable, spec, runs):
        for route, vals in runs.items():
            v, se = vals
            out.append(dict(feature=feature, case=case, observable=observable, route=route, spec=spec, value=v, sigma=se,
                            z=(v - spec) / se if se > 0 else (0.0 if abs(v - spec) < 1e-12 else float('inf'))))

    def mean_se(x): return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))

    # --- per-readout Bernoulli: leak with p, then read the same atom twice
    for p in (SCALE * 1.5e-4, 0.3):
        s1 = 1 - 2 * (2 / 3)                      # mean of one leaked read
        spec_pair = (1 - p) + p * s1 ** 2         # <s1 s2>
        nat = run_text(f"I_ERROR[leakage]({_fmt(p / 3)},{_fmt(2 * p / 3)}) 0\nM 0\nM 0\n", shots)
        c = run_text(f"I_ERROR[loss]({_fmt(p)}) 0\nM 0\nM 0\nM 1\n", shots)
        r1 = to_s(np.stack([c[:, 0], c[:, 2]], 1), 1, TrackParams(), rng)[:, 0]
        r2 = to_s(np.stack([c[:, 1], c[:, 2]], 1), 1, TrackParams(), rng)[:, 0]
        s_flag = r1 * r2
        s_nat = (1 - 2.0 * nat[:, 0]) * (1 - 2.0 * nat[:, 1])
        add("per-readout Bernoulli bias", f"leak p={p:.3g}, same atom read twice", "<s1 s2>", spec_pair,
            {"native leakage (pinned bit)": mean_se(s_nat), "shadow flags (post-processing)": mean_se(s_flag)})
    # --- loss on a leaked atom (covered): leak then loss p
    p = 0.3
    nat = run_text("I_ERROR[leakage](0.0,1.0) 0\nI_ERROR[loss](0.3) 0\nM 0\n", shots)
    add("loss overwrites leak (covered)", "leaked atom, then loss p=0.3", "P(LOST)", p,
        {"native leakage (pinned bit)": mean_se((nat[:, 0] == 2).astype(float))})
    # --- correlated_loss with a leaked partner takes the both-present branch
    nat = run_text("I_ERROR[leakage](0.0,1.0) 0\nI_ERROR[correlated_loss](0.0,0.5,1.0) 0 1\nM 1\n", shots)
    add("p2 branch for a leaked partner", "partner leaked, correlated_loss(0,0.5,1) a b", "P(b LOST)", 1.0,
        {"native correlated_loss": mean_se((nat[:, 0] == 2).astype(float))})
    nat = run_text("I_ERROR[loss](1.0) 0\nI_ERROR[correlated_loss](0.0,0.5,1.0) 0 1\nM 1\n", shots)
    add("p2 branch for a leaked partner", "partner lost (control), same channel", "P(b LOST)", 1.0,
        {"native correlated_loss": mean_se((nat[:, 0] == 2).astype(float))})
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000_000
    write("results/m4_native.csv", covered(shots))
    f = features(5_000_000)
    write("results/m4_features.csv", f)
    for r in f: print(r["feature"], "|", r["case"], "|", r["route"], "| spec %.4g got %.4g z %.1f" % (r["spec"], r["value"], r["z"]))
