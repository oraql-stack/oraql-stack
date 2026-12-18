"""Figures for M4. Usage: python -m src.m4_plot   (writes results/m4_summary.png)"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = pd.read_csv("results/m4_ghz.csv", dtype={"subset": str})
a = pd.read_csv("results/m4_ablate.csv", dtype={"subset": str})
sp = pd.read_csv("results/m4_speed.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

cases = ["ghz4", "ghz6", "reset3"]
for i, c in enumerate(cases):
    d = g[g.case == c]
    ax[0].scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(d)), d.z_ref, s=14, alpha=.7, label="vs per-shot ref" if i == 0 else None)
    ax[0].scatter(np.full(len(d), i) + 0.25, d.z_dm, s=14, alpha=.7, marker="x", color="C1", label="vs exact density matrix" if i == 0 else None)
ax[0].axhspan(-3, 3, color="green", alpha=.08); ax[0].axhline(0, color="k", lw=.5)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(cases); ax[0].set_ylabel("z (sigma)")
ax[0].set_title("Shadow-flag encoding on PPVM, 2e7 shots,\nall Z-products at 30x leak and loss"); ax[0].legend(fontsize=8)

lab = []
for i, c in enumerate(cases):
    for j, (enc, df) in enumerate((("flags exact", g), ("independent cells", a[a.encoding == "indep_marginals"]),
                                   ("no repump", a[a.encoding == "no_repump"]))):
        d = df[df.case == c]
        if len(d) == 0: continue
        ax[1].bar(i + 0.27 * (j - 1), d.delta_vs_dm.abs().max(), width=.25, color=f"C{j}", label=enc if i == 0 or (c == "reset3" and enc == "no repump") else None)
ax[1].axhline(3 * g.sigma_ppvm.median(), color="k", ls="--", lw=.8, label="3 sigma statistical")
ax[1].set_yscale("log"); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(cases)
ax[1].set_ylabel("max |PPVM - exact DM| over Z-products"); ax[1].set_title("One missing feature removed at a time"); ax[1].legend(fontsize=8)

nq = sp.tableau_qubits_flags.values
ax[2].loglog(nq, 1e6 / sp.flags_exact, "o-", label="shadow flags (22 helpers per CZ)")
ax[2].loglog(nq, 1e6 / sp.python_per_shot, "s-", label="per-shot Python reference")
ax[2].loglog(nq, 1e6 / sp.lossfree, "^-", label="loss-free on PPVM")
k = np.median((1e6 / sp.flags_exact) / nq ** 2)
xx = np.linspace(nq.min(), nq.max(), 50); ax[2].loglog(xx, k * xx ** 2, "k:", label=f"{k:.1e} us x n_qubits^2")
ax[2].set_xlabel("tableau qubits in the flags program"); ax[2].set_ylabel("microseconds per shot"); ax[2].legend(fontsize=8)
ax[2].set_title("Cost of the helpers (GHZ chains, reset case)")
plt.tight_layout(); plt.savefig("results/m4_summary.png", dpi=130)
print("fit us per shot = %.2e * nq^2" % k)
