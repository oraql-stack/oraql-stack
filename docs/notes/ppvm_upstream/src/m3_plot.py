"""Figure and ablation table for the twirled Stim route."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    t = pd.read_csv("results/m3_vs_exact.csv")
    runs = pd.read_csv("results/m3_runs.csv")
    ab = pd.read_csv("results/m3_ablate.csv"); ab["PL"] = ab.fails / ab.accepted; ab["err"] = np.sqrt(ab.fails) / ab.accepted
    st = runs[runs.route == "stim"].set_index(["code", "scale"])
    rows = []
    for _, r in ab.iterrows():
        s = st.loc[(r.code, r.scale)]; pl = s.fails / s.accepted; e = np.sqrt(s.fails) / s.accepted
        base = ab[(ab.scale == r.scale) & (ab.variant == "baseline")].iloc[0]
        rows.append(dict(code=r.code, scale=r.scale, variant=r.variant, PL_ref_variant=r.PL, err=r.err,
                         change_vs_ref_pct=100 * (r.PL / base.PL - 1), PL_stim=pl,
                         gap_to_stim_pct=100 * (r.PL / pl - 1), z_vs_stim=(r.PL - pl) / np.hypot(r.err, e)))
    a = pd.DataFrame(rows); a.to_csv("results/m3_ablate_vs_stim.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for k, code in enumerate(("422", "rep3")):
        g = t[(t.code == code) & (t.route == "M3 twirl")].sort_values("scale")
        ax[k].errorbar(g.scale, g.PL_ref, g.err_ref, fmt="o", label="per-shot reference", capsize=3)
        ax[k].errorbar(g.scale * 1.04, g.PL_stim, g.err_stim, fmt="s", label="twirled Stim", capsize=3)
        if code == "422":
            h = t[(t.code == code) & (t.route == "M3 twirl + ancilla hook")].sort_values("scale")
            ax[k].errorbar(g.scale * 1.08, h.PL_stim, h.err_stim, fmt="^", label="twirl + ancilla hook", capsize=3)
        if code == "rep3":
            fz = t[(t.code == code) & (t.route == "bias-aware frozen twirl")].sort_values("scale")
            ax[k].errorbar(fz.scale * 1.08, fz.PL_stim, fz.err_stim, fmt="^", label="bias-aware frozen twirl", capsize=3)
            u = a[(a.variant == "readout_data_uniform")]
            ax[k].errorbar(u.scale * 0.96, u.PL_ref_variant, u.err, fmt="d", label="reference, data readout uniform", capsize=3)
        ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].set_xlabel("noise scale")
        ax[k].set_title({"422": "[[4,2,2]], postselection", "rep3": "repetition d=3, matching"})
        ax[k].set_ylabel("$P_L$ (accepted shots)"); ax[k].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("results/m3_vs_exact.png", dpi=140)
    return a

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(main().round(4))
