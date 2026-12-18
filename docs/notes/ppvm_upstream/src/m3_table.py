"""Build results/m3_vs_exact.csv from results/m3_runs.csv."""
import numpy as np, pandas as pd

def main():
    d = pd.read_csv("results/m3_runs.csv")
    d["PL"] = d.fails / d.accepted
    d["err"] = np.sqrt(d.fails.clip(lower=1)) / d.accepted
    d["accept_frac"] = d.accepted / d.shots
    rows = []
    for (code, s), g in d.groupby(["code", "scale"]):
        ref = g[g.route == "ref"].iloc[0]
        for route in ("stim", "stim_hook", "stim_frozen"):
            if (g.route == route).sum() == 0: continue
            x = g[g.route == route].iloc[0]
            diff = x.PL - ref.PL; sig = np.hypot(x.err, ref.err)
            z = diff / sig; rel = diff / ref.PL
            rows.append(dict(code=code, scale=s, route={"stim": "M3 twirl", "stim_hook": "M3 twirl + ancilla hook", "stim_frozen": "bias-aware frozen twirl"}[route],
                             PL_ref=ref.PL, err_ref=ref.err, fails_ref=ref.fails, PL_stim=x.PL, err_stim=x.err,
                             fails_stim=x.fails, diff=diff, z=z, rel_diff=rel,
                             within_2sigma=abs(z) <= 2, within_10pct=abs(rel) <= 0.10,
                             passes=(abs(z) <= 2) or (abs(rel) <= 0.10),
                             accept_ref=ref.accept_frac, accept_stim=x.accept_frac))
    t = pd.DataFrame(rows).sort_values(["code", "route", "scale"], ascending=[True, True, False])
    t.to_csv("results/m3_vs_exact.csv", index=False)
    return t

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(main().drop(columns=["fails_ref", "fails_stim"]).round(6))
