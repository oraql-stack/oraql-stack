"""Bar chart of shots per second from results/baseline_speed.csv (4-thread setting)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
df = pd.read_csv("results/baseline_speed.csv")
df = df[df.rayon_threads_setting == 4]
order = ["stim_loss_free", "ppvm_fast_loss_free", "ppvm_fast_with_loss_leak", "ppvm_python_api_with_loss_leak"]
labels = ["Stim, loss-free", "PPVM fast, loss-free", "PPVM fast, loss + leakage", "PPVM Python API, loss + leakage"]
fig, ax = plt.subplots(figsize=(8, 4))
circs = ["ghz10", "repcode_d5_r4", "repcode_d9_r4"]
w = 0.2
for i, (b, l) in enumerate(zip(order, labels)):
    vals = [df[(df.circuit == c) & (df.backend == b)].shots_per_s.iloc[0] for c in circs]
    ax.bar([k + (i - 1.5) * w for k in range(3)], vals, w, label=l)
ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels(["GHZ-10", "rep d=5, 4 rounds", "rep d=9, 4 rounds"])
ax.set_ylabel("shots per second"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
ax.set_title("Baseline speed (4 cores; Stim single thread)")
fig.tight_layout(); fig.savefig("results/baseline_speed.png", dpi=150)
