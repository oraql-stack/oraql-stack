"""Merge raw benchmark CSVs into results/baseline_speed.csv with speed-gap factors."""
import csv
rows = []
for thr, f in ((4, "results/baseline_speed_4threads.csv"), (1, "results/baseline_speed_1thread.csv")):
    for r in csv.DictReader(open(f)):
        r["rayon_threads_setting"] = thr
        r["shots_per_s"] = float(r["shots_per_s"])
        rows.append(r)
key = {(r["circuit"], r["backend"], r["rayon_threads_setting"]): r["shots_per_s"] for r in rows}
out = []
for r in rows:
    c, thr = r["circuit"], r["rayon_threads_setting"]
    api = key[(c, "ppvm_python_api_with_loss_leak", thr)]
    fast = key[(c, "ppvm_fast_loss_free", thr)]
    stim = key[(c, "stim_loss_free", thr)]
    out.append(dict(circuit=c, backend=r["backend"], rayon_threads_setting=thr,
                    threads_used=r["threads"], shots_timed=r["shots_timed"],
                    shots_per_s=f"{r['shots_per_s']:.4g}",
                    x_vs_python_api_with_loss=f"{r['shots_per_s']/api:.3g}",
                    x_vs_ppvm_fast_loss_free=f"{r['shots_per_s']/fast:.3g}",
                    x_vs_stim=f"{r['shots_per_s']/stim:.3g}", note=r["note"]))
with open("results/baseline_speed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for o in out:
    if o["rayon_threads_setting"] in (4, 1):
        print(o["circuit"], o["backend"], o["rayon_threads_setting"], o["shots_per_s"], o["x_vs_python_api_with_loss"], o["x_vs_stim"])
