"""Driver: P_L of the per-shot reference and the twirled Stim route, codes x scales.
Appends rows to results/m3_runs.csv (resumable), then m3_table.py builds m3_vs_exact.csv."""
import csv, os, sys
from .m3_run import run_reference, run_stim

OUT = "results/m3_runs.csv"
SCALES = (1.0, 0.5, 0.25, 0.125)
REF_SHOTS = {"422": {1.0: 20_000_000, 0.5: 60_000_000, 0.25: 200_000_000, 0.125: 600_000_000},
             "rep3": {1.0: 20_000_000, 0.5: 60_000_000, 0.25: 200_000_000, 0.125: 600_000_000}}
STIM_SHOTS = 2_000_000_000


def done():
    if not os.path.exists(OUT): return set()
    return {(r["code"], r["scale"], r["route"]) for r in csv.DictReader(open(OUT))}


def main():
    d = done(); new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code", "scale", "route", "fails", "accepted", "shots", "seconds"])
        if new: w.writeheader()
        for code in ("422", "rep3"):
            for s in SCALES:
                for route in ("stim", "stim_hook", "ref"):
                    if (code, str(s), route) in d: continue
                    if route == "ref":
                        r = run_reference(code, s, REF_SHOTS[code][s], seed=int(1000 * s) + 7)
                    else:
                        r = run_stim(code, s, STIM_SHOTS, seed=int(1000 * s) + 3, hook=(route == "stim_hook"))
                    w.writerow(dict(code=code, scale=s, route=route, **r)); f.flush()
                    print(code, s, route, r, flush=True)


if __name__ == "__main__":
    main()
