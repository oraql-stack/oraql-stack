"""Which twirl term explains the rep3 gap? Change one `track` feature at a time in the reference and
measure P_L again (same decoder). Appends to results/m3_ablate.csv."""
import csv, os
from .m3_run import run_reference

ABL = {"baseline": None, "readout_data_uniform": dict(p_one_data=0.5), "readout_anc_uniform": dict(p_one_anc=0.5),
       "readout_all_uniform": dict(p_one_data=0.5, p_one_anc=0.5), "no_alone_rule": dict(alone_zero=True)}
SHOTS = {1.0: 100_000_000, 0.25: 400_000_000}
OUT = "results/m3_ablate.csv"

def main():
    new = not os.path.exists(OUT)
    done = set()
    if not new: done = {(r["code"], r["scale"], r["variant"]) for r in csv.DictReader(open(OUT))}
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code", "scale", "variant", "fails", "accepted", "shots", "seconds"])
        if new: w.writeheader()
        for s in (1.0, 0.25):
            for v, a in ABL.items():
                if ("rep3", str(s), v) in done: continue
                r = run_reference("rep3", s, SHOTS[s], seed=555, abl=a)   # same seed: common random numbers
                w.writerow(dict(code="rep3", scale=s, variant=v, **r)); f.flush(); print(s, v, r, flush=True)

if __name__ == "__main__":
    main()
