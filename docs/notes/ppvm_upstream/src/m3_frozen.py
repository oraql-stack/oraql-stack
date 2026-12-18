"""Bias-aware twirl for a Z-basis memory whose atoms are Z eigenstates (repetition code): a leaked atom
is stuck at its value 0 (lemma M2: a skipped CZ equals CZ with the atom in |m>, m = 0) and reads 1 with
probability 2/3. Encoded as a readout flip flag with probability 2/3 on data and ancillas, no Pauli at the
leak. Appends to results/m3_runs.csv as route `stim_frozen`."""
import csv
from .m3_run import run_stim
from .m3_compare import STIM_SHOTS, OUT

def main():
    done = {(r["code"], r["scale"], r["route"]) for r in csv.DictReader(open(OUT))}
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code", "scale", "route", "fails", "accepted", "shots", "seconds"])
        for s in (1.0, 0.5, 0.25, 0.125):
            if ("rep3", str(s), "stim_frozen") in done: continue
            r = run_stim("rep3", s, STIM_SHOTS, seed=int(1000 * s) + 11, frozen=(2 / 3, 2 / 3))
            w.writerow(dict(code="rep3", scale=s, route="stim_frozen", **r)); f.flush(); print(s, r, flush=True)

if __name__ == "__main__":
    main()
