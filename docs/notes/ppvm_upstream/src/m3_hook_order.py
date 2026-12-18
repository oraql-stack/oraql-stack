"""Ancilla-hook test: [[4,2,2]] with the XXXX check visiting data in order 0,2,1,3. An XXXX ancilla that
leaks after its second CZ leaves X0 X2 (the logical X2, which flips Z0 Z1 undetected) on the data with
probability 1/2. Results in results/m3_hook_order.csv."""
import csv
from .m3_run import run_reference, run_stim

def main():
    with open("results/m3_hook_order.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code", "scale", "route", "fails", "accepted", "shots", "seconds"]); w.writeheader()
        for s in (1.0, 0.25):
            for route in ("ref", "stim", "stim_hook"):
                if route == "ref": r = run_reference("422x", s, 8_000_000, seed=31)
                else: r = run_stim("422x", s, 1_000_000_000, seed=17, hook=(route == "stim_hook"))
                w.writerow(dict(code="422x", scale=s, route=route, **r)); f.flush(); print(s, route, r["fails"] / r["accepted"], r["fails"], flush=True)

if __name__ == "__main__":
    main()
