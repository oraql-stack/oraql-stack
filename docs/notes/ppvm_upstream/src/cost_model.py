"""Cost model for the three routes, compared with the measured speeds.
Usage: python -m src.cost_model     writes results/cost_model.csv and results/cost_model.png

Each model has one or two parameters, fitted on the smallest and largest measured case and
used to predict the held-out cases (the deviation is therefore out of sample).
  python per-shot reference : t = a + b * n_steps          (n_steps = ops + final readouts)
  shadow flags on PPVM      : t = c * n_tab^2              (n_tab = tableau qubits with helpers)
  native fast path (proxy)  : t = k * n_lines * n_atoms^0  (instruction lines, independent channels)
  twirled Stim frame        : t = k * targets + t0         (gate and noise targets in the Stim circuit)
"""
import csv, json
import numpy as np
import stim
from .leak_model import ghz_chain, reset_case

M4 = list(csv.DictReader(open("results/m4_speed.csv")))
CASES = {"ghz4": ghz_chain(4), "ghz6": ghz_chain(6), "ghz10": ghz_chain(10), "ghz20": ghz_chain(20), "reset3": reset_case()}
FIT = ("ghz4", "ghz20")


def f(r, k): return float(r[k])


def steps(n, ops): return len(ops) + n


def native_lines(n, ops):
    """lines in the native best-effort program: gate, plus 1 line per H, 4 per CZ (leak+loss x 2 atoms) + final M"""
    return sum(1 + (1 if o[0] == "H" else 4 if o[0] == "CZ" else 0) for o in ops) + 1


def fit_lin(x, t, idx):  # t = a + b x through the two fit points
    b = (t[idx[1]] - t[idx[0]]) / (x[idx[1]] - x[idx[0]]); return t[idx[0]] - b * x[idx[0]], b


def main():
    rows = []
    names = [r["case"] for r in M4]
    t = {k: {r["case"]: 1e6 / f(r, k) for r in M4} for k in ("python_per_shot", "flags_exact", "native_best_effort", "lossfree")}
    nst = {c: steps(*CASES[c]) for c in names}
    ntab = {r["case"]: f(r, "tableau_qubits_flags") for r in M4}
    nln = {c: native_lines(*CASES[c]) for c in names}
    # python per-shot, linear in steps
    a, b = fit_lin(nst, t["python_per_shot"], FIT)
    # flags: t = c n_tab^2, c = geometric mean over the two fit points
    c = np.sqrt(np.prod([t["flags_exact"][k] / ntab[k] ** 2 for k in FIT]))
    # native proxy: t = t0 + k*lines
    a_n, k_n = fit_lin(nln, t["native_best_effort"], FIT)
    out = []
    for cs in names:
        py_p = a + b * nst[cs]; fl_p = c * ntab[cs] ** 2; nat_p = a_n + k_n * nln[cs]
        for route, exact, meas_t, pred_t in (
            ("a1 shadow flags (existing instructions)", "exact", t["flags_exact"][cs], fl_p),
            ("a2 native fast-path proxy (independent channels, no helpers)", "approximate proxy; exact only once the missing instructions exist", t["native_best_effort"][cs], nat_p)):
            out.append(dict(case=cs, route=route, exactness=exact, held_out=cs not in FIT,
                            baseline="per-shot Python reference",
                            measured_us_per_shot=meas_t, predicted_us_per_shot=pred_t,
                            baseline_measured_us=t["python_per_shot"][cs], baseline_predicted_us=py_p,
                            measured_ratio=t["python_per_shot"][cs] / meas_t, predicted_ratio=py_p / pred_t,
                            ratio_deviation_pct=100 * ((py_p / pred_t) / (t["python_per_shot"][cs] / meas_t) - 1)))
    # route b: Stim frame with helpers; per-shot Python baseline measured by m3_speed on the same circuits
    from .m3_circuits import code_422, code_rep
    from .m3_stim import build
    from .baseline_circuits import ghz_ops, repcode_ops, to_stim_vanilla
    def tg(c): return sum(len(i.targets_copy()) for i in c.flattened())
    base = list(csv.DictReader(open("results/baseline_speed_1thread.csv")))
    bs = {r["circuit"]: float(r["shots_per_s"]) for r in base if r["backend"] == "stim_loss_free"}
    pts = [(tg(stim.Circuit(to_stim_vanilla(o).replace("MR", "MR"))), 1e6 / bs[nm]) for nm, o in
           (("ghz10", ghz_ops(10)), ("repcode_d5_r4", repcode_ops(5, 4)), ("repcode_d9_r4", repcode_ops(9, 4)))]
    X = np.array([[p[0], 1] for p in pts]); y = np.array([p[1] for p in pts])
    kb, tb = np.linalg.lstsq(X, y, rcond=None)[0]
    m3 = {(r["code"], r["workers"]): r for r in csv.DictReader(open("results/m3_speed.csv"))}
    rows_b = {}
    for name, mk in (("422", code_422), ("rep3", code_rep)):
        sc, h = build(mk() if name == "422" else mk(3), 1.0)
        r = m3[(name, "1")]
        rows_b[name] = (tg(sc), 1e6 / f(r, "stim_shots_per_s_sampling_only"), 1e6 / f(r, "python_ref_shots_per_s"))
    k422 = rows_b["422"][1] / rows_b["422"][0]          # one-parameter fit on [[4,2,2]]
    for name in ("422", "rep3"):
        n_t, meas, py = rows_b[name]
        for lab, pred, held in (("fit on [[4,2,2]], t = k*targets", k422 * n_t, name == "rep3"),
                                ("fit on loss-free baseline circuits, t = k*targets + t0", kb * n_t + tb, True)):
            out.append(dict(case=name, route="b twirled Stim, " + lab + " (sampling only, 1 core)", exactness="approximate", held_out=held,
                            baseline="per-shot Python reference (conditional sampler), same circuit",
                            measured_us_per_shot=meas, predicted_us_per_shot=pred, baseline_measured_us=py, baseline_predicted_us=py,
                            measured_ratio=py / meas, predicted_ratio=py / pred,
                            ratio_deviation_pct=100 * ((py / pred) / (py / meas) - 1)))
    out.append(dict(case="-", route="c native leaked state (not built)", exactness="exact in principle", held_out="", baseline="",
                    measured_us_per_shot="", predicted_us_per_shot="", baseline_measured_us="", baseline_predicted_us="",
                    measured_ratio="", predicted_ratio="", ratio_deviation_pct=""))
    with open("results/cost_model.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
    par = dict(python_a_us=a, python_b_us_per_step=b, flags_c_us_per_ntab2=c, native_a_us=a_n, native_k_us_per_line=k_n,
               stim_k_us_per_target=kb, stim_t0_us=tb, fit_points=FIT)
    json.dump(par, open("results/cost_model_params.json", "w"), indent=1)
    print(par)
    for o in out:
        if o["measured_ratio"] != "":
            print(f'{o["case"]:7s} {o["route"][:28]:28s} meas {o["measured_ratio"]:9.3g}  pred {o["predicted_ratio"]:9.3g}  dev {o["ratio_deviation_pct"]:+6.1f}%  heldout={o["held_out"]}')


if __name__ == "__main__":
    main()
