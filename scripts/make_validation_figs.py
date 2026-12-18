# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Sweep, truncation study, negative control and the three validation figures.
    python -m scripts.make_validation_figs"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oraql.backend import dm_reference as R
from scripts import validate_ppvm as V
from oraql.backend import ppvm_lowering as L

OUT = V.OUT


def negative_control():
    """The comparison must be able to fail: flip one convention in the reference and count the failures."""
    prog = V.circuit_random(4, 3, 2, True)
    ex = {V.label(s): L.run_ps(L.lower(prog, "LPS"), s)[0] for s in V.observables(4)}
    res = {}
    orig_keys, orig_rot = R.KEYS2[:], R.rot
    R.KEYS2[:] = ["".join(k[::-1]) for k in orig_keys]                      # swapped two-qubit letter order
    res["two-qubit Pauli letters swapped"] = max(abs(R.run_program(prog).expectation(s) - ex[V.label(s)]) for s in V.observables(4))
    R.KEYS2[:] = orig_keys
    R.rot = lambda v, th: orig_rot(v, -th)                                    # opposite rotation sense
    res["rotation sign flipped"] = max(abs(R.run_program(prog).expectation(s) - ex[V.label(s)]) for s in V.observables(4))
    R.rot = orig_rot
    res["reference as written"] = max(abs(R.run_program(prog).expectation(s) - ex[V.label(s)]) for s in V.observables(4))
    (OUT / "negative_control.json").write_text(json.dumps(res, indent=1))
    return res


def fig_residuals(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cases = list(dict.fromkeys(df.case))
    for i, c in enumerate(cases):
        d = df[df.case == c]
        ax[0].semilogy(np.arange(len(d)) + 0.0, np.maximum(d.exact_diff.abs(), 1e-18), "o", ms=4, label=c[:34])
        ax[1].plot(np.arange(len(d)), d.n_sigma, "o", ms=4)
    ax[0].axhline(1e-6, color="r", ls="--", label="tolerance 1e-6")
    ax[0].set_xlabel("observable index within case"); ax[0].set_ylabel("|PPVM exact - density matrix| (dimensionless)")
    ax[0].set_title("Exact backends (PauliSum / LossyPauliSum)"); ax[0].set_ylim(1e-18, 1e-4); ax[0].legend(fontsize=6)
    ax[1].axhspan(-3, 3, color="g", alpha=0.15); ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("observable index within case"); ax[1].set_ylabel("(sampled - reference) / SE (standard errors)")
    ax[1].set_title(f"Sampled tableau, {int(df.shots.iloc[0])} shots per case"); ax[1].set_ylim(-4, 4)
    fig.tight_layout(); fig.savefig(OUT / "residuals.png", dpi=130); plt.close(fig)


def fig_sweep(sw):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, (axis, xl, logx) in zip(ax, [("T2", "idle $T_2$ (s)", True), ("CZ Pauli error x", "CZ Pauli-error scale (x calibrated)", False),
                                        ("loss x", "loss-probability scale (x calibrated)", False)]):
        d = sw[sw.axis == axis]
        a.plot(d.value, d.F_ppvm, "o-", label="PPVM LossyPauliSum, parity estimate")
        a.plot(d.value, d.F_dm, "s--", mfc="none", label="density matrix, same estimator")
        a.plot(d.value, d.F_true_premeasure, ":", color="gray", label="density matrix, true $\\langle GHZ|\\rho|GHZ\\rangle$ before readout")
        a.set_xlabel(xl)
        if logx: a.set_xscale("log")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("4-atom GHZ fidelity (dimensionless)"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "sweep_ghz.png", dpi=130); plt.close(fig)


def fig_trunc(tr):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    a = tr[tr.max_pauli_weight == 5].sort_values("min_abs_coeff")
    ax[0].loglog(a.min_abs_coeff, np.maximum(a.abs_error, 1e-17), "o-")
    ax[0].set_xlabel("min_abs_coeff (Pauli-coefficient threshold, dimensionless)")
    ax[0].set_ylabel("|error in <Z0 Z1 Z2>| vs density matrix (dimensionless)"); ax[0].set_title("Coefficient cutoff, max_pauli_weight = 5")
    b = tr[tr.min_abs_coeff == 1e-10].sort_values("max_pauli_weight")
    ax[1].semilogy(b.max_pauli_weight, np.maximum(b.abs_error, 1e-17), "o-")
    ax[1].set_xlabel("max_pauli_weight (number of non-identity Paulis)"); ax[1].set_ylabel("|error in <Z0 Z1 Z2>| (dimensionless)")
    ax[1].set_title("Weight cutoff, min_abs_coeff = 1e-10"); ax[1].set_xticks(range(1, 6))
    for w in (5, 3):
        c = tr[tr.max_pauli_weight == w].sort_values("min_abs_coeff")
        ax[2].loglog(c.min_abs_coeff, np.maximum(c.n_terms, 0.8), "o-", label=f"max_pauli_weight = {w}")
    ax[2].set_xlabel("min_abs_coeff (dimensionless)"); ax[2].set_ylabel("Pauli terms kept in the sum (count)")
    ax[2].set_title("Cost"); ax[2].legend(fontsize=7)
    for x in ax: x.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "truncation.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(OUT / "validation_table.csv")
    print(negative_control())
    sw = V.sweep(); print(sw.round(4).to_string())
    tr = V.truncation(); print(tr.to_string())
    fig_residuals(df); fig_sweep(sw); fig_trunc(tr)
    s = dict(n_rows=len(df), n_cases=df.case.nunique(), max_exact_diff=float(df.exact_diff.abs().max()),
             max_abs_n_sigma=float(df.n_sigma.abs().max()), all_exact_pass=bool(df.exact_pass.all()), all_sampled_pass=bool(df.sampled_pass.all()))
    (OUT / "validation_summary.json").write_text(json.dumps(s, indent=1)); print(s)
