# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import pathlib
    import re

    import marimo as mo
    import pandas as pd

    from oraql.paths import ROOT

    os.chdir(ROOT)  # every path below is relative to the repository root
    return json, mo, pathlib, pd, re


@app.cell
def _(mo):
    mo.md(r"""
    # Neutral-atom software stack: design hierarchy with PPVM as the error-model target

    The deliverable is a set of linked design documents, one per layer group, plus schemas and
    a thin prototype that proves the interfaces connect. This page is the entry point.
    Every number below is read from a file in `files/` that a script wrote.

    **Question.** Can a stack from physical parameters up to logical circuits end in the PPVM
    Pauli+loss error model, with each interface a typed contract, and does the result match an
    independent simulation?
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Layer model and contracts
    """)
    return


@app.cell
def _(mo):
    mo.image("design/architecture_diagram.png")
    return


@app.cell
def _(mo, pathlib, pd):
    _docs = [
        ("Survey and reuse decisions", "design/00_survey.md", "which open-source project each layer reuses"),
        ("Architecture, contracts, glossary", "design/01_architecture.md", "layer model, 9 contracts, DSL form"),
        ("L1 Physical", "design/02_physical.md", "atom array, $C_6/r^6$, parameter schema"),
        ("L2 Pulse and calibration", "design/03_pulse_calibration.md", "Lindblad to Pauli+loss twirl, calibration update"),
        ("L3 Native gates and movement", "design/04_native_gates_movement.md", "scheduler, durations, worked 4-atom schedule"),
        ("L4 Circuit", "design/05_circuit.md", "statements, text form, transpilation rules"),
        ("L5 Logical", "design/06_logical.md", "repetition code, distillation counts"),
        ("PPVM lowering", "design/07_ppvm_lowering.md", "backend calls, diagnostics, unsupported constructs"),
        ("PPVM target spec", "packages/oraql-ppvm/src/oraql/backend/ppvm_target.md", "what the DSL must emit"),
        ("Schemas (JSON Schema)", "packages/oraql-contracts/src/oraql/contracts/data/schemas/common.json", "machine-readable contracts"),
        ("Validation summary table", "design/validation/validation_table.csv", "this page, section 5"),
    ]
    _root = pathlib.Path(".")
    doc_df = pd.DataFrame(
        [dict(document=f"[{n}]({p})", covers=c, file_exists=(_root / p).exists()) for n, p, c in _docs]
    )
    assert doc_df.file_exists.all(), doc_df[~doc_df.file_exists]
    mo.vstack([mo.md("### Document map"), mo.md(doc_df.drop(columns="file_exists").to_markdown(index=False))])
    return


@app.cell
def _(mo, pathlib, re):
    _text = pathlib.Path("design/00_survey.md").read_text()
    _sec = _text.split("## 5. Layer-by-reuse matrix")[1].split("## 6.")[0]
    mo.vstack([
        mo.md("## 2. Reuse matrix from the survey ([00_survey.md](design/00_survey.md))"),
        mo.md("Read from the survey file, section 5, so it cannot drift from it. Numbers are rows of the survey's project table."),
        mo.md(_sec.strip()),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. One example at each layer
    """)
    return


@app.cell
def _(json, mo, pathlib):
    def _load(p):
        return json.loads(pathlib.Path(p).read_text())

    def _code(s, lang="json"):
        return mo.md(f"```{lang}\n{s}\n```")

    _phys = _load("packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/PhysicalParameters_rb87.json")
    _keep = [p for p in _phys["parameters"] if p["name"] in ("c6_ghz_um6", "blockade_radius_um", "t2_us", "rydberg_rabi_mhz")] or _phys["parameters"][:4]
    _cal = _load("packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json")
    _cz = [p for p in _cal["primitives"] if p["primitive"] == "cz"][0]
    _nat = _load("design/examples/native_4atom.json")
    _doc = _load("packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/ProgramDocument.json")
    _log = _load("packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/LogicalLowering.json")
    _req = _load("design/examples/ghz_backend_request.json")
    _res = _load("design/examples/ghz_backend_result_LPS.json")
    mo.ui.tabs({
        "L1 PhysicalParameters": mo.vstack([mo.md("[02_physical.md](design/02_physical.md), excerpt of 4 of the parameters"), _code(json.dumps(_keep, indent=1))]),
        "L2 CalibrationRecord (CZ)": mo.vstack([mo.md("[03_pulse_calibration.md](design/03_pulse_calibration.md), twirled CZ entry"), _code(json.dumps(_cz, indent=1))]),
        "L3 NativeProgram": mo.vstack([mo.md("[04_native_gates_movement.md](design/04_native_gates_movement.md), first two ops of the 4-atom schedule"), _code(json.dumps(_nat["ops"][:2], indent=1)[:2500])]),
        "L4 ProgramDocument": mo.vstack([mo.md("[05_circuit.md](design/05_circuit.md), text form that prints and parses"), _code(_doc["text"], "text")]),
        "L5 LogicalLowering": mo.vstack([mo.md("[06_logical.md](design/06_logical.md), distance-3 repetition code, 5 qubits"), _code(json.dumps(_log, indent=1)[:2500])]),
        "PPVM BackendRequest / Result": mo.vstack([mo.md("[07_ppvm_lowering.md](design/07_ppvm_lowering.md)"), _code(json.dumps(_req, indent=1)), _code(json.dumps(_res, indent=1))]),
    })
    return


@app.cell
def _(json, mo, pathlib, pd):
    _cal = json.loads(pathlib.Path("packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json").read_text())
    _rows = []
    for _p in _cal["primitives"]:
        if "pauli2" in _p:
            _p2 = _p["pauli2"]["p"]
            _rows.append(dict(primitive=_p["primitive"], duration_us=_p["duration_us"], p_pauli=sum(_p2), p_loss_total=sum(_p["p_loss"]), largest_term=max(_p2)))
        else:
            _q = _p["pauli1"]
            _rows.append(dict(primitive=_p["primitive"], duration_us=_p["duration_us"], p_pauli=_q["px"] + _q["py"] + _q["pz"], p_loss_total=sum(_p["p_loss"]), largest_term=max(_q["px"], _q["py"], _q["pz"])))
    chan = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(r"""
    ## 4. Derived channel table (Rb-87 `CalibrationRecord`)

    Lindblad simulation, Pauli twirl, conditioned on survival (see [03_pulse_calibration.md](design/03_pulse_calibration.md)).
    `p_pauli` is the summed Pauli probability of the primitive, `p_loss_total` the summed loss over its atoms.
    The CZ carries the 15-entry two-qubit list PPVM consumes, in the order IX, IY, IZ, XI, ..., ZZ.
    Source: [CalibrationRecord_rb87.json](packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/CalibrationRecord_rb87.json).
    """),
        mo.md(chan.to_markdown(index=False, floatfmt=".3g")),
        mo.md(f"Idle: $T_1={_cal['idle']['t1_us']/1e6:.0f}$ s, $T_2={_cal['idle']['t2_us']/1e6:.1f}$ s, loss {_cal['idle']['loss_rate_per_us']:.2e} per us. Readout flip {_cal['readout']['p_flip_0to1']}, readout loss {_cal['readout']['p_loss_readout']}."),
    ])
    return


@app.cell
def _(json, mo, pathlib, pd):
    vt = pd.read_csv("design/validation/validation_table.csv")
    _s = json.loads(pathlib.Path("design/validation/validation_summary.json").read_text())
    _nc = json.loads(pathlib.Path("design/validation/negative_control.json").read_text())
    _tab = (vt.groupby("case").agg(atoms=("n_atoms", "first"), observables=("observable", "count"), max_abs_exact_diff=("exact_diff", lambda x: x.abs().max()),
            max_abs_sigma=("n_sigma", lambda x: x.abs().max()), exact_ok=("exact_pass", "all"), sampled_ok=("sampled_pass", "all")).reset_index())
    mo.vstack([
        mo.md(rf"""
    ## 5. Validation against an independent density-matrix reference

    [dm_reference.py](packages/oraql-ppvm/src/oraql/backend/dm_reference.py) evolves a qutrit-per-atom density matrix ($|0\rangle,|1\rangle,|L\rangle$)
    with the same Pauli+loss channels and does not import PPVM. [validate_ppvm.py](scripts/validate_ppvm.py) runs six 3 to 5 atom
    programs through the lowering and compares {_s['n_rows']} observables: the exact PauliSum or LossyPauliSum value against
    the reference (tolerance $10^{{-6}}$), and the sampled tableau (20000 shots) against it (3 standard errors).

    Result: largest exact difference {_s['max_exact_diff']:.1e}, largest sampled deviation {_s['max_abs_n_sigma']:.2f} SE.
    Full table: [validation_table.csv](design/validation/validation_table.csv).
    """),
        mo.md(_tab.to_markdown(index=False, floatfmt=".2g")),
        mo.image("design/validation/residuals.png"),
        mo.md(f"""**The test can fail.** With one reference convention changed, the largest exact difference becomes
    {_nc['two-qubit Pauli letters swapped']:.1e} (two-qubit Pauli letters swapped) or {_nc['rotation sign flipped']:.1e} (rotation sign flipped), against {_nc['reference as written']:.0e} as written
    ([negative_control.json](design/validation/negative_control.json))."""),
    ])
    return (vt,)


@app.cell
def _(mo):
    axis_pick = mo.ui.dropdown(["T2", "CZ Pauli error x", "loss x"], value="T2", label="Sweep axis")
    axis_pick
    return (axis_pick,)


@app.cell
def _(axis_pick, mo, pd):
    import matplotlib.pyplot as plt

    sw = pd.read_csv("design/validation/sweep_ghz.csv")
    _d = sw[sw.axis == axis_pick.value]
    _lab = {"T2": "idle $T_2$ (s)", "CZ Pauli error x": "CZ Pauli-error scale (x calibrated)", "loss x": "loss-probability scale (x calibrated)"}[axis_pick.value]
    _fig, _ax = plt.subplots(figsize=(6, 3.6))
    _ax.plot(_d.value, _d.F_ppvm, "o-", label="PPVM LossyPauliSum")
    _ax.plot(_d.value, _d.F_dm, "s--", mfc="none", label="density matrix, same estimator")
    _ax.plot(_d.value, _d.F_true_premeasure, ":", color="gray", label="true GHZ fidelity before readout")
    if axis_pick.value == "T2":
        _ax.set_xscale("log")
    _ax.set_xlabel(_lab)
    _ax.set_ylabel("4-atom GHZ fidelity (dimensionless)")
    _ax.grid(alpha=0.3)
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([
        mo.md(r"""
    ### Parameter sweep: 4-atom GHZ fidelity

    $F \approx \tfrac12(P_{0\ldots0}+P_{1\ldots1}) + \tfrac12\langle X^{\otimes 4}\rangle$, lost atoms count as failures.
    Idle dephasing needs $T_2 \lesssim 3$ ms before it matters against the 0.5 ms program length. CZ error and loss dominate at the calibrated point.
    The PPVM and density-matrix estimators agree on every point ([sweep_ghz.csv](design/validation/sweep_ghz.csv)).
    The estimator sits about 1 percentage point below the true pre-readout fidelity because it includes readout loss and flips.
    """),
        _fig,
    ])
    return


@app.cell
def _(mo, pd):
    tr = pd.read_csv("design/validation/truncation.csv")
    mo.vstack([
        mo.md(r"""
    ### Truncation study

    Five atoms, six layers of random non-Clifford gates with Pauli and loss noise, observable $\langle Z_0Z_1Z_2\rangle$ (reference value 0.0153, so the absolute errors below are large relative to the signal).
    LossyPauliSum error against the density matrix as a function of `min_abs_coeff` and `max_pauli_weight`
    ([truncation.csv](design/validation/truncation.csv)).

    - Weight 5 with `min_abs_coeff` $\le 10^{-8}$ is exact to $10^{-16}$. At $10^{-6}$ the error is $3\times10^{-8}$.
    - Dropping to weight 3 or 4 costs $2\times10^{-3}$ and cuts the terms from about 1000 to 126 or 654.
    - At `min_abs_coeff` $=10^{-2}$ every term of this observable is discarded and the result is 0.
    """),
        mo.image("design/validation/truncation.png"),
    ])
    return (tr,)


@app.cell
def _(json, mo, pathlib, pd):
    _pc = json.loads(pathlib.Path("design/profile_checks.json").read_text())
    _ln = json.loads(pathlib.Path("design/laser_noise.json").read_text())
    _rows = []
    for _pid, _r in _pc["profiles"].items():
        _c = _r["cz"]
        _rows.append({"profile": _pid, "CZ protocol": _c["protocol"], "V/Omega": round(_c["V_over_omega"], 1),
                      "model CZ error %": round(100 * (1 - _c["F_avg_model"]), 3), "leak-aware %": round(100 * (1 - _c["F_avg_leak"]), 3),
                      "measured %": round(100 * (1 - _c["F_measured"]), 3), "assumed entries": _r["counts"]["assumed"]})
    _lrows = []
    for _pid, _r in _ln["profiles"].items():
        _lrows.append({"profile": _pid, "no laser noise %": round(100 * _r["no_laser_noise"], 3), "at assumed 1% / 1 kHz %": round(100 * _r["at_profile"], 3),
                       **{f"sigma {100 * s:g}%": round(100 * e, 3) for s, e in zip(_ln["sigmas"], _r["sigma"])},
                       **{f"{w:g} kHz": round(100 * e, 3) for w, e in zip(_ln["widths_khz"], _r["width"])}})
    mo.vstack([
        mo.md(r"""
    ## 5b. Device profiles and laser noise

    L1 holds one `PhysicalParameters` profile per published device ([02_physical.md](design/02_physical.md) section 9).
    The twirl runs unchanged on each; the Cs profile uses a CZ re-optimised for its weak blockade.
    Laser intensity noise (shot-to-shot Rabi error) and laser phase noise (white frequency noise) are assumed
    at 1% and 1 kHz, since no paper quotes them; the sweep shows how the CZ error depends on each.
    Sources: [profile_checks.json](design/profile_checks.json), [laser_noise.json](design/laser_noise.json).
    """),
        mo.md(pd.DataFrame(_rows).to_markdown(index=False)),
        mo.image("design/fig/laser_noise.png"),
        mo.md(pd.DataFrame(_lrows).to_markdown(index=False)),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Limitations and open questions

    The full, current list with priorities is [docs/gaps.md](docs/gaps.md). In short:
    - Nothing is compared with hardware yet. The checks compare PPVM against density matrices with the same channels, and the twirl against the untwirled Lindblad maps (`validate_model`, at most 11 atoms). The model CZ error is below Evered's measured value ([03](design/03_pulse_calibration.md), section 6), and laser noise has no spectrum.
    - Twirling discards coherent error, crosstalk and non-unital damping on the tableau, with diagnostics for what the lowering cannot represent ([07](design/07_ppvm_lowering.md)). Leakage is tracked across gates in oraql-lab, to first order ([docs/leakage.md](docs/leakage.md)).
    - Assumed, not measured: laser noise levels, the leakage entries, the heating coefficient, the blockade threshold, the AOD rules and `rz` as a free frame change ([02](design/02_physical.md), [04](design/04_native_gates_movement.md)).
    - Open: the MSD acceptance rule of the PPVM example, whether programs need echo pulses, and whether reset recools the motion.
    """)
    return


if __name__ == "__main__":
    app.run()
