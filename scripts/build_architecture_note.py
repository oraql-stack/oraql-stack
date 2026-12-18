# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate the LaTeX technical note docs/notes/architecture.tex (and its PDF) from
design/templates/architecture_note.template.tex. Every number comes from the code or a stored result: the default L1
profile (oraql.physical), the packaged CalibrationRecord, the defaults of oraql.pulse.twirl, design/twirl_checks.json and design/leakage_spike.json (appendix).

Run: python -m scripts.build_architecture_note [--no-pdf] [--out DIR]
Placeholders in the template are <<name>>. The PDF is built with latexmk when it is installed.
"""
import argparse
import inspect
import json
import math
import os
import pathlib
import re
import shutil
import subprocess

from oraql.contracts.resources import example
from oraql.paths import DESIGN, NOTES, TEMPLATES
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

NAME = "architecture"
RECORD = "CalibrationRecord_rb87"
PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()


def sci_m(x: float, d: int = 2) -> str:
    """a\\times10^{b}, for use inside math mode."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    return f"{x / 10 ** e:.{d}f}\\times10^{{{e}}}"


def sci(x: float, d: int = 2) -> str:
    """$a\\times10^{b}$, for use in text."""
    return f"${sci_m(x, d)}$"


def tex(s: str) -> str:
    """Escape plain text for LaTeX."""
    out = []
    for ch in s:
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(ch, ch))
    return "".join(out)


def record_rows(rec: dict) -> str:
    rows = []
    for p in rec["primitives"]:
        if "pauli2" in p:
            pp = dict(zip(PAULI2, p["pauli2"]["p"]))
            top = sorted(pp.items(), key=lambda kv: -kv[1])[:3]
            err = f"total {sci(sum(pp.values()))}; " + ", ".join(f"${k}$ {sci(v)}" for k, v in top)
        else:
            q = p["pauli1"]
            err = ", ".join(f"$p_{a}$ {sci(q['p' + a])}" for a in "xyz" if q["p" + a] > 0) or "none"
        loss = ", ".join(sci(x) for x in sorted(set(p["p_loss"]))) if max(p["p_loss"]) > 0 else "none"
        rows.append(f"\\code{{{p['primitive']}}} & {p['duration_us']:.4g} & {err} & {loss} \\\\")
    return "\n".join(rows)


ROUNDS_Q5 = 4                                  # rounds of the spike's memory experiments (scripts/leakage_spike.py)
LEAK_NAMES = {"css_4_2_2": "[[4,2,2]]", "five_qubit": "[[5,1,3]]", "bacon_shor": "[[16,1,4]] Bacon--Shor"}


def _slope(f: dict) -> str:
    return f"${f['slope']:.2f}\\pm{f['slope_se']:.2f}$" if "slope" in f else "--"


def leakage_q5_section(q5: dict | None) -> str:
    """The appendix subsection on leakage detection (spike Q5), or nothing before `leakage_spike q5` has run."""
    if not q5:
        return ""
    q1 = {(r["label"], r["scale"]): r for r in json.loads((DESIGN / "leakage_spike.json").read_text())["q1"]["rows"]}
    data = [dd["data"] for dd in q5["durations"].values()]
    anc = [dd["ancilla"] for dd in q5["durations"].values()]
    rows, back, flat = [], [], []
    for r in sorted(q5["rows"], key=lambda r: list(LEAK_NAMES).index(r["code"])):
        t, al = q1[(f"{r['code']}/track", 1.0)], q1[(f"{r['code']}/as_loss", 1.0)]
        zz = (r["logical_error"] - t["logical_error"]) / math.hypot(r["logical_error_se"], t["logical_error_se"])
        z_loss = (r["logical_error"] - al["logical_error"]) / math.hypot(r["logical_error_se"], al["logical_error_se"])
        if zz <= -2 and abs(z_loss) < 2:
            back.append(LEAK_NAMES[r["code"]])
        elif abs(zz) < 2:
            flat.append(LEAK_NAMES[r["code"]])
        rows.append(f"{{{LEAK_NAMES[r['code']]}}} & {sci(t['logical_error'], 2)} & {sci(r['logical_error'], 2)} & "
                    f"{sci(al['logical_error'], 2)} & {r['logical_error'] / t['logical_error']:.2f} (${zz:+.1f}$) \\\\")
    return f"""\\subsection{{What would detecting leakage buy?}}

A leaked ancilla is repumped at its next reset: {100 * min(a['ended_by']['reset'] for a in anc):.0f}--{100 * max(a['ended_by']['reset'] for a in anc):.0f}\\% of
ancilla leaks end that way, within one round. A leaked data atom is not reset and stays leaked until the final readout,
{min(a['mean_rounds'] for a in data):.1f}--{max(a['mean_rounds'] for a in data):.1f} of {ROUNDS_Q5} rounds on average, with
{min(a['per_shot'] for a in data):.2f}--{max(a['per_shot'] for a in data):.2f} data leaks per shot at $s=1$ (from the runners' leak log,
{q5['log_shots']:,} shots). Table~\\ref{{tab:leak-q5}} gives an upper bound on what detection could recover: with the runner
option \\code{{leak_visible}} every leaked atom reads as lost, an ideal detector at every readout, so the erasure-aware
decoders see it and postselection discards the shot.

\\begin{{table}}[h]
\\centering\\small
\\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\\toprule
Code & track & track, ideal detector & as\\_loss & detector / track ($z$) \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\caption{{$P_L$ at $s=1$ with an ideal leakage detector, next to tracked leakage and leakage as loss.}}
\\label{{tab:leak-q5}}
\\end{{table}}

{"For " + " and ".join(back) + " the detector brings $P_L$ back to its value with leakage as loss within 2 standard errors." if back else ""}
{"For " + " and ".join(flat) + " the change is within 2 standard errors." if flat else ""}
The decoder treats a lost ancilla as lost for good and erases its later readouts, while a detected leaked ancilla is
repumped at its next reset. A decoder that knew about the repump should do better, so these rows are not an upper bound.

"""


def leakage_r(q: dict) -> dict:
    """Table and numbers of the appendix section on atoms left in the Rydberg manifold (`leakage_spike rydberg`)."""
    at = {tuple(r["label"].split("/")): r for r in q["rows"]}
    rows = []
    for r in q["records"]:
        pen = ", ".join(f"{at[(c, 'track', r['key'])]['logical_error'] / at[(c, 'as_loss', r['key'])]['logical_error']:.2f}"
                        for c in LEAK_NAMES)
        rows.append(f"{tex(r['name'])} & " + ", ".join(f"{v:.2f}" for v in r["fate"]) + f" & {sci(r['p_leak'], 2)} & "
                    f"{sci(r['p_loss'], 2)} & {pen} \\\\")
    rec = {r["key"]: r for r in q["records"]}
    return {"leak_r_rows": "\n".join(rows), "leak_r_drop": f"{100 * (1 - rec['default']['p_leak'] / rec['before']['p_leak']):.0f}"}


def leakage_substitutions() -> dict:
    """The appendix on leakage, from design/leakage_spike.json (python -m scripts.leakage_spike q1, q2, q3)."""
    d = json.loads((DESIGN / "leakage_spike.json").read_text())
    q1, q2, q3, q4 = d["q1"], d["q2"], d["q3"], d["q4"]
    runners = ("run_gt_api", "run_gt_presampled")
    rows1 = []
    for c, a in q1["analysis"].items():
        i = a["scales"].index(1.0)
        rows1.append(f"{{{LEAK_NAMES[c]}}} & \\code{{{a['decoder']}}} & {a['scales'][0]:g}--{a['scales'][-1]:g} & "
                     f"{a['ratio'][i]:.2f} (${a['z'][i]:+.1f}$) & {_slope(a['slope_as_loss'])} & "
                     f"{_slope(a['slope_track'])} & {_slope(a['slope_excess'])} \\\\")
    rows2 = []
    species = {"rb87": "Rb-87", "cs133": "Cs-133"}
    for r in q2:
        if r["default"]:
            rows2.append(f"{species[r['profile'].split('_')[0]]} & {'dark atom' if r['case'] == 'dark' else 'atom in $\\ket{r}$'} & "
                         f"{sci(sum(r['pauli']), 1)} ({sci(r['pauli'][2], 1)}) & "
                         + ", ".join(sci(v, 1) for v in r["departures"]) + " & "
                         + ", ".join(sci(v, 1) for v in r["backend_departures"]) + f" & {sci(r['cz_pauli'], 1)} \\\\")
    first = next(iter(q3.values()))
    assert len({(a["blockade_radius_um"], a["rydberg_lifetime_us"], a["p_leak"]) for a in q3.values()}) == 1
    return {
        "leak_pulse": q1["pulse"], "leak_rounds": q1["rounds"],
        "leak_q1_rows": "\n".join(rows1), "leak_q2_rows": "\n".join(rows2),
        "leak_rb": f"{first['blockade_radius_um']:.1f}", "leak_tau": f"{first['rydberg_lifetime_us']:g}",
        "leak_gap_min": f"{min(a['gap_us']['min'] for a in q3.values()):.0f}",
        "leak_blockade_max": sci(max(a["p_blockade_per_cz_atom_manifold"] for a in q3.values()), 1),
        "leak_p_leak": sci(first["p_leak"], 1),
        "leak_q4_n": sum(len(runners) for _ in q4), "leak_q4_shots": f"{q4[0]['shots']:,}",
        "leak_q4_worst_z": f"{max(abs(r[k]['z']) for r in q4 for k in runners):.1f}",
        "leak_q4_scale": f"{max(r['scale'] for r in q4):g}",
        "leak_q4_gap_max": f"{max(r['model_gap_se'] for r in q4):.0f}",
        "leak_q5_section": leakage_q5_section(d.get("q5")),
        "leak_tau_manifold": f"{first['tau_manifold_us']:.0f}",
        **leakage_r(d["rydberg"]),
        "leak_ratio_max": f"{max(max(a['ratio']) for a in q1['analysis'].values()):.1f}",
    }


def substitutions() -> dict:
    pr = ph.load()
    r = ph.rates(pr)
    rec = example(RECORD)
    chk = json.loads((DESIGN / "twirl_checks.json").read_text())
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    defaults = {k: v.default for k, v in inspect.signature(T.cz_record).parameters.items()}
    checks = {k: v for k, v in chk.items() if isinstance(v, dict) and "pass" in v}
    assert all(v["pass"] for v in checks.values()), "a twirl check fails: rerun scripts.check_twirl"

    def detail_number(key_part: str) -> float:
        k = next(k for k in checks if key_part in k)
        return float(re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", checks[k]["detail"])[-1])

    omt, xi, d_over_om = T.TIME_OPTIMAL_TWO_PULSE._s[0][0], T.TIME_OPTIMAL_TWO_PULSE._s[1][1], T.TIME_OPTIMAL_TWO_PULSE._s[0][2]
    om = pr.get("rabi_two_photon_mhz")
    v = ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    ro = rec["readout"]
    budget = chk["budget_pct"]
    return {
        "profile": pr.profile_id,
        "record_date": rec["generated_at"][:10],
        "cz_protocol": rec["cz_protocol"],
        "cz_pauli_sum": sci(sum(cz["pauli2"]["p"])),
        "cz_loss": sci(cz["p_loss"][0]),
        "cz_resid": sci(cz["twirl_residual"]),
        "cz_corr": ",\\ ".join(sci_m(x) for x in cz["p_loss_corr"]),
        "cz_infid": f"{100 * (1 - chk['cz']['F_avg']):.3f}",
        "gamma_r": sci_m(r["gamma_r"]), "gamma_sc_1": sci_m(r["gamma_sc_1"]), "gamma_sc_r": sci_m(r["gamma_sc_r"]),
        "gamma_phi_g": sci_m(r["gamma_phi_g"]), "gamma_1_g": sci_m(r["gamma_1_g"]), "gamma_laser": sci_m(r["gamma_laser"]),
        "omega_mhz": f"{om:g}", "spacing": f"{pr.get('gate_spacing_um'):g}", "v_mhz": f"{v:.0f}", "v_over_omega": f"{v / om:.0f}",
        "rabi_sigma": f"{pr.get('rabi_rel_sigma'):g}",
        "n_segments": T.SMOOTH_PHASE.n, "n_gh": defaults["n_gh"], "n_gh_amp": defaults["n_gh_amp"],
        "quad_err": sci(max(detail_number("quasi-static quadrature"), detail_number("intensity-noise quadrature")), 0),
        "phase_shortcut_diff": sci(detail_number("phase-conjugation shortcut"), 1),
        "to_delta": f"{d_over_om:.4f}", "to_xi": f"{xi:.4f}", "to_omt": f"{omt:.4f}",
        "approximations": ", ".join(f"\\code{{{a['kind']}}}" for a in rec["approximations"]),
        "record_rows": record_rows(rec),
        "t1_s": f"{rec['idle']['t1_us'] / 1e6:g}", "t2_s": f"{rec['idle']['t2_us'] / 1e6:g}",
        "idle_loss": sci(rec["idle"]["loss_rate_per_us"], 1), "readout_us": f"{ro['duration_us']:g}",
        "budget_rows": "\n".join(f"{tex(k)} & {val:.3f} & {100 * val / (100 * (1 - chk['cz']['F_avg'])):.0f} \\\\" for k, val in
                                 sorted(budget.items(), key=lambda kv: -kv[1])),
        "n_checks": len(checks),
        "check_rows": "\n".join(f"{tex(k)} & {tex(c['detail']) if c['detail'] else 'pass'} \\\\" for k, c in checks.items()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--out", default=None, help="output directory (default docs/notes)")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out) if a.out else NOTES
    out.mkdir(parents=True, exist_ok=True)
    t = (TEMPLATES / "architecture_note.template.tex").read_text()
    for k, val in {**substitutions(), **leakage_substitutions()}.items():
        t = t.replace(f"<<{k}>>", str(val))
    assert "<<" not in t, t[t.index("<<"):t.index("<<") + 40]
    (out / f"{NAME}.tex").write_text(t)
    if out != NOTES:
        shutil.copy(NOTES / "refs.bib", out / "refs.bib")
    print(f"wrote {out / f'{NAME}.tex'}")
    if a.no_pdf:
        return 0
    if not shutil.which("latexmk"):
        print("latexmk not found: PDF not built")
        return 0
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{NAME}.tex"], cwd=out,
                       env={**os.environ, "SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1"},     # no build date in the PDF
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
        return r.returncode
    subprocess.run(["latexmk", "-c"], cwd=out, capture_output=True)
    print(f"wrote {out / f'{NAME}.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
