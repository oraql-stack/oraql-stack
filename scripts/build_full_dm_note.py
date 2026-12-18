# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate the LaTeX technical note docs/notes/full_dm_422.tex (and its figures and PDF) from
design/templates/full_dm_note.template.tex and the results of scripts.full_dm memory_422 and scripts.memory css_4_2_2.

Run: python -m scripts.build_full_dm_note [--no-pdf] [--out DIR]
Placeholders in the template are <<name>>. The PDF is built with latexmk when it is installed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from oraql.lab import full_dm as F  # noqa: E402
from oraql.native import record as RC  # noqa: E402
from oraql.paths import DESIGN, FULL_DM, NOTES, TEMPLATES  # noqa: E402
from oraql.physical import physical as ph  # noqa: E402
from scripts import full_dm as FD  # noqa: E402

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
MODES = ("lindblad", "lindblad_rabi", "lindblad_xtalk")


def sci(x: float, d: int = 2) -> str:
    """$m \\times 10^{e}$ for LaTeX (plain decimal for 1e-2 <= x < 1)."""
    if x == 0:
        return "$0$"
    if 1e-2 <= abs(x) < 1:
        return f"${x:.{d + 2}f}$"
    e = math.floor(math.log10(abs(x)))
    return f"${x / 10 ** e:.{d}f}\\times10^{{{e}}}$"


def code(r) -> str:
    return f"{r['basis'].upper()}{'v' if r['verify'] else 'n'}{'L' if r['loss'] else ''}{r['rounds']}"


def rng(vals, fmt) -> str:
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}--{fmt(hi)}"


def figures(D, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    tw = sorted((r for r in D["rows"] if r["mode"] == "twirled"), key=lambda r: (r["basis"], not r["verify"], r["loss"], r["rounds"]))
    x = np.arange(len(tw))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a1.errorbar(x, [r["ppvm"]["logical_error"] for r in tw], yerr=[r["ppvm"]["logical_error_se"] for r in tw], fmt="o",
                color=BLUE, ms=4, lw=1, label="PPVM ($\\pm1$ SE)")
    a1.plot(x, [r["result"]["logical_error"] for r in tw], "D", color=ORANGE, ms=4, label="exact density matrix")
    a1.set_yscale("log")
    a1.set_ylabel("$P_L$ (accepted)")
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    a2.axhspan(-3, 3, color=GRAY, alpha=0.15, lw=0)
    a2.axhline(0, color=GRAY, lw=0.8)
    a2.plot(x - 0.15, [r["ppvm"]["z_acceptance"] for r in tw], "o", color=BLUE, ms=4, label="acceptance")
    a2.plot(x + 0.15, [r["ppvm"]["z_logical_error"] for r in tw], "^", color=ORANGE, ms=4, label="$P_L$")
    a2.set_ylim(-4, 4)
    a2.set_ylabel("$z$")
    a2.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    a2.set_xticks(x, [code(r) for r in tw], rotation=90, fontsize=7)
    for ax in (a1, a2):
        for b in (7.5, 15.5, 23.5):
            ax.axvline(b, color="#e1e0d9", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ppvm_vs_exact.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for basis, col, mk in (("z", BLUE, "o"), ("x", ORANGE, "s")):
        g = sorted((r for r in D["rows"] if r["mode"].startswith("ground_") and r["basis"] == basis), key=lambda r: float(r["mode"][7:]))
        s = [float(r["mode"][7:]) for r in g]
        ax.errorbar(s, [r["result"]["logical_error"] for r in g], yerr=[r["result"]["logical_error_se"] for r in g], fmt=mk + "-",
                    color=col, ms=4, lw=1.5, label=f"{basis.upper()} basis")
        base = next(r for r in D["rows"] if r["mode"] == "lindblad_rabi" and r["rounds"] == 2 and r["basis"] == basis and r["verify"])
        ax.axhline(base["result"]["logical_error"], color=col, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("detuning scale $s$ (fraction of the $T_2^*$ spread)")
    ax.set_ylabel("$P_L$ (accepted)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ground_detuning.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def substitutions(D) -> dict:
    R = json.loads((DESIGN / "memory_422.json").read_text())
    ck = json.loads((DESIGN / "check_422.json").read_text())
    rec = RC.load()
    sub = {"record_date": rec["generated_at"][:10], "profile": D["profile"], "defaults": D["defaults"]}

    # hardware
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    pr = ph.load(D["profile"])
    S = F.sup(F.lindblad_cz(params=pr))
    sub.update(omega=f"{pr.get('rabi_two_photon_mhz'):g}", spacing=f"{pr.get('gate_spacing_um'):g}",
               v_pair=f"{ph.interaction_mhz(pr.get('gate_spacing_um'), params=pr):.0f}", t2star_r=f"{pr.get('t2star_rydberg_us'):g}",
               rabi_sigma=f"{pr.get('rabi_rel_sigma'):g}", t2_s=f"{pr.get('t2_ground_us') / 1e6:g}")
    sub["cz_ns"] = f"{cz['duration_us'] * 1e3:.0f}"
    sub["cz_inf"] = sci(1 - np.real(np.trace(F.sup([F.CZ4]).conj().T @ S)) / 16)[1:-1]
    sub["cz_resid"] = f"{next(a['bound'] for a in rec['approximations'] if a['kind'] == 'coherent_error'):.3f}"
    sub["round_ms"] = f"{ck['round_time_us']['True'] / 1e3:.2f}"

    # method and cost
    rows = D["rows"]
    sub["n_gh"] = next(r["result"]["gauss_hermite_nodes"] for r in rows if r["mode"] == "lindblad_rabi")
    sub["t2star_g_ms"] = f"{D['t2star_ground_us'] / 1e3:g}"
    sub["draws"] = D["draws"]
    timing = json.loads((FULL_DM / "timing.json").read_text())            # wall-clock sidecar of scripts.full_dm: results store none
    jobs = FD.EXPERIMENTS["memory_422"](D["draws"], D["quick"])
    sec = lambda m: np.mean([timing[FD.job_key(j)] for j in jobs if j[1] == m and j[0].rounds == 2])  # noqa: E731
    sub["sec_twirled"], sub["sec_rabi"] = f"{sec('twirled'):.0f}", f"{sec('lindblad_rabi'):.0f}"
    sub["n_jobs"] = sum(r.get("chunks", 1) for r in rows)
    sub["shots"] = f"{R['shots']:,}".replace(",", "{,}")

    # PPVM comparison
    c = D["ppvm_comparison"]
    tw = sorted((r for r in rows if r["mode"] == "twirled"), key=lambda r: (r["basis"], not r["verify"], r["loss"], r["rounds"]))
    zs = [z for r in tw for z in (r["ppvm"]["z_acceptance"], r["ppvm"]["z_logical_error"])]
    sub.update(n_cmp=c["comparisons"], max_z=f"{c['max_abs_z']:.2f}", above_3=c["above_3"], rms_z=f"{math.sqrt(np.mean(np.square(zs))):.2f}")
    sub["ppvm_rows"] = "\n".join(
        f"{r['basis'].upper()} & {'on' if r['verify'] else 'off'} & {'yes' if r['loss'] else 'no'} & {r['rounds']} & "
        f"{r['result']['acceptance']:.4f} & {r['ppvm']['acceptance']:.4f} & {sci(r['result']['logical_error'])} & "
        f"{sci(r['ppvm']['logical_error'])} & ${r['ppvm']['z_logical_error']:+.2f}$ \\\\" for r in tw)

    # untwirled shifts
    sh = [s for s in D["shifts"] if s["mode"] in MODES]
    if any(s["flagged"] for s in sh):
        raise SystemExit("a P_L shift exceeds the PPVM SE: the note's text says it does not; revise the template")
    acc_se = {(r["rounds"], r["basis"], r["verify"]): r["ppvm"]["acceptance_se"] for r in tw if r["loss"]}
    multi = [s for s in sh if s["rounds"] >= 2]
    sub["max_ratio_pct"] = f"{max(abs(s['ratio_logical_error'] - 1) for s in sh) * 100:.1f}"
    sub["min_dacc_pct"] = f"{min(-s['d_acceptance'] for s in multi) * 100:.2f}"
    sub["max_dacc_pct"] = f"{max(-s['d_acceptance'] for s in sh) * 100:.2f}"
    ratios = [-s["d_acceptance"] / acc_se[(s["rounds"], s["basis"], s["verify"])] for s in multi]
    sub["min_dacc_se"], sub["max_dacc_se"] = f"{min(ratios):.0f}", f"{max(ratios):.0f}"
    by = {(s["rounds"], s["basis"], s["verify"], s["mode"]): s for s in sh}
    f = [by[k[:3] + ("lindblad_rabi",)]["d_acceptance"] / by[k]["d_acceptance"] for k in by if k[3] == "lindblad" and k[0] >= 2]
    sub["rabi_lo"], sub["rabi_hi"] = f"{min(f):.1f}", f"{max(f):.1f}"
    res = {(r["rounds"], r["basis"], r["verify"], r["mode"]): r["result"] for r in rows if r["loss"]}
    sub["xtalk_dacc"] = sci(max(res[k]["acceptance"] - res[k[:3] + ("lindblad_rabi",)]["acceptance"]
                                for k in res if k[3] == "lindblad_xtalk"), 1)[1:-1]
    sub["shift_rows"] = "\n".join(
        f"{s['rounds']} & {s['basis'].upper()} & {'on' if s['verify'] else 'off'} & \\emph{{{s['mode'].replace('_', chr(92) + '_')}}} & "
        f"{res[(s['rounds'], s['basis'], s['verify'], s['mode'])]['acceptance']:.4f} & "
        f"${s['d_acceptance'] / acc_se[(s['rounds'], s['basis'], s['verify'])]:+.1f}$ & "
        f"{sci(res[(s['rounds'], s['basis'], s['verify'], s['mode'])]['logical_error'])} & {s['ratio_logical_error']:.3f} \\\\"
        for s in sorted(sh, key=lambda s: (s["basis"], not s["verify"], s["rounds"], MODES.index(s["mode"]))))
    xl = [L for r in rows if r["mode"] == "lindblad_xtalk" for L in r["result"]["crosstalk_layers"]]
    sub["xtalk_inf"] = sci(max(L["max_pair_pair_infidelity"] for L in xl), 1)[1:-1]
    if any(L["lone_atoms_in_zone"] for L in xl):
        raise SystemExit("unpaired atoms in a lit zone: the note says there are none; revise the template")

    # ground detuning
    g = sorted((r for r in rows if r["mode"].startswith("ground_")), key=lambda r: (r["basis"], float(r["mode"][7:])))
    base = {r["basis"]: r["result"]["logical_error"] for r in rows if r["mode"] == "lindblad_rabi" and r["rounds"] == 2 and r["verify"]}
    at = lambda s: [r for r in g if float(r["mode"][7:]) == s]  # noqa: E731
    ratio = lambda s: [r["result"]["logical_error"] / base[r["basis"]] for r in at(s)]  # noqa: E731
    sub["ground_onset"] = "s = 0.3"
    sub["ground_ratio_01"] = rng(ratio(0.1), lambda v: f"{v:.2f}")
    sub["ground_ratio_03"] = rng(ratio(0.3), lambda v: f"{v:.1f}")
    sub["ground_pl_1"] = rng([r["result"]["logical_error"] for r in at(1.0)], lambda v: f"{v:.3f}")
    sub["ground_acc_1"] = rng([r["result"]["acceptance"] for r in at(1.0)], lambda v: f"{v:.2f}")
    sub["ground_rows"] = "\n".join(
        f"{r['basis'].upper()} & {r['mode'][7:]} & ${r['result']['acceptance']:.4f} \\pm {r['result']['acceptance_se']:.4f}$ & "
        f"{sci(r['result']['logical_error'])[:-1]} \\pm {sci(r['result']['logical_error_se'], 1)[1:]} & {sci(base[r['basis']])} \\\\" for r in g)
    return sub


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--out", default=None, help="output directory (default docs/notes)")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out) if a.out else NOTES
    out.mkdir(parents=True, exist_ok=True)
    D = json.loads((FULL_DM / "memory_422.json").read_text())
    figures(D, out / "fig")
    t = (TEMPLATES / "full_dm_note.template.tex").read_text()
    for k, v in substitutions(D).items():
        t = t.replace(f"<<{k}>>", str(v))
    assert "<<" not in t, t[t.index("<<"):t.index("<<") + 40]
    (out / "full_dm_422.tex").write_text(t)
    if out != NOTES:
        shutil.copy(NOTES / "refs.bib", out / "refs.bib")
    print(f"wrote {out / 'full_dm_422.tex'}")
    if a.no_pdf:
        return 0
    if not shutil.which("latexmk"):
        print("latexmk not found: PDF not built")
        return 0
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "full_dm_422.tex"], cwd=out,
                       env={**os.environ, "SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1"},     # no build date in the PDF
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
        return r.returncode
    subprocess.run(["latexmk", "-c"], cwd=out, capture_output=True)
    print(f"wrote {out / 'full_dm_422.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
