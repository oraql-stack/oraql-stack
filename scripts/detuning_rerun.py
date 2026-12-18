# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Old and new numbers of the stored results that moved when the static ground detuning was charged per stretch and the echoes were
balanced (2026-11-25): the committed file at a baseline revision against the file in the working tree.

Run: python -m scripts.detuning_rerun [--base 450096d] [--out ground_detuning_2026-11]      Writes old_new.json, old_new.md and paper_numbers.md
in docs/reports/<out>/. The Rb temperature change (2026-11-26) uses --base 7267ff8 --out rb_temperature_2026-11; the paper's numbers stay against
450096d, the commit v4 quotes.

Memory rows: the decoded (postselected for [[4,2,2]]) logical error of the first of SAMPLERS a row has, and the acceptance; full_dm rows: the exact acceptance and logical error. z is the new value less the old one over the two standard errors in
quadrature, for rows with both (the two runs share their seeds where the program's key is the same, so it is a size, not a test).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess

from oraql.paths import DESIGN, ROOT

REPORTS = ROOT / "docs" / "reports"
MEMORY = ("memory_422", "memory_bs", "memory_513")


def at(rev: str, rel: str):
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{rel}"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


SAMPLERS = ("stim_high_stat", "ppvm_sample_stim", "ppvm_gt_api", "stim")      # the first a row has is the one tabulated


def memory_point(row: dict) -> dict:
    """The tabulated sampler's logical error (decoded, or postselected for the [[4,2,2]]), its counts and the acceptance."""
    name = next(n for n in SAMPLERS if n in row["samplers"])
    s = row["samplers"][name]
    out = {k: s[k] for k in ("logical_error", "logical_error_se", "logical_errors", "acceptance", "accepted", "shots", "logical_error_loss_unaware",
                             "postselect_acceptance", "shots_with_loss") if k in s}
    return dict(out, sampler=name, duration_us=row["total_duration_us"])


def ratio(k1, n1, k2, n2) -> dict:
    """Two proportions: rates with binomial SE and 95% Wilson intervals, their ratio and the unpooled z."""
    def arm(k, n):
        q, z = k / n, 1.959963984540054
        mid, half = (q + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return dict(k=k, n=n, p=q, se=math.sqrt(q * (1 - q) / n), wilson=[mid - half, mid + half])
    a, b = arm(k1, n1), arm(k2, n2)
    return dict(arm1=a, arm2=b, ratio=a["p"] / b["p"], z=(a["p"] - b["p"]) / math.hypot(a["se"], b["se"]))


def paper(get) -> dict:
    """Every number Paper 2 v4 takes from a file that moved; `get(rel)` reads a file of design/ at one of the two revisions."""
    out = {}
    m4, bs, m5 = get("memory_422.json"), get("memory_bs.json"), get("memory_513.json")
    row4 = lambda r, v: next(x for x in m4["rows"] if x["experiment"] == "A" and x["rounds"] == r and x["basis"] == "z" and x["verify"] == v
                             and not x["loss"] and x["scale"] == 1 and not x["keep"])["samplers"]["ppvm_sample_stim"]
    for r in (1, 2):
        a, b = row4(r, False), row4(r, True)
        out[f"table row {r}: [[4,2,2]] verifier off / on, r={r}"] = ratio(a["logical_errors"], a["accepted"], b["logical_errors"], b["accepted"])
    e2 = {(x["scale"], dict(x["options"])["flags"]): x["samplers"] for x in m5["rows"] if "stim_high_stat" in x["samplers"]}
    for s in (0.1, 0.2, 0.3, 0.5, 1.0):
        a, b = e2[(s, True)]["stim_high_stat"], e2[(s, False)]["stim_high_stat"]
        out[f"E2 [[5,1,3]] flags on / off, s={s:g}, Stim"] = dict(ratio(a["logical_errors"], a["shots"], b["logical_errors"], b["shots"]),
                                                                 unflagged_lower_by=1 - b["logical_error"] / a["logical_error"])
    a, b = e2[(1.0, True)]["ppvm_sample_stim"], e2[(1.0, False)]["ppvm_sample_stim"]
    out["table row 6: E2 flags on / off, s=1, PPVM"] = ratio(a["logical_errors"], a["shots"], b["logical_errors"], b["shots"])
    for name, f, r in (("table row 7: Bacon-Shor unaware / erasure, r=2 z", bs, 2), ("table row 8: [[5,1,3]] unaware / erasure, r=3 z", m5, 3)):
        x = next(x for x in f["rows"] if x["rounds"] == r and x["basis"] == "z" and x["loss"])["samplers"]["ppvm_gt_api"]
        c = x["paired_loss_unaware_counts"]
        n = sum(c.values())
        ku, ka = c["unaware_only_err"] + c["both_err"], c["aware_only_err"] + c["both_err"]
        out[name] = dict(ratio(ku, n, ka, n), discordant=[c["aware_only_err"], c["unaware_only_err"]])
    pl = {(x["study"], x["rounds"], x["basis"]): x for x in get("paired_loss_unaware.json")["rows"]}
    out["McNemar"] = {f"{a} r={r} z": {k: v for k, v in pl[(a, r, "z")].items() if "p" in k or "cnemar" in k.lower()} for a, r in (("memory_bs.json", 2), ("memory_513.json", 3))}
    ll = {k: {x["variant"]: (x["errors"], x["accepted"]) for x in v} for k, v in get("leakage_logical.json").items() if isinstance(v, list)}
    pair = lambda key, a, b: ratio(*ll[key][a], *ll[key][b])
    out["table row 9: repetition tracked / as-loss, s=1"] = pair("repetition|r3|x1|z|fast", "tracked", "as_loss")
    out["table row 10: repetition no-repump / repump, s=1"] = pair("repetition|r3|x1|z|fast", "no_repump", "tracked")
    out["table row 11: repetition averaged / state-dependent, s=5"] = pair("repetition|r3|x5|z|python|tracked,tracked_sd", "tracked", "tracked_sd")
    out["table row 12: Bacon-Shor lone theta uncorrected / corrected"] = pair("bacon_shor|r2|x1|z|python|tracked,tracked_lone,tracked_lone_uncorrected", "tracked_lone_uncorrected", "tracked_lone")
    out["repetition s=5 lone theta uncorrected / corrected"] = pair("repetition|r3|x5|z|python|tracked,tracked_lone,tracked_lone_uncorrected", "tracked_lone_uncorrected", "tracked_lone")
    out["[[4,2,2]] s=2 no-repump / repump"] = pair("css_4_2_2|r2|x2|z|fast", "no_repump", "tracked")
    for k, t in (("repetition|r3|x1|z|fast", "repetition s=1"), ("repetition|r3|x5|z|fast", "repetition s=5"), ("css_4_2_2|r2|x2|z|fast", "[[4,2,2]] s=2"),
                 ("bacon_shor|r2|x1|z|fast", "Bacon-Shor s=1")):
        out[f"patch table: {t} base (neither) / patched (tracked)"] = pair(k, "neither", "tracked")
        out[f"Fig. 5(c): {t} as_loss / tracked"] = pair(k, "as_loss", "tracked")
    ec, dm = get("full_dm/echo_422.json"), get("full_dm/memory_422.json")
    res = lambda d, **kw: next(x["result"] for x in d["rows"] if all(x.get(k) == v for k, v in kw.items()))
    for b in "zx":
        tw, gr = res(ec, basis=b, echo=True, mode="twirled"), res(ec, basis=b, echo=True, mode="ground_1")
        rb = res(dm, rounds=2, basis=b, verify=True, loss=True, mode="lindblad_rabi")
        out[f"echoed [[4,2,2]] r=2 {b}, s=1: untwirled shared detuning against the twirl"] = dict(
            ratio_to_twirl=gr["logical_error"] / tw["logical_error"], ratio_se=gr["logical_error_se"] / tw["logical_error"],
            ratio_to_untwirled_charge=gr["logical_error"] / rb["logical_error"], acceptance_twirl=tw["acceptance"], acceptance_untwirled_charge=rb["acceptance"],
            acceptance_shared=gr["acceptance"], acceptance_shared_se=gr["acceptance_se"])
    off, tw = res(ec, basis="z", echo=False, mode="ground_1"), res(ec, basis="z", echo=True, mode="twirled")
    out["no echo, z, s=1, against the echoed twirl"] = dict(ratio=off["logical_error"] / tw["logical_error"], se=off["logical_error_se"] / tw["logical_error"])
    out["per round, [[4,2,2]]"] = m4["per_round"]
    out["max |z| PPVM against Stim"] = {f: dict(checks=len(d["checks"]), max_abs_z=max(abs(x["z"]) for x in d["checks"])) for f, d in (("memory_422", m4), ("memory_513", m5), ("memory_bs", bs))}
    out["full_dm against PPVM"] = dm["ppvm_comparison"]
    circ = [c["sampling"] for f in ("rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024") for c in get(f"circuits/{f}.json")["circuits"].values()]
    out["circuit checks"] = dict(n=len(circ), nominal_max=max(c["max_abs_z"] for c in circ), control_min=min(c["control_max_abs_z"] for c in circ),
                                 control_max=max(c["control_max_abs_z"] for c in circ))
    aud = get("check_513.json")["e2_dem_audit"]
    out["E2 single-fault audit"] = [dict(scale=a["scale"], flags=a["flags"], misdecoded=a["misdecoded_single_terms"], exactly_one_fault_mass=a["exactly_one_fault_mass"],
                                         share_of_p_l=a["exactly_one_fault_mass"] / e2[(a["scale"], a["flags"])]["stim_high_stat"]["logical_error"]) for a in aud]
    return out


def paper_md(old: dict, new: dict) -> str:
    """The numbers of `paper`, old and new, as tables."""
    def cell(x):
        a, b = x["arm1"], x["arm2"]
        one = lambda y: f"{y['k']:,}/{y['n']:,} ({y['p']:.3e} ± {y['se']:.1e}) [{y['wilson'][0]:.3e}, {y['wilson'][1]:.3e}]"
        return f"{one(a)}; {one(b)}; ratio {x['ratio']:.4g}, z {x['z']:+.2f}" + (f"; unflagged lower by {x['unflagged_lower_by']:.1%}" if "unflagged_lower_by" in x else "") + (
            f"; discordant {x['discordant'][0]}/{x['discordant'][1]}" if "discordant" in x else "")
    md = ["# Numbers of Paper 2 v4 that move", "", "Written by `python -m scripts.detuning_rerun` (arm 1 counts; arm 2 counts; unpooled z, 95% Wilson intervals).", ""]
    for k in new:
        if isinstance(new[k], dict) and "arm1" in new[k]:
            md += [f"**{k}**", "", f"- old: {cell(old[k])}", f"- new: {cell(new[k])}", ""]
    for k in ("McNemar", "circuit checks", "full_dm against PPVM", "max |z| PPVM against Stim", "no echo, z, s=1, against the echoed twirl",
              "echoed [[4,2,2]] r=2 z, s=1: untwirled shared detuning against the twirl", "echoed [[4,2,2]] r=2 x, s=1: untwirled shared detuning against the twirl"):
        md += [f"**{k}**", "", f"- old: `{json.dumps(old[k])}`", f"- new: `{json.dumps(new[k])}`", ""]
    md += ["**Per round, [[4,2,2]] (linear fits over rounds 1 to 4)**", "", "| basis | verified | loss | P_L per round old | new | acceptance per round old | new |", "|---|---|---|---|---|---|---|"]
    for o, n in zip(old["per round, [[4,2,2]]"], new["per round, [[4,2,2]]"]):
        md.append(f"| {n['basis']} | {n['variant']} | {n['loss']} | {o['logical_error_per_round']:.3e} | {n['logical_error_per_round']:.3e} | {o['acceptance_per_round']:.4f} | {n['acceptance_per_round']:.4f} |")
    md += ["", "**E2 single-fault audit** (misdecoded single DEM terms; share of the all-shot P_L)", "", "| s | flags | misdecoded old | new | share old | new |", "|---|---|---|---|---|---|"]
    for o, n in zip(old["E2 single-fault audit"], new["E2 single-fault audit"]):
        md.append(f"| {n['scale']:g} | {n['flags']} | {o['misdecoded']} | {n['misdecoded']} | {o['share_of_p_l']:.4%} | {n['share_of_p_l']:.4%} |")
    return "\n".join(md) + "\n"


def key(row: dict) -> tuple:
    return tuple(json.dumps(row.get(k)) for k in ("experiment", "rounds", "basis", "verify", "loss", "scale", "keep", "options"))   # not `bare`: a result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="450096d")
    ap.add_argument("--out", default="ground_detuning_2026-11")
    a = ap.parse_args(argv)
    OUT = REPORTS / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"base": a.base, "memory": {}, "full_dm": {}}
    for f in MEMORY:
        old, new = at(a.base, f"design/{f}.json"), json.loads((DESIGN / f"{f}.json").read_text())
        news = {key(r): r for r in new["rows"]}
        rows = []
        for r in old["rows"]:
            n = news[key(r)]
            o, m = memory_point(r), memory_point(n)
            se = math.hypot(o["logical_error_se"], m["logical_error_se"])
            z = (m["logical_error"] - o["logical_error"]) / se if se else 0.0
            rows.append(dict(rounds=r["rounds"], basis=r["basis"], verify=r["verify"], loss=r["loss"], scale=r["scale"], keep=r.get("keep"), options=r["options"],
                             program_moved=r["program_ref"] != n["program_ref"], old=o, new=m, z=z))
        out["memory"][f] = rows
    for f in ("echo_422", "memory_422"):
        old, new = at(a.base, f"design/full_dm/{f}.json"), json.loads((DESIGN / "full_dm" / f"{f}.json").read_text())
        k = lambda r: tuple(str(r.get(x)) for x in ("rounds", "basis", "verify", "loss", "echo", "mode"))
        olds = {k(r): r["result"] for r in old["rows"]}
        pick = lambda d: {x: d[x] for x in ("acceptance", "acceptance_se", "logical_error", "logical_error_se") if x in d}
        out["full_dm"][f] = [dict(zip(("rounds", "basis", "verify", "loss", "echo", "mode"), k(r)), old=pick(olds[k(r)]), new=pick(r["result"]))
                             for r in new["rows"]]
    out["paper"] = dict(old=paper(lambda rel: at(a.base, f"design/{rel}")), new=paper(lambda rel: json.loads((DESIGN / rel).read_text())))
    (OUT / "old_new.json").write_text(json.dumps(out, indent=1) + "\n")
    md = [f"# Old and new numbers ({a.base} against the working tree)", "", "Written by `python -m scripts.detuning_rerun`. `z`: new less old over the standard errors in quadrature.", ""]
    for f, rows in out["memory"].items():
        md += [f"## {f}.json", "", "| rounds | basis | verify | loss | scale | keep | sampler | options | P_L old | P_L new | z | acceptance old | new |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            o, n = r["old"], r["new"]
            pl = lambda d: f"{d['logical_error']:.3e}({d['logical_error_se']:.0e})"
            ac = lambda d: f"{d.get('acceptance', d.get('postselect_acceptance', float('nan'))):.4f}"
            md.append(f"| {r['rounds']} | {r['basis']} | {r['verify']} | {r['loss']} | {r['scale']} | {r['keep'] or ''} | {o['sampler']} | {r['options'] if len(r['options']) > 1 else ''} | "
                      f"{pl(o)} | {pl(n)} | {r['z']:+.1f} | {ac(o)} | {ac(n)} |")
        md.append("")
    for f, rows in out["full_dm"].items():
        md += [f"## full_dm/{f}.json", "", "| rounds | basis | verify | loss | echo | mode | acceptance old | new | P_L old | P_L new |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            md.append(f"| {r['rounds']} | {r['basis']} | {r['verify']} | {r['loss']} | {r['echo']} | {r['mode']} | {r['old']['acceptance']:.4f} | {r['new']['acceptance']:.4f} | "
                      f"{r['old']['logical_error']:.4e} | {r['new']['logical_error']:.4e} |")
        md.append("")
    (OUT / "old_new.md").write_text("\n".join(md))
    (OUT / "paper_numbers.md").write_text(paper_md(out["paper"]["old"], out["paper"]["new"]))
    print(OUT / "old_new.md")


if __name__ == "__main__":
    main()
