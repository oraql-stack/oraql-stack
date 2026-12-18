# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Build the physics unit tests report: every operation and circuit check, its verdict per level and profile, the asserts and
the known limits, for collaborators.

Run: python -m scripts.build_test_report [--fragment PATH]
  reads design/operations/<profile>.json and design/circuits/<profile>.json (written by scripts.check_operations and
  scripts.check_circuits), fills design/templates/physics_tests.template.html and writes design/inspector/physics_tests.html.
  --fragment also writes the page body alone (no document skeleton), for publishing as a claude.ai artifact.
Every number on the page comes from those files, and the pass thresholds from oraql.lab.operations. Deterministic: the page
carries `results_ref`, the 16-hex-digit sha256 of the sorted-key JSON of the documents it reads, not a commit or a date.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys

from oraql.lab import operations as O
from oraql.paths import DESIGN, TEMPLATES
from scripts.check_operations import SHORT

TEMPLATE = TEMPLATES / "physics_tests.template.html"
OUT = DESIGN / "inspector" / "physics_tests.html"
OPS_LEVELS = [("inputs", "Inputs"), ("simulation", "Simulation"), ("channel", "Channel"), ("sampling", "Sampling")]
CIRC_LEVELS = [("ledger", "Ledger"), ("trajectory", "Atom paths"), ("exact", "Exact runs"), ("sampling", "Sampling")]
GOALS = {1: "Single-qubit operations", 2: "Two-qubit operations"}
WORDS = {
    "right": "agrees with the independent check, or exact",
    "approximate": "agrees within a stated size; the size is shown",
    "measured": "taken from a cited measurement; no model needed",
    "assumed": "an assumed value, stated; no model needed",
    "missing": "no model or no check at this level yet",
    "refused": "an illegal layout the compiler refuses, built on purpose to size what the rule prevents",
    "wrong": "disagrees: a failed check",
}
ORDER = ["wrong", "missing", "refused", "assumed", "measured", "approximate"]
GLYPH = {"right": "✓", "approximate": "≈", "measured": "M", "assumed": "A", "missing": "–", "refused": "⊘", "wrong": "✗"}
SKELETON = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n{head}</head>\n<body>\n{body}\n</body>\n</html>\n')
BODY = '<div class="wrap">'             # the template's head part (title, fonts, style) ends where the page body starts

e = html.escape


def label(p: str) -> tuple[str, str]:
    atom, src = SHORT[p].split(", ", 1)
    return atom, src


def abbrev(p: str) -> str:
    atom, src = label(p)
    return atom.split("-")[0] if sum(label(q)[0] == atom for q in O.PROFILES) == 1 else src[:2]


def chip(word: str) -> str:
    return f'<span class="chip w-{e(word)}">{e(word)}</span>'


def dot(word: str, p: str) -> str:
    who = " ".join(label(p))
    return f'<span class="dot w-{e(word)}" title="{e(who)}: {e(word)}" role="img" aria-label="{e(who)}: {e(word)}">{GLYPH[word]}</span>'


def sci(x: float) -> str:
    """1e-4, not 0.0001 or 1e-04."""
    m, ex = f"{x:.0e}".split("e")
    return f"{m}e{int(ex)}"


def fmt(x) -> str:
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def row(kind: str, cid: str, byp: dict, levels: list) -> str:
    heads = "".join(f'<td class="lv">{"".join(dot(byp[p]["verdict"][k]["word"], p) for p in O.PROFILES)}</td>' for k, _ in levels)
    ok = all(byp[p]["passed"] for p in O.PROFILES)
    n_exp = sum(len(byp[p]["expectations"]) for p in O.PROFILES)
    n_ok = sum(x["passed"] for p in O.PROFILES for x in byp[p]["expectations"])
    detail = []
    for p in O.PROFILES:
        d = byp[p]
        atom, src = label(p)
        lv = "".join(
            f'<div class="dl"><dt>{e(name)}</dt><dd>{chip(d["verdict"][k]["word"])} {e(d["verdict"][k].get("note", ""))}'
            + (f' <span class="size">size {fmt(d["verdict"][k]["size"])}</span>' if d["verdict"][k].get("size") else "")
            + "</dd></div>" for k, name in levels)
        ex = "".join(f'<li class="{"pass" if x["passed"] else "fail"}"><span class="mark" aria-hidden="true">{"✓" if x["passed"] else "✗"}</span>'
                     f'<span class="vh">{"passed" if x["passed"] else "failed"}: </span>{e(x["name"])}</li>' for x in d["expectations"])
        ap = d.get("approximations") or []
        apx = ("<p class='apx-h'>Approximations in force</p><ul class='apx'>" + "".join(f"<li>{e(a)}</li>" for a in ap) + "</ul>") if ap else ""
        detail.append(f'<div class="prof"><h4>{e(atom)} <span>{e(src)}</span></h4><dl>{lv}</dl>'
                      f'<p class="apx-h">Expectations</p><ul class="exp">{ex}</ul>{apx}</div>')
    title = byp[O.PROFILES[0]]["title"]
    return (f'<tbody class="case"><tr><th scope="row">'
            f'<button class="open" type="button" aria-expanded="false" aria-controls="d-{kind}-{cid}"><span class="t">{e(title)}</span>'
            f'<code>{e(cid)}</code></button></th>{heads}'
            f'<td class="ex {"ok" if ok else "bad"}">{n_ok}/{n_exp}</td></tr>'
            f'<tr class="detail" id="d-{kind}-{cid}" hidden><td colspan="{len(levels) + 2}"><div class="profs">{"".join(detail)}</div></td></tr></tbody>')


def table(kind: str, ids: list, docs: dict, levels: list, group=None) -> str:
    head = "".join(f'<th scope="col">{e(n)}</th>' for _, n in levels)
    sub = "".join("<th>" + "".join(f"<span>{e(abbrev(p))}</span>" for p in O.PROFILES) + "</th>" for _ in levels)
    body, last = [], None
    for cid in ids:
        byp = {p: docs[p][cid] for p in O.PROFILES}
        if group:
            g = group(byp[O.PROFILES[0]])
            if g != last:
                body.append(f'<tbody class="grp"><tr><th colspan="{len(levels) + 2}" scope="colgroup">{e(g)}</th></tr></tbody>')
                last = g
        body.append(row(kind, cid, byp, levels))
    return (f'<div class="tw"><table class="m"><thead><tr><th scope="col">Check</th>{head}<th scope="col">Passed</th></tr>'
            f'<tr class="sub"><th></th>{sub}<th></th></tr></thead>' + "".join(body) + "</table></div>")


def limits(docs_by_kind: list) -> list[dict]:
    """Every verdict that is not plain right, on any profile, apart from partly assumed inputs; one entry per distinct note."""
    out = []
    for docs, levels in docs_by_kind:
        first = docs[O.PROFILES[0]]
        for cid in first:
            for k, name in levels:
                bad = {p: docs[p][cid]["verdict"][k] for p in O.PROFILES}
                bad = {p: v for p, v in bad.items() if v["word"] != "right" and not (v["word"] == "approximate" and k == "inputs")}
                groups: dict = {}
                for p, v in bad.items():
                    groups.setdefault((v["word"], v.get("note", "")), []).append(p)
                for (w, note), ps in groups.items():
                    sizes = [docs[p][cid]["verdict"][k].get("size") for p in ps]
                    out.append(dict(title=first[cid]["title"], level=name, word=w, note=note,
                                    who="all three profiles" if len(ps) == len(O.PROFILES) else ", ".join(" ".join(label(p)) for p in ps),
                                    size=max((x for x in sizes if x), default=None)))
    out.sort(key=lambda x: (ORDER.index(x["word"]), x["title"]))
    return out


def build() -> tuple[str, str]:
    ops = {p: json.loads((DESIGN / "operations" / f"{p}.json").read_text()) for p in O.PROFILES}
    circ = {p: json.loads((DESIGN / "circuits" / f"{p}.json").read_text()) for p in O.PROFILES}
    ref = hashlib.sha256(json.dumps(dict(operations=ops, circuits=circ), sort_keys=True).encode()).hexdigest()[:16]
    ops = {p: d["cases"] for p, d in ops.items()}
    circ = {p: d["circuits"] for p, d in circ.items()}
    case_ids, circ_ids = list(ops[O.PROFILES[0]]), list(circ[O.PROFILES[0]])

    tiles = []
    for p in O.PROFILES:
        atom, src = label(p)
        exps = [x for d in [*ops[p].values(), *circ[p].values()] for x in d["expectations"]]
        cz = ops[p]["cz_per_atom"]["simulation"]
        trs = [d["trajectory"] for d in circ[p].values()]
        closest = min(t["closest_um"] for t in trs if t.get("closest_um") is not None)
        tiles.append(
            f'<div class="tile"><p class="who">{e(atom)} <span>{e(src)}</span></p>'
            f'<p class="big">{sum(x["passed"] for x in exps)}<span>/{len(exps)}</span></p>'
            f'<p class="cap">expectations pass over {len(ops[p])} operations and {len(circ[p])} circuits</p>'
            f'<dl class="kv"><div><dt>CZ error the model explains</dt><dd>{cz["model_over_measured"]:.2f}</dd></div>'
            f'<div><dt>Measured CZ error</dt><dd>{cz["one_minus_F_measured"]:.4f}</dd></div>'
            f'<div><dt>Closest non-partner pass, circuits</dt><dd>{closest:.4g} µm <small>(limit {trs[0]["r_move_min_um"]:g})</small></dd></div></dl></div>')

    lim = limits([(ops, OPS_LEVELS), (circ, CIRC_LEVELS)])
    lim_html = "".join(
        f'<li><div class="lh">{chip(x["word"])}<strong>{e(x["title"])}</strong><span class="lvl">{e(x["level"])}</span>'
        f'<span class="who">{e(x["who"])}</span></div><p>{e(x["note"])}'
        + (f' <span class="size">size {fmt(x["size"])}</span>' if x["size"] else "") + "</p></li>" for x in lim)
    legend = "".join(f'<div><dt><span class="dot w-{w}" aria-hidden="true">{GLYPH[w]}</span>{chip(w)}</dt><dd>{e(t)}</dd></div>'
                     for w, t in WORDS.items())
    key = " · ".join(f"{e(abbrev(p))} = {e(' '.join(label(p)))}" for p in O.PROFILES)
    names = [" ".join(label(p)) for p in O.PROFILES]
    dip = circ[O.PROFILES[0]][circ_ids[0]]["trajectory"]["partner_dip_frac"]
    fill = {
        "REF": ref, "NCASES": str(len(case_ids)), "NCIRC": str(len(circ_ids)), "NLIMITS": str(len(lim)),
        "PROFILES": e(", ".join(names[:-1]) + " and " + names[-1]), "KEY": key,
        "REL_PULSE": sci(O.REL_PULSE), "REL_WAIT": sci(O.REL_WAIT), "REL_CZ": sci(O.REL_CZ),
        "SWEEP": f"{O.SWEEP:.0%}", "SWEEP_ZERO": f"{O.SWEEP_ZERO:.0%}", "RESOLVE": f"{O.RESOLVE:g}", "Z_FAIL": f"{O.Z_FAIL:g}", "CONTROL": f"{O.CONTROL:g}", "CONTROL_PCT": f"{O.CONTROL - 1:.0%}",
        "TARGET": f"{O.TARGET_ERROR:.0%}", "DIP": f"{dip:.0%}",
        "TILES": "".join(tiles), "LEGEND": legend, "LIMITS": lim_html,
        "OPS": table("op", case_ids, ops, OPS_LEVELS, lambda d: f"Goal {d['goal']}: {GOALS[d['goal']]}"),
        "CIRC": table("c", circ_ids, circ, CIRC_LEVELS),
    }
    page = TEMPLATE.read_text()
    for k, v in fill.items():
        page = page.replace("{{" + k + "}}", v)
    assert "{{" not in page, page[page.index("{{"):page.index("{{") + 40]
    counts = {w: sum(x["word"] == w for x in lim) for w in ORDER}
    return page, f"results_ref {ref}; {len(case_ids)} operations, {len(circ_ids)} circuits; limits {counts}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fragment", help="also write the page body alone here (for a claude.ai artifact)")
    a = ap.parse_args(argv)
    page, summary = build()
    i = page.index(BODY)
    OUT.write_text(SKELETON.format(head=page[:i], body=page[i:].rstrip()))
    print(f"wrote {OUT.relative_to(DESIGN.parent)}; {summary}")
    if a.fragment:
        with open(a.fragment, "w") as f:
            f.write(page)
        print(f"wrote {a.fragment}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
