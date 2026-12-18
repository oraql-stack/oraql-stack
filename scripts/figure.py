# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Figures and tables of a result for a paper: the same result document the visualizer shows, rendered without a browser.

Run: python -m scripts.figure                                   (lists the results, their figures and tables)
     python -m scripts.figure <result> [figure|table ...] [--fmt pdf,svg,png,csv,tex] [--screen] [--scale N] [--out DIR]
     python -m scripts.figure --stats stats.csv [--x rounds] [--group label] [--id NAME] [--fmt ...] [--out DIR]

<result> is an id of scripts.result_views (for example `leakage`), an exported result such as `layer_l2` (the layer pages'
charts), or a result document (a .json file). Figures go to
pdf/svg/png in the `paper` theme (one journal column; --screen for the visualizer's), tables to csv (with the provenance
and the git commit as `#` lines) and tex (a booktabs tabular, values with their standard error as 2.24(12)). With no
figure or table named, all of them are written. --stats makes a document from a sinter CSV (a research sweep or a job's
stats.csv: docs/research.md) and writes it too, as <id>.json. Output goes to --out (default figures/, not tracked).
"""
import argparse
import json
import pathlib
import subprocess
import sys

from oraql.lab import views as V
from oraql.paths import ROOT
from scripts import result_views as RV

FIGURE_FORMATS, TABLE_FORMATS = ("pdf", "svg", "png"), ("csv", "tex")


def commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "design"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return out + (" (design/ has uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


EXPORTED = ROOT / "oraql-visualizer" / "public" / "data" / "results"


def load(name: str) -> dict:
    """A result by id (scripts.result_views, or an exported one such as layer_l2), or a result document file."""
    p = pathlib.Path(name)
    if p.suffix != ".json" and name not in RV.RESULTS and (EXPORTED / f"{name}.json").exists():
        p = EXPORTED / f"{name}.json"
    if p.suffix == ".json" and p.exists():
        doc = json.loads(p.read_text())
        V.check(doc)
        return doc
    return RV.build(name)


def from_csv(path: str, x: str, group: str, id: str | None) -> dict:
    import sinter
    stats = sinter.read_stats_from_csv_files(path)
    rows = V.summary_rows(stats)
    id = id or pathlib.Path(path).stem
    return V.from_stats(rows, id, f"Sweep {id}", f"How does the logical error change with {x}?", f"sinter CSV {path}",
                        [V.source(str(path), rows)], x=x, group=group)


def write(doc: dict, names: list[str], fmts: list[str], variant: str, scale: float, out: pathlib.Path) -> list[pathlib.Path]:
    figs = {f["id"] for f in doc["figures"]}
    tabs = {t["name"] for t in doc["tables"]}
    unknown = set(names) - figs - tabs
    if unknown:
        raise SystemExit(f"{doc['id']}: no figure or table {sorted(unknown)}; figures {sorted(figs)}, tables {sorted(tabs)}")
    names = names or sorted(figs) + sorted(tabs)
    out.mkdir(parents=True, exist_ok=True)
    written, head = [], [f"commit: {commit()}"]
    for n in names:
        for fmt in fmts:
            f = out / f"{doc['id']}_{n}.{fmt}"
            if n in figs and fmt in FIGURE_FORMATS:
                data = {"pdf": lambda: V.to_pdf(doc, n, variant), "svg": lambda: V.to_svg(doc, n, variant).encode(),
                        "png": lambda: V.to_png(doc, n, variant, scale)}[fmt]()
                f.write_bytes(data)
            elif n in tabs and fmt in TABLE_FORMATS:
                f.write_text(V.to_csv(doc, n, head) if fmt == "csv" else V.to_latex(doc, n))
            else:
                continue
            written.append(f)
    return written


def listing() -> None:
    for k in RV.RESULTS:
        d = RV.build(k)
        print(f"{k}: {d['title']}")
        print("  figures: " + ", ".join(f["id"] for f in d["figures"]))
        print("  tables:  " + ", ".join(t["name"] for t in d["tables"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.figure", description=__doc__.split("\n")[0])
    ap.add_argument("result", nargs="?")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--fmt", default="pdf,csv,tex")
    ap.add_argument("--screen", action="store_true", help="the visualizer's theme instead of the paper theme")
    ap.add_argument("--scale", type=float, default=4, help="PNG pixels per point (default 4)")
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--stats", help="a sinter CSV to make the document from")
    ap.add_argument("--x", default="rounds")
    ap.add_argument("--group", default="label")
    ap.add_argument("--id")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    fmts = [f for f in a.fmt.split(",") if f]
    bad = set(fmts) - set(FIGURE_FORMATS) - set(TABLE_FORMATS)
    if bad:
        raise SystemExit(f"unknown formats {sorted(bad)}; choose from {FIGURE_FORMATS + TABLE_FORMATS}")
    out = pathlib.Path(a.out)
    if a.stats:
        doc = from_csv(a.stats, a.x, a.group, a.id)
        names = [n for n in [a.result, *a.names] if n]
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{doc['id']}.json").write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {out / (doc['id'] + '.json')}")
    elif a.result:
        doc, names = load(a.result), a.names
    else:
        listing()
        return 0
    for f in write(doc, names, fmts, "screen" if a.screen else "paper", a.scale, out):
        print(f"wrote {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
