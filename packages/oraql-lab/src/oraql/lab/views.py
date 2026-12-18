# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Result documents: one JSON document per result with its tables, its figures and where the numbers come from, rendered
the same way on screen (oraql-visualizer), in a paper (`python -m scripts.figure`) and by MCP tools (docs/research.md,
"Figures and tables for papers").

A document follows the `ResultDocument` contract (result_document.json). A table is tidy rows with one unit per column;
the standard error of column `x` is column `x_se`. A figure is a plain Vega-Lite spec drawing one table by name (a concat of
panels may draw several, each by name; built here with Altair); `spec` fills in the rows and the theme (data/vega_theme.json: `screen` or `paper`), and `to_svg`,
`to_pdf` and `to_png` render it with vl-convert, no browser needed. Needs the `viz` extra (altair, vl-convert-python).
"""
from __future__ import annotations

import copy
import csv
import functools
import hashlib
import io
import json
import math
from importlib.resources import files

from oraql.contracts import estimands as E
from oraql.contracts.versions import version

SCHEMA_VERSION = version("result_document.json")
VARIANTS = ("screen", "paper")
# units of the columns oraql.lab.experiment.summarize writes; everything else there is a count, a label or a probability
SUMMARY_COLUMNS = ["label", "decoder", "code", "rounds", "basis", "distance", "loss", "scale", "profile", "level", "shots",
                   "errors", "discards", "acceptance", "acceptance_se", "logical_error", "logical_error_se"]
SUMMARY_DESCRIPTIONS = {"logical_error": E.describe("logical_error"), "acceptance": E.describe("acceptance"),
                        "label": "variant label of the experiment", "scale": "noise scale applied to every channel"}
P_FAIL_TITLE = "P_fail (any observable)"      # axis title of `logical_error` and `p_fail_any_observable`


def sha(obj) -> str:
    """`*_ref` convention (01 section 4): 16 hex digits of the sha256 of the sorted-key JSON."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def source(path: str, contents) -> dict:
    """A `ResultSource`: `contents` is the parsed JSON of the file (or the rows of a job)."""
    return {"path": path, "ref": sha(contents)}


def table(name: str, rows: list[dict], units: dict | None = None, descriptions: dict | None = None,
          columns: list[str] | None = None) -> dict:
    """A `ResultTable`. Columns are `columns` or the keys of the rows in first-seen order; a column missing from a row is
    null there, and so is an empty string. Units default to "1" (dimensionless or a label)."""
    units, descriptions = units or {}, descriptions or {}
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    cols = []
    for c in columns:
        col = {"name": c, "unit": units.get(c, "1")}
        if c in descriptions:
            col["description"] = descriptions[c]
        cols.append(col)
    return {"name": name, "columns": cols, "rows": [{c: _clean(r.get(c)) for c in columns} for r in rows]}


def _clean(v):
    """Cells are JSON scalars: numpy scalars unwrapped, NaN and infinities and empty strings null (CSV cannot tell them apart)."""
    if hasattr(v, "item"):            # numpy scalar
        v = v.item()
    if (isinstance(v, float) and not math.isfinite(v)) or v == "":
        return None
    return v


def figure(id: str, title: str, table: str, chart) -> dict:
    """A `ResultFigure` from an Altair chart (or a Vega-Lite dict) built without data: the data becomes `{"name": table}`
    and Altair's default config is dropped so the theme applies."""
    spec = chart if isinstance(chart, dict) else chart.to_dict(validate=True)
    spec = {k: v for k, v in spec.items() if k not in ("config", "data", "datasets", "$schema")}
    for d in _walk(spec):             # Altair gives data-less layers a placeholder dataset; they inherit the table instead
        if d.get("data") == {"name": "empty"}:
            del d["data"]
    return {"id": id, "title": title, "table": table, "spec": {"data": {"name": table}, **spec}}


def document(id: str, title: str, question: str, script: str, sources: list[dict], tables: list[dict],
             figures: list[dict], notes: list[str] = (), generated: str | None = None, build: dict | None = None) -> dict:
    """A checked `ResultDocument`: the envelope against the contract schema, each spec against Vega-Lite's schema, and
    every field a figure encodes against its table's columns (or a field a transform of the spec computes). `build` is
    the software that produced the rows (`oraql.lab.provenance.build`), for documents not stored in the repository."""
    prov = {"script": script, "sources": list(sources)}
    if generated:
        prov["generated"] = generated
    if build is not None:
        prov["build"] = build
    doc = {"schema_version": SCHEMA_VERSION, "id": id, "title": title, "question": question, "provenance": prov,
           "tables": list(tables), "figures": list(figures)}
    if notes:
        doc["notes"] = list(notes)
    check(doc)
    return doc


def check(doc: dict) -> None:
    """Raise ValueError when `doc` is not a valid result document."""
    from oraql.contracts import schema
    errs = schema.errors(doc, "result_document.json")
    if errs:
        raise ValueError(f"{doc.get('id')}: {errs[0].message} at {list(errs[0].absolute_path)}")
    names = [t["name"] for t in doc["tables"]]
    if len(set(names)) != len(names) or len({f["id"] for f in doc["figures"]}) != len(doc["figures"]):
        raise ValueError(f"{doc['id']}: table names and figure ids must be unique")
    for t in doc["tables"]:
        cols = {c["name"] for c in t["columns"]}
        for c in cols:
            try:
                E.check_column(c)
            except ValueError as e:
                raise ValueError(f"{doc['id']}/{t['name']}: {e}") from None
        if any(set(r) != cols for r in t["rows"]):
            raise ValueError(f"{doc['id']}/{t['name']}: every row must have exactly the columns {sorted(cols)}")
    for f in doc["figures"]:
        used = data_names(f)
        if not used <= set(names):
            raise ValueError(f"{doc['id']}/{f['id']}: no table {sorted(used - set(names))}")
        _validate_spec(f["spec"], f"{doc['id']}/{f['id']}")
        cols = {c["name"] for t in doc["tables"] if t["name"] in used for c in t["columns"]}
        missing = _fields(f["spec"]) - cols - _computed(f["spec"])
        if missing:
            raise ValueError(f"{doc['id']}/{f['id']}: fields {sorted(missing)} are not columns of {f['table']!r}")


def data_names(fig: dict) -> set:
    """Tables a figure reads: its `table`, and any other named data inside the spec (a concat of panels drawing
    different tables)."""
    return {fig["table"]} | {d["data"]["name"] for d in _walk(fig["spec"]) if isinstance(d.get("data"), dict) and "name" in d["data"]}


def _validate_spec(spec: dict, where: str) -> None:
    import jsonschema
    errs = list(_vl_validator().iter_errors(spec))
    if errs:
        raise ValueError(f"{where}: not a valid Vega-Lite spec: {jsonschema.exceptions.best_match(errs).message[:200]}")


@functools.cache
def _vl_validator():
    import jsonschema
    from altair.vegalite.v6 import schema as vl
    return jsonschema.Draft7Validator(vl.load_schema())


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _fields(spec: dict) -> set:
    """Columns the spec reads (`field` of encodings and transforms; nested names like `a.b` read column `a`)."""
    return {d["field"].split(".")[0] for d in _walk(spec) if isinstance(d.get("field"), str)}


def _computed(spec: dict) -> set:
    """Fields the spec's transforms create (`as`, also inside aggregate and window)."""
    out = set()
    for d in _walk(spec):
        for t in d.get("transform", []) if isinstance(d.get("transform"), list) else []:
            a = t.get("as")
            out.update([a] if isinstance(a, str) else [x for x in (a or []) if isinstance(x, str)])
            for agg in t.get("aggregate", []) or t.get("window", []) or []:
                if isinstance(agg, dict) and agg.get("as"):
                    out.add(agg["as"])
    return out


# ---------------------------------------------------------------------------------------------------------- rendering
def theme(variant: str = "screen") -> dict:
    """The Vega config of a variant: `screen` (the visualizer) or `paper` (one journal column, black text, no grid)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: choose from {VARIANTS}")
    return json.loads((files("oraql.lab") / "data" / "vega_theme.json").read_text())[variant]


def get_figure(doc: dict, figure: int | str = 0) -> dict:
    figs = doc["figures"]
    if isinstance(figure, int):
        return figs[figure]
    for f in figs:
        if f["id"] == figure:
            return f
    raise KeyError(f"{doc['id']}: no figure {figure!r}; figures are {[f['id'] for f in figs]}")


def get_table(doc: dict, name: str) -> dict:
    for t in doc["tables"]:
        if t["name"] == name:
            return t
    raise KeyError(f"{doc['id']}: no table {name!r}; tables are {[t['name'] for t in doc['tables']]}")


def spec(doc: dict, figure: int | str = 0, variant: str = "screen") -> dict:
    """The complete Vega-Lite spec of a figure: its rows inlined as a named dataset and the theme as config."""
    from altair.vegalite.v6 import schema as vl
    f = get_figure(doc, figure)
    s = copy.deepcopy(f["spec"])
    s["$schema"] = vl.SCHEMA_URL
    s["datasets"] = {n: get_table(doc, n)["rows"] for n in sorted(data_names(f))}
    s["config"] = theme(variant)
    return s


def _vl_version() -> str:
    from altair.vegalite.v6 import schema as vl
    return ".".join(vl.SCHEMA_VERSION.lstrip("v").split(".")[:2])


def to_svg(doc: dict, figure: int | str = 0, variant: str = "screen") -> str:
    import vl_convert as vlc
    return vlc.vegalite_to_svg(spec(doc, figure, variant), vl_version=_vl_version())


def to_pdf(doc: dict, figure: int | str = 0, variant: str = "paper") -> bytes:
    import vl_convert as vlc
    return vlc.vegalite_to_pdf(spec(doc, figure, variant), vl_version=_vl_version())


def to_png(doc: dict, figure: int | str = 0, variant: str = "screen", scale: float = 2) -> bytes:
    import vl_convert as vlc
    return vlc.vegalite_to_png(spec(doc, figure, variant), vl_version=_vl_version(), scale=scale)


def to_csv(doc: dict, name: str, header: list[str] = ()) -> str:
    """The table as CSV after `#` comment lines: the provenance, `header` (e.g. a commit), the units, and the column types
    as a JSON object (read back by `read_csv`)."""
    t = get_table(doc, name)
    lines = [f"# {doc['id']}/{name}: {doc['title']}", f"# script: {doc['provenance']['script']}"]
    lines += [f"# source: {s['path']} {s['ref']}" for s in doc["provenance"]["sources"]]
    lines += [f"# {h}" for h in header]
    lines.append("# units: " + ", ".join(f"{c['name']}={c['unit']}" for c in t["columns"]))
    lines.append("# types: " + json.dumps({c["name"]: _kind(t["rows"], c["name"]) for c in t["columns"]}))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    cols = [c["name"] for c in t["columns"]]
    w.writerow(cols)
    for r in t["rows"]:
        w.writerow(["" if r[c] is None else _csv_value(r[c]) for c in cols])
    return "\n".join(lines) + "\n" + buf.getvalue()


def _csv_value(v):
    return repr(v) if isinstance(v, float) else v


def _kind(rows: list[dict], col: str) -> str:
    vals = [r[col] for r in rows if r[col] is not None]
    if vals and all(isinstance(v, bool) for v in vals):
        return "bool"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return "number"
    return "string"


def read_csv(text: str) -> list[dict]:
    """Rows back from `to_csv`, typed by its `# types:` line (empty cells are null)."""
    head = [ln for ln in text.splitlines() if ln.startswith("# types: ")]
    kinds = json.loads(head[0][len("# types: "):]) if head else {}
    body = [ln for ln in text.splitlines() if not ln.startswith("#")]
    return [{k: _parse(v, kinds.get(k, "string")) for k, v in r.items()} for r in csv.DictReader(body)]


def _parse(v: str, kind: str):
    if v == "":
        return None
    if kind == "bool":
        return v == "True"
    if kind == "number":
        try:
            return int(v)
        except ValueError:
            return float(v)
    return v


def fmt_se(v: float, se: float | None) -> str:
    """A value with its standard error in parentheses, two significant digits of the error: 2.24(12)\\times10^{-4}."""
    if v is None:
        return "--"
    if not se or not math.isfinite(se):
        return _fmt_plain(v)
    e = math.floor(math.log10(abs(v))) if v else math.floor(math.log10(se))
    if -2 <= e <= 3:
        e = 0
    m, s = v / 10 ** e, se / 10 ** e
    d = max(0, 1 - math.floor(math.log10(s)))
    digits = round(s * 10 ** d)
    if digits >= 100:                     # 0.0996 -> 0.10: one decimal fewer
        d, digits = max(0, d - 1), round(s * 10 ** max(0, d - 1))
    body = f"{m:.{d}f}({digits})"
    return body if e == 0 else f"{body}\\times10^{{{e}}}"


def _fmt_plain(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return _tex(str(v))
    if isinstance(v, int) or (abs(v) >= 1e-2 and abs(v) < 1e4) or v == 0:
        return f"{v:,}".replace(",", "{,}") if isinstance(v, int) else f"{v:.4g}"
    m, e = f"{v:.3e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def _tex(s: str) -> str:
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("$", "\\$"),
                 ("{", "\\{"), ("}", "\\}"), ("|", "\\textbar{}"), (">", "\\textgreater{}"), ("<", "\\textless{}")):
        s = s.replace(a, b)
    return s


def to_latex(doc: dict, name: str, columns: list[str] | None = None) -> str:
    """A booktabs tabular of the table; a column with an `_se` partner is written as value(se) and the partner dropped.
    Units other than "1" go in the header."""
    t = get_table(doc, name)
    units = {c["name"]: c["unit"] for c in t["columns"]}
    cols = columns or [c for c in units if not (c.endswith("_se") and c[:-3] in units)]
    numeric = [all(isinstance(r[c], (int, float)) and not isinstance(r[c], bool) for r in t["rows"] if r[c] is not None)
               for c in cols]
    head = [_tex(c) + (f" ({_tex(units[c])})" if units[c] != "1" else "") for c in cols]
    out = [f"% {doc['id']}/{name}: {doc['title']} ({doc['provenance']['script']})",
           "\\begin{tabular}{" + "".join("r" if n else "l" for n in numeric) + "}", "\\toprule",
           " & ".join(head) + " \\\\", "\\midrule"]
    for r in t["rows"]:
        cells = []
        for c, n in zip(cols, numeric):
            v = r[c]
            if n and v is not None:
                cells.append("$" + (fmt_se(v, r.get(c + "_se")) if c + "_se" in units else _fmt_plain(v)) + "$")
            else:
                cells.append("--" if v is None else _tex(str(v)))
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------------ chart helpers
def _enc(alt, field: str, kind: str, title: str | None, log: bool = False, integer: bool = False, **kw):
    """A positional channel: log scales with a few compact labels, linear ones not forced to include zero."""
    cls = {"x": alt.X, "y": alt.Y}[kind]
    args = dict(title=title if title is not None else field, **kw)
    if field.endswith(":Q"):
        args["scale"] = alt.Scale(type="log") if log else alt.Scale(zero=False)
        if log:
            args["axis"] = alt.Axis(format="~g", tickCount=5)
        elif integer:
            args["axis"] = alt.Axis(format="d", tickMinStep=1)
    return cls(field, **args)


def lines(x: str, y: str, color: str | None = None, dash: str | None = None, facet: str | None = None,
          xtitle: str | None = None, ytitle: str | None = None, logx: bool = False, logy: bool = False,
          xtype: str = "quantitative", errors: bool = True, tooltip: list[str] = (), xint: bool = False):
    """Lines with points and ±1 standard error bars (from the column `<y>_se`), coloured, dashed and faceted by columns."""
    import altair as alt
    xenc = _enc(alt, f"{x}:{xtype[0].upper()}", "x", xtitle if xtitle is not None else x, logx, xint)
    ytitle = ytitle if ytitle is not None else y
    yenc = _enc(alt, f"{y}:Q", "y", ytitle, logy)
    enc = dict(x=xenc, y=yenc)
    if color:
        enc["color"] = alt.Color(f"{color}:N")
    if dash:
        enc["strokeDash"] = alt.StrokeDash(f"{dash}:N")
    tips = list(tooltip) or ([f"{x}:{xtype[0].upper()}", f"{y}:Q"] + ([f"{y}_se:Q"] if errors else [])
                             + [f"{c}:N" for c in (color, dash, facet) if c])
    base = alt.Chart()
    layers = [base.mark_line().encode(**enc), base.mark_point().encode(**{k: v for k, v in enc.items() if k != "strokeDash"},
                                                                        tooltip=tips)]
    if errors:
        floor = "1e-300" if logy else "-1e300"
        bar = base.transform_calculate(lo=f"max(datum.{y} - datum.{y}_se, {floor})", hi=f"datum.{y} + datum.{y}_se")
        benc = dict(x=xenc, y=alt.Y("lo:Q", title=ytitle), y2="hi:Q")
        if color:
            benc["color"] = alt.Color(f"{color}:N")
        layers.insert(0, bar.mark_rule().encode(**benc))
    chart = alt.layer(*layers)
    return _facet(alt, chart, facet)


def bars(x: str, y: str, color: str | None = None, facet: str | None = None, xtitle: str | None = None,
         ytitle: str | None = None, logy: bool = False, errors: bool = False, sort=None, fold: list[str] = ()):
    """Grouped bars (offset by `color`), with ±1 standard error rules from `<y>_se` when `errors`. With `fold`, the
    listed columns become rows: `color` names the column and `y` holds its value (a wide table drawn as bars). On a log
    scale a bar has no zero to start from, so with `logy` bars start at half the smallest positive value and zeros are
    left out."""
    import altair as alt
    if fold and not color:
        raise ValueError("fold needs color: the name of the folded column")
    xenc = alt.X(f"{x}:N", title=xtitle if xtitle is not None else x, sort=sort)
    ytitle = ytitle if ytitle is not None else y
    yenc = _enc(alt, f"{y}:Q", "y", ytitle, logy)
    enc = dict(x=xenc, y=yenc, tooltip=[f"{x}:N", f"{y}:Q"] + ([f"{color}:N"] if color else []) + ([f"{y}_se:Q"] if errors else []))
    if color:
        enc.update(color=alt.Color(f"{color}:N"), xOffset=alt.XOffset(f"{color}:N"))
    base = alt.Chart().transform_fold(list(fold), as_=[color, y]) if fold else alt.Chart()
    if logy:
        base = base.transform_filter(f"datum.{y} > 0").transform_joinaggregate(_min=f"min({y})", groupby=[]).transform_calculate(_floor="datum._min / 2")
        enc["y2"] = alt.Y2("_floor:Q")
    layers = [base.mark_bar().encode(**enc)]
    if errors:
        floor = "1e-300" if logy else "-1e300"
        r = alt.Chart().transform_calculate(lo=f"max(datum.{y} - datum.{y}_se, {floor})", hi=f"datum.{y} + datum.{y}_se")
        renc = dict(x=xenc, y=alt.Y("lo:Q", title=ytitle), y2="hi:Q")
        if color:
            renc["xOffset"] = alt.XOffset(f"{color}:N")
        layers.append(r.mark_rule(color="black").encode(**renc))
    chart = alt.layer(*layers) if len(layers) > 1 else layers[0]
    return _facet(alt, chart, facet)


def dots(x: str, y: str, color: str | None = None, facet: str | None = None, xtitle: str | None = None,
         ytitle: str | None = None, logy: bool = False, errors: bool = False, xtype: str = "nominal", band: float | None = None):
    """Points (no connecting line) with ±1 standard error rules when `errors`, and a grey band |y| <= `band` (for z-scores)."""
    import altair as alt
    ytitle = ytitle if ytitle is not None else y
    xenc = alt.X(f"{x}:{xtype[0].upper()}", title=xtitle if xtitle is not None else x)
    yenc = _enc(alt, f"{y}:Q", "y", ytitle, logy)
    enc = dict(x=xenc, y=yenc, tooltip=[f"{x}:{xtype[0].upper()}", f"{y}:Q"] + ([f"{color}:N"] if color else []))
    if color:
        enc["color"] = alt.Color(f"{color}:N")
    layers = [alt.Chart().mark_point().encode(**enc)]
    if errors:
        floor = "1e-300" if logy else "-1e300"
        r = alt.Chart().transform_calculate(lo=f"max(datum.{y} - datum.{y}_se, {floor})", hi=f"datum.{y} + datum.{y}_se")
        layers.insert(0, r.mark_rule().encode(x=xenc, y=alt.Y("lo:Q", title=ytitle), y2="hi:Q",
                                              **({"color": alt.Color(f"{color}:N")} if color else {})))
    if band:
        b = alt.Chart().transform_aggregate(n="count()").transform_calculate(lo=f"-{band}", hi=f"{band}")
        layers.insert(0, b.mark_rect(color="#000000", opacity=0.06).encode(y=alt.Y("lo:Q", title=ytitle), y2="hi:Q"))
    return _facet(alt, alt.layer(*layers) if len(layers) > 1 else layers[0], facet)


def _facet(alt, chart, facet: str | None):
    """One panel per value of `facet`, each with its own y scale (the data name is replaced by `figure`)."""
    if not facet:
        return chart
    return chart.facet(column=alt.Column(f"{facet}:N"), data=alt.Data(name="table")).resolve_scale(y="independent")


# ------------------------------------------------------------------------------------------------- sinter and jobs
def summary_rows(stats) -> list[dict]:
    """Flat rows of `oraql.lab.experiment.summarize` from sinter stats, or rows that are already summarized."""
    stats = list(stats)
    if stats and not isinstance(stats[0], dict):
        from oraql.lab import experiment as X
        stats = X.summarize(stats)
    return [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in stats]


def from_stats(stats, id: str, title: str, question: str, script: str, sources: list[dict] = (), x: str = "rounds",
               group: str = "label", facet: str | None = "decoder", logy: bool = True, notes: list[str] = (),
               generated: str | None = None, build: dict | None = None) -> dict:
    """A document of a sweep: the summarized rows as table `points`, the logical error (kept shots) and the acceptance
    against `x`, one line per `group`, one panel per `facet` when it takes more than one value."""
    rows = summary_rows(stats)
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in (facet, group)) + (r.get(x) if isinstance(r.get(x), (int, float)) else 0,))
    cols = [c for c in SUMMARY_COLUMNS if any(c in r for r in rows)] + sorted({k for r in rows for k in r} - set(SUMMARY_COLUMNS))
    if facet and len({r.get(facet) for r in rows}) < 2:
        facet = None
    xint = all(isinstance(r.get(x), int) for r in rows)
    t = table("points", rows, columns=cols, descriptions=SUMMARY_DESCRIPTIONS)
    figs = [figure("logical_error", f"Logical error against {x}", "points",
                   lines(x, "logical_error", color=group, facet=facet, ytitle=P_FAIL_TITLE, logy=logy, xint=xint)),
            figure("acceptance", f"Acceptance against {x}", "points",
                   lines(x, "acceptance", color=group, facet=facet, ytitle="acceptance", xint=xint))]
    return document(id, title, question, script, sources or [source("stats", rows)], [t], figs, notes, generated, build)
