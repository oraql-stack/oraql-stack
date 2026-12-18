// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* The figure card: one Vega-Lite figure of a result document with its question as the title, an export menu (SVG, PNG,
   CSV, the full spec, the Python command, a link), a toggle to the same rows as a table, and where the numbers come from.
   Vega is loaded on first use. Exports always use the light `screen` theme, whatever the page theme, so a saved figure
   prints the same as `python -m scripts.figure ... --screen`. */
import type { Result as EmbedResult } from "vega-embed";
import { dataTable } from "./table";
import { download, pythonCommand, tableOf, toCsv, type Figure, type ResultDoc } from "./result";
import { h } from "./ui";

let themes: Promise<Record<string, Record<string, unknown>>> | null = null;
const loadThemes = () => themes ??= fetch("data/vega_theme.json").then(r => r.json());
const embedModule = () => import("vega-embed");

export const isDark = () => {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
};

/** The complete spec of a figure: rows inlined as the named dataset, theme as config, dark colours on screen if asked. */
export async function fullSpec(doc: ResultDoc, fig: Figure, dark = false): Promise<Record<string, unknown>> {
  const config = structuredClone((await loadThemes()).screen);
  if (dark) {
    const css = getComputedStyle(document.documentElement), v = (n: string) => css.getPropertyValue(n).trim();
    const ink = v("--ink"), muted = v("--muted"), rule = v("--rule");
    Object.assign(config, { background: "transparent" });
    config.axis = { ...(config.axis as object), labelColor: ink, titleColor: ink, gridColor: rule, domainColor: muted, tickColor: muted };
    for (const k of ["legend", "header"]) config[k] = { ...(config[k] as object), labelColor: ink, titleColor: ink };
    config.title = { ...(config.title as object), color: ink };
  }
  return { $schema: "https://vega.github.io/schema/vega-lite/v6.json", ...structuredClone(fig.spec),
           datasets: Object.fromEntries([...dataNames(fig)].map(n => [n, tableOf(doc, n).rows])), config };
}

/** Tables a figure reads: its own, and any other named data in the spec (a concat of panels over several tables). */
export function dataNames(fig: Figure): Set<string> {
  const out = new Set([fig.table]);
  const walk = (o: unknown): void => {
    if (Array.isArray(o)) o.forEach(walk);
    else if (o && typeof o === "object") {
      const d = (o as { data?: { name?: string } }).data;
      if (d && typeof d.name === "string") out.add(d.name);
      Object.values(o).forEach(walk);
    }
  };
  walk(fig.spec);
  return out;
}

async function exportView(doc: ResultDoc, fig: Figure) {
  const { vega, vegaLite } = await embedModule();
  const spec = vegaLite.compile((await fullSpec(doc, fig)) as never).spec;
  const view = new vega.View(vega.parse(spec), { renderer: "none" });
  await view.runAsync();
  return view;
}

const ACTIONS: [string, string][] = [["svg", "SVG"], ["png1", "PNG ×1"], ["png2", "PNG ×2"], ["png4", "PNG ×4"], ["csv", "CSV (the figure's table)"],
                                      ["spec", "Vega-Lite spec (JSON)"], ["python", "Copy Python command"], ["link", "Copy link"]];

export async function runAction(doc: ResultDoc, fig: Figure, action: string): Promise<string> {
  const base = `${doc.id}_${fig.id}`;
  if (action === "svg") return download(`${base}.svg`, await (await exportView(doc, fig)).toSVG(), "image/svg+xml");
  if (action.startsWith("png")) {
    const url = await (await exportView(doc, fig)).toImageURL("png", Number(action.slice(3)));
    return download(`${base}.png`, await (await fetch(url)).blob());
  }
  if (action === "csv") return download(`${doc.id}_${fig.table}.csv`, toCsv(doc, fig.table, [`saved from ${location.href}`]), "text/csv");
  if (action === "spec") return download(`${base}.vl.json`, JSON.stringify(await fullSpec(doc, fig), null, 1), "application/json");
  if (action === "python") return copy(pythonCommand(doc, fig.id), "Command copied");
  if (action === "link") return copy(`${location.origin}${location.pathname}#/R?result=${doc.id}&figure=${fig.id}`, "Link copied");
  return "";
}

/** Copy, or when the clipboard is not allowed, show the text so it can be selected. */
async function copy(text: string, done: string): Promise<string> {
  try { await navigator.clipboard.writeText(text); return done; } catch { return text; }
}

/* Cards on the page redraw when the theme changes (the cards of a page that was left drop out). */
const live = new Set<{ el: HTMLElement; render: () => Promise<void> }>();
let listening = false;
function track(card: { el: HTMLElement; render: () => Promise<void> }) {
  if (!listening) {               // registered on the first card, so importing this module does no DOM work
    addEventListener("themechange", () => { for (const c of live) if (c.el.isConnected) void c.render(); else live.delete(c); });
    listening = true;
  }
  live.add(card);
}

/** The card of figure `id` of `doc`, drawing; `note` goes under the chart (for the layer pages). */
export function layerFigure(doc: ResultDoc, id: string, note?: Node | string): HTMLElement {
  const fig = doc.figures.find(f => f.id === id);
  if (!fig) return h("p", { class: "note" }, `No figure ${id}.`);
  const card = figureCard(doc, fig, true);
  if (note !== undefined) card.el.insertBefore(h("p", { class: "note" }, note), card.el.querySelector("footer"));
  void card.render();
  return card.el;
}

/** A single-view spec with no width of its own takes its card's width on screen (`fit`); exports keep the fixed size. */
function fitsCard(spec: Record<string, unknown>): boolean {
  return !["hconcat", "vconcat", "concat", "facet", "repeat"].some(k => k in spec) && !("width" in spec);
}

/** A card for one figure; `render()` draws (again) after a theme change. With `fit` (the layer pages) a single-view chart
    fills the card's width instead of scrolling. */
export function figureCard(doc: ResultDoc, fig: Figure, fit = false): { el: HTMLElement; render: () => Promise<void> } {
  const chart = h("div", { role: "img", "aria-label": fig.title });     // vega-embed makes this inline-block: scroll its parent
  const fits = fit && fitsCard(fig.spec as Record<string, unknown>);
  const scroller = h("div", { class: fits ? "chart fit" : "chart" }, chart);
  const tableBox = h("div", { class: "tablebox", hidden: "" });
  const status = h("span", { class: "note", "aria-live": "polite" });
  const toggle = h("sl-button", { size: "small", "data-action": "table" }, "Table");
  const menu = h("sl-menu", {}, ...ACTIONS.map(([v, label]) => h("sl-menu-item", { value: v }, label)));
  const drop = h("sl-dropdown", { placement: "bottom-end" }, h("sl-button", { slot: "trigger", size: "small", caret: "", "data-action": "export" }, "Export"), menu);
  const el = h("article", { class: "figcard card", id: `fig-${fig.id}`, "data-figure": fig.id },
    h("header", {}, h("h3", {}, fig.title), h("span", { class: "spacer" }), status, toggle, drop), scroller, tableBox,
    h("footer", { class: "note" }, `Table ${fig.table} · ${doc.provenance.script}`));
  menu.addEventListener("sl-select", e => {
    const v = (e as CustomEvent).detail.item.value as string;
    status.textContent = "…";
    runAction(doc, fig, v).then(m => { status.textContent = m; }, err => { status.textContent = `Failed: ${(err as Error).message}`; });
  });
  toggle.addEventListener("click", () => {
    const show = tableBox.hidden;
    tableBox.hidden = !show;
    toggle.setAttribute("variant", show ? "primary" : "default");
    if (show && !tableBox.childElementCount) tableBox.append(dataTable(doc, fig.table));
  });
  let view: EmbedResult | null = null;
  const render = async () => {
    const { default: embed } = await embedModule();
    view?.finalize();
    chart.replaceChildren();
    const spec = await fullSpec(doc, fig, isDark());
    if (fits) Object.assign(spec, { width: "container", autosize: { type: "fit-x", contains: "padding" } });
    view = await embed(chart, spec as never, { actions: false, renderer: "svg", tooltip: { theme: isDark() ? "dark" : "light" } });
    el.dataset.rendered = "true";
  };
  const card = { el, render };
  track(card);
  return card;
}
