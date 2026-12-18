// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, ...kids: (Node | string)[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const k of kids) e.append(k);
  return e;
}
export function svg(tag: string, attrs: Record<string, string | number> = {}, ...kids: (Node | string)[]): SVGElement {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  for (const k of kids) e.append(k);
  return e;
}
export function fmt(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  const a = Math.abs(x);
  return a !== 0 && (a < 1e-2 || a >= 1e5) ? x.toExponential(digits - 1) : String(+x.toPrecision(digits));
}
export const SOURCES = ["citation", "computed", "assumed", "calibrated"] as const;
/** Provenance badge: text plus a class, never colour alone. */
export function badge(source: string): HTMLElement {
  return h("span", { class: `badge src-${source}`, title: `source: ${source}` }, source);
}
export interface Gap { title: string; visible: string; priority: string }
/** The "not modelled here" strip fed from docs/gaps.md. */
export function gapsStrip(gaps: Gap[]): HTMLElement {
  const d = h("details", { class: "gaps" }, h("summary", {}, `Not modelled here (${gaps.length})`));
  const ul = h("ul");
  for (const g of gaps) ul.append(h("li", {}, h("strong", {}, g.title), ` – shows as: ${g.visible || "n/a"}; priority: ${g.priority}`));
  d.append(ul);
  return d;
}
export function question(text: string, sub: string): HTMLElement {
  return h("header", { class: "question" }, h("h2", {}, text), h("p", {}, sub));
}
/** Table with a header row; rows are arrays of nodes or strings. */
export function table(head: string[], rows: (Node | string)[][], cls = ""): HTMLTableElement {
  const t = h("table", cls ? { class: cls } : {});
  t.append(h("thead", {}, h("tr", {}, ...head.map(x => h("th", { scope: "col" }, x)))));
  const tb = h("tbody");
  for (const r of rows) tb.append(h("tr", {}, ...r.map(c => h("td", {}, c))));
  t.append(tb);
  return t;
}
