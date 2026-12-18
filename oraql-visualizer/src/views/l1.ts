// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import type { Store, ViewState } from "../shell/store";
import { badge, fmt, gapsStrip, h, question, SOURCES, table, type Gap } from "../shell/ui";
import { arrayView, type ArrayData } from "./array";

interface Param { name: string; value: number; unit: string; source: string; citation?: string; note?: string }
interface L1 extends ArrayData { species: string; parameters: Param[]; spacing_um: number; r_min_um: number; profile_id: string; gaps: Gap[] }

export function mountL1(root: HTMLElement, d: L1, store: Store): (s: ViewState) => void {
  root.append(question("What is the machine, and how well do we know it?",
    `Profile ${d.profile_id} (${d.species}). The array is to scale; every number below says where it came from.`));
  const arr = arrayView(d, store);
  const counts = Object.fromEntries(SOURCES.map(s => [s, d.parameters.filter(p => p.source === s).length]));
  const filter = h("select", { "aria-label": "filter by source" }, h("option", { value: "" }, "all sources"), ...SOURCES.map(s => h("option", { value: s }, `${s} (${counts[s]})`)));
  const tbody = h("tbody");
  const draw = () => {
    tbody.replaceChildren(...d.parameters.filter(p => !filter.value || p.source === filter.value).map(p => {
      const ref = h("td", { class: "note" }, p.citation ?? p.note ?? "");
      return h("tr", {}, h("td", {}, p.name), h("td", { class: "num" }, fmt(p.value, 5)), h("td", {}, p.unit), h("td", {}, badge(p.source)), ref);
    }));
  };
  filter.addEventListener("change", draw); draw();
  const t = h("table", {}, h("thead", {}, h("tr", {}, ...["parameter", "value", "unit", "source", "reference"].map(x => h("th", { scope: "col" }, x)))), tbody);
  const geom = table(["quantity", "value"], [["gate spacing", `${fmt(d.spacing_um)} µm`], ["min. distance, non-partner atoms", `${fmt(d.r_min_um)} µm`], ["blockade radius", `${fmt(d.blockade_radius_um, 3)} µm`]]);
  root.append(h("div", { class: "grid" },
    h("section", { class: "card" }, h("h3", {}, "Array and zones"), arr.el, geom),
    h("section", { class: "card" }, h("h3", {}, `Parameters (${d.parameters.length})`), h("div", { class: "controls" }, filter), t)),
    gapsStrip(d.gaps));
  return arr.update;
}
