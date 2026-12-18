// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import type { Store, ViewState } from "../shell/store";
import { gapsStrip, h, question, table, type Gap } from "../shell/ui";

interface Lowered { circuit_op: number; native_ops: number[]; rule: string; exact: boolean; feed_forward: string }
interface L4 { meta: { circuit_ref: string; rounds: number; n_statements: number }; timeline_svg: string; detslice_svg: string; lowered: Lowered[]; qubit_map: { circuit_qubit: number; atom_id: number }[]; stim_text: string; gaps: Gap[] }

export function mountL4(root: HTMLElement, d: L4, store: Store): (s: ViewState) => void {
  root.append(question("Which circuit operation became which native operations?",
    `Stim circuit ${d.meta.circuit_ref}, the ${d.meta.rounds}-round [[4,2,2]] memory (${d.meta.n_statements} statements), with the rule that lowered each operation. Click a row to select the native operations it produced.`));
  const stim = (svg: string) => { const w = h("div", { class: "stim" }); w.innerHTML = svg; return w; }; // our own exporter's Stim diagram
  const tabs = h("div", { class: "controls" });
  const timeline = stim(d.timeline_svg), slice = stim(d.detslice_svg); slice.hidden = true;
  const mk = (label: string, show: HTMLElement) => { const b = h("button", { class: "btn" }, label); b.addEventListener("click", () => { timeline.hidden = show !== timeline; slice.hidden = show !== slice; }); return b; };
  tabs.append(mk("Timeline", timeline), mk("Detector slice", slice));
  const tbody = h("tbody"), rows = new Map<number, HTMLTableRowElement>();
  for (const l of d.lowered.filter(x => x.rule !== "tick")) {
    const tr = h("tr", { class: "click", tabindex: "0" }, h("td", { class: "num" }, String(l.circuit_op)), h("td", {}, l.rule), h("td", {}, l.exact ? "exact" : "approximate"), h("td", {}, l.native_ops.length ? `${l.native_ops.length} ops (#${l.native_ops[0]}…)` : "none"));
    const pick = () => store.set({ op: l.native_ops[0] ?? null });
    tr.addEventListener("click", pick); tr.addEventListener("keydown", e => { if (e.key === "Enter") pick(); });
    rows.set(l.circuit_op, tr); tbody.append(tr);
  }
  const lowered = h("table", {}, h("thead", {}, h("tr", {}, ...["circuit op", "rule", "exactness", "native ops"].map(x => h("th", { scope: "col" }, x)))), tbody);
  const map = table(["circuit qubit", "atom"], d.qubit_map.map(m => [String(m.circuit_qubit), String(m.atom_id)]));
  const text = h("details", {}, h("summary", {}, `ProgramDocument text (${d.meta.rounds} rounds, noiseless: L3 attaches the noise, and PPVM runs the native program, not this text)`), h("pre", {}, d.stim_text));
  root.append(h("div", { class: "grid" },
    h("section", { class: "card", style: "grid-column: 1 / -1" }, h("h3", {}, "Circuit"), tabs, timeline, slice),
    h("section", { class: "card" }, h("h3", {}, "Lowering"), lowered),
    h("section", { class: "card" }, h("h3", {}, "Qubit → atom"), map)), text, gapsStrip(d.gaps));
  return s => rows.forEach((tr, id) => { const l = d.lowered.find(x => x.circuit_op === id)!; tr.classList.toggle("sel", s.op !== null && l.native_ops.includes(s.op)); });
}
