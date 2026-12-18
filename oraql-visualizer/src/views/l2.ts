// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { layerFigure } from "../shell/figure";
import type { ResultDoc } from "../shell/result";
import type { Store, ViewState } from "../shell/store";
import { fmt, gapsStrip, h, question, table, type Gap } from "../shell/ui";

interface Prim { primitive: string; arity: number; duration_us: number; pauli1?: { px: number; py: number; pz: number }; pauli2?: { p: number[] }; p_loss: number[]; p_leak?: number[]; twirl_residual?: number }
interface Seg { duration_us: number; omega_rad_us: number; phase_rad: number; delta_rad_us: number }
interface Budget { total: Record<string, number>; sources: Record<string, Record<string, number>> }
interface L2 { meta: { cz_protocol: string }; primitives: Prim[]; pauli2_order: string[]; cz_pauli2: number[]; cz_segments: Seg[]; cz_budget: Budget; approximations: { kind: string; bound: number; note: string }[]; gaps: Gap[]; doc: ResultDoc }

const sum = (a: number[] | undefined) => (a ?? []).reduce((x, y) => x + y, 0);

export function mountL2(root: HTMLElement, d: L2, store: Store): (s: ViewState) => void {
  root.append(question("Where does this gate's error come from?",
    `Native primitives from the pulse-level model (protocol ${d.meta.cz_protocol}), Pauli-twirled. Click a row to select a primitive.`));

  const cz = d.cz_budget;
  const tbody = h("tbody");
  const rowEls = new Map<string, HTMLTableRowElement>();
  for (const p of d.primitives) {
    const pa = p.pauli1 ? p.pauli1.px + p.pauli1.py + p.pauli1.pz : sum(p.pauli2?.p);
    const tr = h("tr", { class: "click", tabindex: "0" }, h("td", {}, p.primitive), h("td", { class: "num" }, String(p.arity)), h("td", { class: "num" }, fmt(p.duration_us)),
      h("td", { class: "num" }, fmt(pa)), h("td", { class: "num" }, fmt(sum(p.p_loss))), h("td", { class: "num" }, fmt(sum(p.p_leak))), h("td", { class: "num" }, fmt(p.twirl_residual)));
    const pick = () => store.set({ prim: store.state.prim === p.primitive ? null : p.primitive });
    tr.addEventListener("click", pick); tr.addEventListener("keydown", e => { if (e.key === "Enter") pick(); });
    rowEls.set(p.primitive, tr); tbody.append(tr);
  }
  const prims = h("table", {}, h("thead", {}, h("tr", {}, ...["primitive", "atoms", "µs", "Σ Pauli", "Σ loss", "Σ leak", "twirl residual"].map(x => h("th", { scope: "col" }, x)))), tbody);

  root.append(h("div", { class: "grid" },
    layerFigure(d.doc, "pulse", "solid and dashed: the laser phase and the detuning Δ. Piecewise-constant segments, amplitude constant."),
    layerFigure(d.doc, "pauli2", `Total CZ twirl residual ${fmt(d.primitives.find(p => p.primitive === "cz")?.twirl_residual)}: the coherent error the twirl drops.`),
    layerFigure(d.doc, "budget", `Total 1 − F_avg = ${fmt(cz.total?.error)}; sources interact, so the bars need not add up.`),
    h("section", { class: "card" }, h("h3", {}, "All native primitives"), prims)),
    h("section", { class: "card" }, h("h3", {}, "Approximations recorded with the gate set"),
      table(["kind", "bound", "note"], d.approximations.map(a => [a.kind, fmt(a.bound), a.note]))),
    gapsStrip(d.gaps));
  return s => rowEls.forEach((tr, name) => tr.classList.toggle("sel", s.prim === name));
}
