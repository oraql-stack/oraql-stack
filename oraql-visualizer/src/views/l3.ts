// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import type { Store, ViewState } from "../shell/store";
import { fmt, gapsStrip, h, question, svg, table, type Gap } from "../shell/ui";
import { arrayView, type ArrayData } from "./array";

interface Op { op_id: number; name: string; targets: number[]; start_us: number; duration_us: number; source_op: number; noise: { kind: string; p: number[] }[] }
interface L3 extends ArrayData { n_atoms: number; total_duration_us: number; ops: Op[]; diagnostics: { severity?: string; code?: string; message?: string }[]; gaps: Gap[] }

const opColor: Record<string, string> = { cz: "var(--z)", ry: "var(--x)", rz: "var(--y)", move: "var(--verifier)", reset: "var(--muted)", measure: "var(--ancilla)", idle: "var(--rule)" };

/** sqrt time axis so 0.3 µs gates and 200 µs moves are both visible; the label says so. */
const sq = (t: number) => Math.sqrt(t);

export function mountL3(root: HTMLElement, d: L3, store: Store): (s: ViewState) => void {
  root.append(question("Can the hardware do this, and how long does it take?",
    `${d.ops.length} native operations on ${d.n_atoms} atoms, ${fmt(d.total_duration_us)} µs per run. Click a bar to select an operation and its atoms.`));
  const frameAt = (t: number) => d.frames.reduce((k, f, i) => (f.end_us ?? 0) <= t ? i : k, 0);   // last frame reached by time t
  const czAt = (f: number) => {   // CZ gates that run while the array stands in frame f
    const t0 = d.frames[f].end_us ?? 0, t1 = d.frames[f + 1]?.start_us ?? Infinity;
    return d.ops.filter(o => o.name === "cz" && o.start_us >= t0 - 1e-6 && o.start_us < t1);
  };
  const arr = arrayView(d, store, { pairs: s => {
    const sel = s.op !== null ? d.ops.find(o => o.op_id === s.op) : undefined;
    const ops = sel?.name === "cz" ? [sel] : czAt(Math.min(s.frame, d.frames.length - 1));
    return ops.filter(o => o.targets.length === 2).map(o => ({ a: String(o.targets[0]), b: String(o.targets[1]) }));
  } });
  const W = 1100, rowH = 18, L = 44, H = d.n_atoms * rowH + 30, X = (t: number) => L + (sq(t) / sq(d.total_duration_us)) * (W - L - 10);
  const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Schedule: one row per atom, time on a square-root axis" });
  for (let a = 0; a < d.n_atoms; a++) g.append(svg("text", { x: 2, y: a * rowH + 13 }, `atom ${a}`));
  const bars = new Map<number, SVGElement[]>();
  for (const o of d.ops) {
    for (const a of o.targets) {
      const x = X(o.start_us), w = Math.max(2, X(o.start_us + o.duration_us) - x);
      const r = svg("rect", { x, y: a * rowH + 2, width: w, height: rowH - 4, fill: opColor[o.name] ?? "var(--muted)", tabindex: 0, role: "button", "aria-label": `${o.name} op ${o.op_id} on atom ${a}` }, svg("title", {}, `${o.name} #${o.op_id}: ${fmt(o.start_us)} µs, ${fmt(o.duration_us)} µs long, atoms ${o.targets.join(",")}`));
      const pick = () => store.set(store.state.op === o.op_id ? { op: null, prim: null } : { op: o.op_id, prim: o.name, atom: String(a), frame: frameAt(o.start_us) });
      r.addEventListener("click", pick); r.addEventListener("keydown", e => { if ((e as KeyboardEvent).key === "Enter") pick(); });
      (bars.get(o.op_id) ?? bars.set(o.op_id, []).get(o.op_id)!).push(r); g.append(r);
    }
  }
  for (const t of [0, 10, 100, 1000, 3000, 10000].filter(t => t <= d.total_duration_us)) {
    g.append(svg("line", { x1: X(t), x2: X(t), y1: 0, y2: H - 18, class: "grid" }), svg("text", { x: X(t) - 6, y: H - 4 }, `${t}`));
  }
  g.append(svg("text", { x: W - 150, y: H - 4 }, "µs (square-root scale)"));
  const cursor = svg("line", { x1: 0, x2: 0, y1: 0, y2: H - 18, stroke: "var(--sel)", "stroke-width": 2, "stroke-dasharray": "4 3" });
  g.append(cursor);
  const kinds = [...new Set(d.ops.map(o => o.name))];
  const legend = h("div", { class: "legend note" }, ...kinds.map(k => h("span", {}, h("i", { style: `background:${opColor[k] ?? "var(--muted)"}` }), k)));
  const detail = h("div", { class: "note", "aria-live": "polite" }, "No operation selected.");
  const diag = d.diagnostics.length
    ? table(["severity", "code", "message"], d.diagnostics.map(x => [x.severity ?? "", x.code ?? "", x.message ?? ""]))
    : h("p", { class: "note" }, "No compiler diagnostics: the schedule passed every feasibility rule the compiler checks, the AOD rules and the minimum distance between moving atoms included.");
  root.append(h("div", { class: "grid" },                           // the schedule gets a row of its own: it is read from a distance
    h("section", { class: "card" }, h("h3", {}, "Move steps"), arr.el),
    h("section", { class: "card" }, h("h3", {}, "Feasibility and diagnostics"), diag)),
    h("section", { class: "card wide" }, h("h3", {}, "Schedule"), g, legend, detail),
    gapsStrip(d.gaps));
  const byId = new Map(d.ops.map(o => [o.op_id, o]));
  return s => {
    arr.update(s);
    const fr = d.frames[Math.min(s.frame, d.frames.length - 1)], cx = X(fr.end_us ?? 0);
    cursor.setAttribute("x1", String(cx)); cursor.setAttribute("x2", String(cx));
    bars.forEach((els, id) => els.forEach(e => { e.setAttribute("stroke", s.op === id ? "var(--sel)" : "none"); e.setAttribute("stroke-width", "2.5"); e.setAttribute("opacity", s.atom !== null && !els.some(x => x.getAttribute("aria-label")!.endsWith(`atom ${s.atom}`)) ? "0.35" : "1"); }));
    const o = s.op !== null ? byId.get(s.op) : undefined;
    const cz = czAt(Math.min(s.frame, d.frames.length - 1)).map(x => x.targets.join("–")).join(", ");
    const now = `Array at step ${s.frame + 1} (after the moves ending ${fmt(fr.end_us ?? 0)} µs; dashed line).${cz ? ` CZ next on atoms ${cz}.` : ""} `;
    detail.textContent = now + (o ? `${o.name} #${o.op_id} on atoms ${o.targets.join(", ")} at ${fmt(o.start_us)} µs for ${fmt(o.duration_us)} µs. Noise attached: ${o.noise.map(n => `${n.kind} [${n.p.map(x => fmt(x, 2)).join(", ")}]`).join("; ")}` : "No operation selected.");
  };
}
