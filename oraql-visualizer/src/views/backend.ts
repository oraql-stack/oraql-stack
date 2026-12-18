// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { layerFigure } from "../shell/figure";
import type { ResultDoc } from "../shell/result";
import type { Store, ViewState } from "../shell/store";
import { fmt, gapsStrip, h, question, table, type Gap } from "../shell/ui";

interface Lowering { backend: string; emit_mode: string; n_steps?: number; per_op?: string[][]; stim_text?: string | null; diagnostics?: { code: string; severity: string; construct: string; layer: string; message: string; reduction?: string }[]; refused?: { message?: string } }
interface GhzRow { noise_scale: number; loss: boolean; basis: string; observable: string; sampler: string; exact_backend: string; sampled: number; std_error: number; exact: number; n_sigma: number; shots: number; passed: boolean }
interface Shift { rounds: number; basis: string; verify: boolean; mode: string; d_acceptance: number; d_logical_error: number; ratio_logical_error: number; ppvm_se: number; flagged: boolean }
interface B {
  example: string; ops: { op_id: number; name: string; targets: number[]; start_us: number }[]; lowerings: Lowering[];
  ghz: { shots: number; n_atoms: number; rows: GhzRow[] };
  full_dm: { profile: string; draws: number; ppvm_comparison: { comparisons: number; max_abs_z: number; above_3: number }; rabi_rel_sigma: number; shifts: Shift[] };
  gaps: Gap[];
  doc: ResultDoc;
}
const label = (l: Lowering) => `${l.backend} ${l.emit_mode}`;
const NOISE = /error|loss|leak|channel|depart|flip/;

export function mountBackend(root: HTMLElement, d: B, _store: Store): (s: ViewState) => void {
  root.append(question("What does the PPVM backend actually run, and what does it leave out?",
    `The ${d.example} lowered four ways, step by step. A backend that cannot represent something says so instead of dropping it silently. Below: the checks that sampled and exact answers agree, and what the Pauli twirl leaves out.`));

  // 1. what each lowering did
  const status = table(["backend", "result", "PPVM calls", "what it said"], d.lowerings.map(l => [
    label(l), l.refused ? "refused" : "lowered", l.n_steps === undefined ? "–" : String(l.n_steps),
    l.refused ? (l.refused.message ?? "") : (l.diagnostics ?? []).length ? (l.diagnostics ?? []).map(x => `${x.code}: ${x.message}${x.reduction ? ` – reduction: ${x.reduction}` : ""}`).join(" | ") : "nothing dropped"]));
  const lowered = d.lowerings.filter(l => !l.refused);
  const mk = (i: number) => { const s = h("select", { "aria-label": i ? "right backend" : "left backend" }, ...lowered.map((l, k) => h("option", { value: String(k) }, label(l)))); s.value = String(Math.min(i, lowered.length - 1)); return s; };
  const left = mk(0), right = mk(1), noiseBox = h("input", { type: "checkbox" }); noiseBox.checked = true;
  const tbody = h("tbody");
  const side = (steps: string[]) => h("td", {}, ...steps.map(t => h("div", { class: NOISE.test(t.split("(")[0]) ? "note" : "", style: "font-family:ui-monospace,monospace;font-size:12px;overflow-wrap:anywhere" }, t)));
  function draw() {
    const a = lowered[+left.value], b = lowered[+right.value];
    tbody.replaceChildren(...d.ops.map((op, i) => {
      const keep = (steps: string[]) => noiseBox.checked ? steps : steps.filter(t => !NOISE.test(t.split("(")[0]));
      const sa = keep(a.per_op![i]), sb = keep(b.per_op![i]), differs = a.per_op![i].join("|") !== b.per_op![i].join("|");
      return h("tr", { style: differs ? "background:color-mix(in srgb,var(--sel) 12%,transparent)" : "" }, h("td", {}, `${op.name} ${op.targets.join(",")}`, h("div", { class: "note" }, `${fmt(op.start_us)} µs${differs ? " · differs" : ""}`)), side(sa), side(sb));
    }));
  }
  for (const el of [left, right, noiseBox]) el.addEventListener("change", draw);
  draw();
  const sidebyside = h("table", {}, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "native op"), h("th", { scope: "col" }, left), h("th", { scope: "col" }, right))), tbody);

  // 2. sampled vs exact, 3. what the twirl leaves out: figures of the layer's result document
  const sh = d.full_dm.shifts.filter(x => !x.mode.startsWith("ground_"));
  const flagged = sh.filter(x => x.flagged).length;

  root.append(h("section", { class: "card" }, h("h3", {}, "What each backend did with the program"), status),
    h("section", { class: "card", style: "margin-top:16px" }, h("h3", {}, "Lowering side by side"), h("div", { class: "controls" }, h("label", {}, noiseBox, " show noise steps (dimmed)"), h("span", { class: "note" }, "shaded rows differ between the two sides")), h("div", { style: "overflow:auto;max-height:560px" }, sidebyside)),
    h("div", { class: "grid", style: "margin-top:16px;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr))" },
      layerFigure(d.doc, "ghz", `${d.ghz.shots.toLocaleString()} shots per row; the exact value comes from Pauli-sum propagation. The band marks |z| ≤ 3.`),
      layerFigure(d.doc, "shifts", `Exact density-matrix runs (${d.full_dm.profile}, ${d.full_dm.draws} draws) with the untwirled Lindblad maps, with Rabi noise (σ=${d.full_dm.rabi_rel_sigma}) and with crosstalk, against the twirled channels PPVM samples. Ratio 1 means the twirl loses nothing here; ${flagged} of ${sh.length} shifts are flagged as significant. Square marks: verifier on. PPVM against the exact twirled model: max |z| = ${fmt(d.full_dm.ppvm_comparison.max_abs_z, 3)} over ${d.full_dm.ppvm_comparison.comparisons} comparisons.`),
      ...(d.doc.figures.some(f => f.id === "ground") ? [layerFigure(d.doc, "ground", "The compiled programs contain no echo pulses, so slow ground-state detuning accumulates coherently, which the Pauli twirl turns into incoherent noise. The ratio grows steeply with the detuning scale; this is the 'unechoed ground detuning' gap in docs/gaps.md.")] : [])),
    gapsStrip(d.gaps));
  return () => {};
}
