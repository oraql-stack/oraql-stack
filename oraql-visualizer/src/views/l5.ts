// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { layerFigure } from "../shell/figure";
import type { ResultDoc } from "../shell/result";
import type { Store, ViewState } from "../shell/store";
import { fmt, gapsStrip, h, question, svg, type Gap } from "../shell/ui";
import { mountJob } from "./job";
import { formatInject, hull, parseInject, simulate, toggle, type CodeWords, type PauliLetter } from "./pauli";

interface Row { rounds: number; basis: string; loss: boolean; noise_scale: number; variant: boolean | null; p: number; se: number; acceptance: number; shots: number; bare: number | null }
interface Study {
  code: CodeWords & { name: string; k: number; distance: number | null; coords: [number, number][]; stabilizer_checks: number[][] };
  study: { decoder: string; variant_header: string; variants: [boolean | null, string][] };
  rows: Row[]; per_round: unknown[]; slopes: { variant: boolean | null; metric: string; slope: number; se: number; points: number }[]; shots: number;
}
interface L5 { studies: Record<string, Study>; gaps: Gap[]; doc: ResultDoc }

const NAMES: Record<string, string> = { css_4_2_2: "[[4,2,2]]", bacon_shor: "[[16,1,4]] Bacon–Shor", five_qubit: "[[5,1,3]] five-qubit" };
const kindOf = (w: string) => (/[XY]/.test(w) && /[ZY]/.test(w) ? "mixed" : /[XY]/.test(w) ? "X" : "Z");
const kindColor: Record<string, string> = { X: "var(--x)", Z: "var(--z)", mixed: "var(--y)" };

export function mountL5(root: HTMLElement, d: L5, store: Store): (s: ViewState) => void {
  const names = Object.keys(d.studies);
  const current = (s: ViewState) => (s.code && d.studies[s.code] ? s.code : "css_4_2_2");
  root.append(question("Why did the decoder fail, and how does logical error scale with noise?",
    "Click a data qubit to inject an error (choose X, Y or Z and the round). The checks it flips, the detection events and the verdict come from the code's own Pauli words. Below: the logical error the full simulation measured."));

  const codeSel = h("select", { "aria-label": "code" }, ...names.map(n => h("option", { value: n }, NAMES[n] ?? n)));
  const roundsSel = h("select", { "aria-label": "number of rounds" }, ...[2, 3, 4].map(r => h("option", { value: String(r) }, `${r} rounds`)));
  roundsSel.value = "3";
  let pauli: PauliLetter = "X", at = 1;
  const pauliBtns = (["X", "Y", "Z"] as PauliLetter[]).map(p => { const b = h("button", { class: "btn", "aria-pressed": String(p === pauli) }, p); b.addEventListener("click", () => { pauli = p; pauliBtns.forEach(x => x.setAttribute("aria-pressed", String(x.textContent === p))); }); return b; });
  const roundSel = h("select", { "aria-label": "round of the injected error" });
  roundSel.addEventListener("change", () => { at = +roundSel.value; });
  const clear = h("button", { class: "btn" }, "Clear errors");
  clear.addEventListener("click", () => store.set({ inject: null }));
  codeSel.addEventListener("change", () => store.set({ code: codeSel.value, inject: null }));
  const fillRounds = () => { roundSel.replaceChildren(...Array.from({ length: +roundsSel.value }, (_, i) => h("option", { value: String(i + 1) }, `in round ${i + 1}`))); at = Math.min(at, +roundsSel.value); roundSel.value = String(at); };
  roundsSel.addEventListener("change", () => { fillRounds(); draw(store.state); });
  fillRounds();
  const controls = h("div", { class: "controls" }, codeSel, roundsSel, h("span", { class: "note" }, "inject"), ...pauliBtns, roundSel, clear);

  const latticeBox = h("div", {}), eventsBox = h("div", {}), verdictBox = h("div", { "aria-live": "polite" });
  const chartsBox = h("div", {});
  const jobBox = h("div", {});
  const jobUpdate = mountJob(jobBox);
  root.append(jobBox, controls, h("div", { class: "grid" },
    h("section", { class: "card" }, h("h3", {}, "Code lattice"), latticeBox),
    h("section", { class: "card" }, h("h3", {}, "Syndrome over rounds"), eventsBox, verdictBox)),
    h("section", {}, chartsBox), gapsStrip(d.gaps));

  let hovered: number | null = null;
  function draw(s: ViewState) {
    const name = current(s), st = d.studies[name], c = st.code;
    codeSel.value = name;
    const inj = parseInject(s.inject), rounds = +roundsSel.value, run = simulate(c, inj, rounds);
    const lastErr = run.cumulative[rounds - 1];

    const xs = c.coords.map(p => p[0]), ys = c.coords.map(p => p[1]);
    const [x0, y0] = [Math.min(...xs), Math.min(...ys)], [ex, ey] = [Math.max(...xs) - x0, Math.max(...ys) - y0];
    const W = 360, H = 300, m = 34, sc = Math.min((W - 2 * m) / (ex || 1), (H - 2 * m) / (ey || 1));
    const P = (i: number): [number, number] => [m + (xs[i] - x0) * sc + (W - 2 * m - ex * sc) / 2, H - m - (ys[i] - y0) * sc - (H - 2 * m - ey * sc) / 2];
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": `${NAMES[name]} data qubits and checks` });
    c.checks.forEach((w, ci) => {
      const sup = [...w].map((ch, i) => (ch === "I" ? -1 : i)).filter(i => i >= 0), pts = hull(sup.map(P)), k = kindOf(w), fired = run.syndrome[rounds - 1][ci];
      const common = { fill: kindColor[k], "fill-opacity": hovered === ci ? 0.35 : 0.1, stroke: fired ? "var(--sel)" : kindColor[k], "stroke-width": fired ? 3 : 1.2, "stroke-dasharray": fired ? "" : "4 3", opacity: hovered !== null && hovered !== ci ? 0.35 : 1 };
      g.append(pts.length >= 3 ? svg("polygon", { points: pts.map(p => p.join(",")).join(" "), ...common }) : svg("line", { x1: pts[0][0], y1: pts[0][1], x2: pts[pts.length - 1][0], y2: pts[pts.length - 1][1], ...common, "stroke-width": fired ? 4 : 2 }));
    });
    for (let i = 0; i < c.n; i++) {
      const [x, y] = P(i), e = lastErr[i];
      const dot = svg("circle", { cx: x, cy: y, r: 11, fill: e !== "I" ? "var(--sel)" : "var(--panel)", stroke: "var(--ink)", "stroke-width": 1.5, tabindex: 0, role: "button", "aria-label": `data qubit ${i}${e !== "I" ? `, error ${e}` : ""}; inject ${pauli} in round ${at}` });
      const click = () => store.set({ inject: formatInject(toggle(inj, { round: at, qubit: i, pauli })) });
      dot.addEventListener("click", click); dot.addEventListener("keydown", ev => { if ((ev as KeyboardEvent).key === "Enter" || (ev as KeyboardEvent).key === " ") { ev.preventDefault(); click(); } });
      dot.style.cursor = "pointer";
      g.append(dot, svg("text", { x, y: y + 4, "text-anchor": "middle", style: "pointer-events:none;font-weight:700", fill: e !== "I" ? "#fff" : "currentColor" }, e !== "I" ? e : String(i)));
    }
    latticeBox.replaceChildren(g, h("p", { class: "note" }, `${NAMES[name]}: n=${c.n}, k=${c.k}${c.distance ? `, d=${c.distance}` : ""}. Shaded regions are the ${c.checks.length} measured checks (X-type, Z-type or mixed); a solid outline means the check flags after round ${rounds}.`),
      h("p", { class: "note" }, inj.length ? `Errors: ${inj.map(i => `${i.pauli}${i.qubit} in round ${i.round}`).join(", ")}.` : "No errors injected yet."));

    const tb = h("tbody");
    c.checks.forEach((w, ci) => {
      const tr = h("tr", {}, h("td", {}, h("code", {}, w.length > 8 ? w.replace(/I+/g, "·") : w)), ...Array.from({ length: rounds }, (_, t) => {
        const ev = run.events[t][ci], on = run.syndrome[t][ci];
        return h("td", { class: "num", title: ev ? "detection event: the check changed" : on ? "still flipped, no new event" : "quiet", style: ev ? "background:var(--sel);color:#fff;font-weight:700" : "" }, ev ? "●" : on ? "○" : "·");
      }));
      tr.addEventListener("mouseenter", () => { hovered = ci; draw(store.state); }); tr.addEventListener("mouseleave", () => { hovered = null; draw(store.state); });
      tb.append(tr);
    });
    eventsBox.replaceChildren(h("table", {}, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "check"), ...Array.from({ length: rounds }, (_, t) => h("th", { scope: "col", class: "num" }, `r${t + 1}`)))), tb),
      h("p", { class: "note" }, "● detection event (what the decoder sees)  ○ still flipped, no new event  · quiet"));
    const text: Record<string, string> = {
      none: "No error injected.",
      detected: `Detected: ${run.stabilizersFired} stabilizer${run.stabilizersFired === 1 ? "" : "s"} flag the final error, so a decoder has events to work with.${run.flipped.length ? ` Left uncorrected it would also flip ${run.flipped.join(", ")}.` : ""}`,
      "undetected-logical": `Undetected logical error: no stabilizer flags it, yet it flips ${run.flipped.join(", ")}. No decoder can see it; this is what the code distance counts.`,
      harmless: "Harmless: no stabilizer flags it and no logical changes (it is a stabilizer or gauge operator).",
    };
    verdictBox.replaceChildren(h("p", { style: "font-weight:600" }, text[run.verdict]));
    renderCharts(name, st);
  }

  // the measured logical error: a figure of the layer's result document; its filters (basis, loss, variant, bare baseline)
  // are Vega-Lite inputs under the chart, local to it and not in the URL
  let chartFor = "";
  function renderCharts(name: string, st: Study) {
    if (chartFor === name) return;
    chartFor = name;
    const sl = st.slopes;
    chartsBox.replaceChildren(layerFigure(d.doc, `measured_${name}`,
      `Decoder: ${st.study.decoder}. ${st.shots.toLocaleString()} shots per point; bars are ±1 standard error; triangles: the bare-qubit baseline. ` +
      (sl.length ? `Fault order (slope of log P_L against log noise): ${sl.map(x => `${fmt(x.slope, 3)} ± ${fmt(x.se, 2)}${x.variant === null ? "" : ` (${x.variant ? "on" : "off"})`}`).join(", ")}.` : "")));
  }
  return s => { jobUpdate(s); draw(s); };
}
