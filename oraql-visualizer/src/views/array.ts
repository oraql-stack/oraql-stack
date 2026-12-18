// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import type { Store, ViewState } from "../shell/store";
import { h, svg } from "../shell/ui";
import type { Pair } from "./array3d";

export interface Atom { id: string; label: string; kind: string }
export interface ArrayData { frames: { label: string; pos: Record<string, [number, number]>; start_us?: number; end_us?: number }[]; atoms: Atom[]; zones_y_um: Record<string, number>; blockade_radius_um: number }

const PAD = 14;
/** The atom array to scale (µm), one frame at a time, with zones. Clicking an atom selects it everywhere. */
export function arrayView2D(d: ArrayData, store: Store, opts: { stepper?: boolean } = {}): { el: HTMLElement; update: (s: ViewState) => void } {
  const all = d.frames.flatMap(f => Object.values(f.pos));
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs) - PAD, x1 = Math.max(...xs) + PAD;
  const zy = Object.values(d.zones_y_um);
  const y0 = Math.min(...ys, ...zy) - PAD, y1 = Math.max(...ys, ...zy) + PAD;
  const S = 8; // px per µm
const W = (x1 - x0) * S, H = (y1 - y0) * S;
  const root = svg("svg", { style: "max-height:460px", viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Atom array to scale, in micrometres" });
  const Y = (y: number) => (y1 - y) * S; // up is +y
  for (const [name, y] of Object.entries(d.zones_y_um)) {
    root.append(svg("line", { x1: 0, x2: W, y1: Y(y) - 0, y2: Y(y), class: "grid", "stroke-dasharray": "3 3" }));
    root.append(svg("text", { x: 3, y: Y(y) - 3 }, `${name} (y=${y} µm)`));
  }
  const kindColor: Record<string, string> = { data: "var(--data)", ancilla: "var(--ancilla)", verifier: "var(--verifier)" };
  const shape: Record<string, string> = { data: "circle", ancilla: "rect", verifier: "diamond" }; // not colour alone
  const g = svg("g");
  const ring = svg("circle", { class: "sel-ring", r: 8, cx: -99, cy: -99 });
  const rb = svg("circle", { fill: "none", stroke: "var(--muted)", "stroke-dasharray": "2 2", r: d.blockade_radius_um * S, cx: -99, cy: -99 });
  root.append(rb, g, ring);
  // scale bar: 10 µm
  root.append(svg("line", { x1: W - 14 - 10 * S, x2: W - 14, y1: H - 5, y2: H - 5, class: "axis", "stroke-width": 2 }), svg("text", { x: W - 14 - 10 * S - 34, y: H - 8 }, "10 µm"));
  const els = new Map<string, SVGElement>();
  for (const a of d.atoms) {
    const k = shape[a.kind] ?? "circle", fill = kindColor[a.kind] ?? "var(--muted)";
    const e = k === "rect" ? svg("rect", { width: 8, height: 8, fill }) : k === "diamond" ? svg("polygon", { points: "0,-6 6,0 0,6 -6,0", fill }) : svg("circle", { r: 5, fill });
    e.setAttribute("tabindex", "0"); e.setAttribute("role", "button"); e.setAttribute("aria-label", `atom ${a.label} (${a.kind})`);
    e.append(svg("title", {}, `${a.label} – ${a.kind}`));
    const pick = () => store.set({ atom: store.state.atom === a.id ? null : a.id });
    e.addEventListener("click", pick);
    e.addEventListener("keydown", ev => { if ((ev as KeyboardEvent).key === "Enter" || (ev as KeyboardEvent).key === " ") { ev.preventDefault(); pick(); } });
    els.set(a.id, e); g.append(e);
  }
  const label = h("p", { class: "note", "aria-live": "polite" });
  const legend = h("div", { class: "legend note" }, ...d.atoms.map(a => a.kind).filter((k, i, arr) => arr.indexOf(k) === i).map(k => h("span", {}, h("i", { style: `background:${kindColor[k]}` }), k)),
    h("span", {}, "dashed ring = blockade radius of the selected atom"));
  const el = h("div", {});
  const controls = h("div", { class: "controls" });
  let slider: HTMLInputElement | null = null;
  if (opts.stepper !== false && d.frames.length > 1) {
    slider = h("input", { type: "range", min: "0", max: String(d.frames.length - 1), value: "0", "aria-label": "move step" });
    slider.addEventListener("input", () => store.set({ frame: +slider!.value }));
    controls.append(h("label", {}, "Step "), slider);
  }
  el.append(controls, root, label, legend);
  const update = (s: ViewState) => {
    const f = d.frames[Math.min(s.frame, d.frames.length - 1)];
    for (const [id, e] of els) {
      const p = f.pos[id]; if (!p) continue;
      const [cx, cy] = [(p[0] - x0) * S, Y(p[1])];
      if (e.tagName === "rect") { e.setAttribute("x", String(cx - 4)); e.setAttribute("y", String(cy - 4)); }
      else if (e.tagName === "polygon") e.setAttribute("transform", `translate(${cx} ${cy})`);
      else { e.setAttribute("cx", String(cx)); e.setAttribute("cy", String(cy)); }
    }
    const sp = s.atom !== null ? f.pos[s.atom] : undefined;
    ring.setAttribute("cx", String(sp ? (sp[0] - x0) * S : -99)); ring.setAttribute("cy", String(sp ? Y(sp[1]) : -99));
    rb.setAttribute("cx", String(sp ? (sp[0] - x0) * S : -99)); rb.setAttribute("cy", String(sp ? Y(sp[1]) : -99));
    label.textContent = `Step ${Math.min(s.frame, d.frames.length - 1) + 1} of ${d.frames.length}: ${f.label}` + (f.end_us ? ` (moves ${Math.round(f.start_us ?? 0)}–${Math.round(f.end_us)} µs)` : "");
    if (slider) slider.value = String(s.frame);
  };
  return { el, update };
}

/** 3D (three.js, loaded on demand) or 2D, switchable; 3D is the default when WebGL works. A play button steps the move frames. */
export function arrayView(d: ArrayData, store: Store, opts: { pairs?: (s: ViewState) => Pair[] } = {}): { el: HTMLElement; update: (s: ViewState) => void } {
  const flat = arrayView2D(d, store);
  const el = h("div", {});
  const bar = h("div", { class: "controls" });
  const b3 = h("button", { class: "btn", "aria-pressed": "false" }, "3D"), b2 = h("button", { class: "btn", "aria-pressed": "true" }, "2D");
  const play = h("button", { class: "btn", "aria-pressed": "false" }, "▶ Play moves");
  bar.append(b3, b2, play);
  const host = h("div", {}); host.append(flat.el);
  el.append(bar, host);
  const glow = h("button", { class: "btn", "aria-pressed": "true", title: "bloom on or off" }, "✦ Glow");
  glow.hidden = true; bar.append(glow);
  let three: { el: HTMLElement; update: (s: ViewState) => void; setGlow: (on: boolean) => void } | null = null;
  const set = async (m: "2D" | "3D") => {
    if (m === "3D" && !three) {
      const mod = await import("./array3d");
      if (!mod.webglAvailable()) { b3.disabled = true; b3.title = "WebGL is not available"; return; }
      three = mod.arrayView3D(d, store, opts.pairs);
    }
    glow.hidden = m !== "3D";
    b3.setAttribute("aria-pressed", String(m === "3D")); b2.setAttribute("aria-pressed", String(m === "2D"));
    const view = m === "3D" ? three! : flat;
    host.replaceChildren(view.el);
    view.update(store.state);
  };
  glow.addEventListener("click", () => { const on = glow.getAttribute("aria-pressed") !== "true"; glow.setAttribute("aria-pressed", String(on)); three?.setGlow(on); });
  b3.addEventListener("click", () => void set("3D")); b2.addEventListener("click", () => void set("2D"));
  let timer = 0;
  play.addEventListener("click", () => {
    if (timer) { clearInterval(timer); timer = 0; play.setAttribute("aria-pressed", "false"); play.textContent = "▶ Play moves"; return; }
    play.setAttribute("aria-pressed", "true"); play.textContent = "❚❚ Pause";
    timer = window.setInterval(() => {
      if (!el.isConnected) { clearInterval(timer); timer = 0; return; }
      store.set({ frame: (store.state.frame + 1) % d.frames.length });
    }, 700);
  });
  void set("3D");
  return { el, update: s => { flat.update(s); three?.update(s); } };
}
