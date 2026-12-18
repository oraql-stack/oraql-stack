// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* The operation checks (#/O) and the circuit checks (#/C): what the tests checked, per profile, read from the committed results
   (design/operations/<profile>.json and design/circuits/<profile>.json, exported to data/o.json and data/c.json). Every number on
   these pages is in those files; the verdicts are the checks' own (oraql.lab.operations.judge). */
import type { Store, ViewState } from "../shell/store";
import { badge, fmt, h, question, table } from "../shell/ui";

type Json = any;
interface Item { id: string; title: string; goal?: number; kind?: string }
interface Page { meta: { source: string; built_by: string }; items: Item[]; profiles: Record<string, Json>; pauli2_order: string[] }

const DEFAULT_PROFILE = "rb87_evered2023";
const LEVELS_O = ["inputs", "simulation", "channel", "sampling"] as const;
const LEVELS_C = ["ledger", "exact", "sampling"] as const;

/** What each probability of a NoiseChannel means, in order (the NoiseChannel contract and oraql.native.noise). */
export function channelLabels(kind: string, n: number, pauli2: string[]): string[] {
  const fates = ["q,k", "q,l", "k,q", "k,k", "k,l", "l,q", "l,k", "l,l"].map(c => `pair ${c}`);
  const shape = ["shape a|00", "shape a|01", "shape a|10", "shape a|11", "shape lone|0", "shape lone|1"];
  switch (kind) {
    case "pauli1": return ["X", "Y", "Z"];
    case "pauli2": return pauli2;
    case "loss": return ["lost"];
    case "leak": return ["leaked", "leaked reads 1"];
    case "readout_flip": return ["0→1", "1→0"];
    case "asymmetric_loss": return ["lost from |0⟩", "lost from |1⟩"];
    case "amplitude_damping": return ["γ"];
    case "correlated_loss": return ["both lost", "one lost alone (each)", "survivor lost, partner gone"];
    case "correlated_leak_loss": {
      const base = [...fates, "alone leaked", "alone lost", "leaked reads 1"];
      if (n === 11) return base;
      if (n === 14) return [...base, "lone X", "lone Y", "lone Z"];
      if (n === 17) return [...base, ...shape];
      if (n === 20) return [...base, ...shape, "lone X", "lone Y", "lone Z"];
      return base.concat(Array.from({ length: Math.max(n - base.length, 0) }, (_, i) => `#${base.length + i}`));
    }
    default: return Array.from({ length: n }, (_, i) => `#${i}`);
  }
}

function verdict(v: Json | undefined): HTMLElement {
  if (!v) return h("span", { class: "note" }, "not run");
  return h("span", { class: `verdict verdict-${v.word.replace(/ /g, "-")}`, title: v.note ?? "" }, v.word);
}

function profileSwitch(d: Page, current: string, store: Store): HTMLElement {
  const bar = h("div", { class: "controls", role: "group", "aria-label": "Profile" });
  for (const [pid, p] of Object.entries(d.profiles)) {
    const b = h("sl-button", { size: "small", pill: "", variant: pid === current ? "primary" : "default", "data-profile": pid }, p.title ?? pid);
    b.addEventListener("click", () => store.set({ profile: pid === DEFAULT_PROFILE ? null : pid, check: store.state.check }));
    bar.append(b);
  }
  return bar;
}

function checksCell(doc: Json): string {
  const e = doc.expectations ?? [];
  const bad = e.filter((x: Json) => !x.passed).length;
  return `${e.length - bad} of ${e.length}` + (bad ? " (fails)" : "");
}

const cell = (x: unknown): string => typeof x === "number" ? fmt(x, 4)
  : Array.isArray(x) ? x.map(cell).join(", ") : x !== null && typeof x === "object" ? JSON.stringify(x) : String(x);

/** A list of flat records (a case's rows) as a table, one column per key in first-seen order. */
function records(v: Json[]): HTMLTableElement {
  const keys = [...new Set(v.flatMap(r => Object.keys(r)))];
  return table(keys, v.map(r => keys.map(k => cell(r[k] ?? ""))), "records");
}

/** Scalars of an object as a two-column table; nested objects are skipped (shown elsewhere), lists joined, and a list of
    records drawn as its own table. */
function kv(o: Json, skip: string[] = []): HTMLTableElement {
  const rows: (Node | string)[][] = [];
  for (const [k, v] of Object.entries(o ?? {})) {
    if (skip.includes(k) || v === null || (typeof v === "object" && !Array.isArray(v))) continue;
    const isRecords = Array.isArray(v) && v.length > 0 && v.every(x => x !== null && typeof x === "object" && !Array.isArray(x));
    rows.push([k, isRecords ? records(v) : cell(v)]);
  }
  return table(["quantity", "value"], rows, "kv");
}

function channelTable(chs: Json[] | null | undefined, pauli2: string[]): HTMLElement {
  if (!chs) return h("p", { class: "note" }, "none");
  return table(["kind", "atoms", "origin", "probabilities"], chs.map(c => {
    const labels = channelLabels(c.kind, c.p.length, pauli2);
    const ps = c.p.map((x: number, i: number) => `${labels[i]} ${fmt(x, 3)}`).join(" · ");
    return [c.kind, (c.targets ?? []).join(" "), c.origin ?? "", ps];
  }));
}

/** Sampling results flattened to rows: probe or basis, sampler, |z|, the control's |z|, |z| against the exact readout. */
function samplingRows(s: Json, prefix = ""): (Node | string)[][] {
  const rows: (Node | string)[][] = [];
  for (const [k, v] of Object.entries(s ?? {})) {
    if (!v || typeof v !== "object" || Array.isArray(v)) continue;
    const vv = v as Json;
    if (k === "api" || k === "stim") {
      rows.push([prefix || "—", k === "api" ? "GT Python runner" : "extended Stim text", fmt(vv.shots, 3), fmt(vv.z, 3), fmt(vv.control_z, 3),
                 vv.z_true === undefined ? "" : fmt(vv.z_true, 3), vv.ok ? "pass" : "fail"]);
    } else if (k !== "control_caught_in") {
      rows.push(...samplingRows(vv, prefix ? `${prefix} / ${k}` : k));
    }
  }
  return rows;
}

function expectations(doc: Json): HTMLElement {
  const ul = h("ul", { class: "expectations" });
  for (const e of doc.expectations ?? []) ul.append(h("li", { class: e.passed ? "pass" : "fail" }, `${e.passed ? "pass" : "FAIL"}: ${e.name}`));
  return ul;
}

function verdictList(doc: Json, levels: readonly string[]): HTMLElement {
  return table(["level", "verdict", "size", "note"], levels.map(l => {
    const v = doc.verdict?.[l];
    return [l, verdict(v), v?.size === undefined ? "" : fmt(v.size, 3), v?.note ?? ""];
  }));
}

function opDetail(doc: Json, d: Page): HTMLElement {
  const sec = h("section", { class: "card", "data-check": doc.case }, h("h3", {}, doc.title), verdictList(doc, LEVELS_O), expectations(doc));
  const ins = doc.inputs;
  if (ins) {
    sec.append(h("h4", {}, "1. Inputs (L1)"), table(["entry", "value", "unit", "source", "reference"],
      ins.entries.map((e: Json) => [e.name, fmt(e.value, 4), e.unit, badge(e.source), e.reference ?? ""])));
  }
  const sim = doc.simulation;
  if (sim) {
    sec.append(h("h4", {}, "2. Simulation (L2)"), h("p", {}, sim.model ?? ""), kv(sim, ["model"]));
    if (sim.independent) sec.append(h("p", { class: "note" }, `Independent model: ${sim.independent.model}`), kv(sim.independent, ["model"]));
    if (sim.logical_error) sec.append(kv(sim.logical_error));
  }
  const ch = doc.channel;
  if (ch) {
    sec.append(h("h4", {}, "3. Channel (what the compiled op carries)"));
    if (ch.note) sec.append(h("p", {}, ch.note));
    if (ch.twirled) sec.append(h("p", { class: "note" }, "Twirled (what PPVM and Stim sample):"), channelTable(ch.twirled, d.pauli2_order));
    if (ch.honest) sec.append(h("p", { class: "note" }, "Honest (never claims a better fidelity than the gate, for any pure input):"), channelTable(ch.honest, d.pauli2_order));
    if (ch.compiled) sec.append(h("p", {}, ch.compiled.ops ? `Compiled ops of this kind: ${ch.compiled.equal} of ${ch.compiled.ops} carry exactly the record's channel.` : (ch.compiled.note ?? "")));
    if (ch.overclaim) sec.append(h("p", {}, ch.overclaim.inputs !== undefined
      ? `The twirled record overclaims for ${ch.overclaim.dishonest} of ${ch.overclaim.inputs} pure inputs (worst ratio of record to actual infidelity ${fmt(ch.overclaim.worst_ratio, 3)}).`
      : ch.overclaim.note ?? ""));
  }
  if (doc.sampling) {
    const rows = samplingRows(doc.sampling);
    sec.append(h("h4", {}, "4. Sampling (PPVM against the exact density matrix)"),
      doc.sampling.note ? h("p", {}, doc.sampling.note) : h("p", { class: "note" }, `Channel scaled up ×${fmt(doc.sampling.scale_up ?? (doc.sampling.z?.scale_up), 3)}; a check passes below |z| 4.5 and its ×1.2 control must exceed it.`),
      rows.length ? table(["probe", "sampler", "shots", "|z|", "control |z|", "|z| vs exact readout", "result"], rows) : h("span"));
  }
  const sw = doc.sensitivity;
  if (sw) {
    const inactive = Object.entries(sw.inactive ?? {}).map(([k, why]) => `${k} (${why})`);
    sec.append(h("h4", {}, "Inputs are honest (each L1 entry +10%)"),
      h("p", {}, `${sw.listed_and_read} of ${sw.listed} listed entries change the channel; listed but not read: ${sw.listed_not_read.join(", ") || "none"}; ` +
        `read but not listed: ${sw.read_not_listed.join(", ") || "none"}.`),
      inactive.length ? h("p", { class: "note" }, `Inactive on this profile: ${inactive.join("; ")}`) : h("span"));
  }
  if (doc.approximations?.length) {
    const ul = h("ul");
    for (const a of doc.approximations) ul.append(h("li", {}, a));
    sec.append(h("h4", {}, "Approximations in force"), ul);
  }
  return sec;
}

function circDetail(doc: Json): HTMLElement {
  const sec = h("section", { class: "card", "data-check": doc.circuit }, h("h3", {}, doc.title), verdictList(doc, LEVELS_C), expectations(doc));
  const lg = doc.ledger;
  if (lg) {
    sec.append(h("h4", {}, "Ledger"), h("p", {}, `${lg.atoms} atoms, ${lg.ops} ops over ${fmt(lg.duration_us, 4)} µs; ${lg.channels} channels, ` +
      `${lg.unsourced} without a source; every atom covered: ${lg.covered ? "yes" : "no"}. Diagnostics: ${(doc.diagnostics ?? []).join(", ") || "none"}.`),
      table(["channel class", "first-order error (sum over the program)", "share"], Object.entries(lg.budget).map(([k, v]) => [k, fmt(v as number, 3), `${fmt(100 * (v as number) / lg.budget_total, 2)}%`])));
  }
  const ex = doc.exact;
  if (ex) {
    sec.append(h("h4", {}, "Exact (density matrix, postselection)"), table(["model", "acceptance", "logical error per observable"],
      Object.entries(ex).map(([k, v]: [string, Json]) => [k, fmt(v.acceptance, 4), v.logical_error.map((x: number) => fmt(x, 4)).join(", ")])),
      h("p", { class: "note" }, `Lindblad against twirled: acceptance ${fmt(doc.shifts.lindblad_vs_twirled_acceptance, 3)}, logical error ` +
        `${doc.shifts.lindblad_vs_twirled_logical.map((x: number) => fmt(x, 3)).join(", ")} (relative); crosstalk moves an observable by ${fmt(doc.shifts.crosstalk_abs, 3)}.`));
  }
  const s = doc.sampling;
  if (s) {
    sec.append(h("h4", {}, "PPVM against exact"), table(["", "acceptance", "logical error per observable"], [
      ["PPVM", fmt(s.acceptance, 4), s.logical_error.map((x: number) => fmt(x, 4)).join(", ")],
      ["z against the exact twirled run", fmt(s.z[0], 3), s.z.slice(1).map((x: number) => fmt(x, 3)).join(", ")],
      ["z against the ×1.2 control", fmt(s.control_z[0], 3), s.control_z.slice(1).map((x: number) => fmt(x, 3)).join(", ")],
    ]), h("p", { class: "note" }, `${fmt(s.shots, 3)} shots.`));
  }
  return sec;
}

function mountChecks(root: HTMLElement, d: Page, store: Store, kind: "O" | "C"): (s: ViewState) => void {
  const levels = kind === "O" ? LEVELS_O : LEVELS_C;
  const key = kind === "O" ? "cases" : "circuits";
  root.append(question(kind === "O" ? "Does each operation do what the physics says, on this device?" : "Is every atom and channel of a small circuit accounted for, and does sampling match exact?",
    `${kind === "O" ? "Each case" : "Each circuit"} as ${d.meta.built_by} left it in ${d.meta.source}. Pick a profile, then a row.`));
  const body = h("div");
  root.append(body);
  let shown = "";
  return s => {
    const pid = s.profile && d.profiles[s.profile] ? s.profile : DEFAULT_PROFILE in d.profiles ? DEFAULT_PROFILE : Object.keys(d.profiles)[0];
    const sig = `${pid}|${s.check}`;
    if (sig === shown) return;
    shown = sig;
    const p = d.profiles[pid];
    if (!p) { body.replaceChildren(h("p", {}, "No stored checks. Run the check script, then python -m scripts.export_viz_data.")); return; }
    const docs = p[key] as Record<string, Json>;
    const tbody = h("tbody");
    for (const it of d.items) {
      const doc = docs[it.id];
      if (!doc) continue;
      const cells: (Node | string)[] = [it.title];
      if (kind === "O") cells.push(String(it.goal));
      else cells.push(`${doc.ledger?.atoms ?? ""} atoms, ${fmt(doc.ledger?.duration_us, 4)} µs`);
      for (const l of levels) cells.push(verdict(doc.verdict?.[l]));
      cells.push(checksCell(doc));
      const tr = h("tr", { class: "click" + (s.check === it.id ? " sel" : ""), tabindex: "0", "data-row": it.id }, ...cells.map(c => h("td", {}, c)));
      const pick = () => store.set({ check: store.state.check === it.id ? null : it.id });
      tr.addEventListener("click", pick); tr.addEventListener("keydown", e => { if (e.key === "Enter") pick(); });
      tbody.append(tr);
    }
    const head = [kind === "O" ? "case" : "circuit", kind === "O" ? "goal" : "size", ...levels, "expectations passed"];
    const grid = h("table", { class: "checks" }, h("thead", {}, h("tr", {}, ...head.map(x => h("th", { scope: "col" }, x)))), tbody);
    const all = Object.values(docs).flatMap((x: Json) => x.expectations ?? []);
    const failed = all.filter((e: Json) => !e.passed).length;
    const summary = h("p", { "aria-live": "polite" }, `${p.title}: ${all.length - failed} of ${all.length} expectations pass. Hover a verdict for its note.`);
    const detail = s.check && docs[s.check] ? (kind === "O" ? opDetail(docs[s.check], d) : circDetail(docs[s.check])) : h("p", { class: "note" }, "Select a row to see its levels.");
    const sweep = kind === "O" && p.sweep ? h("p", { class: "note" }, `Input sweep: ${p.sweep.varied} of ${p.sweep.entries} entries changed by ${fmt(100 * p.sweep.change, 2)}% one at a time` +
      (Object.keys(p.sweep.refused ?? {}).length ? `; refused by the stack: ${Object.keys(p.sweep.refused).join(", ")}` : "") + ".") : h("span");
    body.replaceChildren(profileSwitch(d, pid, store), summary, h("section", { class: "card" }, grid), sweep, detail);
  };
}

export const mountOperations = (root: HTMLElement, d: Page, store: Store) => mountChecks(root, d, store, "O");
export const mountCircuits = (root: HTMLElement, d: Page, store: Store) => mountChecks(root, d, store, "C");
