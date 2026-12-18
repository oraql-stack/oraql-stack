// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Result documents (the ResultDocument contract, written by oraql.lab.views): types, the catalogue filter and CSV in the
   same layout as views.to_csv, so a table saved from the page and one written by `python -m scripts.figure` read alike. */
import { loadLayer } from "./data";

export type Cell = string | number | boolean | null;
export interface Column { name: string; unit: string; description?: string }
export interface Table { name: string; columns: Column[]; rows: Record<string, Cell>[] }
export interface Figure { id: string; title: string; table: string; spec: Record<string, unknown> }
export interface ResultDoc {
  schema_version: string; id: string; title: string; question: string;
  provenance: { script: string; sources: { path: string; ref: string }[]; generated?: string };
  tables: Table[]; figures: Figure[]; notes?: string[];
}
export interface IndexEntry { id: string; topic: string; title: string; question: string; figures: string[]; tables: string[] }

export const loadIndex = (f: typeof fetch = fetch) => loadLayer<{ results: IndexEntry[] }>("results/index", f);
/** A result document: from the viewer server when it runs (jobs too, `job:<id>`), else the exported file. */
export async function loadResult(id: string, f: typeof fetch = fetch): Promise<ResultDoc> {
  try {
    const r = await f(`api/result/${encodeURIComponent(id)}`);
    if (r.ok && (r.headers.get("content-type") ?? "").includes("json")) return await r.json() as ResultDoc;
  } catch { /* no server: the exported file */ }
  return loadLayer<ResultDoc>(`results/${id}`, f);
}

export function tableOf(doc: ResultDoc, name: string): Table {
  const t = doc.tables.find(x => x.name === name);
  if (!t) throw new Error(`${doc.id}: no table ${name}`);
  return t;
}

/** Entries whose title, question, id or table and figure names contain every word of `query`, in `topic` if given. */
export function filterIndex(entries: IndexEntry[], query: string, topic: string | null): IndexEntry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return entries.filter(e => (!topic || e.topic === topic) &&
    words.every(w => [e.id, e.title, e.question, ...e.figures, ...e.tables].join(" ").toLowerCase().includes(w)));
}

function kind(rows: Record<string, Cell>[], col: string): "bool" | "number" | "string" {
  const vals = rows.map(r => r[col]).filter(v => v !== null && v !== undefined);
  if (vals.length && vals.every(v => typeof v === "boolean")) return "bool";
  return vals.every(v => typeof v === "number") ? "number" : "string";
}

const quote = (v: string) => /[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
const cell = (v: Cell) => v === null || v === undefined ? "" : typeof v === "boolean" ? (v ? "True" : "False") : quote(String(v));

/** The table as CSV after `#` lines with the provenance, `header`, the units and the types as JSON (oraql.lab.views.to_csv). */
export function toCsv(doc: ResultDoc, name: string, header: string[] = []): string {
  const t = tableOf(doc, name), cols = t.columns.map(c => c.name);
  const lines = [`# ${doc.id}/${name}: ${doc.title}`, `# script: ${doc.provenance.script}`,
    ...doc.provenance.sources.map(s => `# source: ${s.path} ${s.ref}`), ...header.map(x => `# ${x}`),
    "# units: " + t.columns.map(c => `${c.name}=${c.unit}`).join(", "),
    "# types: " + JSON.stringify(Object.fromEntries(cols.map(c => [c, kind(t.rows, c)]))),
    cols.map(quote).join(","), ...t.rows.map(r => cols.map(c => cell(r[c])).join(","))];
  return lines.join("\n") + "\n";
}

/** The command that writes this figure (or table) for a paper. */
export const pythonCommand = (doc: ResultDoc, name: string, fmt = "pdf,svg") =>
  `python -m scripts.figure ${doc.id} ${name} --fmt ${fmt}`;

/* Inside a claude.ai artifact the page is framed and may not download by itself: the viewer's `downloads` capability saves
   the file after the viewer confirms (`claude.use("downloads")`, null when this view cannot). Anywhere else (the dev server,
   the single file opened locally) there is no `window.claude` and the browser downloads it. */
interface Saver { save(r: { filename: string; data: Blob | string }): Promise<{ status: string }> }
type Host = { use(name: "downloads"): Promise<Saver | null> };
const host = (): Host | undefined => (window as unknown as { claude?: Host }).claude;

/** True when the page runs inside a claude.ai artifact, where only some file types can be saved (no glTF). */
export const inArtifact = (): boolean => typeof host()?.use === "function";

const NOT_SAVED: Record<string, string> = {
  declined: "Not saved", rate_limited: "A save is already waiting: try again in a moment",
  rejected_extension: "This file type cannot be saved here", too_large: "Too large to save here",
};

/** Save `data` as `name`; resolves with a short status for the page ("Saved", or why not). */
export async function download(name: string, data: Blob | string, type = "text/plain"): Promise<string> {
  const h = host();
  if (h && typeof h.use === "function") {
    const saver = await h.use("downloads");
    if (!saver) return "Saving files is not available in this view";
    try { const r = await saver.save({ filename: name, data }); return r.status === "delivered" ? "Sent" : "Saved"; }
    catch (e) { const code = (e as { code?: string }).code ?? ""; return NOT_SAVED[code] ?? "Saving files is not available in this view"; }
  }
  const blob = typeof data === "string" ? new Blob([data], { type }) : data;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  return "Saved";
}
