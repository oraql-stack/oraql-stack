// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Shared by the browser tests: the exported data on disk, console-error capture, and reading a saved CSV. */
import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";
import type { IndexEntry, ResultDoc } from "../../src/shell/result";

const DATA = new URL("../../public/data/", import.meta.url);
export const index = (): IndexEntry[] => JSON.parse(readFileSync(new URL("results/index.json", DATA), "utf8")).results;
export const doc = (id: string): ResultDoc => JSON.parse(readFileSync(new URL(`results/${id}.json`, DATA), "utf8"));

/** Errors the page logs, except failed requests to the viewer server (/api), which is absent in these tests. */
export function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", m => { if (m.type() === "error" && !m.location().url.includes("/api/") && !/status of 404|status of 503/.test(m.text())) errors.push(m.text()); });
  page.on("pageerror", e => errors.push(String(e)));
  return errors;
}

/** Rows of a CSV written by toCsv (or oraql.lab.views.to_csv), typed by its `# types:` line. */
export function parseCsv(text: string): Record<string, unknown>[] {
  const lines = text.trimEnd().split("\n");
  const types: Record<string, string> = JSON.parse((lines.find(l => l.startsWith("# types: ")) ?? "# types: {}").slice(9));
  const body = lines.filter(l => !l.startsWith("#"));
  const split = (l: string) => { const out: string[] = []; let cur = "", q = false;
    for (const ch of l) { if (ch === '"') q = !q; else if (ch === "," && !q) { out.push(cur); cur = ""; } else cur += ch; }
    out.push(cur); return out; };
  const head = split(body[0]);
  return body.slice(1).map(l => Object.fromEntries(split(l).map((v, i) => {
    const k = head[i], t = types[k];
    return [k, v === "" ? null : t === "number" ? Number(v) : t === "bool" ? v === "True" : v];
  })));
}

export function pngSize(buf: Buffer): [number, number] {
  if (buf.subarray(1, 4).toString() !== "PNG") throw new Error("not a PNG");
  return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
}
