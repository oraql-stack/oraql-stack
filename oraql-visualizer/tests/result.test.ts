// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { filterIndex, pythonCommand, toCsv, type IndexEntry, type ResultDoc } from "../src/shell/result";

const DATA = new URL("../public/data/results/", import.meta.url);
const leakage: ResultDoc = JSON.parse(readFileSync(new URL("leakage.json", DATA), "utf8"));
const index: IndexEntry[] = JSON.parse(readFileSync(new URL("index.json", DATA), "utf8")).results;

describe("toCsv", () => {
  it("writes the layout of oraql.lab.views.to_csv: provenance, extra lines, units, types, then the rows", () => {
    const lines = toCsv(leakage, "points", ["commit: abc"]).trimEnd().split("\n");
    expect(lines[0]).toBe("# leakage/points: Leakage across gates: [[4,2,2]] memory");
    expect(lines[1]).toBe("# script: python -m scripts.leakage_study");
    expect(lines[2]).toMatch(/^# source: design\/leakage\.json [0-9a-f]{16}$/);
    expect(lines[3]).toBe("# commit: abc");
    expect(lines[4]).toMatch(/^# units: pulse=1, leakage=1, /);
    expect(JSON.parse(lines[5].slice("# types: ".length))).toMatchObject({ loss: "bool", logical_error: "number", pulse: "string" });
    expect(lines[6].split(",")).toEqual(leakage.tables[0].columns.map(c => c.name));
    expect(lines).toHaveLength(7 + leakage.tables[0].rows.length);
    expect(lines[7]).toMatch(/,True,/);
  });
  it("quotes cells with commas and leaves nulls empty", () => {
    const doc: ResultDoc = { ...leakage, tables: [{ name: "t", columns: [{ name: "a", unit: "1" }, { name: "b", unit: "us" }],
                                                    rows: [{ a: 'x, "y"', b: null }, { a: "z", b: 2.5e-7 }] }] };
    expect(toCsv(doc, "t").trimEnd().split("\n").slice(-3)).toEqual(["a,b", '"x, ""y""",', "z,2.5e-7"]);
  });
});

describe("the catalogue", () => {
  it("filters by every word and by topic", () => {
    expect(filterIndex(index, "", null)).toHaveLength(index.length);
    expect(filterIndex(index, "rydberg MANIFOLD", null).map(e => e.id)).toEqual(["leakage_rydberg_carry"]);
    expect(filterIndex(index, "q3_gaps", null).map(e => e.id)).toEqual(["leakage_spike"]);   // figure ids count
    expect(filterIndex(index, "", "no such topic")).toEqual([]);
  });
  it("gives the command that writes a figure for a paper", () => {
    expect(pythonCommand(leakage, "logical_error")).toBe("python -m scripts.figure leakage logical_error --fmt pdf,svg");
  });
});
