// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* A result table as an interactive grid (Tabulator: sort, filter by column, scroll), with units in the headers and a CSV
   button that writes the same file as the figure menu. Tabulator is loaded on first use. */
import { download, tableOf, toCsv, type Cell, type ResultDoc } from "./result";
import { fmt, h } from "./ui";

export function dataTable(doc: ResultDoc, name: string): HTMLElement {
  const t = tableOf(doc, name);
  const grid = h("div", { class: "grid-table" });
  const csv = h("sl-button", { size: "small", "data-action": "table-csv" }, "CSV");
  const status = h("span", { class: "save-status", "aria-live": "polite" });
  csv.addEventListener("click", async () => { status.textContent = await download(`${doc.id}_${name}.csv`, toCsv(doc, name, [`saved from ${location.href}`]), "text/csv"); });
  const el = h("div", { class: "datatable" }, h("div", { class: "controls" }, h("span", { class: "note" }, `${t.rows.length} rows · ${name}`), h("span", {}, status, " ", csv)), grid);
  void import("./tabulator").then(({ Tabulator }) => {
    const numeric = new Set(t.columns.filter(c => t.rows.every(r => r[c.name] === null || typeof r[c.name] === "number")).map(c => c.name));
    new Tabulator(grid, {
      data: t.rows, layout: "fitDataTable", maxHeight: 360, placeholder: "No rows",
      columns: t.columns.map(c => ({
        title: c.unit !== "1" ? `${c.name} (${c.unit})` : c.name, field: c.name, headerTooltip: c.description ?? c.name,
        sorter: numeric.has(c.name) ? "number" : "string", hozAlign: numeric.has(c.name) ? "right" : "left",
        headerFilter: numeric.has(c.name) ? undefined : "input",
        formatter: (cell: { getValue: () => Cell }) => { const v = cell.getValue(); return typeof v === "number" ? fmt(v, 4) : v === null ? "–" : String(v); },
      })),
    });
  });
  return el;
}
