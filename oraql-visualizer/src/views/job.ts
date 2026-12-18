// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { figureCard } from "../shell/figure";
import { loadJob, type JobResults } from "../shell/data";
import type { ViewState } from "../shell/store";
import { fmt, h, table } from "../shell/ui";

/* The panel an agent fills with view_load: one experiment job's result document (built by the viewer server from the
   job's rows, oraql.lab.jobs.result_document), its rows, and the model notes that must go with any conclusion. Follows
   the job while it runs (polls every 3 s). */
export function mountJob(box: HTMLElement, fetcher: typeof fetch = fetch): (s: ViewState) => void {
  let id: string | null = null, timer = 0;
  const stop = () => { if (timer) { clearTimeout(timer); timer = 0; } };

  function render(r: JobResults) {
    const rows = r.rows;
    const charts = r.doc && r.doc.figures.length
      ? r.doc.figures.map(f => { const c = figureCard(r.doc!, f); void c.render(); return c.el; })
      : [h("p", { class: "note" }, r.doc ? "No row sampled yet (still starting)." : "No chart: the viewer server has no `viz` extra (altair, vl-convert-python).")];
    const tbl = table(["label", "decoder", "rounds", "basis", "shots", "errors", "accepted", "logical error"],
      rows.map(q => [q.label, q.decoder, String(q.rounds), q.basis, String(q.shots), String(q.errors), `${(100 * q.acceptance).toFixed(1)}%`, `${fmt(q.logical_error)} ± ${fmt(q.logical_error_se)}`]));
    box.replaceChildren(h("section", { class: "card", style: "margin-bottom:16px" },
      h("h3", {}, `Experiment ${r.job_id} `, h("span", { class: `badge ${r.state === "done" ? "src-computed" : "src-assumed"}` }, r.state)),
      h("p", { class: "note" }, `Loaded by an agent with view_load. ${rows.length} rows${r.state === "running" ? "; updating while it runs" : ""}. Level ${rows[0]?.level ?? "?"}, profile ${rows[0]?.profile ?? "?"}.`),
      ...charts, h("details", {}, h("summary", {}, "Rows"), tbl),
      h("details", { open: "" }, h("summary", {}, `Model notes (${r.model_notes.length}): report these with any conclusion`), h("ul", {}, ...r.model_notes.map(n => h("li", { class: "note" }, n))))));
  }

  async function poll(job: string) {
    try {
      const r = await loadJob(job, fetcher);
      if (id !== job) return;
      render(r);
      if (r.state === "running") timer = window.setTimeout(() => void poll(job), 3000);
    } catch (e) {
      if (id === job) box.replaceChildren(h("p", { class: "note" }, `Could not load job ${job}: ${(e as Error).message}.`));
    }
  }
  return s => {
    if (s.job === id) return;
    stop(); id = s.job;
    if (!id) { box.replaceChildren(); return; }
    box.replaceChildren(h("p", { class: "note" }, `Loading job ${id}…`));
    void poll(id);
  };
}
