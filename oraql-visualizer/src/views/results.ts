// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Results (#/R): the catalogue of result documents (search, topic filter) and one result with its figure cards, tables,
   notes and provenance. The figures are the ones `python -m scripts.figure` writes for papers. */
import { figureCard } from "../shell/figure";
import { filterIndex, loadResult, type IndexEntry, type ResultDoc } from "../shell/result";
import type { Store, ViewState } from "../shell/store";
import { dataTable } from "../shell/table";
import { h, question } from "../shell/ui";

export function mountResults(root: HTMLElement, index: { results: IndexEntry[] }, store: Store): (s: ViewState) => void {
  let shown: string | null | undefined;

  const catalogue = () => {
    const topics = [...new Set(index.results.map(r => r.topic))];
    const search = h("sl-input", { placeholder: "Search titles, questions, figures", clearable: "", size: "small", "aria-label": "Search results", style: "min-width:280px" });
    let topic: string | null = null;
    const topicBtns = [null, ...topics].map(t => {
      const b = h("sl-button", { size: "small", pill: "", variant: t === null ? "primary" : "default", "data-topic": t ?? "" }, t ?? "All topics");
      b.addEventListener("click", () => { topic = t; topicBtns.forEach(x => x.setAttribute("variant", x === b ? "primary" : "default")); list(); });
      return b;
    });
    const out = h("div", { class: "result-list" });
    const count = h("p", { class: "note", "aria-live": "polite" });
    const list = () => {
      const hits = filterIndex(index.results, search.value ?? "", topic);
      count.textContent = `${hits.length} of ${index.results.length} results`;
      out.replaceChildren(...hits.map(r => {
        const b = h("button", { class: "result-entry card", "data-result": r.id },
          h("span", { class: "topic" }, r.topic), h("strong", {}, r.title), h("span", {}, r.question),
          h("span", { class: "note" }, `${r.figures.length} figures · ${r.tables.length} tables`));
        b.addEventListener("click", () => store.set({ result: r.id, figure: null }));
        return b;
      }));
      if (!hits.length) out.append(h("p", {}, "No result matches. Try a shorter search or another topic."));
    };
    search.addEventListener("sl-input", list);
    list();
    return h("div", {}, question("What has the stack found, and what does each result show?",
      "Every study under design/ as a result document: its figures and tables, exportable for analysis and papers."),
      h("div", { class: "controls" }, search, ...topicBtns), count, out);
  };

  const page = (doc: ResultDoc) => {
    const back = h("button", { class: "linkbtn" }, "← All results");
    back.addEventListener("click", () => store.set({ result: null, figure: null }));
    const cards = doc.figures.map(f => figureCard(doc, f));
    const prov = h("details", { class: "card prov", open: "" }, h("summary", {}, "Where the numbers come from"),
      h("p", {}, "Written by ", h("code", {}, doc.provenance.script), doc.provenance.generated ? ` on ${doc.provenance.generated}` : "", "."),
      h("ul", {}, ...doc.provenance.sources.map(s => h("li", {}, h("code", {}, s.path), ` (ref ${s.ref})`))),
      h("p", { class: "note" }, "The page only reshapes these files; every number shown is in them. Paper figures: ",
        h("code", {}, `python -m scripts.figure ${doc.id}`), "."));
    const notes = doc.notes?.length ? h("ul", { class: "notes" }, ...doc.notes.map(n => h("li", {}, n))) : "";
    const tables = h("section", { class: "tables" }, h("h3", {}, `Tables (${doc.tables.length})`),
      ...doc.tables.map(t => {
        const d = h("details", { class: "card", "data-table": t.name }, h("summary", {}, `${t.name} · ${t.rows.length} rows`));
        d.addEventListener("toggle", () => { if ((d as HTMLDetailsElement).open && d.childElementCount === 1) d.append(dataTable(doc, t.name)); });
        return d;
      }));
    const el = h("div", { class: "result-page", "data-result": doc.id }, back, question(doc.question, doc.title), notes,
      h("section", { class: "figures" }, ...cards.map(c => c.el)), tables, prov);
    cards.forEach(c => void c.render());
    return el;
  };

  const focus = (figure: string | null) => {
    root.querySelectorAll(".figcard").forEach(c => c.classList.toggle("sel", (c as HTMLElement).dataset.figure === figure));
    if (figure) root.querySelector(`[data-figure="${figure}"]`)?.scrollIntoView({ block: "start" });
  };

  return (s: ViewState) => {
    if (s.result === shown) { focus(s.figure); return; }
    shown = s.result;
    if (!s.result) { root.replaceChildren(catalogue()); return; }
    const id = s.result;
    root.replaceChildren(h("p", { class: "note" }, "Loading…"));
    loadResult(id).then(doc => {
      if (shown !== id) return;
      root.replaceChildren(page(doc));
      focus(store.state.figure);
    }, e => {
      if (shown !== id) return;
      root.replaceChildren(h("p", {}, `No result ${id}: ${(e as Error).message}. Run python -m scripts.export_viz_data.`));
    });
  };
}
