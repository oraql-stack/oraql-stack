# oraql-visualizer

Interactive views of each oraql layer, driven by the stack's own contract documents and shareable with an agent over the MCP server. Plan and decisions: [PLAN.md](PLAN.md).

Status: slice 1 works for the [[4,2,2]] memory: L1 (array, zones, parameters with provenance), L2 (CZ pulse, 15-entry Pauli channel, error budget, primitives), L3 (move steps, schedule, diagnostics), L4 (Stim diagrams, lowering). L5 (codes, error injector, logical error vs noise) and the backend view follow the same pattern.

```bash
# from the repository root: regenerate the data the views read
uv run python -m scripts.export_viz_data
```
```bash
# then the app (this folder)
npm ci && npm run dev        # http://127.0.0.1:5201/#/L2
```

**Results (`#/R`).** A catalogue of every result document (`public/data/results/`, written by `scripts.export_viz_data` from `scripts/result_views.py`), with search and a topic filter. Each result page shows its question, notes, provenance and figure cards. Each figure card has an Export menu with these entries: SVG, PNG ×1/×2/×4, the CSV of its table (with provenance, units and types as `#` lines, the same layout as `python -m scripts.figure`), the full Vega-Lite spec, the Python command that writes the figure for a paper, and a link. A Table toggle shows the same rows in a sortable, filterable grid. Exports always use the light theme. The charts are Vega-Lite (vega-embed), the controls Shoelace, the grids Tabulator; Vega, Tabulator and three.js load only with a view that needs them.

**Layer charts.** The charts of L2, L5 and the backend are figure cards too, with the same Export menu. Each layer file carries a result document (`doc`, built by `scripts/layer_figures.py` from the layer data), also published as `results/layer_<id>.json`, so `python -m scripts.figure layer_l2 pauli2` writes the same chart for a paper. L5's filters (basis, loss, variant, bare baseline) are Vega-Lite inputs under the chart.

**3D views.** The array (L1, L3) saves a PNG at 4× the screen resolution and the scene as glTF (`.glb`). `npm run figures` saves the listed 3D views to `../figures/` from a script (`tests/e2e/figures.spec.ts`).

Checks: `npm run typecheck && npm test && npm run build && npm run e2e` (Playwright on the production build: every route and result opens without errors and draws its figures, and the exports are checked against the documents; run `npx playwright install chromium` once). CI also runs `python -m scripts.export_viz_data --check`.

**With an agent.** Build once (`npm run build`), set `ORAQL_VIEWER_DIR=/path/to/oraql-visualizer/dist` for `oraql-mcp`, open the URL that `view_show` returns, and the agent's `view_show` / `view_get_state` calls move and read the page. With `npm run dev` the Vite proxy forwards `/api` to the server on port 5202.

The view state is one object in the URL hash (`#/L3?atom=7&op=40&prim=move`), so any view can be linked.

Inspiration: [neutral-atom-compute-visualizer](https://github.com/luke-mcevoy/neutral-atom-compute-visualizer) (ideas only; no stated license, so no code is reused).
