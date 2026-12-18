# Plan: oraql-visualizer

Visual, inspectable views of each oraql layer for students, scientists and engineers. Visualization only.

## Context

The reference project (luke-mcevoy/neutral-atom-compute-visualizer) is a hard-coded explainer of one paper, with no license: ideas only. Our advantage is that every layer already hands the next a **JSON contract document** with provenance (measured/assumed) and `*_ref` hashes, and the repo already builds self-contained inspector pages from data (`scripts/build_inspector.py`, `design/templates/`). So: the viewer renders what the stack computed, and invents no numbers.

## Decisions (kept deliberately boring)

1. **Location: folder `oraql-visualizer/` in this repo.** Not a separate repo: a schema change and its view must land in one PR. Own `package.json`, outside the uv workspace; couples to Python only through JSON files. Easy to split out later.
2. **Stack: TypeScript + Vite, plain DOM, a ~30-line store, no UI framework.** Observable Plot for 2D charts, three.js only for the Bloch sphere. One page per layer sharing a small shell; view state lives in the URL hash (permalinks for free).
3. **Reuse for the hard parts, do not rebuild:** Stim's own SVG diagrams (`timeline-svg`, `timeslice-svg`, `detslice-svg`) embedded for L4, and a link-out to Crumble; sinter/DEM output for L5 curves and the matching graph; QuTiP-free, since the Lindblad results already come from `oraql.pulse`; Pulser's register drawing as UX reference only.
4. **Data: one generator, `scripts/export_viz_data.py`**, writes `oraql-visualizer/public/data/<layer>.json`, validating each file against the shipped contract schemas in Python (no browser-side validation library). Output is generated, never hand-edited; CI fails on a diff, as for `design/`. TypeScript types are generated from the same schemas.
5. **Output:** a static site (GitHub Pages) plus single-file HTML per page (vite-plugin-singlefile) so pages still publish as artifacts like today's inspectors. Existing inspectors stay untouched.
6. **MCP-driven:** the viewer is a second client of the same stack, not a separate product; see the MCP section for the shared view state.
7. **Deferred on purpose** (add only when a user asks): Pyodide live recompute, anywidget/marimo embedding, guided tours, Explain/Inspect/Audit lenses, React. Sliders in v1 move precomputed sweeps from the stack's own sweep scripts.

## Working alongside the MCP server (agent and user share one view)

Yes, dynamic zoom is part of the design, and it is cheap because of decision 2: **the whole view state is one small serializable object** (`{layer, selection, time, params, study/profile}`), already mirrored in the URL hash. Whoever changes it, the user clicking or an agent calling a tool, the other sees it.

- **A local viewer server ships in `oraql-lab`** next to the MCP server (`oraql.lab.mcp_server`, docs/mcp.md): it serves the static site, holds the current view state, and pushes changes to the browser over SSE (one-way push is enough; the browser posts user changes back with plain HTTP).
- **Three new MCP tools, nothing more:** `view_show(layer, selection?, time?, params?)` (zoom/jump, returns the permalink), `view_get_state()` (what the user is looking at and has selected, so the agent can answer "why is this one bad?" about the selection), `view_load(result_id)` (display a result the agent just produced, e.g. a job, a sweep or a memory run, without an export step).
- **Live data path:** views fetch from the server, which calls the same `oraql.lab` functions the other tools use. Static `public/data/` stays as the fallback so the published site and single-file pages work with no server. The loader has one interface (`getLayerData(layer, key)`) with two backends, so views don't know which.
- **Agent zoom = a state change, animated:** `view_show` from L5 to L2 plays the same descend transition a click does, so the user can follow what the agent is doing. The agent's moves are shown in a small activity line ("agent opened L3, op 12") and can be undone with browser back, since they are history entries.
- **Safety and scope:** server binds to localhost only; tools are read/display only (they never run long jobs themselves; `view_load` shows a job the existing job tools started).
- **Slice 1 gets this too:** the first slice includes `view_show` and `view_get_state` for L1 to L4, because it is the cheapest way to prove the shared-state design. Check the tool list in docs/mcp.md first and fold these into it rather than duplicating existing tools (e.g. result and job tools already there).
- **Test:** an agent-acceptance scenario in the style of `scripts/agent_acceptance.py`: "show me why this gate has high Z error" must end with the viewer on L2 with that gate selected, verified by `view_get_state`.

## UX rules (the few that matter, all cheap)

- **Stack is the navigation:** home is the existing architecture diagram; click a layer to enter it. The same atom/gate keeps its id and colour on every layer; selecting one highlights it everywhere (one selection in the store).
- **Each view answers one named question**, stated in its header (L2: where does this gate's error come from? L3: can the hardware do this move, how long does it take? L5: why did the decoder fail on this shot?).
- **Provenance and limits visible:** measured/assumed/derived badge on every number, and a "not modelled here" strip fed from `docs/gaps.md`. No other tool has this and scientists will trust it.
- **Units and scale always shown** (µs, µm, rad, MHz per 01 §4); one transport bar (play, scrub, speed, log time) for anything animated.
- **One fixed colour code** for states and error types across layers, colour-blind safe, never colour alone; light and dark; keyboard operable; `prefers-reduced-motion`; a data-table alternative for charts.
- **Reproducible:** permalink URL, "copy as Python" for the call that reproduces the view, SVG/CSV export, each figure linked to its design-doc section.

## Build order: one vertical slice first

**Slice 1, "follow one CZ gate down the stack"** across L1 → L2 → L3 → L4 for one profile and one code ([[4,2,2]]):
- L1: array and zones to scale, parameters with provenance badges.
- L2: pulse + populations over time, Bloch replay, the 15-entry Pauli twirl bars, error budget.
- L3: scheduled gates and AOD moves animated on the array, feasibility rules lit.
- L4: embedded Stim timeline with the gate's noise locations.
Ship that, put it in front of 2 or 3 people (a student, an experimentalist), and fix the shell before building more.

**Then:** L5 (code lattice, syndrome replay, P_L vs noise from sinter data), backend (circuit-to-PPVM mapping, twirled vs Lindblad), the other two codes. The cross-layer "why" trace (L5 error → L4 → L3 → L2 → L1 via `*_ref`) comes once at least three layers share ids.

## Layout

```
oraql-visualizer/
  README.md  PLAN.md  package.json  vite.config.ts
  src/shell/   nav, store, url state, transport bar, provenance badge
  src/views/   l1.ts l2.ts l3.ts l4.ts l5.ts backend.ts
  public/data/ generated
  tests/       vitest (loaders, store) + one Playwright smoke test per page
scripts/export_viz_data.py
```

## Verification
- `npm run typecheck && npm test && npm run build`; Playwright opens every page with no console errors.
- `uv run python -m scripts.export_viz_data`, then `git diff oraql-visualizer/public/data` shows only intended changes.
- A test checks that numbers shown in each view equal those in the matching `design/*.json` source.
- Manual: walk the slice end to end in the browser, in light and dark, with the keyboard only.

## First actions after approval
Copy this plan to `oraql-visualizer/PLAN.md`, scaffold the folder and CI job, write the exporter for L1/L2, then build slice 1.

## Slice 1 status (2026-10-19)
Done: exporter (`scripts/export_viz_data.py`, schema-checked, `--check` in CI), Vite/TS app with the URL-hash store, L1 to L4 views for [[4,2,2]], viewer server (`oraql.lab.viewer`) and the tools `view_show` / `view_get_state`, vitest and pytest (`tests/test_viewer.py`) coverage, a CI job. Verified by hand in the browser, including an agent move followed live.

Deviations and open items:
- **Bloch replay and populations over time are not in slice 1:** the calibration record has no time-resolved Lindblad run to draw. L2 shows the pulse, the twirled Pauli channel and the budget; the replay needs an export of a run from `oraql.pulse.twirl` (next).
- **`view_load` is deferred** (displaying a job result); only show/get_state exist.
- **L3 move steps are time-aligned** (since the 3D polish): the exporter derives each frame's time window from the groups of simultaneous `move` ops and asserts that exactly the moved atoms changed. A cursor in the schedule follows the step, selecting an op jumps to its step, and CZ pairs come from the schedule.
- **No Playwright smoke test yet**; only vitest and the manual browser check.
- **Not yet tried with people** (planned: 2 or 3 users, a student and an experimentalist).

## L5 status
L5 view done for the three registered codes: code lattice with the checks' supports, an error injector (X, Y, Z in a chosen round) that computes the syndrome, detection events per round and a verdict (detected, undetected logical error, harmless) from the code's own Pauli words (`src/views/pauli.ts`, tested), and the measured logical error against noise and rounds with bare baseline and fault order from `design/memory_*.json`. The view state gained `code` and `inject` (URL, server, `view_show`). Not included: running a decoder in the browser, so the view says what a decoder would see, not what it would do.

## Backend and view_load status
- **view_load:** done. `oraql.lab.viewer` serves `GET /api/job/<id>` (rows so far and model notes, read-only); the L5 page shows the job (chart per axis, rows, notes) and polls while it runs. Tool `view_load(job_id)` fails with "no job" for an unknown id.
- **Backend view (`#/B`):** the GHZ-4 native program lowered on GT python_api, GT stim_text, LPS and PS, op by op (PS refuses loss, GT stim_text drops it with a diagnostic; both are shown, not hidden); sampled-vs-exact z-scores from `design/ghz_comparison.json`; twirled vs Lindblad from `design/full_dm/memory_422.json`, with the ground-detuning sweep as its own chart.
- Not done: Bloch sphere replay, L5 views for the rotated/unrotated surface codes and the distance axis added on main, Playwright smoke test, user testing.

## Visualization plan, phase 2 status (2026-10-24)
The repository-wide plan (shared notes, `visualization_plan.md`) makes this app the single home for visualization. Phase 1 (#32) added result documents (`oraql.lab.views`). Phase 2 adds:
- the Results route (`#/R`), figure cards (vega-embed) with exports, Tabulator tables and Shoelace controls;
- 3D export (4× PNG and glTF) and `npm run figures`;
- Playwright tests, run in CI;
- `result` and `figure` in the view state and the viewer server.

The Playwright smoke test listed as not done above now exists.

Deviations from the plan:
- The code and profile selectors are left for phase 5, when there is data per code and profile to switch to. Until then a selector would do nothing.
- 3D PNGs keep the scene's dark background and glow instead of a transparent background, because bloom does not composite onto transparency.
- The L1 3D view crashed on opening (`geometricPairs` used before it was defined). It is fixed here, and the new browser test caught it.

## Visualization plan, phase 3 status (2026-10-25)
- Every result file under `design/` now has a result document, a layer view, or a recorded reason (`scripts/result_views.py`, `coverage()`; a test fails on a new file without one). There are 31 documents: 12 leakage studies, honest twirl and its clusters, twirl checks and offsets, laser noise, profile checks, the calibration demo, the exact density-matrix echo and spectator runs, PPVM validation, code checks (five codes), move timing, repump importance, the overnight run (B1 to B11), and one Checks page with every z-score. The other four are the layer charts.
- The design-document figures `fig/laser_noise.png` and `fig/twirl_checks.png` are rendered from those documents (paper theme) by their scripts; `check_twirl` now saves the dephasing points and the Pauli channel it draws.
- Observable Plot is gone: the charts of L2, L5, the backend and the job panel are Vega-Lite figure cards, and the main bundle shrank from 472 kB to 196 kB.
- Not done: the L5 lattice pages of the rotated and unrotated surface codes. They have checks but no noisy study yet, so their noisy-study pages wait for that data (phase 5's per-code export).

