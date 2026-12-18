// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import "@shoelace-style/shoelace/dist/themes/light.css";
import "@shoelace-style/shoelace/dist/themes/dark.css";
import "@shoelace-style/shoelace/dist/components/button/button.js";
import "@shoelace-style/shoelace/dist/components/dropdown/dropdown.js";
import "@shoelace-style/shoelace/dist/components/input/input.js";
import "@shoelace-style/shoelace/dist/components/menu/menu.js";
import "@shoelace-style/shoelace/dist/components/menu-item/menu-item.js";
import "./style.css";
import { loadLayer } from "./shell/data";
import { loadIndex } from "./shell/result";
import { isDark } from "./shell/figure";
import { formatHash, LAYERS, parseHash, Store, type LayerId, type ViewState } from "./shell/store";
import { h } from "./shell/ui";
import { mountBackend } from "./views/backend";
import { mountL1 } from "./views/l1";
import { mountL2 } from "./views/l2";
import { mountL3 } from "./views/l3";
import { mountL4 } from "./views/l4";
import { mountL5 } from "./views/l5";
import { mountResults } from "./views/results";
import { mountCircuits, mountOperations } from "./views/checks";

const TITLES: Record<LayerId, [string, string]> = {
  home: ["Overview", "The stack, top to bottom. Click a layer to look inside."],
  L1: ["L1 Physical", "Atoms, array, zones and the parameters with their provenance."],
  L2: ["L2 Pulse", "What each native gate does, and the Pauli and loss channel left after the twirl."],
  L3: ["L3 Native", "Gates and atom moves scheduled in time."],
  L4: ["L4 Circuit", "The Stim circuit and how it lowered to native operations."],
  L5: ["L5 Logical", "Codes, syndromes, and how logical error scales with noise."],
  B: ["Backend", "How a native program becomes PPVM calls, and what each backend refuses or drops."],
  R: ["Results", "Every study as a result document: figures and tables to inspect and export for papers."],
  O: ["Operations", "Each operation checked on each profile: inputs, simulation, channel and sampling, as the tests left them."],
  C: ["Circuits", "Small circuits checked on each profile: every channel accounted for, exact against twirled, PPVM against exact."],
};
const STACK: LayerId[] = ["L5", "L4", "L3", "L2", "L1"];

const store = new Store(parseHash(location.hash));
const app = document.getElementById("app")!;
const nav = h("nav", { "aria-label": "Layers" });
const activity = h("div", { class: "activity", "aria-live": "polite" });
const main = h("main");
app.append(nav, activity, main);

const navBtns = new Map<LayerId, HTMLButtonElement>();
for (const id of LAYERS) {
  if (id === "R" || id === "O") nav.append(h("span", { class: "navsep", "aria-hidden": "true" }));
  const b = h("button", {}, id === "home" ? "Overview" : TITLES[id][0]);
  b.addEventListener("click", () => store.set(id === "R" ? { layer: id, result: null, figure: null } : { layer: id }));
  navBtns.set(id, b); nav.append(b);
}
nav.prepend(h("span", { class: "brand" }, "oraql"));
nav.append(h("span", { class: "spacer" }));
const theme = h("button", { "aria-label": "toggle light and dark theme" }, "◐");
/* Shoelace follows the page theme through its sl-theme-dark class; charts redraw on "themechange". */
const syncTheme = () => { document.documentElement.classList.toggle("sl-theme-dark", isDark()); dispatchEvent(new Event("themechange")); };
theme.addEventListener("click", () => {
  document.documentElement.dataset.theme = isDark() ? "light" : "dark";
  syncTheme();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncTheme);
document.documentElement.classList.toggle("sl-theme-dark", isDark());
nav.append(theme);

function home(): HTMLElement {
  const wrap = h("div", {}, h("header", { class: "question" }, h("h2", {}, "What is inside a neutral-atom quantum computer, layer by layer?"),
    h("p", {}, "Each layer hands the next one a document. Pick a layer to see that document made visible, with where its numbers came from.")));
  const stack = h("div", { style: "display:grid;gap:8px;max-width:640px" });
  for (const id of STACK) {
    const b = h("button", { class: "btn card", style: "text-align:left", }, h("strong", {}, TITLES[id][0]), h("br"), h("span", { class: "note" }, TITLES[id][1]));
    b.addEventListener("click", () => store.set({ layer: id }));
    stack.append(b);
  }
  const results = h("button", { class: "btn card", style: "text-align:left;max-width:640px;margin-top:8px" }, h("strong", {}, TITLES.R[0]), h("br"), h("span", { class: "note" }, TITLES.R[1]));
  results.addEventListener("click", () => store.set({ layer: "R", result: null, figure: null }));
  const checks = h("div", { style: "display:grid;gap:8px;max-width:640px;margin-top:8px" });
  for (const id of ["O", "C"] as LayerId[]) {
    const b = h("button", { class: "btn card", style: "text-align:left" }, h("strong", {}, TITLES[id][0]), h("br"), h("span", { class: "note" }, TITLES[id][1]));
    b.addEventListener("click", () => store.set({ layer: id }));
    checks.append(b);
  }
  wrap.append(stack, results, checks, h("p", { class: "note" }, "The backend (below L3) lowers a native program to PPVM calls: open it from the navigation."));
  return wrap;
}

let updater: ((s: ViewState) => void) | null = null;
let rendered: LayerId | null = null;
const mounts = { L1: mountL1, L2: mountL2, L3: mountL3, L4: mountL4, L5: mountL5, B: mountBackend, R: mountResults, O: mountOperations, C: mountCircuits } as const;
const loaders: Partial<Record<LayerId, () => Promise<any>>> = { R: () => loadIndex() };

async function render(layer: LayerId) {
  rendered = layer;
  main.replaceChildren();
  updater = null;
  navBtns.forEach((b, id) => id === layer ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (layer === "home") { main.append(home()); return; }
  main.append(h("p", { class: "note" }, "Loading…"));
  try {
    const d = await (loaders[layer] ?? (() => loadLayer(layer)))();
    if (rendered !== layer) return;
    main.replaceChildren();
    updater = mounts[layer](main, d, store);
    updater(store.state);
  } catch (e) {
    main.replaceChildren(h("p", {}, `Could not load ${layer}: ${(e as Error).message}. Run python -m scripts.export_viz_data, or start the viewer server.`));
  }
}

/* Shared state with the viewer server (agent over MCP): follow its events, report the user's moves. Quiet when there is no server. */
let linked = false;
async function link() {
  try {
    const r = await fetch("api/state");
    if (!r.ok || !(r.headers.get("content-type") ?? "").includes("json")) throw new Error("no server");
    const remote = await r.json() as ViewState & { agent_pending?: boolean };
    const es = new EventSource("api/events");
    es.onmessage = e => store.set(JSON.parse(e.data), "agent");
    es.onerror = () => { es.close(); linked = false; setTimeout(link, 15000); };
    linked = true;
    if (remote.agent_pending) store.set(remote, "agent"); else void post(store.state);
  } catch { setTimeout(link, 15000); }
}
const post = (s: ViewState) => fetch("api/state", { method: "POST", body: JSON.stringify(s) }).catch(() => {});
void link();

store.subscribe((s, from) => {
  if (linked && from !== "agent") void post(s);
  if (location.hash !== formatHash(s)) history.pushState(null, "", formatHash(s));
  if (from === "agent") activity.textContent = `agent: ${formatHash(s).slice(2)}`;
  if (s.layer !== rendered) void render(s.layer); else updater?.(s);
});
addEventListener("popstate", () => store.set(parseHash(location.hash), "hash"));

/* the surface that tests and the viewer server use: read the state, change it as an agent */
(window as unknown as { oraqlView: unknown }).oraqlView = {
  getState: () => store.state,
  show: (p: Partial<ViewState>) => store.set(p, "agent"),
};
void render(store.state.layer);
