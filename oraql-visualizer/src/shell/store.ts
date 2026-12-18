// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* The whole view state is one small object, mirrored in the URL hash (#/L3?atom=4&op=12&prim=cz), so a link, a click or
   an agent call all change the same thing. */
export type LayerId = "home" | "L1" | "L2" | "L3" | "L4" | "L5" | "B" | "R" | "O" | "C";
export const LAYERS: LayerId[] = ["home", "L1", "L2", "L3", "L4", "L5", "B", "R", "O", "C"];

export interface ViewState {
  layer: LayerId;
  atom: string | null;   // atom id, shared by every layer
  op: number | null;     // L3 native op id
  prim: string | null;   // L2 primitive name (cz, move, ...)
  frame: number;         // L1/L3 array step
  code: string | null;   // L5 code (a registry name)
  inject: string | null; // L5 injected errors, "round:qubit:P,..." (round from 1, P in X Y Z)
  job: string | null;    // L5 experiment job loaded by an agent (view_load)
  result: string | null;  // R: a result document id (leakage, ...); null shows the catalogue
  figure: string | null;  // R: a figure of that result, scrolled to and outlined
  profile: string | null; // O and C: the L1 profile whose checks are shown (null: the default)
  check: string | null;   // O: an operation case id (cz_per_atom, ...); C: a circuit id (ghz3, ...)
}

export const initial: ViewState = { layer: "home", atom: null, op: null, prim: null, frame: 0, code: null, inject: null, job: null, result: null, figure: null, profile: null, check: null };

export function parseHash(hash: string): ViewState {
  const m = /^#\/?([A-Za-z0-9]+)?(?:\?(.*))?$/.exec(hash) ?? [];
  const layer = (LAYERS as string[]).includes(m[1] ?? "") ? (m[1] as LayerId) : "home";
  const q = new URLSearchParams(m[2] ?? "");
  const op = q.get("op");
  const frame = Number(q.get("frame") ?? 0);
  return { layer, atom: q.get("atom"), op: op === null || Number.isNaN(+op) ? null : +op, prim: q.get("prim"),
           frame: Number.isFinite(frame) && frame >= 0 ? Math.floor(frame) : 0, code: q.get("code"), inject: q.get("inject"), job: q.get("job"),
           result: q.get("result"), figure: q.get("figure"), profile: q.get("profile"), check: q.get("check") };
}

export function formatHash(s: ViewState): string {
  const q = new URLSearchParams();
  if (s.atom !== null) q.set("atom", s.atom);
  if (s.op !== null) q.set("op", String(s.op));
  if (s.prim !== null) q.set("prim", s.prim);
  if (s.frame) q.set("frame", String(s.frame));
  if (s.code !== null) q.set("code", s.code);
  if (s.inject) q.set("inject", s.inject);
  if (s.job) q.set("job", s.job);
  if (s.result) q.set("result", s.result);
  if (s.figure) q.set("figure", s.figure);
  if (s.profile) q.set("profile", s.profile);
  if (s.check) q.set("check", s.check);
  const qs = q.toString();
  return `#/${s.layer}${qs ? "?" + qs : ""}`;
}

export type Listener = (s: ViewState, from: string) => void;

export class Store {
  state: ViewState;
  private listeners = new Set<Listener>();
  constructor(state: ViewState = initial) { this.state = state; }
  /** Merge a partial state; `from` says who (user, hash, agent) so listeners can animate agent moves differently. */
  set(patch: Partial<ViewState>, from = "user"): void {
    const next = { ...this.state, ...patch };
    if (formatHash(next) === formatHash(this.state)) return;
    this.state = next;
    this.listeners.forEach(l => l(next, from));
  }
  subscribe(l: Listener): () => void { this.listeners.add(l); return () => this.listeners.delete(l); }
}
