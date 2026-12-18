// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Pauli algebra for the L5 error injector: which checks an error flips, and what it does to the logical qubits.
   Words are strings over I X Y Z, one letter per data qubit (the same words the code is defined by). Phases do not matter here. */
export type PauliLetter = "X" | "Y" | "Z";
export interface Injection { round: number; qubit: number; pauli: PauliLetter }

const bits = (c: string): [number, number] => (c === "X" ? [1, 0] : c === "Z" ? [0, 1] : c === "Y" ? [1, 1] : [0, 0]);
const letter = (x: number, z: number) => (x ? (z ? "Y" : "X") : z ? "Z" : "I");

export function anticommutes(a: string, b: string): boolean {
  let n = 0;
  for (let i = 0; i < a.length; i++) { const [ax, az] = bits(a[i]), [bx, bz] = bits(b[i]); n += ax * bz + az * bx; }
  return n % 2 === 1;
}
export function multiply(a: string, b: string): string {
  return Array.from(a, (c, i) => { const [ax, az] = bits(c), [bx, bz] = bits(b[i]); return letter(ax ^ bx, az ^ bz); }).join("");
}

const RE = /^\d+:\d+:[XYZ](,\d+:\d+:[XYZ])*$/;
export function parseInject(s: string | null): Injection[] {
  if (!s || !RE.test(s)) return [];
  return s.split(",").map(t => { const [r, q, p] = t.split(":"); return { round: +r, qubit: +q, pauli: p as PauliLetter }; });
}
export function formatInject(list: Injection[]): string | null {
  return list.length ? list.map(i => `${i.round}:${i.qubit}:${i.pauli}`).join(",") : null;
}
/** Add an error, or remove it if the same one is already there. */
export function toggle(list: Injection[], e: Injection): Injection[] {
  const same = (x: Injection) => x.round === e.round && x.qubit === e.qubit && x.pauli === e.pauli;
  return list.some(same) ? list.filter(x => !same(x)) : [...list, e];
}

export interface CodeWords { n: number; checks: string[]; stabilizers: string[]; logical_z: string[]; logical_x: string[] }
export interface Run {
  cumulative: string[];     // the accumulated error after each round
  syndrome: boolean[][];    // [round][check]: the check's value flipped relative to no error
  events: boolean[][];      // [round][check]: detection event = syndrome changed since the round before
  stabilizersFired: number; // after the last round
  flipped: string[];        // logical operators whose measured value the final error flips
  verdict: "none" | "detected" | "undetected-logical" | "harmless";
}

/** Run `rounds` rounds of syndrome measurement with the injected errors: an error of round r happens before round r's checks. */
export function simulate(code: CodeWords, inj: Injection[], rounds: number): Run {
  const cumulative: string[] = [], syndrome: boolean[][] = [], events: boolean[][] = [];
  let err = "I".repeat(code.n), prev = code.checks.map(() => false);
  for (let t = 1; t <= rounds; t++) {
    for (const e of inj.filter(i => i.round === t && i.qubit < code.n)) err = multiply(err, "I".repeat(e.qubit) + e.pauli + "I".repeat(code.n - e.qubit - 1));
    const s = code.checks.map(c => anticommutes(err, c));
    cumulative.push(err); syndrome.push(s); events.push(s.map((v, i) => v !== prev[i])); prev = s;
  }
  const stabilizersFired = code.stabilizers.filter(s => anticommutes(err, s)).length;
  const flipped = [...code.logical_z.map((w, i) => anticommutes(err, w) ? `Z${i}` : ""), ...code.logical_x.map((w, i) => anticommutes(err, w) ? `X${i}` : "")].filter(Boolean);
  const any = inj.some(i => i.qubit < code.n);
  const verdict = !any ? "none" : stabilizersFired > 0 ? "detected" : flipped.length ? "undetected-logical" : "harmless";
  return { cumulative, syndrome, events, stabilizersFired, flipped, verdict };
}

/** Convex hull (Andrew's monotone chain) of points, for drawing a check's support. */
export function hull(pts: [number, number][]): [number, number][] {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const build = (arr: [number, number][]) => { const h: [number, number][] = []; for (const q of arr) { while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], q) <= 0) h.pop(); h.push(q); } h.pop(); return h; };
  return [...build(p), ...build([...p].reverse())];
}
