// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { describe, expect, it } from "vitest";
import { loadJob, loadLayer } from "../src/shell/data";
import { formatHash, initial, parseHash, Store } from "../src/shell/store";

describe("view state in the URL hash", () => {
  it("round-trips", () => {
    const s = { layer: "L5" as const, atom: "4", op: 12, prim: "cz", frame: 2, code: "five_qubit", inject: "1:2:X,2:0:Z", job: "20261021T033111Z-3c5e701a", result: "leakage", figure: "logical_error", profile: "cs133_radnaev2024", check: "cz_per_atom" };
    expect(parseHash(formatHash(s))).toEqual(s);
  });
  it("falls back to home on junk and ignores bad numbers", () => {
    expect(parseHash("#/nope").layer).toBe("home");
    expect(parseHash("#/L2?op=abc&frame=-3")).toMatchObject({ layer: "L2", op: null, frame: 0 });
    expect(parseHash("")).toEqual(initial);
  });
});

describe("store", () => {
  it("notifies once per real change and says who changed it", () => {
    const st = new Store(), seen: string[] = [];
    st.subscribe((s, from) => seen.push(`${s.layer}:${from}`));
    st.set({ layer: "L2" }, "agent"); st.set({ layer: "L2" }, "agent"); st.set({ atom: "1" });
    expect(seen).toEqual(["L2:agent", "L2:user"]);
  });
});

describe("loadLayer", () => {
  const json = (body: unknown, type = "application/json") => ({ ok: true, headers: { get: () => type }, json: async () => body }) as unknown as Response;
  it("prefers the server, then falls back to the exported file", async () => {
    const calls: string[] = [];
    const f = (async (u: string) => { calls.push(u); return u.startsWith("api/") ? { ok: false } as Response : json({ from: "file" }); }) as unknown as typeof fetch;
    expect(await loadLayer("L1", f)).toEqual({ from: "file" });
    expect(calls).toEqual(["api/data/L1", "data/l1.json"]);
  });
  it("ignores an HTML answer (a dev server's index page)", async () => {
    const f = (async (u: string) => u.startsWith("api/") ? json("<html>", "text/html") : json({ ok: 1 })) as unknown as typeof fetch;
    expect(await loadLayer("L2", f)).toEqual({ ok: 1 });
  });
});

describe("loadJob", () => {
  const res = (ok: boolean, status: number, body: unknown, type = "application/json") => ({ ok, status, headers: { get: () => type }, json: async () => body }) as unknown as Response;
  it("returns the job's results", async () => {
    const f = (async (u: string) => { expect(u).toBe("api/job/j1"); return res(true, 200, { job_id: "j1", state: "done", rows: [], model_notes: [] }); }) as unknown as typeof fetch;
    expect((await loadJob("j1", f)).state).toBe("done");
  });
  it("says which problem it is", async () => {
    await expect(loadJob("x", (async () => res(false, 404, {})) as unknown as typeof fetch)).rejects.toThrow("no job x");
    await expect(loadJob("x", (async () => res(true, 200, "<html>", "text/html")) as unknown as typeof fetch)).rejects.toThrow("not running");
  });
});
