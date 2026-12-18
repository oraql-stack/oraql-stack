// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* One loader, two backends: the viewer server (live, /api/data/<id>) when it answers, else the exported files in data/. */
export async function loadLayer<T = any>(id: string, fetcher: typeof fetch = fetch): Promise<T> {
  for (const url of [`api/data/${id}`, `data/${id.toLowerCase()}.json`]) {
    try {
      const r = await fetcher(url);
      if (r.ok && (r.headers.get("content-type") ?? "").includes("json")) return await r.json() as T;
    } catch { /* try the next backend */ }
  }
  throw new Error(`no data for ${id}`);
}

/** Results of an experiment job from the viewer server (rows so far while it runs). */
export interface JobResults { job_id: string; state: string; rows: JobRow[]; model_notes: string[]; doc: import("./result").ResultDoc | null }
export interface JobRow { label: string; decoder: string; code: string; rounds: number; basis: string; loss: boolean; scale: number; profile: string; level: string; shots: number; errors: number; discards: number; acceptance: number; acceptance_se: number; logical_error: number; logical_error_se: number }
export async function loadJob(id: string, fetcher: typeof fetch = fetch): Promise<JobResults> {
  const r = await fetcher(`api/job/${encodeURIComponent(id)}`);
  if (!r.ok || !(r.headers.get("content-type") ?? "").includes("json")) throw new Error(r.status === 404 ? `no job ${id}` : "the viewer server is not running");
  return await r.json() as JobResults;
}
