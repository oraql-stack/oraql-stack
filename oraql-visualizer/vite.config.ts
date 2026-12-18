// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// ONEFILE=1 npm run build writes one self-contained dist/index.html (data inlined by main.ts's fetch fallback is not
// possible, so the single file is for use next to a data/ folder or the viewer server).
export default defineConfig({
  base: "./",
  plugins: process.env.ONEFILE ? [viteSingleFile()] : [],
  build: { chunkSizeWarningLimit: 800 },   // three.js and Vega are large, but each loads only with a view that needs it
  server: { port: 5201, host: "127.0.0.1", proxy: {
      // the viewer server only runs while an agent uses view_show; without it answer 503 quietly and the page uses data/
      "/api": { target: "http://127.0.0.1:5202", configure: proxy => {
        proxy.removeAllListeners("error");
        proxy.on("error", (_e, _req, res) => { const r = res as import("node:http").ServerResponse; if (!r.headersSent) r.writeHead(503); r.end(); });
      } },
    } },
});
