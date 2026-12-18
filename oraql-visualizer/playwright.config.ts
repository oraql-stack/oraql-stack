// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { defineConfig } from "@playwright/test";

/* Browser tests against the production build (vite preview): `npm run e2e` (smoke and export), `npm run figures` (saves the
   3D views listed in tests/e2e/figures.spec.ts to ../figures/ at print resolution). WebGL runs on SwiftShader, so the 3D
   views work headless and in CI. */
export default defineConfig({
  testDir: "tests/e2e",
  timeout: 90_000,
  fullyParallel: true,
  reporter: process.env.CI ? "list" : "line",
  use: {
    baseURL: "http://127.0.0.1:4173", acceptDownloads: true, viewport: { width: 1280, height: 900 }, actionTimeout: 10_000,
    launchOptions: { args: ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"] },
  },
  webServer: { command: "npm run build && npx vite preview --port 4173 --strictPort --host 127.0.0.1", url: "http://127.0.0.1:4173",
               reuseExistingServer: !process.env.CI, timeout: 180_000 },
  projects: [{ name: "e2e", testIgnore: /figures\.spec/ }, { name: "figures", testMatch: /figures\.spec/ }],
});
