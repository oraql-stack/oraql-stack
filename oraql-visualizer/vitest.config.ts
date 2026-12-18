// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import { defineConfig } from "vitest/config";

// unit tests only: the browser tests in tests/e2e run under Playwright (npm run e2e)
export default defineConfig({ test: { include: ["tests/*.test.ts"] } });
