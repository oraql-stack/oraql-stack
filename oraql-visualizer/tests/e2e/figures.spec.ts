// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* `npm run figures`: the 3D views as print-resolution PNGs (and glTF scenes) in ../figures/, next to what
   `python -m scripts.figure` writes for the 2D figures. Each entry is a route and the button that opens its 3D view. */
import { mkdirSync, copyFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

const OUT = new URL("../../../figures/", import.meta.url);
const SCENES: { name: string; route: string; open?: string }[] = [
  { name: "l1_array_3d", route: "L1", open: "3D" },
  { name: "l3_schedule_3d", route: "L3", open: "3D" },
];

for (const s of SCENES) {
  test(`figure ${s.name}`, async ({ page }) => {
    mkdirSync(OUT, { recursive: true });
    await page.goto(`/#/${s.route}`);
    if (s.open) await page.getByRole("button", { name: s.open, exact: true }).click();
    await expect(page.locator(".scene3d")).toHaveAttribute("data-ready", "true", { timeout: 30_000 });   // first frame drawn
    const bar = page.locator(".export3d");
    await page.waitForTimeout(1500);                       // let the scene settle (atoms move to their frame positions)
    for (const [action, ext] of [["png3d", "png"], ["gltf", "glb"]]) {
      const wait = page.waitForEvent("download", { timeout: 30_000 });
      await bar.locator(`[data-action="${action}"]`).click({ noWaitAfter: true });   // the PNG render holds the page for seconds
      copyFileSync((await (await wait).path())!, new URL(`${s.name}.${ext}`, OUT));
    }
  });
}
