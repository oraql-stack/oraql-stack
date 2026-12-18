// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* What a user saves from the page: the CSV of a figure equals the document's table, SVG and PNG are real images, the
   copied command and link are right, a table shows its rows, and the 3D views save a 4x PNG and a glTF scene. */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { doc, parseCsv, pngSize } from "./helpers";

/** Open a card's Export menu and choose `label`. Waits until the previous menu has finished its hide animation: a click
    during it reopens the menu, and the finishing hide then closes it again. */
async function choose(page: Page, figure: string, label: string) {
  const card = page.locator(`[data-figure="${figure}"]`);
  await expect(card.locator("sl-menu")).toBeHidden();
  await card.locator('[data-action="export"]').click();
  await expect(card.locator("sl-dropdown")).toHaveAttribute("open");
  await card.locator("sl-menu-item", { hasText: label }).click();
}

async function exportFigure(page: Page, figure: string, label: string) {
  const card = page.locator(`[data-figure="${figure}"]`);
  await expect(card.locator("sl-menu")).toBeHidden();
  await card.locator('[data-action="export"]').click();
  const item = card.locator("sl-menu-item", { hasText: label });
  await expect(item).toBeVisible();
  const wait = page.waitForEvent("download");
  await item.click();
  const d = await wait;
  return { name: d.suggestedFilename(), data: readFileSync((await d.path())!) };
}

test.beforeEach(async ({ page }) => {
  await page.goto("/#/R?result=leakage");
  await expect(page.locator(".figcard[data-rendered=true]")).toHaveCount(2, { timeout: 30_000 });
});

test("CSV of a figure is the document's table, with provenance and units", async ({ page }) => {
  const { name, data } = await exportFigure(page, "logical_error", "CSV");
  expect(name).toBe("leakage_points.csv");
  const text = data.toString();
  const d = doc("leakage"), t = d.tables.find(x => x.name === "points")!;
  expect(text).toContain(`# script: ${d.provenance.script}`);
  expect(text).toContain(`# source: ${d.provenance.sources[0].path} ${d.provenance.sources[0].ref}`);
  expect(text).toContain("# units: pulse=1");
  expect(parseCsv(text)).toEqual(t.rows);
});

/* One download per test: Chromium holds back a page's second automatic download until the user allows it. */
test("SVG", async ({ page }) => {
  const svg = await exportFigure(page, "logical_error", "SVG");
  expect(svg.name).toBe("leakage_logical_error.svg");
  expect(svg.data.toString()).toMatch(/^<svg[\s\S]*<\/svg>\s*$/);
});

test("PNG at twice the size of the chart", async ({ page }) => {
  const width = Number(await page.locator('[data-figure="logical_error"] svg.marks').getAttribute("width"));
  const png = await exportFigure(page, "logical_error", "PNG ×2");
  expect(png.name).toBe("leakage_logical_error.png");
  expect(pngSize(png.data)[0]).toBe(2 * width);
});

test("the full Vega-Lite spec, in the light theme whatever the page theme", async ({ page }) => {
  await page.getByRole("button", { name: /theme/ }).click();
  const spec = JSON.parse((await exportFigure(page, "logical_error", "Vega-Lite spec")).data.toString());
  expect(spec.datasets.points).toHaveLength(doc("leakage").tables[0].rows.length);
  expect(spec.config.range.category[0]).toBe("#0072B2");
  expect(spec.config.background).toBe("white");
});

test("copy the Python command and the link", async ({ page }) => {
  await page.evaluate(() => {           // record what is copied (headless has no clipboard to read back)
    const w = window as unknown as { copied: string[] }; w.copied = [];
    Object.defineProperty(navigator, "clipboard", { value: { writeText: async (t: string) => { w.copied.push(t); } } });
  });
  const card = page.locator('[data-figure="acceptance"]');
  for (const [label, want, done] of [["Copy Python command", "python -m scripts.figure leakage acceptance --fmt pdf,svg", "Command copied"],
                                     ["Copy link", "/#/R?result=leakage&figure=acceptance", "Link copied"]]) {
    await choose(page, "acceptance", label);
    await expect(card.locator("header .note")).toHaveText(done);
    expect((await page.evaluate(() => (window as unknown as { copied: string[] }).copied)).at(-1)).toContain(want);
  }
});

test("a figure's table shows its rows and saves the same CSV", async ({ page }) => {
  const card = page.locator('[data-figure="logical_error"]');
  await card.locator('[data-action="table"]').click();
  await expect(card.locator(".tabulator-row").first()).toBeVisible();
  await expect(card.locator(".datatable .note")).toHaveText("32 rows · points");
  const wait = page.waitForEvent("download");
  await card.locator('[data-action="table-csv"]').click();
  expect(parseCsv(readFileSync((await (await wait).path())!).toString())).toEqual(doc("leakage").tables[0].rows);
});

for (const [route, open] of [["L1", "3D"]] as const) {
  test(`3D view on ${route} saves a 4x PNG and a glTF scene`, async ({ page }) => {
    await page.goto(`/#/${route}`);
    if (open) await page.getByRole("button", { name: open, exact: true }).click();
    // The bar shows before the first frame, whose shader compile blocks the page for seconds on SwiftShader; wait for it.
    await expect(page.locator(".scene3d")).toHaveAttribute("data-ready", "true", { timeout: 30_000 });
    const bar = page.locator(".export3d");
    const canvas = await page.locator(".scene3d canvas").first().evaluate(c => (c as HTMLCanvasElement).clientWidth);
    // The 4x render holds the page for about 1 s on a laptop and 9 s on CI, so don't wait on the page after the click
    // (Playwright's post-click checks would run into its 10 s action timeout); the download wait covers the render.
    let wait = page.waitForEvent("download", { timeout: 30_000 });
    await bar.locator('[data-action="png3d"]').click({ noWaitAfter: true });
    const [w] = pngSize(readFileSync((await (await wait).path())!));
    expect(w).toBe(4 * canvas);
    wait = page.waitForEvent("download");
    await bar.locator('[data-action="gltf"]').click();
    const glb = readFileSync((await (await wait).path())!);
    expect(glb.subarray(0, 4).toString()).toBe("glTF");
    expect(glb.length).toBeGreaterThan(10_000);
  });
}

/* Inside a claude.ai artifact the page may not download by itself: saves go through the viewer's `downloads` capability.
   A fake host stands in for the viewer (records each save; `decline` makes the viewer say no). */
const fakeHost = (decline: boolean) => {
  const saved: { filename: string; text: string }[] = [];
  (window as unknown as Record<string, unknown>).__saved = saved;
  (window as unknown as Record<string, unknown>).claude = { use: async (name: string) => name !== "downloads" ? null : {
    save: async ({ filename, data }: { filename: string; data: Blob | string }) => {
      if (decline) throw { code: "declined", message: "no" };
      saved.push({ filename, text: typeof data === "string" ? data : await data.text() });
      return { status: "saved" };
    } } };
};

test("inside an artifact, an export goes through the viewer's downloads capability", async ({ page }) => {
  await page.addInitScript(fakeHost, false);
  await page.reload();                                  // beforeEach opened the page already; the fake host needs a new document
  await expect(page.locator(".figcard[data-rendered=true]")).toHaveCount(2, { timeout: 30_000 });
  await choose(page, "logical_error", "CSV");
  const card = page.locator('[data-figure="logical_error"]');
  await expect(card.locator("header .note")).toHaveText("Saved");
  const saved = await page.evaluate(() => (window as unknown as { __saved: { filename: string; text: string }[] }).__saved);
  expect(saved.map(s => s.filename)).toEqual(["leakage_points.csv"]);
  expect(saved[0].text).toContain(`# script: ${doc("leakage").provenance.script}`);
});

test("inside an artifact, a declined save says so, and the 3D views offer no glTF", async ({ page }) => {
  await page.addInitScript(fakeHost, true);
  await page.reload();                                  // beforeEach opened the page already; the fake host needs a new document
  await expect(page.locator(".figcard[data-rendered=true]")).toHaveCount(2, { timeout: 30_000 });
  await choose(page, "logical_error", "CSV");
  await expect(page.locator('[data-figure="logical_error"] header .note')).toHaveText("Not saved");
  await page.goto("/#/L1");
  await expect(page.locator('[data-action="png3d"]').first()).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('[data-action="gltf"]')).toHaveCount(await page.locator('[data-action="png3d"]').count());
  await expect(page.locator('[data-action="gltf"]').first()).toBeHidden();
});
