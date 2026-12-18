// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Every route and every result opens without an error, and every figure of every result draws. */
import { expect, test } from "@playwright/test";
import { collectErrors, doc, index } from "./helpers";

const LAYERS = ["home", "L1", "L2", "L3", "L4", "L5", "B", "R", "O", "C"];

for (const layer of LAYERS) {
  test(`route ${layer} opens`, async ({ page }) => {
    const errors = collectErrors(page);
    await page.goto(`/#/${layer}`);
    await expect(page.locator("main h2").first()).toBeVisible();
    await expect(page.locator("main")).not.toContainText("Could not load");
    expect(errors).toEqual([]);
  });
}

for (const r of index()) {
  test(`result ${r.id}: every figure draws`, async ({ page }) => {
    const errors = collectErrors(page);
    await page.goto(`/#/R?result=${r.id}`);
    await expect(page.locator("main h2")).toBeVisible();
    await expect(page.locator(".figcard[data-rendered=true]")).toHaveCount(r.figures.length, { timeout: 30_000 });
    for (const f of r.figures) await expect(page.locator(`[data-figure="${f}"] svg.marks`)).toBeVisible();
    await expect(page.locator(".tables details")).toHaveCount(r.tables.length);
    expect(errors).toEqual([]);
  });
}

test("the catalogue filters by search and topic, and opens a result", async ({ page }) => {
  await page.goto("/#/R");
  await expect(page.locator(".result-entry")).toHaveCount(index().length);
  await page.locator("sl-input").locator("input").fill("rydberg manifold");
  await expect(page.locator(".result-entry")).toHaveCount(1);
  await page.locator(".result-entry").click();
  await expect(page).toHaveURL(/#\/R\?result=leakage_rydberg_carry$/);
  await page.getByText("← All results").click();
  await expect(page.locator(".result-entry")).toHaveCount(index().length);
});

test("a figure in the URL is outlined and the theme redraws the charts", async ({ page }) => {
  await page.goto("/#/R?result=leakage_spike&figure=q3_gaps");
  await expect(page.locator('[data-figure="q3_gaps"]')).toHaveClass(/sel/);
  await expect(page.locator(".figcard[data-rendered=true]")).toHaveCount(6, { timeout: 30_000 });
  await page.getByRole("button", { name: /theme/ }).click();         // headless starts light
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator("html")).toHaveClass(/sl-theme-dark/);
  await expect(page.locator('[data-figure="q3_gaps"] svg.marks')).toBeVisible();
});

/* The layer pages draw their charts as figure cards from the layer's result document (scripts/layer_figures.py). */
for (const [layer, min] of [["L2", 3], ["L5", 1], ["B", 3]] as const) {
  test(`layer ${layer} draws its figure cards`, async ({ page }) => {
    const errors = collectErrors(page);
    await page.goto(`/#/${layer}`);
    await expect(page.locator(".figcard[data-rendered=true]").nth(min - 1)).toBeVisible({ timeout: 30_000 });
    expect(errors).toEqual([]);
  });
}

test("L5's filters are Vega inputs that redraw the chart", async ({ page }) => {
  await page.goto("/#/L5?code=css_4_2_2");
  const card = page.locator('[data-figure="measured_css_4_2_2"]');
  await expect(card.locator("svg.marks")).toBeVisible({ timeout: 30_000 });
  const before = await card.locator(".mark-symbol path").count();
  await card.locator('select[name="loss"]').selectOption({ label: "with atom loss" });
  await expect.poll(async () => card.locator(".mark-symbol path").count()).not.toBe(before);
});

test("an agent's job (view_load) shows its result document as figure cards", async ({ page }) => {
  const d = doc("leakage");                       // stands in for oraql.lab.jobs.result_document of a finished job
  const rows = d.tables[0].rows.slice(0, 2);
  await page.route("**/api/job/test-job", r => r.fulfill({ contentType: "application/json", body: JSON.stringify({
    job_id: "test-job", state: "done", rows, model_notes: ["a model note"], doc: { ...d, id: "job:test-job" } }) }));
  const errors = collectErrors(page);
  await page.goto("/#/L5?job=test-job");
  await expect(page.getByText("Experiment test-job")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('.figcard[data-figure="logical_error"][data-rendered=true]')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("a model note")).toBeVisible();
  expect(errors).toEqual([]);
});

test("the operation checks switch profile and open a case at four levels", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("/#/O?profile=cs133_radnaev2024&check=cz_per_atom");
  await expect(page.locator('[data-check="cz_per_atom"] h3')).toBeVisible();
  for (const level of ["1. Inputs", "2. Simulation", "3. Channel", "4. Sampling"]) await expect(page.locator('[data-check="cz_per_atom"]')).toContainText(level);
  await expect(page.locator('[data-check="cz_per_atom"]')).toContainText("pair q,k");
  await page.locator('sl-button[data-profile="rb87_evered2023"]').click();
  await expect(page).toHaveURL(/#\/O\?check=cz_per_atom$/);
  await page.goto("/#/C?check=css_4_2_2_r1");
  await expect(page.locator('[data-check="css_4_2_2_r1"]')).toContainText("Ledger");
  expect(errors).toEqual([]);
});
