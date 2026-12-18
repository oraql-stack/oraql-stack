// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Checks the views make before loading three.js (kept apart so a page without 3D does not load it). */
export function webglAvailable(): boolean {
  try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; }
}
export const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
