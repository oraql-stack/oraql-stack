// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import type { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { download, inArtifact } from "../shell/result";
import { h } from "../shell/ui";

/* Small three.js helpers shared by the 3D views (array, hardware); loaded only with them. */
export function glowTexture(): THREE.Texture {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d")!, grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)"); grad.addColorStop(0.3, "rgba(255,255,255,.35)"); grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
export function labelSprite(text: string, color: string, scale = 1): THREE.Sprite {
  const c = document.createElement("canvas"); c.width = 416; c.height = 48;
  const g = c.getContext("2d")!; g.font = "600 24px system-ui, sans-serif"; g.fillStyle = color; g.fillText(text, 4, 32);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  sp.scale.set(39 * scale, 4.5 * scale, 1); sp.center.set(0, 0.5);
  return sp;
}
export { reduceMotion, webglAvailable } from "./webgl";

/** Marks a 3D view ready (`data-ready="true"`) once it has drawn its first frame. That frame compiles the shaders, which on
    software GL (SwiftShader, as in the browser tests) blocks the page for seconds after the view appears. */
export function markReady(el: HTMLElement): void {
  if (!el.dataset.ready) el.dataset.ready = "true";
}

/** Buttons over a 3D view that save it for a paper: a PNG at four times the screen resolution, and the scene as glTF
    (.glb, for Blender and other 3D tools). The PNG is drawn by `draw` (default the composer: glow and background as on
    screen). */
export function exportBar(name: string, renderer: THREE.WebGLRenderer, composer: EffectComposer, scene: THREE.Scene,
                          draw: () => void = () => composer.render()): HTMLElement {
  const status = h("span", { class: "note", "aria-live": "polite" });
  const png = h("button", { class: "btn", "data-action": "png3d", title: "save this view as a PNG at 4x resolution" }, "PNG ×4");
  const glb = h("button", { class: "btn", "data-action": "gltf", title: "save the 3D scene as glTF (.glb)" }, "glTF");
  png.addEventListener("click", async () => {
    // The 4x render blocks the page (about a second on a laptop GPU, many on software GL), so finish the click and show the
    // status first, and encode the PNG off the main thread (toBlob copies the canvas when called, before the restore).
    status.textContent = "Rendering…"; png.disabled = glb.disabled = true;
    await new Promise(r => requestAnimationFrame(() => setTimeout(r)));
    try {
      const pr = renderer.getPixelRatio();
      let blob: Promise<Blob | null>;
      try {
        renderer.setPixelRatio(4); composer.setPixelRatio(4); draw();
        blob = new Promise(r => renderer.domElement.toBlob(r, "image/png"));
      } finally { renderer.setPixelRatio(pr); composer.setPixelRatio(pr); draw(); }   // a failed export leaves the view as it was
      const b = await blob; if (!b) throw new Error("the canvas gave no image");
      status.textContent = await download(`${name}.png`, b);
    } catch (e) { status.textContent = `Failed: ${(e as Error).message}`; }
    finally { png.disabled = glb.disabled = false; }
  });
  glb.addEventListener("click", async () => {
    status.textContent = "…";
    try {
      const out = await new GLTFExporter().parseAsync(scene, { binary: true, onlyVisible: true });
      status.textContent = await download(`${name}.glb`, new Blob([out as ArrayBuffer], { type: "model/gltf-binary" }));
    } catch (e) { status.textContent = `Failed: ${(e as Error).message}`; }
  });
  if (inArtifact()) glb.hidden = true;        // a claude.ai artifact cannot save glTF files
  return h("div", { class: "export3d" }, status, png, glb);
}
