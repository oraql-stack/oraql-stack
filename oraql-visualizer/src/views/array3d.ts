// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import type { Store, ViewState } from "../shell/store";
import { h } from "../shell/ui";
import { exportBar, glowTexture, labelSprite, markReady, reduceMotion } from "./three-util";
export { webglAvailable } from "./webgl";
import type { ArrayData } from "./array";

/* The atom array in 3D, 1 scene unit = 1 µm: x along the row, -z = the zone axis (y in the data), up = tweezer light.
   Each atom sits in its tweezer (a faint beam from above); zones are translucent slabs; the selected atom gets a pulsing ring
   and the blockade sphere. Shape (sphere / cube / octahedron) and colour both say the atom's kind. Orbit with the mouse,
   click an atom to select it everywhere. The loop runs only while the element is in the page. */

export interface Pair { a: string; b: string }
/** `pairs` says which atoms are being entangled in the current state (from the schedule); without it, atoms within the blockade radius of each other. */
export function arrayView3D(d: ArrayData, store: Store, pairs?: (s: ViewState) => Pair[]): { el: HTMLElement; update: (s: ViewState) => void; setGlow: (on: boolean) => void } {
  const el = h("div", { class: "scene3d" });
  const tip = h("div", { class: "tip3d", hidden: "" });
  const canvasHost = h("div", { style: "position:relative;height:440px;touch-action:none", role: "img", "aria-label": "3D view of the atom array; use the 2D view for keyboard selection" });
  canvasHost.append(tip); el.append(canvasHost);

  const scene = new THREE.Scene();
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setClearColor(0x0a0f1f, 1);          // a dark lab scene in both themes, so the glow reads
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  canvasHost.prepend(renderer.domElement);
  renderer.domElement.style.cssText = "width:100%;height:100%;display:block;border-radius:8px";

  const all = d.frames.flatMap(f => Object.values(f.pos));
  const cx = (Math.min(...all.map(p => p[0])) + Math.max(...all.map(p => p[0]))) / 2;
  const camera = new THREE.PerspectiveCamera(40, 1, 1, 1000);
  camera.position.set(cx + 10, 85, 115); camera.lookAt(cx, 0, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(cx, 0, 0); controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.49; controls.minDistance = 30; controls.maxDistance = 300;

  const ink = "#dfe6f5", muted = "#6b7690", rule = "#2a3350", accent = "#56b4e9", sel = "#ff8a3d";
  const kindColor: Record<string, string> = { data: "#3aa0e0", ancilla: "#ff8a3d", verifier: "#2fd4a0" };
  scene.add(new THREE.AmbientLight(0xffffff, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(40, 90, 60); scene.add(key);

  // floor grid and zones
  const grid = new THREE.GridHelper(220, 44, new THREE.Color(muted), new THREE.Color(rule));
  grid.position.set(cx, -1.5, 0); (grid.material as THREE.Material).transparent = true; (grid.material as THREE.Material).opacity = 0.5; scene.add(grid);
  const xs = all.map(p => p[0]), w = Math.max(...xs) - Math.min(...xs) + 40;
  const zoneColors = ["#56b4e9", "#009e73", "#e69f00", "#cc79a7"];
  Object.entries(d.zones_y_um).forEach(([name, y], i) => {
    const slab = new THREE.Mesh(new THREE.BoxGeometry(w, 0.4, 9), new THREE.MeshBasicMaterial({ color: zoneColors[i % 4], transparent: true, opacity: 0.16, depthWrite: false }));
    slab.position.set(cx, -1, -y); scene.add(slab);
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(slab.geometry), new THREE.LineBasicMaterial({ color: zoneColors[i % 4], transparent: true, opacity: 0.6 }));
    edge.position.copy(slab.position); scene.add(edge);
    const lab = labelSprite(`${name}  y=${y} µm`, ink); lab.position.set(cx - w / 2 + 16, 3.5, -y - 6.5); scene.add(lab);
  });

  // atoms: shape + colour by kind, in a tweezer beam, with a glow
  const glow = glowTexture();
  const geo: Record<string, THREE.BufferGeometry> = { data: new THREE.SphereGeometry(0.85, 24, 16), ancilla: new THREE.BoxGeometry(1.4, 1.4, 1.4), verifier: new THREE.OctahedronGeometry(1.1) };
  const beamGeo = new THREE.CylinderGeometry(0.1, 0.45, 40, 12, 1, true); beamGeo.translate(0, 20, 0);
  const nodes = new Map<string, { g: THREE.Group; target: THREE.Vector3; mesh: THREE.Mesh; halo: THREE.Sprite }>();
  const pickables: THREE.Object3D[] = [];
  for (const a of d.atoms) {
    const col = new THREE.Color(kindColor[a.kind] ?? "#888"), g = new THREE.Group();
    const mesh = new THREE.Mesh(geo[a.kind] ?? geo.data, new THREE.MeshStandardMaterial({ color: col, roughness: 0.35, metalness: 0.1, emissive: col, emissiveIntensity: 0.5 }));
    mesh.userData.id = a.id; pickables.push(mesh);
    const beam = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({ color: 0xff6a5a, transparent: true, opacity: 0.1, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: col, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }));
    halo.scale.set(6, 6, 1);
    g.add(mesh, beam, halo); scene.add(g);
    nodes.set(a.id, { g, target: new THREE.Vector3(), mesh, halo });
  }

  // selection: pulsing ring and blockade sphere
  const ring = new THREE.Mesh(new THREE.TorusGeometry(2.4, 0.15, 10, 48), new THREE.MeshBasicMaterial({ color: sel })); ring.rotation.x = Math.PI / 2; ring.visible = false; scene.add(ring);
  const blockade = new THREE.Mesh(new THREE.SphereGeometry(d.blockade_radius_um, 32, 16), new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0.08, depthWrite: false }));
  blockade.visible = false; scene.add(blockade);
  const blockadeWire = new THREE.LineSegments(new THREE.WireframeGeometry(new THREE.SphereGeometry(d.blockade_radius_um, 16, 8)), new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.18 }));
  blockadeWire.visible = false; scene.add(blockadeWire);

  const toScene = (p: [number, number]) => new THREE.Vector3(p[0], 0, -p[1]);
  let state: ViewState = store.state;
  let active: Pair[] = [];
  const place = (snap: boolean) => {
    const f = d.frames[Math.min(state.frame, d.frames.length - 1)];
    for (const [id, n] of nodes) { const p = f.pos[id]; if (p) { n.target.copy(toScene(p)); if (snap) n.g.position.copy(n.target); } }
  };
  place(true);

  // entangling pairs: a glowing link between the two atoms, pulsing; atoms in a pair get a bigger halo
  const linkGeo = new THREE.CylinderGeometry(0.18, 0.18, 1, 10, 1, true);
  const links: THREE.Mesh[] = [];
  const linkMat = (c: string) => new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false });
  for (let i = 0; i < 8; i++) { const m = new THREE.Mesh(linkGeo, linkMat("#ffd23f")); m.visible = false; scene.add(m); links.push(m); }
  const geometricPairs = (): Pair[] => {
    const ids = [...nodes.keys()], out: Pair[] = [];
    for (let i = 0; i < ids.length; i++) for (let j = i + 1; j < ids.length; j++)
      if (nodes.get(ids[i])!.target.distanceTo(nodes.get(ids[j])!.target) < d.blockade_radius_um) out.push({ a: ids[i], b: ids[j] });
    return out;
  };
  const refreshPairs = () => { active = pairs ? pairs(state) : geometricPairs(); };
  refreshPairs();                                    // after geometricPairs: L1 passes no pairs and uses it at once
  const up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3();

  // glow: bloom on a dark scene (toggle with setGlow)
  const composer = new EffectComposer(renderer);
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.55, 0.6, 0.5);
  composer.addPass(new RenderPass(scene, camera)); composer.addPass(bloom); composer.addPass(new OutputPass());
  let glowOn = true;
  canvasHost.append(exportBar("array_3d", renderer, composer, scene, () => glowOn ? composer.render() : renderer.render(scene, camera)));

  // picking: click without dragging selects; hover shows the label
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const hit = (ev: PointerEvent) => {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects(pickables, false)[0]?.object.userData.id as string | undefined;
  };
  let down: [number, number] | null = null;
  renderer.domElement.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) { down = null; return; }
    down = null;
    const id = hit(e);
    store.set({ atom: id === undefined || id === store.state.atom ? null : id });
  });
  const byId = new Map(d.atoms.map(a => [a.id, a]));
  renderer.domElement.addEventListener("pointermove", e => {
    const id = hit(e), a = id !== undefined ? byId.get(id) : undefined;
    renderer.domElement.style.cursor = a ? "pointer" : "grab";
    tip.hidden = !a;
    if (a) { tip.textContent = `${a.label} – ${a.kind}`; const r = canvasHost.getBoundingClientRect(); tip.style.left = `${e.clientX - r.left + 12}px`; tip.style.top = `${e.clientY - r.top + 12}px`; }
  });
  renderer.domElement.addEventListener("pointerleave", () => { tip.hidden = true; });

  const resize = () => {
    const { clientWidth: w2, clientHeight: h2 } = canvasHost;
    if (!w2 || !h2) return;
    renderer.setSize(w2, h2, false); composer.setSize(w2, h2); camera.aspect = w2 / h2; camera.updateProjectionMatrix();
  };
  const ro = new ResizeObserver(resize); ro.observe(canvasHost); resize();

  const clock = new THREE.Clock();
    let seen = false;
  const frame = () => {
    if (el.isConnected) seen = true;
    else if (seen) { ro.disconnect(); renderer.dispose(); return; }   // the page switched layer: stop
    else { requestAnimationFrame(frame); return; }                    // not attached yet
    requestAnimationFrame(frame);
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime, k = reduceMotion() ? 1 : 1 - Math.exp(-dt * 7);
    const inPair = new Set(active.flatMap(p => [p.a, p.b]));
    for (const [id, n] of nodes) {
      n.g.position.lerp(n.target, k);
      const hs = inPair.has(id) ? 11 + (reduceMotion() ? 0 : 2 * Math.sin(t * 6)) : 6; n.halo.scale.set(hs, hs, 1);
      if (!reduceMotion()) n.mesh.position.y = Math.sin(t * 2 + n.target.x) * 0.15;   // atoms shimmer in their traps
    }
    const sel = state.atom !== null ? nodes.get(state.atom) : undefined;
    ring.visible = blockade.visible = blockadeWire.visible = !!sel;
    if (sel) {
      ring.position.copy(sel.g.position); blockade.position.copy(sel.g.position); blockadeWire.position.copy(sel.g.position);
      const s = reduceMotion() ? 1 : 1 + 0.12 * Math.sin(t * 4); ring.scale.set(s, s, s);
    }
    links.forEach((m, i) => {
      const p = active[i], a = p && nodes.get(p.a), b = p && nodes.get(p.b);
      m.visible = !!(a && b);
      if (!a || !b) return;
      dir.subVectors(b.g.position, a.g.position); const len = dir.length();
      m.position.copy(a.g.position).addScaledVector(dir, 0.5); m.scale.set(1, Math.max(len, 0.01), 1);
      m.quaternion.setFromUnitVectors(up, dir.normalize());
      (m.material as THREE.MeshBasicMaterial).opacity = reduceMotion() ? 0.9 : 0.6 + 0.35 * Math.sin(t * 6);
    });
    controls.update();
    if (glowOn) composer.render(); else renderer.render(scene, camera);
    markReady(el);
  };
  frame();
  return { el, update: s => { state = s; place(false); refreshPairs(); }, setGlow: on => { glowOn = on; } };
}
