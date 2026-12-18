// SPDX-FileCopyrightText: 2026 Jacob M. Taylor
// SPDX-License-Identifier: Apache-2.0
/* Shared by the memory inspector pages: helpers, charts, tab navigation and the generic L4, L3 and L2 panels. */
const D = JSON.parse(document.getElementById("data").textContent);
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); e.innerHTML = html; return e; };
const fmt = (x, d = 2) => x == null || Number.isNaN(x) ? "–" : (Math.abs(x) > 0 && (Math.abs(x) < 1e-2 || Math.abs(x) >= 1e4) ? x.toExponential(d) : (+x).toFixed(Math.max(d, 0)));
const pct = x => (100 * x).toFixed(1) + "%";
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const tip = $("#tip");
function showTip(ev, text) { tip.textContent = text; tip.style.display = "block"; const x = Math.min(ev.clientX + 14, innerWidth - 380); tip.style.left = x + "px"; tip.style.top = (ev.clientY + 14) + "px"; }
function hideTip() { tip.style.display = "none"; }

/* ------------------------------------------------------------ charts */
function chart({ series, xlabel, ylabel, logx = false, logy = false, w = 520, h = 300, xticks, yfmt = v => fmt(v, 1) }) {
  series = series.filter(se => se.pts.length);
  const m = { l: 62, r: 14, t: 12, b: 42 };
  const pts = series.flatMap(s => s.pts).filter(p => !logy || p[1] > 0);
  if (!pts.length) return el("p", { class: "note" }, "No data.");
  const xs = pts.map(p => p[0]), ys = pts.flatMap(p => [p[1] - (p[2] || 0), p[1] + (p[2] || 0)]).filter(v => !logy || v > 0);
  const tx = v => logx ? Math.log10(v) : v, ty = v => logy ? Math.log10(v) : v;
  let x0 = tx(Math.min(...xs)), x1 = tx(Math.max(...xs)); const xp = (x1 - x0) * 0.06 || 0.5; x0 -= xp; x1 += xp;
  let y0 = ty(Math.min(...ys)), y1 = ty(Math.max(...ys));
  if (logy) { y0 = Math.floor(y0); y1 = Math.ceil(y1); } else { y0 = Math.min(0, y0); y1 = y1 * 1.12 || 1; }
  const X = v => m.l + (tx(v) - x0) / (x1 - x0) * (w - m.l - m.r), Y = v => h - m.b - (ty(v) - y0) / (y1 - y0) * (h - m.t - m.b);
  let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${ylabel} against ${xlabel}">`;
  const yt = logy ? Array.from({ length: y1 - y0 + 1 }, (_, i) => 10 ** (y0 + i)) : Array.from({ length: 5 }, (_, i) => y0 + (y1 - y0) * i / 4);
  for (const v of yt) s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css("--rule")}" stroke-width="1"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${logy ? "1e" + Math.round(Math.log10(v)) : yfmt(v)}</text>`;
  for (const v of (xticks || [...new Set(xs)])) s += `<text x="${X(v)}" y="${h - m.b + 18}" text-anchor="middle">${v}</text>`;
  s += `<line x1="${m.l}" x2="${w - m.r}" y1="${h - m.b}" y2="${h - m.b}" stroke="${css("--muted")}" stroke-width="1"/>`;
  s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 6}" text-anchor="middle" class="lbl">${xlabel}</text><text transform="translate(14 ${(m.t + h - m.b) / 2}) rotate(-90)" text-anchor="middle" class="lbl">${ylabel}</text>`;
  for (const se of series) {
    const p = se.pts.filter(q => !logy || q[1] > 0);
    if (!p.length) continue;
    s += `<polyline fill="none" stroke="${se.color}" stroke-width="2" ${se.dash ? 'stroke-dasharray="5 4"' : ""} points="${p.map(q => X(q[0]) + "," + Y(q[1])).join(" ")}"/>`;
    for (const q of p) {
      if (q[2]) s += `<line x1="${X(q[0])}" x2="${X(q[0])}" y1="${Y(Math.max(q[1] - q[2], logy ? q[1] / 10 : q[1] - q[2]))}" y2="${Y(q[1] + q[2])}" stroke="${se.color}" stroke-width="1.2"/>`;
      s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="3.6" fill="${se.color}" stroke="${css("--panel")}" stroke-width="1.5"/>`;
    }
  }
  s += "</svg>";
  const box = el("div");
  box.appendChild(el("div", { class: "scroll" }, s));
  box.appendChild(el("div", { class: "legend" }, series.map(se => `<span><i style="background:${se.color}"></i>${se.name}</span>`).join("")));
  return box;
}


/* ------------------------------------------------------------ tabs: LAYERS = [[id, name, caption], ...] */
function initTabs(LAYERS, arrows = ["L5", "L4", "L3"]) {
  const panels = $("#panels"), nav = $("#nav");
  LAYERS.forEach(([id, nm, ct], i) => {
    const b = el("button", { role: "tab", id: "tab-" + id, "aria-selected": i === 0 ? "true" : "false", "aria-controls": "p-" + id }, `<span class="id">${id}</span><span class="nm">${nm}</span><span class="ct">${ct}</span>`);
    b.addEventListener("click", () => select(id));
    nav.appendChild(b);
    if (i < LAYERS.length - 1) nav.appendChild(el("div", { class: "arrow", "aria-hidden": "true" }, arrows.includes(id) ? "↓ contract" : ""));
    panels.appendChild(el("section", { class: "layer" + (i === 0 ? " on" : ""), id: "p-" + id, role: "tabpanel", "aria-labelledby": "tab-" + id }));
  });
  window.select = function (id) {
    for (const [lid] of LAYERS) {
      $("#tab-" + lid).setAttribute("aria-selected", lid === id ? "true" : "false");
      $("#p-" + lid).classList.toggle("on", lid === id);
    }
    try { localStorage.setItem(document.title + "-tab", id); } catch (e) {}
  };
}
function finishTabs(LAYERS) {
  for (const a of document.querySelectorAll(".jump a[data-tab]")) a.addEventListener("click", ev => {
    ev.preventDefault(); select(a.dataset.tab); $("#panels").scrollIntoView({ block: "start" });
  });
  const h = location.hash.slice(1);
  if (h && LAYERS.some(l => l[0] === h)) select(h);
  else try { const t = localStorage.getItem(document.title + "-tab"); if (t && LAYERS.some(l => l[0] === t)) select(t); } catch (e) {}
}

/* ------------------------------------------------------------ PPVM against Stim, one dot per comparison */
function zDots(ck, label = c => `${c.experiment} r=${c.rounds} ${c.basis} ${c.quantity}`, bound = 3) {
  const W = 560, H = 40 + ck.length * 9, m = { l: 20, r: 20 };
  const X = z => m.l + (z + 4) / 8 * (W - m.l - m.r);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="PPVM minus Stim, in standard errors">`;
  s += `<rect x="${X(-bound)}" y="0" width="${X(bound) - X(-bound)}" height="${H - 24}" fill="${css("--accent-soft")}"/>`;
  for (const z of [-4, -3, -2, -1, 0, 1, 2, 3, 4]) s += `<line x1="${X(z)}" x2="${X(z)}" y1="0" y2="${H - 24}" stroke="${css("--rule")}"/><text x="${X(z)}" y="${H - 8}" text-anchor="middle">${z}</text>`;
  ck.forEach((c, i) => { s += `<circle cx="${X(Math.max(-4, Math.min(4, c.z)))}" cy="${8 + i * 9}" r="3.2" fill="${c.passed ? (/accept/.test(c.quantity) ? css("--move") : css("--accent")) : css("--bad")}"><title>${label(c)}: z=${c.z.toFixed(2)}</title></circle>`; });
  return s + "</svg>";
}

/* ------------------------------------------------------------ L4: Stim circuit, rewrite rules */
function panelL4(p, D, o) {
  const doc = D.program_document, cl = D.circuit_lowering;
  p.appendChild(el("div", { class: "lede" }, `<h2>Circuit layer</h2><p>Stim is the circuit format. L5 builds a <code>stim.Circuit</code>, and L4 wraps it as a <code>ProgramDocument</code> in dialect <code>stim</code>, one statement per instruction, with a parse round trip. The L3 compiler applies the rewrite rules and records them per statement in <code>CircuitLowering</code>.</p>`));
  const t = el("div", { class: "card" }, `<h3>Timeline, ${o.timelineCaption}</h3>`);
  t.appendChild(el("div", { class: "stimfig" }, D.timeline_svg));
  p.appendChild(t);
  const count = {};
  cl.lowered.forEach(lo => { if (lo.native_ops.length) { count[lo.rule] = count[lo.rule] || { n: 0, ops: 0 }; count[lo.rule].n++; count[lo.rule].ops += lo.native_ops.length; } });
  const g = el("div", { class: "grid2" });
  g.appendChild(el("div", { class: "card" }, `<h3>Rewrite rules used (${o.docCaption})</h3><table><tr><th>Rule</th><th class="num">Statements</th><th class="num">Native ops</th></tr>${Object.entries(count).sort((a, b) => b[1].ops - a[1].ops).map(([k, v]) => `<tr><td class="mono">${k}</td><td class="num">${v.n}</td><td class="num">${v.ops}</td></tr>`).join("")}</table><p class="note">Every rule is exact, up to global phase. The rules are checked as matrices in <code>check_transpile_rules</code> and on random circuits in <code>check_random_circuits</code>. Moves and idles are inserted by the scheduler and carry <code>source_op = -1</code>.</p>`));
  const rows = doc.statements.map((st, i) => [i, st, cl.lowered.find(lo => lo.circuit_op === i)]).filter(([, st]) => st.kind !== "tick").slice(0, 60);
  g.appendChild(el("div", { class: "card" }, `<h3>Statement to native ops (first 60)</h3><div class="scroll" style="max-height:420px"><table><tr><th>#</th><th>Statement</th><th>Rule</th><th class="num">Ops</th></tr>${rows.map(([i, st, lo]) => `<tr><td class="mono">${i}</td><td class="mono">${st.name} ${st.targets.join(" ")}</td><td class="mono">${lo ? lo.rule : ""}</td><td class="num">${lo ? lo.native_ops.length : ""}</td></tr>`).join("")}</table></div>`));
  p.appendChild(g);
  p.appendChild(el("div", { class: "card" }, `<h3>ProgramDocument text (${o.docCaption})</h3><pre class="stim">${doc.text.replace(/</g, "&lt;")}</pre>`));
}

/* ------------------------------------------------------------ L3: zone map, schedule, time budget */
/* D.atoms = [{id, label, kind}] with kind data | ancilla | verifier; D.zones = {name: y_um} */
function panelL3(p, D, o) {
  const prog = D.native_program, posn = D.positions, cal = D.calibration, atoms = D.atoms;
  const label = Object.fromEntries(atoms.map(a => [a.id, a.label])), kind = Object.fromEntries(atoms.map(a => [a.id, a.kind]));
  p.appendChild(el("div", { class: "lede" }, `<h2>Native layer</h2><p>${o.lede} During each Rydberg pulse, only the paired atoms are inside the zone, partners sit ${fmt(D.spacing_um, 0)} µm apart, and every other atom is at least r<sub>min</sub> = ${fmt(D.r_min_um, 2)} µm away. Moves of one pass obey the AOD rules (order kept, rows and columns move together).</p>`));
  const zc = el("div", { class: "card" }, "<h3>Zone map</h3>");
  const W = 600, H = 300;
  const xs = posn.flatMap(s => Object.values(s.pos).map(v => v[0]));
  const xmin = Math.min(...xs) - 10, xmax = Math.max(...xs) + 10, ymin = -50, ymax = 50;
  const PX = x => 60 + (x - xmin) / (xmax - xmin) * (W - 80), PY = y => 16 + (ymax - y) / (ymax - ymin) * (H - 40);
  const colorOf = a => kind[a] === "data" ? css("--ink") : kind[a] === "verifier" ? css("--reset") : css("--move");
  const svgWrap = el("div", { class: "scroll" });
  const slider = el("input", { type: "range", min: "0", max: String(posn.length - 1), value: "0", id: "step-" + p.id, "aria-label": "Move step" });
  const lab = el("div", { class: "mono note" });
  const small = atoms.length > 12;
  function draw(k) {
    const s = posn[k];
    let g = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Atom positions at ${s.label}">`;
    for (const [z, y] of Object.entries(D.zones)) {
      g += `<rect x="40" y="${PY(y + 5)}" width="${W - 50}" height="${PY(y - 5) - PY(y + 5)}" fill="${z.startsWith("E") ? css("--accent-soft") : "transparent"}" stroke="${css("--rule")}" rx="4"/><text x="34" y="${PY(y) + 4}" text-anchor="end" class="lbl">${z}</text>`;
    }
    for (const [a, [x, y]] of Object.entries(s.pos)) {
      g += `<circle cx="${PX(x)}" cy="${PY(y)}" r="${small ? 3.5 : (kind[a] === "data" ? 6 : 5)}" fill="${colorOf(a)}"><title>${label[a]}</title></circle>` + (small ? "" : `<text x="${PX(x)}" y="${PY(y) - 9}" text-anchor="middle">${label[a]}</text>`);
    }
    g += `<text x="${W - 10}" y="${H - 6}" text-anchor="end">x, y in µm; E-zone bands ±5 µm${small ? "; hover an atom for its name" : ""}</text></svg>`;
    svgWrap.innerHTML = g;
    lab.textContent = `step ${k} of ${posn.length - 1} · ${s.label}`;
  }
  slider.addEventListener("input", () => draw(+slider.value));
  zc.append(svgWrap, slider, lab);
  zc.appendChild(el("div", { class: "legend" }, `<span><i style="background:var(--ink)"></i>data</span><span><i style="background:var(--move)"></i>ancilla</span>` + (atoms.some(a => a.kind === "verifier") ? `<span><i style="background:var(--reset)"></i>verifier</span>` : "")));
  draw(0);
  p.appendChild(zc);

  const gc = el("div", { class: "card" }, `<h3>Schedule, ${o.scheduleCaption}</h3><p class="note">${prog.ops.length} native ops over ${fmt(prog.total_duration_us / 1000, 2)} ms. Hover a bar for its timing and attached noise channels. CZ pulses last ${fmt(D.cz_us, 3)} µs and are drawn at a minimum width.</p>`);
  const color = n => ({ cz: css("--accent"), move: css("--move"), measure: css("--measure"), reset: css("--reset"), idle: css("--idle") })[n] || css("--raman");
  const n = atoms.length, rowH = n > 12 ? 13 : 22, GW = 1100, GH = n * rowH + 40, T = prog.total_duration_us;
  const step = Math.max(1, Math.ceil(T / 1000 / 12));
  let g = `<svg viewBox="0 0 ${GW} ${GH}" width="${GW}" role="img" aria-label="Gantt chart of native ops">`;
  const gx = t => 40 + t / T * (GW - 50);
  for (let ms = 0; ms <= T / 1000; ms += step) g += `<line x1="${gx(ms * 1000)}" x2="${gx(ms * 1000)}" y1="0" y2="${n * rowH}" stroke="${css("--rule")}"/><text x="${gx(ms * 1000)}" y="${n * rowH + 16}" text-anchor="middle">${ms} ms</text>`;
  atoms.forEach((a, r) => { g += `<text x="34" y="${r * rowH + rowH - 5}" text-anchor="end" class="lbl" style="font-size:${n > 12 ? 9 : 11}px">${a.label}</text>`; });
  const row = Object.fromEntries(atoms.map((a, r) => [a.id, r]));
  g += prog.ops.map((op, i) => op.targets.map(a => `<rect data-i="${i}" x="${gx(op.start_us)}" y="${row[a] * rowH + 2}" width="${Math.max(2, gx(op.start_us + op.duration_us) - gx(op.start_us))}" height="${rowH - 4}" fill="${color(op.name)}" rx="1.5"/>`).join("")).join("");
  g += "</svg>";
  const gw = el("div", { class: "scroll" }, g);
  gw.addEventListener("mousemove", ev => {
    const i = ev.target.getAttribute && ev.target.getAttribute("data-i");
    if (i == null) return hideTip();
    const op = prog.ops[+i];
    showTip(ev, `op ${op.op_id} ${op.name} [${op.targets.map(a => label[a]).join(",")}]${op.zone ? " zone " + op.zone : ""}\nstart ${fmt(op.start_us, 3)} µs, ${fmt(op.duration_us, 3)} µs\n` + op.noise.map(c => `${c.kind}(${c.p.map(v => fmt(v, 2)).join(", ")})`).join("\n"));
  });
  gw.addEventListener("mouseleave", hideTip);
  gc.appendChild(gw);
  gc.appendChild(el("div", { class: "legend" }, [["CZ (Rydberg)", "--accent"], ["Raman rotation", "--raman"], ["AOD move", "--move"], ["imaging", "--measure"], ["reset", "--reset"], ["idle", "--idle"]].map(([nm, c]) => `<span><i style="background:var(${c})"></i>${nm}</span>`).join("")));
  p.appendChild(gc);

  const groups = [["data", "Data atoms"], ["other", atoms.some(a => a.kind === "verifier") ? "Ancillas and verifier" : "Ancillas"]];
  const count = { data: atoms.filter(a => a.kind === "data").length, other: atoms.filter(a => a.kind !== "data").length };
  const busy = {};
  for (const op of prog.ops) for (const a of op.targets) { const k = (kind[a] === "data" ? "data" : "other") + "|" + op.name; busy[k] = (busy[k] || 0) + op.duration_us; }
  const names = ["move", "measure", "reset", "ry", "rz", "cz", "idle"];
  p.appendChild(el("div", { class: "card" }, `<h3>Where the time goes</h3><table><tr><th>Op</th>${groups.map(([, t]) => `<th class="num">${t}, µs per atom</th>`).join("")}</tr>${names.map(nm => `<tr><td class="mono">${nm}</td>${groups.map(([k]) => `<td class="num">${fmt((busy[k + "|" + nm] || 0) / count[k], 1)}</td>`).join("")}</tr>`).join("")}</table><p class="note">${o.timeNote} Idle noise is amplitude damping and dephasing, T₁ = ${fmt(cal.idle.t1_us / 1e6, 0)} s and T₂ = ${fmt(cal.idle.t2_us / 1e6, 1)} s, twirled, plus trap loss.</p>`));
}

/* ------------------------------------------------------------ L2: CalibrationRecord */
function panelL2(p, D) {
  const cal = D.calibration, prims = cal.primitives;
  p.appendChild(el("div", { class: "lede" }, `<h2>Pulse layer</h2><p>Each native primitive is simulated as a Lindblad process on a four-level atom (|0⟩, |1⟩, |r⟩, lost) and Pauli-twirled into a PPVM channel plus a loss probability. That gives the <code>CalibrationRecord</code> that L3 attaches to every op. Noise sweeps scale this record as a whole.</p>`));
  const cz = prims.find(q => q.primitive === "cz");
  const order = ["IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ"];
  const W = 560, H = 260, m = { l: 56, b: 34, t: 10 };
  const vals = cz.pauli2.p, lmin = -9, lmax = -3;
  const Y = v => H - m.b - (Math.log10(Math.max(v, 1e-9)) - lmin) / (lmax - lmin) * (H - m.b - m.t);
  const bw = (W - m.l - 10) / 15;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Two-qubit Pauli error probabilities of the CZ">`;
  for (let e = lmin; e <= lmax; e++) s += `<line x1="${m.l}" x2="${W - 10}" y1="${Y(10 ** e)}" y2="${Y(10 ** e)}" stroke="${css("--rule")}"/><text x="${m.l - 6}" y="${Y(10 ** e) + 4}" text-anchor="end">1e${e}</text>`;
  vals.forEach((v, i) => { s += `<rect x="${m.l + i * bw + 3}" y="${Y(v)}" width="${bw - 6}" height="${H - m.b - Y(v)}" fill="${css("--accent")}"><title>${order[i]} ${v.toExponential(3)}</title></rect><text x="${m.l + i * bw + bw / 2}" y="${H - m.b + 16}" text-anchor="middle">${order[i]}</text>`; });
  s += "</svg>";
  const g = el("div", { class: "grid2" });
  const c1 = el("div", { class: "card" }, `<h3>CZ, ${cal.cz_protocol}</h3>`);
  c1.appendChild(el("div", { class: "scroll" }, s));
  const corr = cz.p_loss_corr ? ` Correlated loss (used by default) p₀ ${fmt(cz.p_loss_corr[0], 2)}, p₁ ${fmt(cz.p_loss_corr[1], 2)}, p₂ ${fmt(cz.p_loss_corr[2], 2)}.` : "";
  c1.appendChild(el("p", { class: "note" }, `15-entry Pauli channel in the fixed order IX … ZZ, total ${fmt(vals.reduce((a, b) => a + b, 0), 3)}. Loss per atom ${fmt(cz.p_loss[0], 3)}.${corr} Duration ${fmt(cz.duration_us, 4)} µs. Twirl residual ${fmt(cz.twirl_residual, 3)}.`));
  g.appendChild(c1);
  g.appendChild(el("div", { class: "card" }, `<h3>Primitive channels</h3><div class="scroll"><table><tr><th>Primitive</th><th class="num">µs</th><th class="num">Pauli total</th><th class="num">Loss</th></tr>${prims.map(q => { const tot = q.pauli1 ? q.pauli1.px + q.pauli1.py + q.pauli1.pz : q.pauli2.p.reduce((a, b) => a + b, 0); return `<tr><td class="mono">${q.primitive}</td><td class="num">${fmt(q.duration_us, 3)}</td><td class="num">${fmt(tot, 2)}</td><td class="num">${fmt(q.p_loss[0], 2)}</td></tr>`; }).join("")}<tr><td class="mono">readout</td><td class="num">${fmt(cal.readout.duration_us, 0)}</td><td class="num">${fmt((cal.readout.p_flip_0to1 + cal.readout.p_flip_1to0) / 2, 2)}</td><td class="num">${fmt(cal.readout.p_loss_readout, 2)}</td></tr></table></div><p class="note">Idle: T₁ ${fmt(cal.idle.t1_us / 1e6, 0)} s, T₂ ${fmt(cal.idle.t2_us / 1e6, 1)} s, trap loss ${fmt(cal.idle.loss_rate_per_us, 1)} per µs. Each transfer adds ${fmt(D.heating_quanta, 1)} motional quanta (assumed), which dephase the atom through its trap's light shift and raise its later CZs; a reset is assumed to recool the motion (flag <code>reset_recools_motion</code>).</p>`));
  p.appendChild(g);
  p.appendChild(el("div", { class: "card" }, `<h3>What the twirl discards</h3><table><tr><th>Kind</th><th class="num">Bound</th><th>Note</th></tr>${cal.approximations.map(a => `<tr><td class="mono">${a.kind}</td><td class="num">${a.bound != null ? fmt(a.bound, 2) : ""}</td><td>${a.note}</td></tr>`).join("")}</table>`));
}

/* ---------- generic study summary (oraql.testing.analysis.summarize) */
const PR = (R, basis, variant, loss) => R.per_round.find(d => d.basis === basis && d.variant === variant && d.loss === loss);
const SL = (R, variant, metric) => R.slopes.find(d => d.variant === variant && (!metric || d.metric === metric)) || { slope: NaN, se: NaN };

/* ------------------------------------------------------------ generic page of one memory study (build_inspector data_code)
   D.study {name, decoder, variant_key, variant_names, variant_header, rounds_exp, noise_exp, z_bound, k}, D.code (CodeSpec),
   D.results (summary with reduced rows: main, hs, bare), D.check (check_memory), D.presampled, D.logical_lowering.
   T holds the page's narrative: intro, l5Lede, codeNote, decodingNote, kinds, l3Lede, l3TimeNote, timelineCaption,
   docCaption, scheduleCaption, backendLede. */
const ex1 = v => v == null || Number.isNaN(v) ? "–" : (+v).toExponential(1);
const vlabel = (S, v) => (S.variant_names.find(([k]) => k === v) || [v, v == null ? "" : String(v)])[1];

function codeDrawing(code) {
  const xs = code.coords.map(c => c[0]), ys = code.coords.map(c => c[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const span = Math.max(x1 - x0, y1 - y0) || 1, S = 220, o = 40, W = S + 2 * o;
  const X = q => o + (code.coords[q][0] - x0) / span * S, Y = q => o + (code.coords[q][1] - y0) / span * S;
  const col = { X: css("--accent"), Z: css("--move"), Y: css("--raman") }, off = { X: [-5, 0], Z: [0, 5], Y: [4, -4] };
  const supp = w => [...w].map((c, i) => c !== "I" ? i : -1).filter(i => i >= 0);
  let s = `<svg viewBox="0 0 ${W} ${W + 24}" width="100%" style="max-width:340px;display:block;margin:auto" role="img" aria-label="${code.name} layout">`;
  for (const q of supp(code.logical_z[0])) s += `<circle cx="${X(q)}" cy="${Y(q)}" r="17" fill="${css("--accent-soft")}"/>`;
  for (const q of supp(code.logical_x[0])) s += `<circle cx="${X(q)}" cy="${Y(q)}" r="14" fill="none" stroke="${css("--raman")}" stroke-dasharray="4 3"/>`;
  for (const w of code.checks) {
    const sp = supp(w);
    if (sp.length !== 2) continue;
    const L = w[sp[0]] === w[sp[1]] ? w[sp[0]] : "Y", [dx, dy] = off[L];
    s += `<line x1="${X(sp[0]) + dx}" y1="${Y(sp[0]) + dy}" x2="${X(sp[1]) + dx}" y2="${Y(sp[1]) + dy}" stroke="${col[L]}" stroke-width="4" stroke-linecap="round"/>`;
  }
  for (let q = 0; q < code.n; q++) s += `<circle cx="${X(q)}" cy="${Y(q)}" r="8" fill="${css("--ink")}"/><text x="${X(q) + 12}" y="${Y(q) - 10}">d${q}</text>`;
  s += `<text x="${o - 18}" y="${W + 16}" class="lbl">shaded: Z̄ support · dashed: X̄ support</text></svg>`;
  return s;
}

function panelL5(p, D, T) {
  const S = D.study, R = D.results, ck = D.check, code = D.code, rows = R.rows;
  const ps = R.decoder === "postselect";
  const variants = [...new Set(rows.map(r => r.variant))];
  p.appendChild(el("div", { class: "lede" }, `<h2>Logical layer</h2><p>${T.l5Lede}</p>`));
  const g = el("div", { class: "grid2" });
  const c0 = el("div", { class: "card" }, `<h3>Code: ${code.name}, [[${code.n},${code.logical_z.length},${code.distance}]]</h3>`);
  c0.appendChild(el("div", { class: "scroll" }, codeDrawing(code)));
  const weight2 = code.checks.some(w => [...w].filter(c => c !== "I").length === 2);
  if (weight2) c0.appendChild(el("div", { class: "legend" }, `<span><i style="background:var(--accent)"></i>X·X check</span><span><i style="background:var(--move)"></i>Z·Z check</span>`));
  c0.appendChild(el("div", { class: "scroll" }, `<table><tr><th>Stabilizer</th><th>Measured as</th></tr>${code.stabilizers.map((w, i) => `<tr><td class="mono">${w}</td><td class="mono">${code.stabilizer_checks[i].length === 1 && code.checks[code.stabilizer_checks[i][0]] === w ? "itself" : "product of " + code.stabilizer_checks[i].length + " checks"}</td></tr>`).join("")}<tr><td class="mono">${code.logical_z[0]}</td><td>Z̄</td></tr><tr><td class="mono">${code.logical_x[0]}</td><td>X̄</td></tr></table>`));
  if (T.codeNote) c0.appendChild(el("p", { class: "note" }, T.codeNote));
  g.appendChild(c0);
  const vh = S.variant_key ? `, ${S.variant_header.toLowerCase()} ` : "";
  g.appendChild(el("div", { class: "card" }, `<h3>Noiseless checks</h3><table><tr><th>Check</th><th>Result</th></tr>
    <tr><td>Checks commute with stabilizers and logicals; stabilizers are check products</td><td><span class="pill ok">pass</span></td></tr>
    <tr><td>Detectors deterministic (rounds 1–3, both bases)</td><td class="mono">${ck.determinism.filter(d => d.ok).length}/${ck.determinism.length}</td></tr>
    ${ck.distance.map(d => `<tr><td>Circuit distance, ${d.basis.toUpperCase()} basis${S.check_key ? vh + vlabel(S, d[S.check_key]) : ""}</td><td class="mono">${d.distance} (expected ${d.expected})</td></tr>`).join("")}
    <tr><td>Contract documents, invariants, AOD feasibility</td><td class="mono">${ck.compile.length} programs</td></tr></table>
    <p class="note">${T.decodingNote || ""} Distance: the shortest undetected logical error under uniform test noise (<code>check_memory ${S.name}</code>).</p>`));
  p.appendChild(g);
  const line = (b, v, loss, f) => rows.filter(r => r.experiment === S.rounds_exp && r.basis === b && r.variant === v && r.loss === loss && !r.keep).sort((a, c) => a.rounds - c.rounds).map(f);
  const colors = [css("--accent"), css("--raman"), css("--move"), css("--reset")];
  const g2 = el("div", { class: "grid2" });
  for (const b of ["z", "x"]) {
    const series = [];
    variants.forEach((v, i) => {
      const nm = S.variant_key ? `${S.variant_header.toLowerCase()} ${vlabel(S, v)}, ` : "";
      series.push({ name: `${nm}no loss`, color: colors[(2 * i) % 4], pts: line(b, v, false, r => [r.rounds, r.main.p, r.main.se]) });
      series.push({ name: `${nm}with loss${ps ? "" : ", erasure-aware"}`, color: colors[(2 * i + 1) % 4], pts: line(b, v, true, r => [r.rounds, r.main.p, r.main.se]) });
      if (!ps) series.push({ name: `${nm}with loss, loss-unaware`, color: colors[(2 * i + 1) % 4], dash: true, pts: line(b, v, true, r => [r.rounds, r.main.loss_unaware]).filter(q => q[1] != null) });
    });
    series.push({ name: `bare (${S.k} atom${S.k > 1 ? "s" : ""}), same duration`, color: css("--bare"), dash: true, pts: line(b, variants[0], false, r => [r.rounds, r.bare]).filter(q => q[1] != null) });
    const c = el("div", { class: "card" }, `<h3>${b === "z" ? "Z basis" : "X basis"}: logical error against rounds</h3>`);
    c.appendChild(chart({ xlabel: "rounds", ylabel: ps ? "P(logical error), accepted" : "P(logical error), decoded", logy: true, series }));
    g2.appendChild(c);
  }
  p.appendChild(g2);
  const g3 = el("div", { class: "grid2" });
  const ca = el("div", { class: "card" }, `<h3>${ps ? "Accepted fraction" : "Postselection: accepted fraction"}</h3>`);
  ca.appendChild(chart({ xlabel: "rounds", ylabel: "accepted fraction", yfmt: v => v.toFixed(2), series: variants.flatMap((v, i) => [false, true].map((loss, j) => ({
    name: `Z${S.variant_key ? ", " + vlabel(S, v) : ""}, ${loss ? "with" : "no"} loss`, color: colors[(2 * i + j) % 4], pts: line("z", v, loss, r => [r.rounds, r.main.acc]) }))) }));
  g3.appendChild(ca);
  const cs = el("div", { class: "card" }, `<h3>Noise sweep</h3>`);
  const E2 = v => rows.filter(r => r.experiment === S.noise_exp && r.variant === v && r.hs).sort((a, c) => a.noise_scale - c.noise_scale);
  const sweep = variants.flatMap((v, i) => {
    const sl = SL(R, v, ps ? "postselect" : "decoded");
    const out = [{ name: `${S.variant_key ? vlabel(S, v) + ", " : ""}${ps ? "accepted" : "decoded"}, slope ${fmt(sl.slope, 2)} ± ${fmt(sl.se, 2)}`, color: colors[(2 * i) % 4], pts: E2(v).map(r => [r.noise_scale, r.hs.p, r.hs.se]) }];
    if (!ps) { const s2 = SL(R, v, "postselect"); out.push({ name: `postselected${Number.isNaN(s2.slope) ? "" : ", slope " + fmt(s2.slope, 2)}`, color: colors[(2 * i + 1) % 4], dash: true, pts: E2(v).map(r => [r.noise_scale, r.hs.ps]) }); }
    return out;
  });
  const scales = [...new Set(rows.filter(r => r.experiment === S.noise_exp && r.hs).map(r => r.noise_scale))].sort((a, b) => a - b);
  cs.appendChild(chart({ xlabel: "noise scale (× calibrated record)", ylabel: "P(logical error)", logx: true, logy: true, xticks: scales, series: sweep }));
  cs.appendChild(el("p", { class: "note" }, "Stim high-statistics samples of the same lowered circuit (PPVM agrees on every checked row). The record is scaled as a whole. A slope of t means t faults are needed for a logical error."));
  g3.appendChild(cs);
  p.appendChild(g3);
  const ll = D.logical_lowering, kinds = T.kinds || { 0: "stabilizer", 1: "gadget (flag, verifier)", 2: "final data parity", 3: "logical check" };
  p.appendChild(el("div", { class: "card" }, `<h3>LogicalLowering, ${T.docCaption}</h3><div class="scroll" style="max-height:420px"><table><tr><th>Detector</th><th>Round</th><th>Kind</th><th>Index</th><th>Measurement records</th></tr>${ll.detectors.map(d => `<tr><td class="mono">D${d.id}</td><td class="mono">${d.coords[0]}</td><td>${kinds[d.coords[1]] || d.coords[1]}</td><td class="mono">${d.coords[2] ?? ""}</td><td class="mono">${d.meas_indices.join(" ")}</td></tr>`).join("")}${ll.observables.map(o => `<tr><td class="mono">L${o.id}</td><td></td><td>observable</td><td></td><td class="mono">${o.meas_indices.join(" ")}</td></tr>`).join("")}</table></div><p class="note">loss_policy <code>${ll.loss_policy}</code> · circuit_ref <code>${ll.circuit_ref}</code></p>`));
}

function panelB(p, D, T) {
  const S = D.study, R = D.results;
  p.appendChild(el("div", { class: "lede" }, `<h2>Backend</h2><p>${T.backendLede || "The <code>NativeProgram</code> is lowered to PPVM. Loss-free runs go through Stim text and <code>sample_stim</code>, and the same text is also sampled by Stim as an independent check. Runs with loss use PPVM's GeneralizedTableau through <code>run_gt_presampled</code>. Rotations by multiples of π/2 are lowered to PPVM's Clifford gates."}</p>`));
  const g = el("div", { class: "grid2" });
  const c1 = el("div", { class: "card" }, `<h3>PPVM against Stim, (PPVM − Stim)/SE</h3>`);
  c1.appendChild(el("div", { class: "scroll" }, zDots(R.checks, c => `${c.experiment} r=${c.rounds} ${c.basis}${c.variant != null ? " " + vlabel(S, c.variant) : ""} x${c.noise_scale} ${c.quantity}`, S.z_bound)));
  c1.appendChild(el("div", { class: "legend" }, `<span><i style="background:var(--accent)"></i>logical error</span><span><i style="background:var(--move)"></i>acceptance</span><span><i style="background:var(--accent-soft)"></i>±${S.z_bound} SE</span>`));
  c1.appendChild(el("p", { class: "note" }, `${R.checks.filter(c => c.passed).length} of ${R.checks.length} within ${S.z_bound} SE.`));
  g.appendChild(c1);
  const ps = D.presampled;
  g.appendChild(el("div", { class: "card" }, `<h3>Presampled runner against run_gt_api</h3>${ps ? `<table><tr><th>Program</th><th class="num">Columns</th><th class="num">LOST max |z|</th><th class="num">ONE max |z|</th><th>Decoded</th></tr>${ps.rows.map(r => `<tr><td class="mono">${r.program}</td><td class="num">${r.columns}</td><td class="num">${fmt(r.lost_max_z, 2)}</td><td class="num">${fmt(r.one_max_z, 2)}</td><td class="mono">${Object.entries(r.decode_z).map(([k, v]) => `${k} z ${fmt(v, 2)}`).join(", ")}</td></tr>`).join("")}</table>` : "<p class='note'>not run</p>"}<p class="note">Programs with loss (<code>check_presampled</code>): every measurement column has the same LOST and ONE frequencies under both runners.</p>`));
  p.appendChild(g);
  const loss = R.rows.filter(r => r.experiment === S.rounds_exp && r.loss).sort((a, c) => a.basis.localeCompare(c.basis) || a.rounds - c.rounds);
  if (R.decoder !== "postselect" && loss.length) p.appendChild(el("div", { class: "card" }, `<h3>Erasure-aware decoding</h3><div class="scroll"><table><tr><th>Basis</th><th class="num">Rounds</th><th class="num">Shots with a lost atom</th><th class="num">P(logical), erasure-aware</th><th class="num">P(logical), loss-unaware</th></tr>${loss.map(r => `<tr><td class="mono">${r.basis.toUpperCase()}</td><td class="num">${r.rounds}</td><td class="num">${pct(r.main.shots_with_loss / r.main.shots)}</td><td class="num">${ex1(r.main.p)}</td><td class="num">${ex1(r.main.loss_unaware)}</td></tr>`).join("")}</table></div><p class="note">${T.erasureNote || "A lost ancilla erases its readouts from its first LOST on. A lost data atom shows only at the final readout, with an unknown loss time, so its final bit and every ancilla readout that touched it are erased. Erased readouts get probability 1/2 in the decoder; shots are grouped by erasure pattern."}</p>`));
}

function codePage(D, T) {
  const S = D.study, R = D.results, ck = D.check, v0 = R.per_round.length ? R.per_round[0].variant : null;
  const ps = R.decoder === "postselect";
  $("#meta").innerHTML = [["profile", "rb87_evered2023"], ["CZ protocol", D.calibration.cz_protocol], ["physical_ref", D.calibration.physical_ref],
    ["shots", `${R.shots.toLocaleString()} (${R.loss_shots.toLocaleString()} with loss)`], ["decoder", R.decoder]]
    .map(([k, v]) => `<span>${k} <b class="mono">${v}</b></span>`).join("");
  const pz = PR(R, "z", v0, false) || {}, pzl = PR(R, "z", v0, true) || {}, px = PR(R, "x", v0, false) || {};
  const main = SL(R, v0, ps ? "postselect" : "decoded");
  const d0 = ck.distance.filter(d => !S.check_key || d[S.check_key] === ck.distance[0][S.check_key]);
  const tiles = [
    ["P(logical) / round, Z", ex1(pz.logical_error_per_round), `no loss; with loss ${ex1(pzl.logical_error_per_round)}${pzl.loss_unaware_per_round != null ? ", loss-unaware " + ex1(pzl.loss_unaware_per_round) : ""}`],
    ["P(logical) / round, X", ex1(px.logical_error_per_round), `no loss; bare ${ex1(px.bare_per_round)} per round in X`],
    ["Circuit distance", d0.map(d => d.distance).join(" / "), "Z / X basis, shortest undetected logical error under uniform test noise"],
    ["Fault order", `${fmt(main.slope, 2)} <small>± ${fmt(main.se, 2)}</small>`, `slope of log P(logical) against log noise scale (${ps ? "accepted" : "decoded"})`],
    ["Round time", `${fmt(Object.values(ck.round_time_us)[0] / 1000, 2)} <small>ms</small>`, `${ck.compile[0].move_passes} feasible move passes in a 1-round program`],
    ["PPVM vs Stim", `${R.checks.filter(c => c.passed).length}/${R.checks.length}`, `loss-free rows within ${S.z_bound} SE; max |z| ${fmt(Math.max(...R.checks.map(c => Math.abs(c.z))), 2)}`],
  ];
  $("#summary").innerHTML = tiles.map(([k, v, d]) => `<div class="stat"><div class="eyebrow">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  const LAYERS = [["L5", "Logical", "code, detectors, decoding"], ["L4", "Circuit", "Stim circuit, rewrite rules"],
    ["L3", "Native", "zones, moves, schedule, noise"], ["L2", "Pulse", "twirled gate channels"], ["B", "Backend", "PPVM sampling, cross-checks"]];
  initTabs(LAYERS);
  panelL5($("#p-L5"), D, T);
  panelL4($("#p-L4"), D, { timelineCaption: T.timelineCaption, docCaption: T.docCaption });
  panelL3($("#p-L3"), D, { lede: T.l3Lede, scheduleCaption: T.scheduleCaption, timeNote: T.l3TimeNote || "" });
  panelL2($("#p-L2"), D);
  panelB($("#p-B"), D, T);
  finishTabs(LAYERS);
}
