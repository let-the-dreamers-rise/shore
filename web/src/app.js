import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import catalogue from "../../shore/catalogue.json";
import contrast from "../../shore/contrast.json";
import { BAR, FILAMENTS, barHeight, bendModulus, checkModulus, measuredMaterials, rescale, suggestedMass } from "./calibrate.js";
import { MATERIALS, bounds, buildCurves, checkSize, checkSpec, readSTL } from "./core.js";
import { readModel, toSTL } from "./formats.js";
import { isRainbow } from "./pressure.js";
import { fromLink, fromText, toFile, toLink } from "./project.js";
import { build3MFStream } from "./threemf.js";

const COLORS = { "TPU 85A": 0xf0eadc, "TPU 95A": 0xff7a1a, PETG: 0xc0359a, PLA: 0x2f7bff };
const $ = (s) => document.querySelector(s);
const node = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };

// ---------- tabs ----------
function show() {
  if (openLink()) return;
  const asked = location.hash.slice(1), tab = document.getElementById(`tab-${asked}`) ? asked : "insole";
  document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== `tab-${tab}`));
  document.querySelectorAll("nav a").forEach((a) => { const on = a.dataset.tab === tab; a.classList.toggle("on", on); on ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"); });
  if (tab === "science") drawChart();
  if (tab === "filaments") drawFilaments();
}
addEventListener("hashchange", () => { show(); document.querySelector(".tab:not([hidden])").scrollIntoView(); });
addEventListener("resize", () => { if (location.hash === "#science") drawChart(); });

// ---------- heat maps ----------
function inferno(t) {
  const s = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
  const x = Math.min(Math.max(t, 0), 1) * (s.length - 1), i = Math.min(Math.floor(x), s.length - 2), f = x - i;
  return s[i].map((v, k) => v + f * (s[i + 1][k] - v));
}
// soft open lattice (plum) -> TPU 85A (cream) -> TPU 95A (orange), matching the material colours
function brand(t) {
  const s = [[70, 40, 80], [240, 234, 220], [255, 122, 26]];
  const x = Math.min(Math.max(t, 0), 1) * (s.length - 1), i = Math.min(Math.floor(x), s.length - 2), f = x - i;
  return s[i].map((v, k) => v + f * (s[i + 1][k] - v));
}
function paint(canvas, data, inside, nx, ny, vmin, vmax, cmap, log = false) {
  canvas.width = ny; canvas.height = nx;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(ny, nx);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const o = ((nx - 1 - i) * ny + j) * 4, n = i * ny + j;
    if (!inside[n]) { img.data[o + 3] = 0; continue; }
    const v = log ? (Math.log(data[n]) - Math.log(vmin)) / (Math.log(vmax) - Math.log(vmin)) : (data[n] - vmin) / (vmax - vmin);
    const [r, g, b] = cmap(v);
    img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  canvas.parentElement.classList.add("ready");
  canvas.style.imageRendering = "auto";
}

// ---------- 3D viewer ----------
const viewers = {};
const farther = (aspect) => Math.max(1, 1.4 / aspect);   // how much farther a narrow view stands back to show the whole part
if (new URLSearchParams(location.search).has("film")) { document.documentElement.classList.add("film"); globalThis.shoreViewers = viewers; }
function shadeCut(material) {
  material.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace("#include <dithering_fragment>", "#include <dithering_fragment>\n  if (!gl_FrontFacing) gl_FragColor.rgb *= 0.5;");
  };
}
function view(el, parts, cutAt) {
  try { draw(el, parts, cutAt); }
  catch { el.replaceChildren(node("p", "This browser can't show the part in 3D. The 3MF below is complete.", "placeholder")); }
}
function draw(el, parts, cutAt) {
  let v = viewers[el.id];
  if (!v) {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    el.replaceChildren();
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.localClippingEnabled = true;
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(32, 1, 0.1, 5000);
    camera.up.set(0, 0, 1);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x222233, 1.5));
    const key = new THREE.DirectionalLight(0xffffff, 2.4); key.position.set(-1, -2, 2.5); scene.add(key);
    const rim = new THREE.DirectionalLight(0xff9a50, 0.8); rim.position.set(2, 1, 0.5); scene.add(rim);
    const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
    renderer.domElement.style.touchAction = "pan-y";      // an upward swipe scrolls the page, a sideways one turns the part
    const group = new THREE.Group(); scene.add(group);
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const legend = document.createElement("div"); legend.className = "legend"; el.appendChild(legend);
    const cut = document.createElement("label"); cut.className = "cut";
    cut.innerHTML = '<span>Section</span><input type="range" min="0" max="1" step="0.01" />'; el.appendChild(cut);
    const slider = cut.querySelector("input");
    slider.addEventListener("input", () => { v.plane.constant = -(v.ymin + Number(slider.value) * (v.ymax - v.ymin)); v.changed = true; });
    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h) return;             // the tab is hidden
      renderer.setSize(w, h); camera.position.multiplyScalar(farther(w / h) / farther(camera.aspect)); camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.render(scene, camera); };
    new ResizeObserver(resize).observe(el); resize();
    v = viewers[el.id] = { scene, camera, controls, group, legend, plane, slider, ymin: 0, ymax: 0, changed: true };
    (function loop() {                  // draws only when something moved, so an open page leaves the GPU idle
      if (controls.update() || v.changed) { v.changed = false; renderer.render(scene, camera); }
      requestAnimationFrame(loop);
    })();
  }
  v.group.children.forEach((m) => { m.geometry.dispose(); m.material.dispose(); });
  v.group.clear(); v.group.position.set(0, 0, 0); v.group.updateMatrixWorld(true);
  const box = new THREE.Box3();
  for (const p of parts) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p.verts, 3));
    g.setIndex(new THREE.BufferAttribute(p.faces, 1));
    g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ color: COLORS[p.material] ?? 0xffffff, roughness: 0.5, metalness: 0.05, flatShading: true, side: THREE.DoubleSide, clippingPlanes: [v.plane] });
    shadeCut(mat);
    const m = new THREE.Mesh(g, mat);
    v.group.add(m); box.expandByObject(m);
  }
  const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3()), s = size.length();
  v.group.position.sub(c);
  v.ymin = -size.y / 2 - 0.01; v.ymax = size.y / 2 + 0.01;
  v.slider.value = cutAt; v.plane.constant = -(v.ymin + cutAt * (v.ymax - v.ymin));
  v.camera.position.set(-s * 0.42, -s * 0.95, s * 0.7).multiplyScalar(farther(v.camera.aspect)); v.controls.target.set(0, 0, 0);
  v.changed = true;
  v.legend.replaceChildren(...parts.map((p) => {
    const item = node("span", p.material), dot = node("i");
    dot.style.background = `#${(COLORS[p.material] ?? 0xffffff).toString(16).padStart(6, "0")}`;
    item.prepend(dot);
    return item;
  }));
}

// ---------- jobs ----------
// Each build gets a worker of its own: two tabs can build at once, and a crash or a full memory ends with the job.
function run(job, prog, button) {
  return new Promise((resolve, reject) => {
    const bar = prog.querySelector("i"), label = prog.querySelector("span");
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    prog.classList.add("on"); button.disabled = true; bar.style.width = "0"; label.textContent = "Starting";
    const finish = () => { worker.terminate(); button.disabled = false; prog.classList.remove("on"); };
    worker.onmessage = (e) => {
      const d = e.data;
      if (d.type === "progress") { bar.style.width = `${Math.round(d.frac * 100)}%`; label.textContent = d.msg; }
      else { finish(); d.type === "done" ? resolve(d.res) : reject(new Error(d.msg)); }
    };
    worker.onerror = () => { finish(); reject(new Error("The build stopped, most likely out of memory. Try a smaller part.")); };
    worker.postMessage(job);
  });
}

function tools(attr) {
  const toolOf = {}, materials = [];
  document.querySelectorAll(`[data-${attr}]`).forEach((s) => {
    const m = s.value;
    if (m && !(m in toolOf)) { toolOf[m] = Number(s.dataset[attr === "tool" ? "tool" : "mtool"]); materials.push(m); }
  });
  return { toolOf, materials };
}

async function imageData(file) {
  const bmp = await createImageBitmap(file).catch(() => { throw new Error("This file isn't a picture that the browser can read. Use a PNG or JPEG."); }), c = new OffscreenCanvas(bmp.width, bmp.height), ctx = c.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  return { w: bmp.width, h: bmp.height, data: ctx.getImageData(0, 0, bmp.width, bmp.height).data };
}

const fmt = (v) => `${Math.round(v)} kPa`;
const stat = (big, small) => { const d = node("div", undefined, "stat"); d.append(node("b", big), node("span", small)); return d; };
const partStats = (parts) => parts.map((p) => stat(p.toolhead, `${p.material} · ${p.grams.toFixed(p.grams < 10 ? 1 : 0)} g`));

const urls = new Map();
function save(blob, name) {
  const a = node("a"), url = URL.createObjectURL(blob);
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
const FORMATS = [["stl", "STL per filament", "zip", "for any other slicer"], ["vtk", "Stiffness field", "vtk", "for ParaView or a simulation"]];
// `again(format)` repeats the build and hands back the file in another format.
function showResult(out, stats, blob, name, again) {
  if (urls.has(out)) URL.revokeObjectURL(urls.get(out));
  const url = URL.createObjectURL(blob), row = node("div", undefined, "dl"), link = node("a", "Download 3MF");
  urls.set(out, url); link.href = url; link.download = name;
  row.append(node("span", `${name} · ${(blob.size / 1e6).toFixed(1)} MB · each part on its toolhead in Snapmaker Orca`), link);
  const more = node("div", undefined, "more"), said = node("span", "", "bad");
  more.append(node("span", "Also save as"), ...FORMATS.map(([format, label, ext, use]) => {
    const b = node("button", `${label} (.${ext})`); b.type = "button"; b.title = use;
    b.addEventListener("click", async () => {
      b.disabled = true; said.textContent = "";
      try { save((await again(format)).blob, name.replace(/3mf$/, ext)); } catch (e) { said.textContent = e.message; }
      b.disabled = false;
    });
    return b;
  }), said);
  out.replaceChildren(...stats, row, more);
}
// The result on screen stays downloadable after an edit, but says that it is the earlier one.
function outdated(tab) {
  const out = $(`#out${tab}`);
  if (out.querySelector(".dl") && !out.querySelector(".stale")) out.prepend(node("p", "You changed the settings after this build. Build again to use them.", "info wide stale"));
}
// A failed build takes the earlier result off the screen, so that nobody downloads or reads the wrong one.
function showError(out, viewer, e) {
  out.replaceChildren(node("p", e.message, "error"));
  const v = viewers[viewer.id];
  if (v) { v.group.clear(); v.legend.replaceChildren(); v.changed = true; }
}

function numberIn(id, name) {
  const e = $(id), v = e.valueAsNumber;
  if (!(v >= +e.min && v <= +e.max)) throw new Error(`${name} must be between ${e.min} and ${e.max}.`);
  return v;
}

// A file input is emptied when it is opened, so that the same file can be picked again after an edit.
for (const id of ["#pmap", "#stl"]) $(id).addEventListener("click", (e) => { e.target.value = ""; });
let map = null;                         // the visitor's pressure map; null: the built-in sample
let reading = null;                     // the file being read; a build waits for it
$("#pmap").addEventListener("change", (e) => { reading = readMap(e); });
async function readMap(e) {
  const file = e.target.files[0], info = $("#mapInfo");
  if (!file) return;
  try { map = await imageData(file); info.className = "info"; info.textContent = `${file.name}, ${map.w} × ${map.h} pixels, read ${isRainbow(map) ? "as a rainbow scale, from blue (low) to red (high)" : "by brightness: brighter is higher"}. Press Build the insole.`; outdated("Insole"); }
  catch (err) { e.target.value = ""; info.className = "info bad"; info.textContent = `${err.message} The ${map ? "earlier" : "sample"} map stays in use.`; }
  $("#mapSample").hidden = !map;
}
$("#mapSample").addEventListener("click", () => { map = null; $("#pmap").value = ""; $("#mapInfo").textContent = ""; $("#mapSample").hidden = true; outdated("Insole"); });

$("#tissue").addEventListener("input", (e) => ($("#tissueOut").value = e.target.value));
$("#goInsole").addEventListener("click", async () => {
  const out = $("#outInsole");
  $("#goInsole").disabled = true;
  try {
    await reading;
    const { toolOf, materials } = tools("tool");
    if (!materials.length) throw new Error("Load at least one filament.");
    const job = { kind: "insole", catalogue, contrast, measured: { ...measured }, materials, toolOf, image: map, peak: numberIn("#peak", "The peak pressure (kPa)"),
      length: numberIn("#length", "The insole length (mm)"), tissueModulus: +$("#tissue").value, maxContour: numberIn("#contour", "Max shaping (mm)"), base: 6 };
    const res = await run(job, $("#progInsole"), $("#goInsole"));
    const vmax = Math.max(...res.pFlat);
    paint($("#mFlat"), res.pFlat, res.inside, res.nx, res.ny, 0, vmax, inferno);
    paint($("#mShape"), res.pShape, res.inside, res.nx, res.ny, 0, vmax, inferno);
    paint($("#mShore"), res.pShore, res.inside, res.nx, res.ny, 0, vmax, inferno);
    paint($("#mStiff"), res.eMap, res.inside, res.nx, res.ny, res.stats.softest, res.stats.stiffest, brand, true);
    $("#kFlat").textContent = fmt(res.stats.peakFlat); $("#kShape").textContent = fmt(res.stats.peakShape);
    $("#kShore").textContent = fmt(res.stats.peakShore); $("#kStiff").textContent = `${res.stats.softest.toFixed(1)}–${Math.round(res.stats.stiffest)} MPa`;
    view($("#viewInsole"), res.preview, 0.45);
    const cut = 100 * (1 - res.stats.peakShore / res.stats.peakFlat);
    showResult(out, [stat(`${Math.abs(cut).toFixed(0)}%`, cut >= 0 ? "lower peak pressure than the flat insole (simulated)" : "higher peak pressure than the flat insole: these filaments are too stiff (simulated)"), ...partStats(res.parts)], res.blob, "shore-insole.3mf", (format) => run({ ...job, format }, $("#progInsole"), $("#goInsole")));
  } catch (e) {
    showError(out, $("#viewInsole"), e);
    for (const id of ["Flat", "Shape", "Shore", "Stiff"]) { const f = $(`#m${id}`).parentElement; f.classList.remove("ready"); f.querySelector(".wait").textContent = "No result"; $(`#k${id}`).textContent = "–"; $(`#m${id}`).width = 0; }
  } finally { $("#goInsole").disabled = false; }
});

// ---------- any model ----------
const r1 = (v) => Math.round(v * 10) / 10;
const AXES = ["x", "y", "z"];

// Presets follow the loaded model's own size: a = its longest axis, c = the side it lies on, b = the third.
function frameOf({ min, max }) {
  const size = max.map((v, k) => v - min[k]), a = size.indexOf(Math.max(...size)), c = a === 2 ? 1 : 2, b = 3 - a - c;
  const at = (fa, fb, fc) => { const p = []; [[a, fa], [b, fb], [c, fc]].forEach(([k, f]) => { p[k] = r1(min[k] + f * size[k]); }); return p; };
  return { a, at, thin: Math.min(size[b], size[c]), long: size[a] };
}
const PRESETS = {
  grip: { sample: "handle", make: ({ at, thin }) => ({ base: 8, zones: [{ type: "box", min: at(0, 0.3, 0.3), max: at(1, 0.7, 0.7), E: 3000, blend: r1(thin / 8) }] }) },
  finger: { sample: "bar", make: ({ at, thin }) => ({ base: 3, zones: [{ type: "box", min: at(0, 0, 0), max: at(1, 1, 0.25), E: 2500, blend: r1(thin / 6) }, { type: "sphere", center: at(1, 0.5, 0.5), radius: r1(thin / 3), E: 1.5, blend: r1(thin * 0.4) }] }) },
  gradient: { sample: "bar", make: ({ a }) => ({ base: 15, zones: [{ type: "gradient", axis: AXES[a], from: 2, to: 3000 }] }) },
  bumper: { sample: "bar", make: ({ at, thin, long }) => ({ base: 1500, zones: [0, 1].map((end) => ({ type: "sphere", center: at(end, 0.5, 0.5), radius: r1(Math.min(thin / 2, long / 5)), E: 4, blend: r1(Math.min(thin / 2, long / 6)) })) }) },
};

const model = { name: "", stl: null, box: null, own: false, spec: { base: 8, zones: [] } };

function useModel(name, stl) {
  const box = bounds(readSTL(stl));
  checkSize(box);
  if ($("#outModel .dl")) showError($("#outModel"), $("#viewModel"), new Error("The model changed. Compile again."));
  Object.assign(model, { name, stl, box });
  const size = box.max.map((v, k) => v - box.min[k]), info = $("#modelInfo");
  info.className = "info";
  info.textContent = `${name}: ${size.map((v) => v.toFixed(0)).join(" × ")} mm. ` + AXES.map((x, k) => `${x} ${r1(box.min[k])} to ${r1(box.max[k])}`).join(", ") + ".";
}

function setPreset() {
  const p = PRESETS[$("#preset").value];
  if (!p) return;
  if (!model.own) useModel(p.sample === "handle" ? "Sample handle" : "Sample bar", p.sample === "handle" ? sampleHandle() : sampleBar());
  setSpec(p.make(frameOf(model.box)));
}

const FIELDS = {
  gradient: [["axis", "Axis"], ["from", "From, MPa"], ["to", "To, MPa"]],
  sphere: [["center", "Centre"], ["radius", "Radius, mm"], ["E", "Stiffness, MPa"], ["blend", "Blend, mm"]],
  box: [["min", "From"], ["max", "To"], ["E", "Stiffness, MPa"], ["blend", "Blend, mm"]],
};
const TITLES = { gradient: "Gradient", sphere: "Sphere", box: "Box" };

function zoneCard(zone, n) {
  const card = node("div", undefined, "zone"), head = node("header"), remove = node("button", "Remove"), fields = node("div", undefined, "fields");
  const E = zone.type === "gradient" ? Math.sqrt(zone.from * zone.to) : zone.E;
  card.style.setProperty("--zone", E < 30 ? "#e9e4d8" : E < 300 ? "#ff7a1a" : "#2f7bff");
  remove.type = "button"; remove.setAttribute("aria-label", `Remove zone ${n + 1}`);
  remove.addEventListener("click", () => { model.spec.zones.splice(n, 1); edited(true); });
  head.append(node("span", `${n + 1}. ${TITLES[zone.type]}`), remove);
  const add = (label, input) => { const l = node("label", label); l.append(input); fields.append(l); };
  const number = (label, get, set) => {
    const i = node("input"); i.type = "number"; i.step = "any"; i.value = get() ?? 0;
    i.addEventListener("input", () => { set(i.value === "" ? null : i.valueAsNumber); edited(false); });
    add(label, i);
  };
  for (const [key, label] of FIELDS[zone.type]) {
    if (key === "axis") {
      const s = node("select"); s.append(...AXES.map((x) => node("option", x))); s.value = zone.axis;
      s.addEventListener("change", () => { zone.axis = s.value; edited(false); });
      add(label, s);
    } else if (Array.isArray(zone[key])) AXES.forEach((x, k) => number(`${label} ${x}`, () => zone[key][k], (v) => { zone[key][k] = v; }));
    else number(label, () => zone[key], (v) => { zone[key] = v; });
  }
  card.append(head, fields);
  return card;
}

function specError(check) {
  try { check(); $("#specError").textContent = ""; return true; }
  catch (e) { $("#specError").textContent = e instanceof SyntaxError ? "This JSON isn't valid yet. Check for a missing comma, quote or bracket." : e.message; return false; }
}
const drawZones = () => { $("#base").value = model.spec.base; $("#zones").replaceChildren(...model.spec.zones.map(zoneCard)); };
function setSpec(spec) {
  model.spec = { zones: [], ...spec };
  outdated("Model"); drawZones(); $("#spec").value = JSON.stringify(model.spec, null, 1);
  specError(() => checkSpec(model.spec));
}
function edited(redraw) {
  outdated("Model");
  $("#preset").value = "custom";
  $("#spec").value = JSON.stringify(model.spec, null, 1);
  if (redraw) drawZones();
  specError(() => checkSpec(model.spec));
}
$("#preset").addEventListener("change", setPreset);
$("#base").addEventListener("input", (e) => { model.spec.base = e.target.valueAsNumber; edited(false); });
$("#spec").addEventListener("input", () => {
  $("#preset").value = "custom"; outdated("Model");
  specError(() => { const spec = checkSpec(JSON.parse($("#spec").value)); model.spec = { zones: [], ...spec }; drawZones(); });
});
document.querySelectorAll("[data-add]").forEach((b) => b.addEventListener("click", () => {
  const { at, thin } = frameOf(model.box), type = b.dataset.add;
  // A gradient covers the whole part, so it goes under the other zones.
  if (type === "gradient") model.spec.zones.unshift({ type, axis: AXES[frameOf(model.box).a], from: 5, to: 2000 });
  else model.spec.zones.push(type === "sphere" ? { type, center: at(0.5, 0.5, 0.5), radius: r1(thin / 3), E: 5, blend: r1(thin / 6) }
    : { type, min: at(0.25, 0.25, 0.25), max: at(0.75, 0.75, 0.75), E: 2000, blend: r1(thin / 8) });
  edited(true);
}));
$("#stl").addEventListener("change", (e) => { reading = loadModel(e.target.files[0]); });
async function loadModel(file) {
  if (!file) return;
  try {
    const { stl, note } = await readModel(file.name, await file.arrayBuffer());
    useModel(file.name, stl);
    if (note) $("#modelInfo").textContent += ` ${note}`;
    model.own = true;
    setPreset();                        // zones of the visitor's own stay as they are
  } catch (err) {
    $("#stl").value = "";
    $("#modelInfo").className = "info bad"; $("#modelInfo").textContent = `${file.name}: ${err.message} ${model.name} stays loaded.`;
  }
  $("#stlSample").hidden = !model.own;
}
async function sampleGrip() {
  const res = await fetch("sample-grip.stl").catch(() => null);
  if (!res?.ok) { $("#modelInfo").className = "info bad"; $("#modelInfo").textContent = `The sample grip didn't load. Check your connection and try again. ${model.name} stays loaded.`; return; }
  $("#stl").value = "";
  await loadModel(new File([await res.blob()], "sample-grip.stl"));
}
$("#stlGrip").addEventListener("click", () => { reading = sampleGrip(); });
$("#heroGrip").addEventListener("click", async () => { $("#preset").value = "grip"; reading = sampleGrip(); await reading; $("#goModel").click(); });
$("#stlSample").addEventListener("click", () => {
  model.own = false; $("#stlSample").hidden = true; $("#stl").value = "";
  if ($("#preset").value === "custom") useModel("Sample handle", sampleHandle()); else setPreset();
});

const stlFrom = (v, f) => toSTL(f.flat().map((n) => v[n]));
function sampleHandle() {
  // 80 mm handle, 20 mm diameter, axis along x, resting on z = 0
  const L = 80, R = 10, N = 48, v = [], f = [];
  for (let s = 0; s < 2; s++) for (let n = 0; n < N; n++) { const a = (2 * Math.PI * n) / N; v.push([s ? L / 2 : -L / 2, R * Math.cos(a), R + R * Math.sin(a)]); }
  v.push([-L / 2, 0, R], [L / 2, 0, R]);
  for (let n = 0; n < N; n++) {
    const m = (n + 1) % N;
    f.push([n, m, N + m], [n, N + m, N + n], [2 * N, m, n], [2 * N + 1, N + n, N + m]);
  }
  return stlFrom(v, f);
}
function sampleBar() {
  // 50 x 12 x 12 mm bar as a binary STL
  const L = 50, W = 12, H = 12, v = [[0, 0, 0], [L, 0, 0], [L, W, 0], [0, W, 0], [0, 0, H], [L, 0, H], [L, W, H], [0, W, H]].map(([x, y, z]) => [x - L / 2, y - W / 2, z]);
  const f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
  return stlFrom(v, f);
}

$("#goModel").addEventListener("click", async () => {
  const out = $("#outModel");
  $("#goModel").disabled = true;
  try {
    await reading;
    const { name } = model;             // the visitor may load another model while this one builds
    const { toolOf, materials } = tools("mtool");
    if (!materials.length) throw new Error("Load at least one filament.");
    if (!specError(() => checkSpec(JSON.parse($("#spec").value)))) throw new Error("Fix the stiffness zones first.");
    if (!model.stl) throw new Error("Load a model first.");
    const job = { kind: "model", catalogue, contrast, measured: { ...measured }, materials, toolOf, spec: structuredClone(model.spec), stl: model.stl, period: 16, voids: $("#voids").checked };
    const res = await run(job, $("#progModel"), $("#goModel"));
    view($("#viewModel"), res.preview, 0.5);
    const pct = (v) => `${v < 0.01 ? "Under 1" : Math.round(100 * v)}% of the part`;
    const notes = [];
    if (res.softer) notes.push(`${pct(res.softer)} should be softer than these filaments reach, so it gets their softest, ${res.reach[0].toFixed(1)} MPa.`);
    if (res.stiffer) notes.push(`${pct(res.stiffer)} should be stiffer than these filaments reach, so it gets their stiffest, ${Math.round(res.reach[1]).toLocaleString("en")} MPa.`);
    showResult(out, [...partStats(res.parts), ...notes.map((t) => node("p", t, "info wide"))], res.blob, `shore-${name.replace(/\.(stl|obj|3mf)$/i, "").replace(/\s+/g, "-").toLowerCase()}.3mf`, (format) => run({ ...job, format }, $("#progModel"), $("#goModel")));
  } catch (e) { showError(out, $("#viewModel"), e); }
  finally { $("#goModel").disabled = false; }
});

// ---------- science chart ----------
function drawChart() {
  const c = $("#chart"), ctx = c.getContext("2d"), W = c.clientWidth, H = c.clientHeight, pad = 64, right = 24, dpr = Math.min(devicePixelRatio, 2);
  c.width = W * dpr; c.height = H * dpr; ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H); ctx.font = "13px Satoshi, sans-serif"; ctx.lineWidth = 1;
  const lx = (f) => pad + f * (W - pad - right), ly = (e) => H - pad - ((Math.log10(e) - 1) / (Math.log10(5000) - 1)) * (H - pad - 24);
  for (const e of [10, 100, 1000]) {
    ctx.strokeStyle = "#24232a"; ctx.beginPath(); ctx.moveTo(pad, ly(e)); ctx.lineTo(W - right, ly(e)); ctx.stroke();
    ctx.fillStyle = "#9a978f"; ctx.fillText(`${e.toLocaleString()} MPa`, 4, ly(e) + 4);
  }
  ctx.setLineDash([4, 5]); ctx.strokeStyle = "#5a5750"; ctx.beginPath(); ctx.moveTo(pad, ly(3500)); ctx.lineTo(W - right, ly(3500)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#9a978f"; ctx.fillText("solid PLA", 4, ly(3500) + 4);
  for (const f of [0, 0.25, 0.5, 0.75, 1]) ctx.fillText(`${f * 100}%`, lx(f) - 12, H - pad + 22);
  ctx.fillText("PLA share in TPU 95A (by volume)", lx(0.5) - 100, H - 16);
  const fams = { pillar: "#2f7bff", dither: "#ffc46b", gyroid: "#5fd068", plate: "#ff5a6e" };
  const ends = [];
  for (const [fam, col] of Object.entries(fams)) {
    const rows = catalogue.rows.filter((r) => r.family === fam && r.stiff === "PLA" && r.soft === "TPU 95A").sort((a, b) => a.fraction - b.fraction);
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2.5; ctx.beginPath();
    rows.forEach((r, k) => (k ? ctx.lineTo(lx(r.fraction), ly(r.Ez)) : ctx.moveTo(lx(r.fraction), ly(r.Ez))));
    ctx.stroke(); rows.forEach((r) => { ctx.beginPath(); ctx.arc(lx(r.fraction), ly(r.Ez), 3, 0, 7); ctx.fill(); });
    const hi = rows.findIndex((r) => r.fraction >= 1 / 3), a = rows[Math.max(hi - 1, 0)], b = rows[hi];
    const u = b.fraction > a.fraction ? (1 / 3 - a.fraction) / (b.fraction - a.fraction) : 0, E = Math.exp(Math.log(a.Ez) + u * (Math.log(b.Ez) - Math.log(a.Ez)));
    ends.push({ fam, col, y: ly(E), E });
  }
  ctx.strokeStyle = "#ffffff22"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(lx(1 / 3), 24); ctx.lineTo(lx(1 / 3), H - pad); ctx.stroke();
  ends.sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 18);
  ctx.font = "600 13px Satoshi, sans-serif";
  for (const e of ends) {
    const t = `${e.fam} · ${Math.round(e.E).toLocaleString()} MPa`, w = ctx.measureText(t).width;
    ctx.fillStyle = "#121216e6"; ctx.fillRect(lx(1 / 3) + 8, e.y - 9, w + 10, 18);
    ctx.fillStyle = e.col; ctx.fillText(t, lx(1 / 3) + 13, e.y + 4);
  }
  ctx.fillStyle = "#9a978f"; ctx.font = "12px Satoshi, sans-serif"; ctx.fillText("one third PLA", lx(1 / 3) + 6, 36);
  ctx.lineWidth = 1;
}

// ---------- my filaments ----------
const STORE = "shore-measured";
let measured = {};                      // filament name -> modulus in MPa
try { const kept = JSON.parse(localStorage.getItem(STORE) ?? "{}"); measuredMaterials(kept); measured = kept; } catch { /* no storage, or an old entry: use the built-in values */ }
const mpa = (v) => `${v < 100 ? v.toFixed(1) : Math.round(v).toLocaleString("en")} MPa`;

function setMeasured(next, keep = true) {
  measuredMaterials(next);              // throws before anything changes
  measured = next;
  if (keep) try { localStorage.setItem(STORE, JSON.stringify(measured)); } catch { /* private window: the values last until it closes */ }
  outdated("Model"); outdated("Insole"); drawMeasured();
}
function drawMeasured() {
  const names = Object.keys(measured), text = names.length ? `Using your measured ${names.map((n) => `${n} (${mpa(measured[n])})`).join(", ")}.` : "";
  document.querySelectorAll(".using").forEach((p) => { p.textContent = text; });
  if (!$("#tab-filaments").hidden) drawFilaments();
}

function setBar() {
  const name = $("#barName").value;
  $("#barHeight").value = barHeight(name); $("#barWidth").value = BAR.width; $("#barSpan").value = BAR.span;
  $("#barMass").value = suggestedMass(name); $("#barSag").value = "";
  drawBend(); drawFilaments();
}
function readBend() {
  const v = (id) => $(id).valueAsNumber;
  return bendModulus({ mass: v("#barMass"), sag: v("#barSag"), span: v("#barSpan"), width: v("#barWidth"), height: v("#barHeight") });
}
function drawBend() {
  const out = $("#bendOut"), name = $("#barName").value;
  out.className = "info"; $("#keepBend").disabled = true;
  if ($("#barSag").value === "") { out.textContent = "Type the sag to see the stiffness."; return; }
  try {
    const e = readBend();
    checkModulus(name, e);
    out.textContent = `Your ${name} is ${mpa(e)}, ${Math.abs(e / MATERIALS[name].modulus - 1) < 0.005 ? "the same as" : `${Math.round(100 * Math.abs(e / MATERIALS[name].modulus - 1))}% ${e > MATERIALS[name].modulus ? "stiffer" : "softer"} than`} SHORE's built-in value.`;
    $("#keepBend").disabled = false;
  } catch (e) { out.className = "info bad"; out.textContent = e.message; }
}
$("#barName").append(...FILAMENTS.map((m) => node("option", m.name)));
$("#barName").addEventListener("change", setBar);
for (const id of ["#barMass", "#barSag", "#barSpan", "#barWidth", "#barHeight"]) $(id).addEventListener("input", drawBend);
$("#keepBend").addEventListener("click", () => {
  const name = $("#barName").value, out = $("#bendOut");
  try { const e = +readBend().toPrecision(3); setMeasured({ ...measured, [name]: e }); out.className = "info"; out.textContent = `Saved: ${name} is ${mpa(e)}. Every build now uses it.`; }
  catch (e) { out.className = "info bad"; out.textContent = e.message; }
});
$("#bars").addEventListener("click", async () => {
  const parts = FILAMENTS.map((m, n) => {
    const { mtool } = [...document.querySelectorAll("[data-mtool]")].find((s) => s.value === m.name)?.dataset ?? {};
    if (mtool === undefined) return null;
    const y = n * (BAR.width + 8), h = barHeight(m.name), corners = [0, 1, 2, 3, 4, 5, 6, 7].flatMap((c) => [c & 1 ? BAR.length : 0, y + (c & 2 ? BAR.width : 0), c & 4 ? h : 0]);
    return { material: m.name, extruder: +mtool + 1, verts: new Float32Array(corners), faces: new Uint32Array([0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]) };
  }).filter(Boolean);
  if (!parts.length) { $("#barsNote").textContent = "Load at least one filament under Any model first."; return; }
  $("#barsNote").textContent = `Bars for ${parts.map((p) => `T${p.extruder - 1} ${p.material}`).join(", ")}, as loaded under Any model.`;
  save(await build3MFStream(parts, "SHORE test bars"), "shore-test-bars.3mf");
});

function drawFilaments() {
  $("#filamentRows").replaceChildren(...FILAMENTS.map((m) => {
    const tr = node("tr"), input = node("input"), cell = node("td"), last = node("td"), reset = node("button", "Reset", "link"), fault = node("span", "", "bad");
    input.type = "number"; input.step = "any"; input.min = 0; input.value = measured[m.name] ?? ""; input.placeholder = "not measured"; input.setAttribute("aria-label", `Your ${m.name} in MPa`);
    input.addEventListener("change", () => {
      const next = { ...measured };
      if (input.value === "") delete next[m.name]; else next[m.name] = input.valueAsNumber;
      try { setMeasured(next); } catch (e) { fault.textContent = e.message; }
    });
    reset.type = "button"; reset.hidden = !(m.name in measured); reset.setAttribute("aria-label", `Reset ${m.name}`);
    reset.addEventListener("click", () => { const next = { ...measured }; delete next[m.name]; try { setMeasured(next); } catch (e) { fault.textContent = e.message; } });
    cell.append(input, fault); last.append(reset);
    tr.append(node("th", m.name), node("td", mpa(m.modulus)), cell, last);
    return tr;
  }));
  drawReach();
}

new ResizeObserver(drawReach).observe($("#reach"));

// What the selected filament's gyroids reach with its softer neighbour: built in, and measured.
function drawReach() {
  const name = $("#barName").value, k = FILAMENTS.findIndex((m) => m.name === name), soft = k ? FILAMENTS[k - 1].name : "air", W = Math.min(640, $("#reach").clientWidth || 640), H = 280, L = 66, B = 40;
  const line = (values) => {
    const m = measuredMaterials(values), [c] = buildCurves(rescale(catalogue.rows, contrast.rows, values), [m[soft], m[name]], 16);
    const share = new Map(catalogue.rows.filter((r) => r.family === "gyroid" && r.stiff === name && r.soft === soft).map((r) => [r.param, r.fraction]));
    return c.levels.map((v, n) => [v === 0 ? 0 : share.get(v) ?? 1, c.moduli[n]]).filter(([f]) => soft !== "air" || f > 0);
  };
  const lines = [line({}), ...(name in measured || soft in measured ? [line(measured)] : [])], all = lines.flat().map((p) => p[1]);
  const lo = Math.log10(Math.min(...all) * 0.8), hi = Math.log10(Math.max(...all) * 1.25), x = (f) => L + f * (W - L - 16), y = (e) => H - B - ((Math.log10(e) - lo) / (hi - lo)) * (H - B - 16);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), add = (tag, a, text) => { const e = document.createElementNS(svg.namespaceURI, tag); for (const [n, v] of Object.entries(a)) e.setAttribute(n, v); if (text) e.textContent = text; svg.append(e); };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Stiffness of ${name} gyroids in ${soft} against the share of ${name}${lines[1] ? ", built in and with your measurement" : ""}.`);
  const span = hi - lo, ticks = [0.05, 0.35, 0.65, 0.95].map((u) => { const v = 10 ** (lo + u * span), p = 10 ** Math.floor(Math.log10(v)); return Math.round((v / p) * 2) / 2 * p; });
  for (const e of new Set(ticks)) { add("line", { x1: L, x2: W - 16, y1: y(e), y2: y(e), class: "grid" }); add("text", { x: 0, y: y(e) + 4 }, `${+e.toPrecision(2)} MPa`); }
  for (const f of [0, 0.25, 0.5, 0.75, 1]) add("text", { x: x(f), y: H - 20, "text-anchor": f === 1 ? "end" : "middle" }, `${100 * f}%`);
  add("text", { x: x(0.5), y: H - 3, "text-anchor": "middle" }, `share of ${name} in ${soft}`);
  lines.forEach((pts, n) => add("polyline", { points: pts.map(([f, e]) => `${x(f).toFixed(1)},${y(e).toFixed(1)}`).join(" "), class: n ? "mine" : "stock" }));
  $("#reach").replaceChildren(svg);
  $("#reachKey").replaceChildren(node("span", "built in", "stock"), ...(lines[1] ? [node("span", "your filament", "mine")] : []));
}

// ---------- projects ----------
const slots = (attr) => [...document.querySelectorAll(`[data-${attr}]`)].map((s) => s.value);
function project() {
  const num = (id) => ($(id).value === "" ? 0 : $(id).valueAsNumber);
  return {
    app: "shore", version: 1, tab: $("#tab-insole").hidden ? "model" : "insole", measured,
    insole: { peak: num("#peak"), length: num("#length"), tissue: num("#tissue"), contour: num("#contour"), tools: slots("tool") },
    model: { name: model.name, own: model.own, sample: model.name === "Sample bar" ? "bar" : "handle", preset: $("#preset").value, spec: model.spec, tools: slots("mtool"), voids: $("#voids").checked },
  };
}
function apply(p) {
  setMeasured(p.measured, false);       // the visitor's own stored measurements stay
  for (const [id, v] of [["#peak", p.insole.peak], ["#length", p.insole.length], ["#tissue", p.insole.tissue], ["#contour", p.insole.contour]]) $(id).value = v;
  $("#tissueOut").value = $("#tissue").value;
  p.insole.tools.forEach((v, k) => { document.querySelector(`[data-tool="${k}"]`).value = v; });
  p.model.tools.forEach((v, k) => { document.querySelector(`[data-mtool="${k}"]`).value = v; });
  $("#voids").checked = p.model.voids;
  const own = Boolean(p.model.stl);
  if (own) useModel(p.model.name || "Your model", p.model.stl);
  else useModel(p.model.sample === "bar" ? "Sample bar" : "Sample handle", p.model.sample === "bar" ? sampleBar() : sampleHandle());
  model.own = own; $("#stlSample").hidden = !own; $("#stl").value = "";
  setSpec(p.model.spec);
  $("#preset").value = PRESETS[p.model.preset] ? p.model.preset : "custom";
  if (p.model.own && !own) { $("#preset").value = "custom"; $("#modelInfo").textContent = `These zones were made for ${p.model.name}. That file isn't loaded, so choose it above.`; }
}
const say = (text, bad) => document.querySelectorAll(".project-note").forEach((p) => { p.className = `info project-note${bad ? " bad" : ""}`; p.textContent = text; });

let startError = "";
function openLink() {
  let p = null;
  try { p = fromLink(location.hash); if (!p && location.hash.startsWith("#open=")) throw new Error("This link is cut short. Ask for it again."); if (p) apply(p); }
  catch (e) { startError = e.message; p = { tab: "model" }; }
  if (!p) return false;
  history.replaceState(null, "", `#${p.tab}`);
  show();
  say(startError || "Opened from a link. Press the build button to see the part.", Boolean(startError));
  startError = "";
  [...document.querySelectorAll(".project-note")].find((e) => e.offsetParent)?.scrollIntoView({ block: "center" });
  return true;
}
document.querySelectorAll("[data-project]").forEach((b) => b.addEventListener("click", async () => {
  const what = b.dataset.project;
  try {
    await reading;
    if (what === "open") { $("#projectFile").click(); return; }
    if (!$("#tab-model").hidden) checkSpec(JSON.parse($("#spec").value));
    checkSpec(model.spec);
    if (what === "save") {
      const base = model.name.replace(/\.(stl|obj|3mf)$/i, "").replace(/\s+/g, "-").toLowerCase();
      save(toFile(project(), model.own ? model.stl : null), `${base}.shore.json`);
      say(`Saved ${base}.shore.json with your zones, filaments and measurements${model.own ? ", and the model" : ""}.${map ? " The pressure map isn't in it." : ""}`);
    } else {
      const link = toLink(location.href.split("#")[0], project()), text = `SHORE stiffness settings: ${$("#tab-insole").hidden ? model.name : "offloading insole"}`;
      $("#shareLink").value = link;
      $("#shareNote").textContent = [model.own && "It doesn't carry your model file, so send that too, or save the project instead.", map && "It doesn't carry your pressure map."].filter(Boolean).join(" ");
      $("#shareWhatsApp").href = `https://wa.me/?text=${encodeURIComponent(`${text}\n${link}`)}`;
      $("#shareTelegram").href = `https://t.me/share/url?url=${encodeURIComponent(link)}&text=${encodeURIComponent(text)}`;
      $("#shareMore").hidden = !navigator.share; $("#shareMore").onclick = () => navigator.share({ title: "SHORE", text, url: link }).catch(() => {});
      $("#shareCopy").textContent = "Copy link";
      $("#share").showModal();
    }
  } catch (e) { say(e.message, true); }
}));
$("#shareCopy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("#shareLink").value); $("#shareCopy").textContent = "Copied"; }
  catch { $("#shareLink").select(); $("#shareCopy").textContent = "Press Ctrl+C or Cmd+C"; }
});
$("#share").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
$("#projectFile").addEventListener("click", (e) => { e.target.value = ""; });
$("#projectFile").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  reading = file.text().then((t) => { const p = fromText(t); apply(p); location.hash = `#${p.tab}`; say(`Opened ${file.name}. Press the build button to see the part.`); }).catch((err) => say(`${file.name}: ${err.message}`, true));
});

for (const id of ["#peak", "#length", "#tissue", "#contour"]) $(id).addEventListener("input", () => outdated("Insole"));
document.querySelectorAll("[data-tool]").forEach((s) => s.addEventListener("change", () => outdated("Insole")));
for (const s of [...document.querySelectorAll("[data-mtool]"), $("#voids")]) s.addEventListener("change", () => outdated("Model"));

setPreset();
setBar();
drawMeasured();
// A reload keeps this tab's settings. A model or pressure map of the visitor's own has to be chosen again.
const KEPT = "shore-tab";
try { const kept = sessionStorage.getItem(KEPT); if (kept) apply(fromText(kept)); } catch { /* no storage, or settings that were half typed */ }
addEventListener("pagehide", () => { try { sessionStorage.setItem(KEPT, JSON.stringify(project())); } catch { /* private window */ } });
show();
let autoBuilt = false;
function autoBuild() { if (!autoBuilt && !$("#tab-insole").hidden) { autoBuilt = true; $("#goInsole").click(); } }
if (document.fonts) document.fonts.ready.then(autoBuild); else autoBuild();
addEventListener("hashchange", autoBuild);
