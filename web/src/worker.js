// Runs SHORE builds off the main thread. Messages: {kind: "insole" | "model", ...} -> progress, result.
import * as core from "./core.js";
import { measuredMaterials, rescale } from "./calibrate.js";
import { build3MFStream, buildSTLs, buildVTK } from "./threemf.js";

const say = (msg, frac) => postMessage({ type: "progress", msg, frac });

function resampleImage(img, inside, nx, ny, peak) {
  // img: {w, h, data: Uint8ClampedArray RGBA}, mapped with heel at the bottom row and toes at the top
  // and its brightest point set to the peak
  const p = new Float64Array(nx * ny);
  let top = 0;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    if (!inside[i * ny + j]) continue;
    const u = Math.min(img.w - 1, Math.floor(((j + 0.5) / ny) * img.w));
    const v = Math.min(img.h - 1, Math.floor((1 - (i + 0.5) / nx) * img.h));
    const o = (v * img.w + u) * 4;
    const lum = (0.299 * img.data[o] + 0.587 * img.data[o + 1] + 0.114 * img.data[o + 2]) * img.data[o + 3];
    p[i * ny + j] = lum; top = Math.max(top, lum);
  }
  if (!top) throw new Error("This pressure map is black under the whole insole. Use a map where brighter means more pressure.");
  for (let n = 0; n < p.length; n++) if (inside[n]) p[n] = 20 + (p[n] / top) * (peak - 20);
  return p;
}

function upsample(src, nx, ny, f) {
  const out = new Float64Array(nx * f * ny * f);
  for (let i = 0; i < nx * f; i++) for (let j = 0; j < ny * f; j++) out[i * ny * f + j] = src[Math.floor(i / f) * ny + Math.floor(j / f)];
  return out;
}

function previewSurfaces(labels, grid, ladder, step) {
  const { nx, ny, nz } = grid, g2 = { nx: Math.ceil(nx / step), ny: Math.ceil(ny / step), nz: Math.ceil(nz / step) };
  const small = new Int8Array(g2.nx * g2.ny * g2.nz);
  for (let i = 0; i < g2.nx; i++) for (let j = 0; j < g2.ny; j++) for (let k = 0; k < g2.nz; k++)
    small[(i * g2.ny + j) * g2.nz + k] = labels[((i * step) * ny + j * step) * nz + k * step];
  return ladder.map((m, k) => (m.modulus === 0 ? null : { material: m.name, ...core.voxelSurface(small, g2, k, [0, 0, 0], core.VOXEL_MM * step) })).filter(Boolean);
}

async function exportParts(labels, grid, ladder, toolOf, origin, format, target) {
  if (format === "vtk") {
    say("Writing the stiffness field", 0.8);
    const heads = [-2, ...ladder.map((m) => (m.modulus ? toolOf[m.name] : -1))];
    return { blob: buildVTK(grid, core.VOXEL_MM, origin, target, Int16Array.from(labels, (v) => heads[v + 1])) };
  }
  const parts = [];
  ladder.forEach((m, k) => {
    if (m.modulus === 0) return;
    let voxels = 0; for (let n = 0; n < labels.length; n++) voxels += labels[n] === k;
    if (!voxels) return;
    say(`Meshing ${m.name}`, 0.75);
    parts.push({ material: m.name, grams: (voxels * core.VOXEL_MM ** 3 * m.density) / 1000, extruder: toolOf[m.name] + 1, ...core.voxelSurface(labels, grid, k, origin) });
  });
  if (!parts.length) throw new Error("Nothing left to print: every zone is softer than your softest filament's thinnest lattice.");
  say(format === "stl" ? "Writing the STL files" : "Writing the 3MF", 0.9);
  return { blob: await (format === "stl" ? buildSTLs(parts) : build3MFStream(parts)), parts: parts.map((p) => ({ material: p.material, toolhead: `T${p.extruder - 1}`, grams: p.grams, triangles: p.faces.length / 3 })) };
}

async function insole(job) {
  const foot = { ...core.FOOT, tissueModulus: job.tissueModulus };
  const length = job.length, width = length * 0.385, coarse = 2.0, f = Math.round(coarse / core.VOXEL_MM);
  const nx = Math.round(length / coarse), ny = Math.round(width / coarse);
  const { inside, h } = core.outline(nx, ny, length, width);
  const p0 = job.image ? resampleImage(job.image, inside, nx, ny, job.peak) : core.samplePressure(inside, nx, ny, h, length, width);
  if (!job.image) for (let n = 0; n < p0.length; n++) p0[n] *= job.peak / 800;      // the sample map is drawn for 800 kPa
  say("Reading the pressure map", 0.05);
  const materials = measuredMaterials(job.measured), rows = rescale(job.catalogue.rows, job.contrast.rows, job.measured);
  const ladder = [materials.air, ...job.materials.map((k) => materials[k])].sort((a, b) => a.modulus - b.modulus);
  const period = 24, curves = core.buildCurves(rows, ladder, period);
  const eLo = curves[0].moduli[1], eHi = ladder[ladder.length - 1].modulus;
  const gap = core.contactGap(p0, inside, foot);
  const contour = gap.map((v) => Math.min(Math.max(v, 0), job.maxContour));
  say("Flat insole and best single stiffness", 0.12);
  const flat = new Float64Array(p0.length); for (let n = 0; n < p0.length; n++) if (inside[n]) flat[n] = foot.baselineModulus;
  const pFlat = core.forward(p0, inside, flat, foot, core.baselineGap(p0, inside, foot));
  const cState = core.baselineGap(p0, inside, foot, contour);
  let pShape = null, peakShape = Infinity;
  for (let s = 0; s < 12; s++) {
    const eu = eLo * Math.pow(eHi / eLo, s / 11), e = new Float64Array(p0.length);
    for (let n = 0; n < p0.length; n++) if (inside[n]) e[n] = eu;
    const p = core.forward(p0, inside, e, foot, cState), pk = Math.max(...p);
    if (pk < peakShape) { peakShape = pk; pShape = p; }
  }
  say("Grading stiffness (300 steps)", 0.25);
  const { eMap, pressure } = core.design(p0, inside, foot, eLo, eHi, contour);
  say("Building voxels", 0.45);
  const vx = nx * f, vy = ny * f, base = job.base, nz = Math.ceil((base + job.maxContour) / core.VOXEL_MM);
  const insideF = upsample(Float64Array.from(inside), nx, ny, f), eF = upsample(eMap, nx, ny, f), cF = upsample(contour, nx, ny, f);
  const solid = new Uint8Array(vx * vy * nz);
  const topK = new Int32Array(vx * vy);
  for (let ij = 0; ij < vx * vy; ij++) {
    if (!insideF[ij]) continue;
    const top = (base + cF[ij]) / core.VOXEL_MM;
    for (let k = 0; k < nz; k++) if (k + 0.5 < top) { solid[ij * nz + k] = 1; topK[ij] = k; }
  }
  const grid = { nx: vx, ny: vy, nz };
  say("Placing materials in graded gyroids", 0.55);
  const labels = core.assign(grid, solid, (i, j) => eF[i * vy + j], ladder, curves, period);
  for (let ij = 0; ij < vx * vy; ij++) if (insideF[ij]) { const n = ij * nz + topK[ij]; if (labels[n] === 0) labels[n] = 1; }
  const preview = previewSurfaces(labels, grid, ladder, 2);
  const wanted = job.format === "vtk" ? Float32Array.from(labels, (v, n) => (v < 0 ? 0 : eF[Math.floor(n / nz)])) : null;
  const exp = await exportParts(labels, grid, ladder, job.toolOf, [0, 0, 0], job.format, wanted);
  return {
    nx, ny, inside, p0, pFlat, pShape, pShore: pressure, eMap, preview, ...exp,
    stats: { peakFlat: Math.max(...pFlat), peakShape, peakShore: Math.max(...pressure), softest: eLo, stiffest: eHi },
  };
}

// A lattice must not open onto the outside: boundary voxels take the softest printed material.
function skin(labels, solid, { nx, ny, nz }) {
  const at = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && solid[(i * ny + j) * nz + k];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
    const n = (i * ny + j) * nz + k;
    if (!solid[n] || labels[n] !== 0) continue;
    if (!at(i - 1, j, k) || !at(i + 1, j, k) || !at(i, j - 1, k) || !at(i, j + 1, k) || !at(i, j, k - 1) || !at(i, j, k + 1)) labels[n] = 1;
  }
}

async function model(job) {
  say("Reading the model", 0.05);
  core.checkSpec(job.spec);
  const tris = core.readSTL(job.stl);
  core.checkSize(core.bounds(tris));
  say("Voxelizing at 0.4 mm", 0.15);
  const { grid, solid, origin, extent } = core.voxelize(tris);
  const materials = measuredMaterials(job.measured), rows = rescale(job.catalogue.rows, job.contrast.rows, job.measured);
  const ladder = [...(job.voids ? [materials.air] : []), ...job.materials.map((k) => materials[k])].sort((a, b) => a.modulus - b.modulus);
  if (ladder.length < 2) throw new Error("Load a second filament, or allow the open lattice, so there are two stiffnesses to mix.");
  const curves = core.buildCurves(rows, ladder, job.period);
  const P = core.VOXEL_MM;
  say("Placing materials in graded gyroids", 0.45);
  const reach = [job.voids ? curves[0].moduli[1] : ladder[0].modulus, ladder[ladder.length - 1].modulus];
  const wanted = job.format === "vtk" ? new Float32Array(solid.length) : null;
  let softer = 0, stiffer = 0, total = 0;
  const labels = core.assign(grid, solid, (i, j, k) => {
    const e = core.evaluateField(job.spec, origin[0] + (i + 0.5) * P, origin[1] + (j + 0.5) * P, origin[2] + (k + 0.5) * P, extent);
    if (wanted) wanted[(i * grid.ny + j) * grid.nz + k] = e;
    total++; softer += e < reach[0] * 0.99; stiffer += e > reach[1] * 1.01;
    return e;
  }, ladder, curves, job.period);
  if (job.voids) skin(labels, solid, grid);
  const step = Math.max(1, Math.round(Math.cbrt(solid.reduce((s, v) => s + v, 0) / 4e5)));
  const preview = previewSurfaces(labels, grid, ladder, step);
  const exp = await exportParts(labels, grid, ladder, job.toolOf, origin, job.format, wanted);
  return { preview, reach, softer: softer / total, stiffer: stiffer / total, ...exp };
}

onmessage = async (e) => {
  try {
    const res = e.data.kind === "insole" ? await insole(e.data) : await model(e.data);
    postMessage({ type: "done", res });
  } catch (err) {
    postMessage({ type: "error", msg: String(err && err.message ? err.message : err) });
  }
};
