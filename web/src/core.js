// SHORE core in the browser: the same algorithms as the Python package (shore/), on typed arrays.
// Parity with Python is checked by web/test/parity.mjs against outputs the Python code writes.

export const VOXEL_MM = 0.4;
export const MATERIALS = {
  air: { name: "air", modulus: 0, poisson: 0 },
  "TPU 85A": { name: "TPU 85A", modulus: 13.2, poisson: 0.48, density: 1.2 },
  "TPU 95A": { name: "TPU 95A", modulus: 43.8, poisson: 0.48, density: 1.21 },
  PETG: { name: "PETG", modulus: 2000, poisson: 0.38, density: 1.27 },
  PLA: { name: "PLA", modulus: 3500, poisson: 0.36, density: 1.24 },
};

export function shoreAToModulus(s) {
  return (0.0981 * (56 + 7.62336 * s)) / (0.137505 * (254 - 2.54 * s));
}

export function minLevel(period, sheetVoxels = 2) {
  return (sheetVoxels * 2 * Math.PI * 1.2) / (2 * period);
}

// ---------- catalogue curves (gyroid level -> effective z modulus) ----------
export function buildCurves(rows, ladder, period) {
  const out = [];
  for (let k = 0; k + 1 < ladder.length; k++) {
    const soft = ladder[k], stiff = ladder[k + 1];
    const sel = rows
      .filter((r) => r.family === "gyroid" && r.stiff === stiff.name && r.soft === soft.name)
      .sort((a, b) => a.param - b.param)
      .filter((r) => r.param >= minLevel(period));
    if (!sel.length) throw new Error(`catalogue has no gyroid rows for ${stiff.name} in ${soft.name}`);
    let lv = [0, ...sel.map((r) => r.param), 2];
    let ez = [Math.max(soft.modulus, 1e-3), ...sel.map((r) => r.Ez), stiff.modulus];
    for (let i = 1; i < ez.length; i++) ez[i] = Math.max(ez[i], ez[i - 1]);
    const L = [lv[0]], E = [ez[0]];
    for (let i = 1; i < ez.length; i++) if (ez[i] - E[E.length - 1] > 1e-9 * ez[ez.length - 1]) { L.push(lv[i]); E.push(ez[i]); }
    out.push({ soft, stiff, levels: L, moduli: E });
  }
  return out;
}

function interpLog(t, xs, ys) {
  const x = Math.log(t);
  if (x <= Math.log(xs[0])) return ys[0];
  for (let i = 1; i < xs.length; i++) {
    const a = Math.log(xs[i - 1]), b = Math.log(xs[i]);
    if (x <= b) return ys[i - 1] + ((x - a) / (b - a)) * (ys[i] - ys[i - 1]);
  }
  return ys[ys.length - 1];
}

export function levelFor(curve, target) {
  const lo = curve.moduli[0], hi = curve.moduli[curve.moduli.length - 1];
  const t = Math.min(Math.max(target, lo), hi);
  let level = interpLog(t, curve.moduli, curve.levels);
  if (curve.levels.length > 1) {
    const thin = curve.levels[1], eThin = curve.moduli[1];
    if (level < thin) level = Math.log(t) > 0.5 * (Math.log(lo) + Math.log(eThin)) ? thin : 0;
  }
  return level;
}

// ---------- graded gyroid assignment ----------
// grid: {nx, ny, nz}; solid: Uint8Array; target(i,j,k) -> MPa. Returns Int8Array of ladder indices (-1 outside).
export function assign(grid, solid, target, ladder, curves, period) {
  const { nx, ny, nz } = grid;
  const moduli = ladder.map((m) => Math.max(m.modulus, 1e-3));
  const out = new Int8Array(nx * ny * nz).fill(-1);
  const w = (2 * Math.PI) / period;
  const sx = new Float64Array(nx), cx = new Float64Array(nx), sy = new Float64Array(ny), cy = new Float64Array(ny), sz = new Float64Array(nz), cz = new Float64Array(nz);
  for (let i = 0; i < nx; i++) { sx[i] = Math.sin((i + 0.5) * w); cx[i] = Math.cos((i + 0.5) * w); }
  for (let j = 0; j < ny; j++) { sy[j] = Math.sin((j + 0.5) * w); cy[j] = Math.cos((j + 0.5) * w); }
  for (let k = 0; k < nz; k++) { sz[k] = Math.sin((k + 0.5) * w); cz[k] = Math.cos((k + 0.5) * w); }
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
    const idx = (i * ny + j) * nz + k;
    if (!solid[idx]) continue;
    const t = Math.min(Math.max(target(i, j, k), moduli[0]), moduli[moduli.length - 1]);
    let rung = 0;
    while (rung < ladder.length - 2 && t >= moduli[rung + 1]) rung++;
    const g = Math.abs(sx[i] * cy[j] + sy[j] * cz[k] + sz[k] * cx[i]);
    out[idx] = g < levelFor(curves[rung], t) ? rung + 1 : rung;
  }
  return out;
}

// ---------- insole model (see shore/insole.py for the physics) ----------
export const FOOT = { tissueModulus: 1.0, tissueThickness: 12, insoleThickness: 8, baselineModulus: 1.0, bottomOutStrain: 0.5 };

export function outline(nx, ny, length = 260, width = 100) {
  const h = length / nx, inside = new Uint8Array(nx * ny);
  for (let i = 0; i < nx; i++) {
    const X = ((i + 0.5) * h) / length;
    let half = (width / 2) * (0.62 + 0.38 * Math.sin(Math.PI * Math.pow(Math.min(Math.max(X, 0), 1), 0.85)));
    if (X > 0.93) half *= Math.sqrt(Math.min(Math.max((1 - X) / 0.07, 0), 1));
    if (X < 0.06) half *= Math.sqrt(Math.min(Math.max(X / 0.06, 0), 1));
    const lat = 1 - 0.18 * Math.exp(-(((X - 0.45) / 0.13) ** 2));
    for (let j = 0; j < ny; j++) {
      const Y = (j + 0.5) * h - width / 2;
      inside[i * ny + j] = Y < half && Y > -half * lat ? 1 : 0;
    }
  }
  return { inside, h };
}

export function samplePressure(inside, nx, ny, h, length = 260, width = 100) {
  const p = new Float64Array(nx * ny);
  const bumps = [[0.12, 0, 0.07, 18, 320], [0.7, 18, 0.05, 12, 680], [0.7, 2, 0.05, 11, 420], [0.68, -22, 0.05, 10, 220], [0.9, 20, 0.04, 10, 450], [0.48, -28, 0.12, 9, 90]];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    if (!inside[i * ny + j]) continue;
    const X = ((i + 0.5) * h) / length, Y = (j + 0.5) * h - width / 2;
    let v = 60;
    for (const [x0, y0, sx, sy, a] of bumps) v += a * Math.exp(-(((X - x0) / sx) ** 2) - ((Y - y0) / sy) ** 2);
    p[i * ny + j] = v;
  }
  return p;
}

const series = (a, b) => 1 / (1 / a + 1 / b);
function contactPressure(c, kt, ki, cap) {
  const ks = series(kt, ki), cStar = (cap * ki) / ks;
  return c <= cStar ? ks * c : ki * cap + kt * (c - cStar);
}

export function contactGap(p0, inside, foot = FOOT) {
  const kt = foot.tissueModulus / foot.tissueThickness;
  const k0 = series(kt, foot.baselineModulus / foot.insoleThickness);
  let pmax = 0;
  for (let n = 0; n < p0.length; n++) if (inside[n]) pmax = Math.max(pmax, p0[n] / 1000);
  const g = new Float64Array(p0.length);
  for (let n = 0; n < p0.length; n++) if (inside[n]) g[n] = (pmax - p0[n] / 1000) / k0;
  return g;
}

export function baselineGap(p0, inside, foot = FOOT, contour = null) {
  const kt = foot.tissueModulus / foot.tissueThickness, cap = foot.bottomOutStrain * foot.insoleThickness, k0 = foot.baselineModulus / foot.insoleThickness;
  const idx = [];
  for (let n = 0; n < p0.length; n++) if (inside[n]) idx.push(n);
  const comp = new Float64Array(idx.length);
  idx.forEach((n, m) => {
    const p = p0[n] / 1000; let lo = 0, hi = 1e3;
    for (let it = 0; it < 60; it++) { const mid = (lo + hi) / 2; if (contactPressure(mid, kt, k0, cap) > p) hi = mid; else lo = mid; }
    comp[m] = (lo + hi) / 2;
  });
  let cmax = -Infinity; for (const c of comp) cmax = Math.max(cmax, c);
  const gap = new Float64Array(idx.length);
  let gmin = Infinity;
  idx.forEach((n, m) => { gap[m] = cmax - comp[m] - (contour ? contour[n] : 0); gmin = Math.min(gmin, gap[m]); });
  for (let m = 0; m < gap.length; m++) gap[m] -= gmin;
  return { idx, gap };
}

export function forward(p0, inside, eMap, foot, state) {
  const kt = foot.tissueModulus / foot.tissueThickness, cap = foot.bottomOutStrain * foot.insoleThickness;
  const { idx, gap } = state;
  let total = 0; for (const n of idx) total += p0[n] / 1000;
  const ki = idx.map((n) => eMap[n] / foot.insoleThickness);
  const load = (d) => { let s = 0; for (let m = 0; m < idx.length; m++) s += contactPressure(Math.max(d - gap[m], 0), kt, ki[m], cap); return s - total; };
  let lo = 0, hi = Math.max(...gap) + 1e3;
  for (let it = 0; it < 100; it++) { const mid = (lo + hi) / 2; if (load(mid) > 0) hi = mid; else lo = mid; }
  const d = (lo + hi) / 2, out = new Float64Array(p0.length);
  for (let m = 0; m < idx.length; m++) out[idx[m]] = contactPressure(Math.max(d - gap[m], 0), kt, ki[m], cap) * 1000;
  return out;
}

export function design(p0, inside, foot, eMin, eMax, contour, iterations = 300) {
  const state = baselineGap(p0, inside, foot, contour);
  const e = new Float64Array(p0.length);
  for (const n of state.idx) e[n] = Math.sqrt(eMin * eMax);
  let p;
  for (let it = 0; it < iterations; it++) {
    p = forward(p0, inside, e, foot, state);
    let mean = 0; for (const n of state.idx) mean += p[n]; mean /= state.idx.length;
    for (const n of state.idx) if (p[n] > 0) e[n] = Math.min(Math.max(e[n] * Math.sqrt(mean / p[n]), eMin), eMax);
  }
  return { eMap: e, pressure: forward(p0, inside, e, foot, state), state };
}

// ---------- stiffness zones for any model (see shore/field.py) ----------
export function evaluateField(spec, x, y, z, extent) {
  let lf = Math.log(spec.base);
  for (const zn of spec.zones || []) {
    if (zn.type === "gradient") {
      const a = { x: 0, y: 1, z: 2 }[zn.axis], c = [x, y, z][a];
      const u = (c - extent.min[a]) / Math.max(extent.max[a] - extent.min[a], 1e-9);
      lf = Math.log(zn.from) + u * (Math.log(zn.to) - Math.log(zn.from));
    } else if (zn.type === "sphere") {
      const d = Math.hypot(x - zn.center[0], y - zn.center[1], z - zn.center[2]) - zn.radius;
      const w = zn.blend > 0 ? Math.min(Math.max(1 - d / zn.blend, 0), 1) : d <= 0 ? 1 : 0;
      lf = (1 - w) * lf + w * Math.log(zn.E);
    } else if (zn.type === "box") {
      const dx = Math.max(zn.min[0] - x, x - zn.max[0], 0), dy = Math.max(zn.min[1] - y, y - zn.max[1], 0), dz = Math.max(zn.min[2] - z, z - zn.max[2], 0);
      const d = Math.hypot(dx, dy, dz);
      const w = zn.blend > 0 ? Math.min(Math.max(1 - d / zn.blend, 0), 1) : d <= 0 ? 1 : 0;
      lf = (1 - w) * lf + w * Math.log(zn.E);
    } else throw new Error(`unknown zone type ${zn.type}`);
  }
  return Math.exp(lf);
}

// Rejects a spec with a message a person can act on; the field itself never sees a bad number.
export function checkSpec(spec) {
  const num = (v, what) => { if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${what} needs a number.`); };
  const stiff = (v, what) => { num(v, what); if (v <= 0) throw new Error(`${what} must be above 0 MPa.`); };
  if (!spec || typeof spec !== "object" || Array.isArray(spec)) throw new Error('The zones must be an object such as {"base": 8, "zones": []}.');
  const known = (o, keys, what) => { const k = Object.keys(o).find((x) => !keys.includes(x)); if (k) throw new Error(`${what} has an entry "${k}" that SHORE doesn't know. It takes ${keys.join(", ")}.`); };
  known(spec, ["base", "zones"], "The zones object");
  stiff(spec.base, "The stiffness everywhere else");
  if (spec.zones !== undefined && !Array.isArray(spec.zones)) throw new Error("\"zones\" must be a list.");
  (spec.zones ?? []).forEach((z, n) => {
    const name = `Zone ${n + 1}`;
    if (z?.type === "gradient") {
      if (!["x", "y", "z"].includes(z.axis)) throw new Error(`${name}: the axis must be x, y or z.`);
      stiff(z.from, `${name} "from"`); stiff(z.to, `${name} "to"`);
      known(z, ["type", "axis", "from", "to"], name);
    } else if (z?.type === "sphere" || z?.type === "box") {
      known(z, ["type", ...(z.type === "box" ? ["min", "max"] : ["center", "radius"]), "E", "blend"], name);
      for (const k of z.type === "box" ? ["min", "max"] : ["center"]) {
        if (!Array.isArray(z[k]) || z[k].length !== 3) throw new Error(`${name}: "${k}" needs three numbers.`);
        z[k].forEach((v) => num(v, `${name} "${k}"`));
      }
      if (z.type === "box") z.min.forEach((v, a) => { if (v > z.max[a]) throw new Error(`${name}: on ${"xyz"[a]}, "From" is above "To".`); });
      if (z.type === "sphere") { num(z.radius, `${name} radius`); if (z.radius < 0) throw new Error(`${name}: the radius can't be negative.`); }
      stiff(z.E, `${name} stiffness`);
      if (z.blend !== undefined) { num(z.blend, `${name} blend`); if (z.blend < 0) throw new Error(`${name}: the blend can't be negative.`); }
    } else throw new Error(`${name}: the type must be gradient, sphere or box.`);
  });
  return spec;
}

// ---------- STL in, voxels ----------
export const BED_MM = 270;              // the U1 prints 270 x 270 x 270 mm
export const MAX_VOXELS = 30e6;         // what a browser tab holds comfortably

export function readSTL(buf) {
  const size = buf.byteLength, count = size >= 84 ? new DataView(buf).getUint32(80, true) : -1;
  const tris = [];
  if (count > 0 && 84 + 50 * count <= size) {
    const dv = new DataView(buf);
    for (let t = 0; t < count; t++) for (let v = 0; v < 3; v++) {
      const o = 84 + t * 50 + 12 + v * 12;
      tris.push([dv.getFloat32(o, true), dv.getFloat32(o + 4, true), dv.getFloat32(o + 8, true)]);
    }
  } else {
    const text = new TextDecoder().decode(new Uint8Array(buf));
    if (!/^\s*solid/i.test(text)) throw new Error(count > 0 ? "This STL is cut short. Export or download it again." : "This isn't an STL file.");
    for (const m of text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)) tris.push([+m[1], +m[2], +m[3]]);
  }
  if (tris.length < 12 || tris.length % 3) throw new Error("This STL holds no closed model.");
  if (tris.some((v) => !v.every(Number.isFinite))) throw new Error("This STL has broken coordinates.");
  return tris; // flat list of vertices, 3 per triangle
}

export function bounds(tris) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const v of tris) for (let a = 0; a < 3; a++) { min[a] = Math.min(min[a], v[a]); max[a] = Math.max(max[a], v[a]); }
  return { min, max };
}

export function checkSize({ min, max }) {
  const size = max.map((v, a) => v - min[a]), text = size.map((v) => v.toFixed(v < 10 ? 1 : 0)).join(" × ");
  if (size.some((v) => v > BED_MM)) throw new Error(`This model is ${text} mm. The U1 prints up to ${BED_MM} mm each way, so scale it down or cut it.`);
  if (size.some((v) => v < 2)) throw new Error(`This model is ${text} mm, too small to hold a graded lattice. Was it exported in metres or inches? STL units are read as mm.`);
  if (size.reduce((p, v) => p * Math.ceil(v / VOXEL_MM), 1) > MAX_VOXELS) throw new Error(`This model is ${text} mm, too much for a browser tab at 0.4 mm. Use the command line, or cut the part.`);
}

// Rays run a hair off the voxel centres, so that none meets a mesh edge head-on and counts it twice.
const RAY_X = 1.7e-5, RAY_Y = 2.9e-5;

// Solid voxels by winding number along z, so overlapping shells stay solid; parity where the faces disagree.
export function voxelize(tris, pitch = VOXEL_MM) {
  const { min, max } = bounds(tris);
  const [nx, ny, nz] = [0, 1, 2].map((a) => Math.max(Math.ceil((max[a] - min[a]) / pitch), 1));
  const hits = Array.from({ length: nx * ny }, () => []);   // z, winding, z, winding, ...
  for (let t = 0; t < tris.length; t += 3) {
    const [A, B, C] = [tris[t], tris[t + 1], tris[t + 2]];
    const d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1]);
    if (Math.abs(d) < 1e-12) continue;
    const i0 = Math.max(0, Math.ceil((Math.min(A[0], B[0], C[0]) - min[0]) / pitch - 0.5 - RAY_X)), i1 = Math.min(nx - 1, Math.floor((Math.max(A[0], B[0], C[0]) - min[0]) / pitch - 0.5));
    const j0 = Math.max(0, Math.ceil((Math.min(A[1], B[1], C[1]) - min[1]) / pitch - 0.5 - RAY_Y)), j1 = Math.min(ny - 1, Math.floor((Math.max(A[1], B[1], C[1]) - min[1]) / pitch - 0.5));
    for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) {
      const px = min[0] + (i + 0.5 + RAY_X) * pitch, py = min[1] + (j + 0.5 + RAY_Y) * pitch;
      const w0 = ((B[1] - C[1]) * (px - C[0]) + (C[0] - B[0]) * (py - C[1])) / d;
      const w1 = ((C[1] - A[1]) * (px - C[0]) + (A[0] - C[0]) * (py - C[1])) / d;
      const w2 = 1 - w0 - w1;
      if (w0 >= 0 && w1 >= 0 && w2 >= 0) hits[i * ny + j].push(w0 * A[2] + w1 * B[2] + w2 * C[2], d < 0 ? 1 : -1);
    }
  }
  const solid = new Uint8Array(nx * ny * nz);
  hits.forEach((zs, ij) => {
    const n = zs.length / 2;
    if (n < 2) return;
    const order = Array.from({ length: n }, (_, k) => k).sort((a, b) => zs[2 * a] - zs[2 * b]);
    const total = order.reduce((s, k) => s + zs[2 * k + 1], 0);   // 0 when every face points outwards
    let wind = 0;
    for (let p = 0; p + 1 < n; p++) {
      wind += total === 0 ? zs[2 * order[p] + 1] : 1 - 2 * (p % 2);
      if (wind === 0) continue;
      const z0 = zs[2 * order[p]], z1 = zs[2 * order[p + 1]];
      for (let k = Math.max(0, Math.ceil((z0 - min[2]) / pitch - 0.5)); k < nz && min[2] + (k + 0.5) * pitch <= z1; k++) solid[ij * nz + k] = 1;
    }
  });
  if (!solid.includes(1)) throw new Error("This model has no inside. Repair the mesh so that it is closed, then try again.");
  return { grid: { nx, ny, nz }, solid, origin: min, extent: { min, max } };
}

// ---------- voxel surface (exact boundary faces), for the 3MF and the preview ----------
export function voxelSurface(labels, grid, value, origin = [0, 0, 0], pitch = VOXEL_MM) {
  const { nx, ny, nz } = grid;
  const verts = [], faces = [], map = new Map();
  const at = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? -2 : labels[(i * ny + j) * nz + k]);
  const vid = (i, j, k) => {
    const key = (i * (ny + 1) + j) * (nz + 1) + k;
    let id = map.get(key);
    if (id === undefined) { id = verts.length / 3; map.set(key, id); verts.push(origin[0] + i * pitch, origin[1] + j * pitch, origin[2] + k * pitch); }
    return id;
  };
  const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
    if (labels[(i * ny + j) * nz + k] !== value) continue;
    for (const [dx, dy, dz] of dirs) {
      if (at(i + dx, j + dy, k + dz) === value) continue;
      let q;
      if (dx === 1) q = [[i + 1, j, k], [i + 1, j + 1, k], [i + 1, j + 1, k + 1], [i + 1, j, k + 1]];
      else if (dx === -1) q = [[i, j, k], [i, j, k + 1], [i, j + 1, k + 1], [i, j + 1, k]];
      else if (dy === 1) q = [[i, j + 1, k], [i, j + 1, k + 1], [i + 1, j + 1, k + 1], [i + 1, j + 1, k]];
      else if (dy === -1) q = [[i, j, k], [i + 1, j, k], [i + 1, j, k + 1], [i, j, k + 1]];
      else if (dz === 1) q = [[i, j, k + 1], [i + 1, j, k + 1], [i + 1, j + 1, k + 1], [i, j + 1, k + 1]];
      else q = [[i, j, k], [i, j + 1, k], [i + 1, j + 1, k], [i + 1, j, k]];
      const [a, b, c, d] = q.map((p) => vid(...p));
      faces.push(a, b, c, a, c, d);
    }
  }
  return { verts: new Float32Array(verts), faces: new Uint32Array(faces) };
}
