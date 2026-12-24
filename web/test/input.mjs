// What people load: STL reading, size limits, zone checks, and a stiffness curve for every filament pair.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as core from "../src/core.js";
import { isRainbow, resampleImage } from "../src/pressure.js";

const L = [40, 10, 10], v = [0, 1, 2, 3, 4, 5, 6, 7].map((n) => [n & 1 ? L[0] : 0, n & 2 ? L[1] : 0, n & 4 ? L[2] : 0]);
const f = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]];
const binary = (header = "") => {
  const b = new ArrayBuffer(84 + 50 * f.length), dv = new DataView(b);
  new Uint8Array(b).set(new TextEncoder().encode(header)); dv.setUint32(80, f.length, true);
  f.forEach((t, n) => t.forEach((i, k) => v[i].forEach((c, a) => dv.setFloat32(96 + n * 50 + k * 12 + a * 4, c, true))));
  return b;
};
const text = "solid bar\n" + f.map((t) => `facet normal 0 0 0\n outer loop\n${t.map((i) => `  vertex ${v[i].map((c) => c.toExponential(6)).join(" ")}`).join("\n")}\n endloop\nendfacet`).join("\n") + "\nendsolid";
const bytes = (s) => new TextEncoder().encode(s).buffer;

const want = core.readSTL(binary());
assert.equal(want.length, 36);
assert.deepEqual(core.readSTL(binary("solid facet exported by a CAD tool")), want);   // binary files may start with "solid"
assert.deepEqual(core.readSTL(bytes(text)), want);
assert.throws(() => core.readSTL(binary().slice(0, 300)), /cut short/);
assert.throws(() => core.readSTL(bytes("hello, this is not a model")), /isn't an STL/);
assert.throws(() => core.readSTL(new ArrayBuffer(0)), /isn't an STL/);
assert.throws(() => core.readSTL(bytes("solid empty\nendsolid")), /no closed model/);

const { solid, grid } = core.voxelize(want);
assert.equal(solid.reduce((s, x) => s + x, 0), 100 * 25 * 25);
assert.deepEqual([grid.nx, grid.ny, grid.nz], [100, 25, 25]);

// Overlapping shells stay solid, an inside-out mesh still fills, and a shell inside another cuts a hole.
const count = (t) => core.voxelize(t).solid.reduce((s, x) => s + x, 0), move = (t, k) => t.map((p) => p.map((c, a) => c + k[a]));
const flip = (t) => t.map((_, n) => t[n - (n % 3) + 2 - (n % 3)]), shrink = (t) => t.map((p) => p.map((c, a) => c / 2 + L[a] / 4));
assert.equal(count([...want, ...move(want, [8, 0, 0])]), 120 * 25 * 25);
assert.equal(count(flip(want)), 100 * 25 * 25);
assert.ok(count([...want, ...flip(shrink(want))]) < 0.9 * 100 * 25 * 25);

const box = (...max) => ({ min: [0, 0, 0], max });
core.checkSize(box(40, 10, 10));
assert.throws(() => core.checkSize(box(300, 10, 10)), /up to 270 mm/);
assert.throws(() => core.checkSize(box(0.04, 0.01, 0.01)), /too small/);
assert.throws(() => core.checkSize(box(260, 260, 260)), /browser tab/);

const ok = { base: 8, zones: [{ type: "gradient", axis: "x", from: 2, to: 3000 }, { type: "sphere", center: [0, 0, 0], radius: 3, E: 5 }, { type: "box", min: [0, 0, 0], max: [1, 1, 1], E: 9, blend: 1 }] };
core.checkSpec(ok);
const broken = (change) => { const s = structuredClone(ok); change(s); return () => core.checkSpec(s); };
assert.throws(broken((s) => { s.base = 0; }), /above 0 MPa/);
assert.throws(broken((s) => { delete s.zones[1].E; }), /Zone 2 stiffness needs a number/);
assert.throws(broken((s) => { s.zones[0].axis = "w"; }), /axis/);
assert.throws(broken((s) => { s.zones[2].min = [0, 1]; }), /three numbers/);
assert.throws(broken((s) => { s.zones[2].type = "cone"; }), /gradient, sphere or box/);
assert.throws(broken((s) => { s.zones[2].min = [2, 0, 0]; }), /on x, "From" is above "To"/);
assert.throws(broken((s) => { s.zones[2].blend = -1; }), /negative/);

assert.throws(broken((s) => { s.zones[1].raduis = 4; }), /Zone 2 has an entry "raduis"/);

// The same pressures drawn in grey, on a jet scale with a white background, and on viridis-like greens.
const nx = 20, ny = 10, every = new Uint8Array(nx * ny).fill(1), truth = Float64Array.from(every, (_, n) => n / (nx * ny - 1));
const jet = (t) => [1.5 - Math.abs(4 * t - 3), 1.5 - Math.abs(4 * t - 2), 1.5 - Math.abs(4 * t - 1)].map((c) => 255 * Math.min(1, Math.max(0, c)));
const picture = (ramp) => { const data = new Uint8ClampedArray(4 * nx * ny); truth.forEach((t, n) => data.set([...ramp(t), 255], 4 * ((nx - 1 - Math.floor(n / ny)) * ny + (n % ny)))); return { w: ny, h: nx, data }; };
const climbs = (p) => p.every((v, n) => !n || v >= p[n - 1] - 1e-9);
const grey = resampleImage(picture((t) => [255 * t, 255 * t, 255 * t]), every, nx, ny, 800), rainbow = resampleImage(picture(jet), every, nx, ny, 800);
assert.ok(climbs(grey) && climbs(rainbow) && Math.max(...rainbow) === 800 && rainbow[0] < 60);
assert.ok(isRainbow(picture(jet)) && !isRainbow(picture((t) => [255 * t, 80 * t, 0])));
const framed = picture((t) => (t < 0.3 ? [255, 255, 255] : jet(t)));
assert.equal(resampleImage(framed, every, nx, ny, 800)[0], 20);                 // white paper is no pressure
assert.throws(() => resampleImage(picture(() => [0, 0, 0]), every, nx, ny, 800), /empty/);

const rows = JSON.parse(readFileSync(new URL("../../shore/catalogue.json", import.meta.url))).rows;
const all = Object.values(core.MATERIALS);
for (const a of all) for (const b of all) if (a.modulus < b.modulus) {
  for (const period of [16, 24]) {
    const [curve] = core.buildCurves(rows, [a, b], period), mid = Math.sqrt(Math.max(a.modulus, 1) * b.modulus);
    const level = core.levelFor(curve, mid);
    assert.ok(level > 0 && level < 2, `${b.name} in ${a.name}`);
  }
}
console.log("ok  STL reading, size limits, zone checks, pressure maps, all 10 filament pairs");
