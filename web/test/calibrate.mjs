// Measured filaments and projects: the same rescaled catalogue as Python, and settings that survive a file or a link.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { bendModulus, measuredMaterials, rescale, suggestedMass } from "../src/calibrate.js";
import { buildCurves, levelFor } from "../src/core.js";
import { fromLink, fromText, toFile, toLink } from "../src/project.js";

const root = new URL("../..", import.meta.url).pathname, python = process.argv[2] ?? "python3";
const read = (f) => JSON.parse(readFileSync(`${root}shore/${f}`)).rows;
const rows = read("catalogue.json"), contrast = read("contrast.json");

const measured = { "TPU 85A": 17.2, "TPU 95A": 35, PLA: 2600 };
const mine = rescale(rows, contrast, measured);
const theirs = JSON.parse(execFileSync(python, ["-c", `
import json
from shore import calibrate
from shore.cli import MATERIALS
m = calibrate.check_moduli(${JSON.stringify(measured)}, MATERIALS)
rows = calibrate.rescale(json.load(open("shore/catalogue.json"))["rows"], json.loads(calibrate.OUT.read_text())["rows"], MATERIALS, m)
print(json.dumps([r["Ez"] for r in rows]))`], { cwd: root }));
assert.equal(mine.length, theirs.length);
mine.forEach((r, n) => assert.ok(Math.abs(r.Ez / theirs[n] - 1) < 1e-9));
assert.equal(rescale(rows, contrast, {}), rows);                   // nothing measured: the catalogue itself

// A softer PLA needs a thicker sheet for the same target.
const level = (m) => { const all = measuredMaterials(m), [c] = buildCurves(rescale(rows, contrast, m), [all["TPU 95A"], all.PLA], 16); return levelFor(c, 700); };
assert.ok(level({ PLA: 2200 }) > level({}) * 1.1);
assert.throws(() => measuredMaterials({ PLA: 90 }), /between 1750 and 7000/);
assert.throws(() => measuredMaterials({ PLA: 1800, PETG: 2500 }), /can't be as stiff/);

assert.ok(Math.abs(bendModulus({ mass: 20.394, sag: (0.2 * 80 ** 3) / (48 * 20 * 64), span: 80, width: 12, height: 4 }) - 20) < 0.01);
assert.throws(() => bendModulus({ mass: 20, sag: 9, span: 80, width: 12, height: 4 }), /tenth/);
assert.throws(() => bendModulus({ mass: 20, sag: NaN, span: 80, width: 12, height: 4 }), /above 0/);
for (const n of ["TPU 85A", "TPU 95A", "PETG", "PLA"]) assert.ok(suggestedMass(n) >= 10 && suggestedMass(n) <= 1000, n);

const p = {
  app: "shore", version: 1, tab: "model", measured, insole: { peak: 700, length: 250, tissue: 1.4, contour: 6, tools: ["TPU 85A", "TPU 95A", "", ""] },
  model: { name: "Griff größer.stl", own: true, sample: "handle", preset: "custom", spec: { base: 8, zones: [{ type: "sphere", center: [0, 0, 0], radius: 3, E: 5 }] }, tools: ["PLA", "", "TPU 95A", ""], voids: false },
};
assert.deepEqual(fromLink(new URL(toLink("https://x.test/app", p)).hash), p);
const stl = new ArrayBuffer(84 + 50 * 12), dv = new DataView(stl);
dv.setUint32(80, 12, true);
const back = fromText(await toFile(p, stl).text());
assert.deepEqual(new Uint8Array(back.model.stl), new Uint8Array(stl));
delete back.model.stl; assert.deepEqual(back, p);
assert.equal(fromLink("#model"), null);
assert.throws(() => fromLink("#open=eyJhcHAiOiJzaG9y"), /cut short/);
assert.throws(() => fromText("{}"), /isn't a SHORE project/);
assert.throws(() => fromText(JSON.stringify({ ...p, measured: { PLA: 5 } })), /between/);
assert.throws(() => fromText(JSON.stringify({ ...p, model: { ...p.model, tools: ["<b>", "", "", ""] } })), /isn't a SHORE project/);
console.log("ok  measured filaments match Python, bend test, project files and links");
