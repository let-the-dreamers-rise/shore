// Browser core vs Python reference: same insole result and identical gyroid labels.
import { readFileSync } from "node:fs";
import * as core from "../src/core.js";
const ref = JSON.parse(readFileSync(new URL("./reference.json", import.meta.url)));
const cat = JSON.parse(readFileSync(new URL("../../shore/catalogue.json", import.meta.url)));
const { inside, h } = core.outline(130, 50);
const p0 = core.samplePressure(inside, 130, 50, h);
const g = core.contactGap(p0, inside);
const contour = g.map((v) => Math.min(Math.max(v, 0), 8));
const { eMap, pressure } = core.design(p0, inside, core.FOOT, 1.0572644005199598, 43.8, contour);
let cnt = 0, em = 0, pk = 0, p0pk = 0;
for (let n = 0; n < inside.length; n++) if (inside[n]) { cnt++; em += eMap[n]; pk = Math.max(pk, pressure[n]); p0pk = Math.max(p0pk, p0[n]); }
em /= cnt;
const ladder = ["TPU 85A", "TPU 95A", "PLA"].map((k) => core.MATERIALS[k]);
const curves = core.buildCurves(cat.rows, ladder, 16);
const n = 24, solid = new Uint8Array(n ** 3).fill(1);
const labels = core.assign({ nx: n, ny: n, nz: n }, solid, (i) => Math.exp(Math.log(5) + (i / (n - 1)) * (Math.log(3000) - Math.log(5))), ladder, curves, 16);
let diff = 0; for (let k = 0; k < labels.length; k++) if (labels[k] !== ref.labels[k]) diff++;
const rel = (a, b) => Math.abs(a - b) / Math.abs(b);
const checks = { inside: cnt === ref.inside_count, p0: rel(p0pk, ref.p0_peak) < 1e-9, peak: rel(pk, ref.peak) < 1e-3, e_mean: rel(em, ref.e_mean) < 1e-3, labels: diff === 0 };
console.log({ peak: [pk, ref.peak], e_mean: [em, ref.e_mean], labelDiff: diff, checks });
if (!Object.values(checks).every(Boolean)) process.exit(1);
