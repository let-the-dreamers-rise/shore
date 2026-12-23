// Measured filament moduli, as in shore/calibrate.py: the bend test and the catalogue rescaled to its result.
import { MATERIALS } from "./core.js";

const GRAVITY = 9.80665, MAX_FACTOR = 2;
export const FILAMENTS = Object.values(MATERIALS).filter((m) => m.modulus > 0);

// Bars that sag a few millimetres under kitchen weights. PLA and PETG get a thinner bar than TPU.
export const BAR = { length: 100, width: 12, span: 80 };
export const barHeight = (name) => (name.startsWith("TPU") ? 4 : 2);

export function bendModulus({ mass, sag, span, width, height }) {
  if (![mass, sag, span, width, height].every((v) => Number.isFinite(v) && v > 0)) throw new Error("Fill in every measurement with a number above 0.");
  if (sag > span / 10) throw new Error("The bar sags more than a tenth of the span, where the bending formula stops holding. Use less weight.");
  return ((mass / 1000) * GRAVITY * span ** 3) / (48 * sag * ((width * height ** 3) / 12));
}

// The weight that bends a bar of this filament by about 2.5 mm, rounded to something a kitchen has.
export function suggestedMass(name) {
  const h = barHeight(name), grams = (1000 * 2.5 * 48 * MATERIALS[name].modulus * ((BAR.width * h ** 3) / 12)) / (BAR.span ** 3 * GRAVITY);
  return [5, 10, 20, 50, 100, 200, 300, 500, 1000].reduce((a, b) => (Math.abs(Math.log(b / grams)) < Math.abs(Math.log(a / grams)) ? b : a));
}

export function checkModulus(name, e) {
  const base = MATERIALS[name].modulus, lo = base / MAX_FACTOR, hi = base * MAX_FACTOR;
  if (!(e >= lo && e <= hi)) throw new Error(`${name} should come out between ${+lo.toPrecision(3)} and ${+hi.toPrecision(3)} MPa, not ${Number.isFinite(e) ? +e.toPrecision(3) : "blank"}. Check the measurement.`);
  return e;
}

// The built-in materials with measured moduli in place.
export function measuredMaterials(measured = {}) {
  const out = { ...MATERIALS };
  for (const [name, e] of Object.entries(measured)) {
    if (!MATERIALS[name]?.modulus) throw new Error(`No filament is called ${name}.`);
    out[name] = { ...MATERIALS[name], modulus: checkModulus(name, e) };
  }
  const order = FILAMENTS.map((m) => out[m.name]);
  for (let k = 1; k < order.length; k++) if (order[k - 1].modulus >= order[k].modulus) throw new Error(`${order[k - 1].name} can't be as stiff as ${order[k].name}. Check both measurements.`);
  return out;
}

function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + ((x - xs[i - 1]) / (xs[i] - xs[i - 1])) * (ys[i] - ys[i - 1]);
  return ys[ys.length - 1];
}

// The catalogue's gyroid rows with Ez for these moduli; without measurements, the catalogue as it is.
export function rescale(rows, contrast, measured = {}) {
  if (!Object.keys(measured).length) return rows;
  const materials = measuredMaterials(measured), key = (r) => `${r.stiff}|${r.soft}|${r.param}`, table = new Map(contrast.map((r) => [key(r), r]));
  return rows.filter((r) => r.family === "gyroid").map((r) => {
    const stiff = materials[r.stiff].modulus, soft = materials[r.soft].modulus;
    if (!soft) return { ...r, Ez: (r.Ez * stiff) / MATERIALS[r.stiff].modulus };
    const t = table.get(key(r));
    return { ...r, Ez: soft * Math.exp(interp(Math.log(stiff / soft), t.contrast.map(Math.log), t.ratio.map(Math.log))) };
  });
}
