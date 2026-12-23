// Model files in: STL, OBJ and 3MF (Snapmaker Orca, OrcaSlicer, Bambu Studio, PrusaSlicer, CAD) -> one binary STL in mm.
import { bounds, readSTL } from "./core.js";

const UNIT_MM = { micron: 0.001, millimeter: 1, centimeter: 10, inch: 25.4, foot: 304.8, meter: 1000 };

export function toSTL(tris) {
  const buf = new ArrayBuffer(84 + (50 * tris.length) / 3), dv = new DataView(buf);
  dv.setUint32(80, tris.length / 3, true);
  tris.forEach((v, n) => v.forEach((c, a) => dv.setFloat32(84 + Math.floor(n / 3) * 50 + 12 + (n % 3) * 12 + a * 4, c, true)));
  return buf;
}

export function readOBJ(text) {
  const verts = [], tris = [];
  for (const line of text.split("\n")) {
    const p = line.trim().split(/\s+/);
    if (p[0] === "v") verts.push([+p[1], +p[2], +p[3]]);
    else if (p[0] === "f") {
      const face = p.slice(1).map((c) => { const i = parseInt(c, 10); return verts[i < 0 ? verts.length + i : i - 1]; });
      if (face.length < 3 || face.includes(undefined)) throw new Error("This OBJ names corners that it doesn't hold. Export it again.");
      for (let k = 2; k < face.length; k++) tris.push(face[0], face[k - 1], face[k]);
    }
  }
  if (tris.length < 12) throw new Error("This OBJ holds no closed model.");
  if (!tris.every((v) => v.every(Number.isFinite))) throw new Error("This OBJ has broken coordinates.");
  return tris;
}

// The files of a ZIP archive, by name, each unpacked when asked for.
export function openZip(buf) {
  const dv = new DataView(buf), size = buf.byteLength, files = new Map(), broken = () => new Error("This 3MF is cut short. Export or download it again.");
  let end = size - 22;
  while (end >= 0 && dv.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw broken();
  const count = dv.getUint16(end + 10, true);
  let o = dv.getUint32(end + 16, true);
  if (o === 0xffffffff || count === 0xffff) throw new Error("This 3MF is too big for a browser. Export the model as STL.");
  for (let n = 0; n < count; n++) {
    if (o + 46 > size || dv.getUint32(o, true) !== 0x02014b50) throw broken();
    const method = dv.getUint16(o + 10, true), packed = dv.getUint32(o + 20, true), nameLen = dv.getUint16(o + 28, true), local = dv.getUint32(o + 42, true);
    const name = new TextDecoder().decode(new Uint8Array(buf, o + 46, nameLen));
    files.set(name.replace(/^\//, "").toLowerCase(), async () => {
      if (local + 30 > size) throw broken();
      const start = local + 30 + dv.getUint16(local + 26, true) + dv.getUint16(local + 28, true);
      if (start + packed > size) throw broken();
      const data = new Blob([new Uint8Array(buf, start, packed)]);
      if (method === 0) return data.text();
      if (method !== 8) throw new Error("This 3MF uses an unusual compression. Export the model as STL.");
      return new Response(data.stream().pipeThrough(new DecompressionStream("deflate-raw"))).text().catch(() => { throw broken(); });
    });
    o += 46 + nameLen + dv.getUint16(o + 30, true) + dv.getUint16(o + 32, true);
  }
  return files;
}

const attr = (tag, name) => tag.match(new RegExp(`(?:^|\\s)(?:[\\w.-]+:)?${name}\\s*=\\s*"([^"]*)"`))?.[1];
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const matrix = (tag) => { const m = attr(tag, "transform")?.trim().split(/\s+/).map(Number); return m?.length === 12 ? m : IDENTITY; };
const move = ([x, y, z], m) => [0, 1, 2].map((a) => x * m[a] + y * m[3 + a] + z * m[6 + a] + m[9 + a]);
const compose = (first, then) => [0, 3, 6].flatMap((r) => move(first.slice(r, r + 3), [...then.slice(0, 9), 0, 0, 0])).concat(move(first.slice(9), then));
const mirrors = (m) => m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]) < 0;

function parseModel(xml) {
  const objects = new Map(), unit = UNIT_MM[attr(xml.match(/<(?:\w+:)?model\b[^>]*>/)?.[0] ?? "", "unit") ?? "millimeter"] ?? 1;
  for (const [, head, body] of xml.matchAll(/<object\b([^>]*[^/])>([\s\S]*?)<\/object>/g)) {
    const verts = Array.from(body.matchAll(/<vertex\b[^>]*>/g), ([t]) => [+attr(t, "x"), +attr(t, "y"), +attr(t, "z")]);
    const faces = Array.from(body.matchAll(/<triangle\b[^>]*>/g), ([t]) => [+attr(t, "v1"), +attr(t, "v2"), +attr(t, "v3")]);
    const parts = Array.from(body.matchAll(/<component\b[^>]*>/g), ([t]) => ({ id: attr(t, "objectid"), path: attr(t, "path"), m: matrix(t) }));
    objects.set(attr(head, "id"), { name: attr(head, "name"), kind: attr(head, "type"), verts, faces, parts });
  }
  const items = Array.from(xml.matchAll(/<item\b[^>]*>/g), ([t]) => ({ id: attr(t, "objectid"), path: attr(t, "path"), m: matrix(t), printable: attr(t, "printable") !== "0" }));
  return { objects, items, unit };
}

// One object of a 3MF as triangles in mm. With several on the plate, the biggest; `note` then says so.
export async function read3MF(buf) {
  const zip = openZip(buf), models = new Map();
  const main = [...zip.keys()].find((n) => n === "3d/3dmodel.model") ?? [...zip.keys()].find((n) => n.endsWith(".model"));
  if (!main) throw new Error("This 3MF holds no model.");
  const open = async (path) => {
    const key = path.replace(/^\//, "").toLowerCase();
    if (!models.has(key)) { if (!zip.has(key)) throw new Error("This 3MF is missing a part. Export it again."); models.set(key, parseModel(await zip.get(key)())); }
    return models.get(key);
  };
  // Modifiers, blockers and cut-outs of the Orca family are volumes, not plastic.
  const settings = zip.has("metadata/model_settings.config") ? await zip.get("metadata/model_settings.config")() : "";
  const helpers = new Set(Array.from(settings.matchAll(/<part\b[^>]*>/g), ([t]) => (["normal_part", undefined].includes(attr(t, "subtype")) ? null : attr(t, "id"))));
  const slic3r = zip.has("metadata/slic3r_pe_model.config") ? await zip.get("metadata/slic3r_pe_model.config")() : "";
  if (/key="volume_type"\s+value="(?!ModelPart)/.test(slic3r)) throw new Error("This 3MF has modifiers or blockers. Remove them in PrusaSlicer, or export the model as STL.");

  const collect = async (path, id, place, out, depth) => {
    const model = await open(path), o = model.objects.get(id);
    if (!o || depth > 16) throw new Error("This 3MF is damaged. Export it again.");
    if (o.kind && o.kind !== "model" && o.kind !== "solidsupport") return;
    if (!o.faces.length && !o.parts.length) return;
    const at = o.verts.map((v) => move(v, place)), flip = mirrors(place);
    for (const f of o.faces) for (const i of flip ? [f[0], f[2], f[1]] : f) { if (!at[i]) throw new Error("This 3MF is damaged. Export it again."); out.push(at[i]); }
    for (const p of o.parts) if (!helpers.has(p.id)) await collect(p.path ?? path, p.id, compose(p.m, place), out, depth + 1);
  };
  const root = await open(main), found = [];
  const items = root.items.length ? root.items.filter((i) => i.printable) : [...root.objects.keys()].map((id) => ({ id, m: IDENTITY }));
  for (const item of items) {
    const tris = [];
    await collect(item.path ?? main, item.id, item.m, tris, 0);
    if (tris.length >= 12) found.push(root.unit === 1 ? tris : tris.map((v) => v.map((c) => c * root.unit)));
  }
  if (!found.length) throw new Error("This 3MF holds no closed model.");
  if (!found.every((t) => t.every((v) => v.every(Number.isFinite)))) throw new Error("This 3MF has broken coordinates.");
  const volume = (t) => { const { min, max } = bounds(t); return max.reduce((p, v, a) => p * (v - min[a]), 1); };
  return { tris: found.reduce((a, b) => (volume(b) > volume(a) ? b : a)), note: found.length > 1 ? `The plate holds ${found.length} objects; this is the biggest.` : "" };
}

// Any supported file -> { stl, note }.
export async function readModel(name, buf) {
  const head = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
  if (head[0] === 0x50 && head[1] === 0x4b) { const { tris, note } = await read3MF(buf); return { stl: toSTL(tris), note }; }
  if (/\.obj$/i.test(name)) return { stl: toSTL(readOBJ(new TextDecoder().decode(buf))), note: "" };
  if (/\.3mf$/i.test(name)) throw new Error("This isn't a 3MF file.");
  readSTL(buf);
  return { stl: buf, note: "" };
}
