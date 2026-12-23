// A SHORE project: the settings of every tab, as a file (with the model inside) or as a link (without it).
import { checkSpec, readSTL } from "./core.js";
import { FILAMENTS, measuredMaterials } from "./calibrate.js";

const KNOWN = new Set(FILAMENTS.map((m) => m.name));
const bad = () => { throw new Error("This isn't a SHORE project, or it is damaged."); };

const toText = (bytes) => { let s = ""; for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192)); return btoa(s); };
const toBytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

function checkTools(tools) {
  if (!Array.isArray(tools) || tools.length !== 4 || !tools.every((t) => t === "" || KNOWN.has(t))) bad();
  return tools;
}

// The project with only what this version knows, or an error in plain words.
export function checkProject(p) {
  if (!p || typeof p !== "object" || p.app !== "shore" || p.version !== 1 || !p.insole || !p.model) bad();
  const number = (v) => (typeof v === "number" && Number.isFinite(v) ? v : bad());
  const { insole, model } = p;
  measuredMaterials(p.measured ?? {});
  const out = {
    app: "shore", version: 1, tab: p.tab === "insole" ? "insole" : "model", measured: { ...p.measured },
    insole: { peak: number(insole.peak), length: number(insole.length), tissue: number(insole.tissue), contour: number(insole.contour), tools: checkTools(insole.tools) },
    model: { name: String(model.name ?? "").slice(0, 120), own: model.own === true, sample: model.sample === "bar" ? "bar" : "handle", preset: String(model.preset ?? "custom"), spec: checkSpec(model.spec), tools: checkTools(model.tools), voids: model.voids !== false },
  };
  if (model.stl !== undefined) {
    try { out.model.stl = toBytes(model.stl).buffer; readSTL(out.model.stl); } catch { bad(); }
  }
  return out;
}

export function toFile(project, stl) {
  const p = structuredClone(project);
  if (stl) p.model.stl = toText(new Uint8Array(stl));
  return new Blob([JSON.stringify(p)], { type: "application/json" });
}
export function fromText(text) {
  let p;
  try { p = JSON.parse(text); } catch { bad(); }
  return checkProject(p);
}

export function toLink(page, project) {
  const code = toText(new TextEncoder().encode(JSON.stringify(project))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return `${page}#open=${code}`;
}
export function fromLink(hash) {
  const code = /^#open=([\w-]+)$/.exec(hash)?.[1];
  if (!code) return null;
  let p;
  try { p = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(toBytes(code.replace(/-/g, "+").replace(/_/g, "/")))); } catch { throw new Error("This link is cut short. Ask for it again."); }
  return checkProject(p);
}
