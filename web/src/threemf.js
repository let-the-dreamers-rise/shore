// What a build can leave as: a 3MF with per-part toolheads for Snapmaker Orca (mirroring shore/export3mf.py),
// one STL per filament for other slicers, and the voxel field for ParaView.

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();

const CONTENT_TYPES = `<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="text/xml"/>
</Types>`;
const RELS = `<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>`;

// Written as a stream, for multi-million-triangle parts: text is produced in chunks, compressed with
// the browser's CompressionStream, and sizes/CRC go in data descriptors, so no giant string is ever built.
async function deflateChunks(gen) {
  const cs = new CompressionStream("deflate-raw");
  const writer = cs.writable.getWriter();
  const enc = new TextEncoder();
  let crc = 0xffffffff, size = 0;
  const pump = (async () => {
    for (const s of gen()) {
      const b = typeof s === "string" ? enc.encode(s) : s;
      for (let i = 0; i < b.length; i++) crc = CRC_TABLE[(crc ^ b[i]) & 0xff] ^ (crc >>> 8);
      size += b.length;
      await writer.write(b);
    }
    await writer.close();
  })();
  const out = await new Response(cs.readable).blob();
  await pump;
  return { blob: out, crc: (crc ^ 0xffffffff) >>> 0, size };
}

// Middle of the U1's printable area (Snapmaker's own profile: x 0.5 to 270.5, y 1 to 271 mm).
const BED_CENTRE = [135.5, 136];

function placement(parts) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const { verts } of parts) for (let i = 0; i < verts.length; i++) { const a = i % 3; lo[a] = Math.min(lo[a], verts[i]); hi[a] = Math.max(hi[a], verts[i]); }
  const shift = [BED_CENTRE[0] - (lo[0] + hi[0]) / 2, BED_CENTRE[1] - (lo[1] + hi[1]) / 2, -lo[2]];
  return `1 0 0 0 1 0 0 0 1 ${shift.map((v) => v.toFixed(3)).join(" ")}`;
}

// parts: [{material, extruder, verts: Float32Array, faces: Uint32Array}]; the object lands on the middle of the bed.
export async function build3MFStream(parts, name = "shore") {
  const top = parts.length + 1;
  function* model() {
    yield `<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n<metadata name="Application">SHORE</metadata><resources>`;
    for (let n = 0; n < parts.length; n++) {
      const p = parts[n];
      yield `<object id="${n + 1}" type="model"><mesh><vertices>`;
      let buf = [];
      for (let i = 0; i < p.verts.length; i += 3) {
        buf.push(`<vertex x="${p.verts[i].toFixed(3)}" y="${p.verts[i + 1].toFixed(3)}" z="${p.verts[i + 2].toFixed(3)}"/>`);
        if (buf.length === 20000) { yield buf.join(""); buf = []; }
      }
      yield buf.join("") + "</vertices><triangles>"; buf = [];
      for (let i = 0; i < p.faces.length; i += 3) {
        buf.push(`<triangle v1="${p.faces[i]}" v2="${p.faces[i + 1]}" v3="${p.faces[i + 2]}"/>`);
        if (buf.length === 20000) { yield buf.join(""); buf = []; }
      }
      yield buf.join("") + "</triangles></mesh></object>";
    }
    yield `<object id="${top}" type="model"><components>${parts.map((_, n) => `<component objectid="${n + 1}"/>`).join("")}</components></object></resources><build><item objectid="${top}" transform="${placement(parts)}"/></build></model>`;
  }
  const cfg = parts.map((p, n) => `  <part id="${n + 1}" subtype="normal_part">\n   <metadata key="name" value="${p.material}"/>\n   <metadata key="extruder" value="${p.extruder}"/>\n   <metadata key="sparse_infill_density" value="100%"/>\n  </part>`).join("\n");
  const settings = `<?xml version="1.0" encoding="UTF-8"?>\n<config>\n <object id="${top}">\n  <metadata key="name" value="${name}"/>\n  <metadata key="extruder" value="${parts[0].extruder}"/>\n  <metadata key="sparse_infill_density" value="100%"/>\n${cfg}\n </object>\n</config>\n`;
  const files = [["[Content_Types].xml", function* () { yield CONTENT_TYPES; }], ["_rels/.rels", function* () { yield RELS; }],
    ["3D/3dmodel.model", model], ["Metadata/model_settings.config", function* () { yield settings; }]];
  return zipStream(files, "model/3mf");
}

// files: [name, generator of strings or byte arrays]
async function zipStream(files, type) {
  const enc = new TextEncoder(), out = [], central = [];
  let offset = 0;
  for (const [fname, gen] of files) {
    const nameB = enc.encode(fname), { blob, crc, size } = await deflateChunks(gen);
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint16(6, 8, true); lh.setUint16(8, 8, true); lh.setUint16(26, nameB.length, true);
    const dd = new DataView(new ArrayBuffer(16));
    dd.setUint32(0, 0x08074b50, true); dd.setUint32(4, crc, true); dd.setUint32(8, blob.size, true); dd.setUint32(12, size, true);
    out.push(new Uint8Array(lh.buffer), nameB, blob, new Uint8Array(dd.buffer));
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true); ch.setUint16(8, 8, true); ch.setUint16(10, 8, true);
    ch.setUint32(16, crc, true); ch.setUint32(20, blob.size, true); ch.setUint32(24, size, true); ch.setUint16(28, nameB.length, true); ch.setUint32(42, offset, true);
    central.push(new Uint8Array(ch.buffer), nameB);
    offset += 30 + nameB.length + blob.size + 16;
  }
  const cenSize = central.reduce((s, c) => s + c.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, cenSize, true); end.setUint32(16, offset, true);
  return new Blob([...out, ...central, new Uint8Array(end.buffer)], { type });
}

// One binary STL per filament, all in the same coordinates, so that a slicer loads them as parts of one object.
export function buildSTLs(parts) {
  function* stl({ verts, faces }) {
    const head = new Uint8Array(84);
    new DataView(head.buffer).setUint32(80, faces.length / 3, true);
    yield head;
    for (let from = 0; from < faces.length; from += 60000) {
      const end = Math.min(from + 60000, faces.length), block = new DataView(new ArrayBuffer(((end - from) / 3) * 50));
      for (let i = from; i < end; i++) for (let a = 0; a < 3; a++) block.setFloat32(Math.floor((i - from) / 3) * 50 + 12 + ((i - from) % 3) * 12 + a * 4, verts[3 * faces[i] + a], true);
      yield new Uint8Array(block.buffer);
    }
  }
  return zipStream(parts.map((p) => [`T${p.extruder - 1}-${p.material.replace(/\s+/g, "-")}.stl`, () => stl(p)]), "application/zip");
}

// Legacy VTK image: per voxel, the stiffness asked for and the toolhead (-1 air, -2 outside). ParaView opens it.
export function buildVTK({ nx, ny, nz }, pitch, origin, target, toolhead) {
  const n = nx * ny * nz, stiffness = new DataView(new ArrayBuffer(4 * n)), head = new DataView(new ArrayBuffer(2 * n));
  let at = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++, at++) {
    const v = (i * ny + j) * nz + k;
    stiffness.setFloat32(4 * at, target[v]); head.setInt16(2 * at, toolhead[v]);
  }
  return new Blob([`# vtk DataFile Version 3.0\nSHORE stiffness field\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS ${nx + 1} ${ny + 1} ${nz + 1}\nORIGIN ${origin.join(" ")}\nSPACING ${pitch} ${pitch} ${pitch}\nCELL_DATA ${n}\nSCALARS target_MPa float 1\nLOOKUP_TABLE default\n`,
    stiffness, "\nSCALARS toolhead short 1\nLOOKUP_TABLE default\n", head, "\n"], { type: "application/octet-stream" });
}
