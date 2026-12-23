// Files in and out: 3MF and OBJ read like Python, STL set and VTK field written so that Python reads them back.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { VOXEL_MM, bounds, readSTL, voxelSurface, voxelize } from "../src/core.js";
import { readModel } from "../src/formats.js";
import { build3MFStream, buildSTLs, buildVTK } from "../src/threemf.js";

const root = new URL("../..", import.meta.url).pathname, python = process.argv[2] ?? "python3";
const dir = mkdtempSync(join(tmpdir(), "shore-"));
const load = (name) => { const b = readFileSync(join(dir, name)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const py = (code) => execFileSync(python, ["-c", code, dir], { cwd: root, encoding: "utf8" });
try {
  py(`
import sys; sys.path.insert(0, "tests")
from pathlib import Path
from test_formats import BOX, orca_3mf
d = Path(sys.argv[1]); orca_3mf(d / "orca.3mf")
for n in ("m.stl", "m.obj", "m.3mf"): BOX.export(d / n)`);
  for (const name of ["m.stl", "m.obj", "m.3mf"]) {
    const { stl, note } = await readModel(name, load(name)), tris = readSTL(stl), { min, max } = bounds(tris);
    assert.deepEqual(max.map((v, a) => Math.round((v - min[a]) * 1000) / 1000), [40, 10, 8], name);
    assert.equal(voxelize(tris).solid.reduce((s, v) => s + v, 0), 100 * 25 * 20, name);
    assert.equal(note, "");
  }
  const { stl, note } = await readModel("orca.3mf", load("orca.3mf")), tris = readSTL(stl);
  assert.deepEqual(bounds(tris), { min: [95, 80, 0], max: [105, 120, 8] });   // the bigger object, turned, without its modifier
  assert.match(note, /2 objects/);
  let volume = 0;
  for (let t = 0; t < tris.length; t += 3) { const [a, b, c] = tris.slice(t, t + 3); volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6; }
  assert.ok(Math.abs(volume - 3200) < 1e-3);                                  // a mirrored part keeps its faces outwards

  await assert.rejects(readModel("x.3mf", load("orca.3mf").slice(0, 400)), /cut short/);
  await assert.rejects(readModel("x.3mf", new TextEncoder().encode("hello").buffer), /isn't a 3MF/);
  await assert.rejects(readModel("x.obj", new TextEncoder().encode("v 0 0 0\nf 1 2 3").buffer), /names corners/);
  await assert.rejects(readModel("x.obj", new ArrayBuffer(0)), /no closed model/);

  const grid = { nx: 10, ny: 8, nz: 6 }, labels = Int8Array.from({ length: 480 }, (_, n) => (Math.floor(n / 48) < 5 ? 0 : 1));
  const parts = ["TPU 85A", "PLA"].map((material, k) => ({ material, extruder: k + 1, ...voxelSurface(labels, grid, k, [1, 2, 3]) }));
  const out = { "s.zip": buildSTLs(parts), "s.3mf": build3MFStream(parts), "s.vtk": buildVTK(grid, VOXEL_MM, [1, 2, 3], Float32Array.from(labels, (v, n) => 10 + n), Int16Array.from(labels)) };
  for (const [name, blob] of Object.entries(out)) writeFileSync(join(dir, name), Buffer.from(await (await blob).arrayBuffer()));
  assert.equal(readSTL((await readModel("s.3mf", load("s.3mf"))).stl).length, parts.reduce((s, p) => s + p.faces.length, 0));
  process.stdout.write(py(`
import io, sys, zipfile
from pathlib import Path
import numpy as np, trimesh
d = Path(sys.argv[1])
with zipfile.ZipFile(d / "s.zip") as z:
    assert z.testzip() is None and z.namelist() == ["T0-TPU-85A.stl", "T1-PLA.stl"]
    for n in z.namelist():
        m = trimesh.load(io.BytesIO(z.read(n)), file_type="stl")
        assert m.is_watertight and abs(m.volume - 240 * 0.4 ** 3) < 1e-4, (n, m.volume)
b = (d / "s.vtk").read_bytes().split(b"LOOKUP_TABLE default\\n")
assert b"DIMENSIONS 11 9 7" in b[0]
e = np.frombuffer(b[1][:4 * 480], ">f4").reshape((10, 8, 6), order="F")
assert np.array_equal(e, 10 + np.arange(480).reshape(10, 8, 6))
assert np.frombuffer(b[2][:960], ">i2").reshape((10, 8, 6), order="F")[:, 0, 0].tolist() == [0] * 5 + [1] * 5
print("ok  3MF, OBJ and STL in; STL set and VTK field out")`));
} finally { rmSync(dir, { recursive: true }); }
