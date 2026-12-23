// The streamed 3MF must be a zip that Python reads with matching CRCs, with the object on the middle of the bed.
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { voxelSurface } from "../src/core.js";
import { build3MFStream } from "../src/threemf.js";

const n = 6, surface = voxelSurface(new Int8Array(n ** 3), { nx: n, ny: n, nz: n }, 0, [-40, 7, -3]);
const blob = await build3MFStream([{ material: "PLA", extruder: 1, ...surface }]);
const dir = mkdtempSync(join(tmpdir(), "shore-")), file = join(dir, "t.3mf");
writeFileSync(file, Buffer.from(await blob.arrayBuffer()));
const check = `
import re, sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None
m = z.read("3D/3dmodel.model").decode()
v = [list(map(float, p)) for p in re.findall(r'x="(.*?)" y="(.*?)" z="(.*?)"', m)]
t = list(map(float, re.search(r'transform="(.*?)"', m)[1].split()))[9:]
mid = [(min(c) + max(c)) / 2 + s for c, s in zip(zip(*v), t)]
assert abs(mid[0] - 135.5) < 1e-3 and abs(mid[1] - 136) < 1e-3, mid
assert abs(min(p[2] for p in v) + t[2]) < 1e-3
print("ok  3MF archive and placement")
`;
try { process.stdout.write(execFileSync("python3", ["-c", check, file])); } finally { rmSync(dir, { recursive: true }); }
