"""Command line: compile a mesh and a stiffness spec into a U1 multi-toolhead 3MF."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import field
from .compiler import GYROID_PERIOD_VOXELS, apply_skin, assign, curves_from_catalogue
from .export3mf import mask_mesh, write_3mf
from .materials import AIR, PETG, PLA, TPU85A, TPU95A
from .voxelize import voxelize

MATERIALS = {m.name: m for m in (AIR, TPU85A, TPU95A, PETG, PLA)}
VOXEL_MM = 0.4
BED_MM = 270.0  # the U1 prints 270 x 270 x 270 mm
DEFAULT_CATALOGUE = os.path.join(os.path.dirname(__file__), "catalogue.json")


def read_stl(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Binary or ASCII STL -> (vertices, faces) with shared vertices."""
    with open(path, "rb") as f:
        data = f.read()
    count = int(np.frombuffer(data[80:84], "<u4")[0]) if len(data) >= 84 else 0
    if count and 84 + 50 * count <= len(data):
        rec = np.frombuffer(data[84:84 + 50 * count], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        tri = rec["v"].astype(float)
    elif data.lstrip()[:5].lower() == b"solid":
        nums = [ln.split()[1:4] for ln in data.decode(errors="ignore").splitlines() if ln.strip().lower().startswith("vertex")]
        tri = np.array(nums, dtype=float).reshape(-1, 3, 3)
    else:
        raise ValueError(f"{path} is cut short or isn't an STL file.")
    if len(tri) < 4 or not np.isfinite(tri).all():
        raise ValueError(f"{path} holds no closed model.")
    verts, inv = np.unique(tri.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def compile_mesh(stl: str, spec: dict, ladder_names: list[str], out: str, catalogue: dict,
                 period: int = GYROID_PERIOD_VOXELS) -> dict:
    field.check(spec)
    verts, faces = read_stl(stl)
    size = np.ptp(verts, axis=0)
    if size.max() > BED_MM:
        raise ValueError(f"The model is {' x '.join(f'{v:.0f}' for v in size)} mm. The U1 prints up to {BED_MM:.0f} mm each way.")
    unknown = [n for n in ladder_names if n not in MATERIALS]
    if unknown or len(set(ladder_names)) < 2 or len(set(ladder_names)) < len(ladder_names):
        raise ValueError(f"Name at least two different materials, each once, out of: {', '.join(MATERIALS)}." + (f" Unknown: {', '.join(unknown)}." if unknown else ""))
    solid, origin = voxelize(verts, faces, VOXEL_MM)
    if not solid.any():
        raise ValueError("The model has no inside. Repair the mesh so that it is closed.")
    toolheads = [n for n in ladder_names if n != AIR.name]
    ladder = sorted((MATERIALS[n] for n in ladder_names), key=lambda m: m.modulus)
    centres = [origin[a] + (np.arange(solid.shape[a]) + 0.5) * VOXEL_MM for a in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
    target = field.evaluate(spec, (x, y, z))
    curves = curves_from_catalogue(catalogue["rows"], ladder, period)
    labels = assign(solid, target, ladder, curves, period)
    if ladder[0].modulus == 0:
        labels = apply_skin(labels, solid)
    parts, report = [], []
    for k, mat in enumerate(ladder):
        mask = labels == k
        if mat.modulus == 0 or not mask.any():
            continue
        v, f = mask_mesh(mask, VOXEL_MM, origin)
        extruder = toolheads.index(mat.name) + 1
        parts.append((mat.name, extruder, v, f))
        report.append({"material": mat.name, "toolhead": f"T{extruder - 1}", "volume_cm3": round(float(mask.sum()) * VOXEL_MM ** 3 / 1000, 2)})
    if not parts:
        raise ValueError("Nothing left to print: every zone is softer than your softest filament's thinnest lattice.")
    write_3mf(out, parts, name=os.path.splitext(os.path.basename(stl))[0])
    return {"voxels": int(solid.sum()), "parts": report,
            "target_MPa": [float(target[solid].min()), float(target[solid].max())]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="shore", description=__doc__)
    ap.add_argument("stl")
    ap.add_argument("spec", help="JSON stiffness spec (see shore.field)")
    ap.add_argument("-m", "--materials", default="TPU 85A,TPU 95A,PLA", help="filaments in toolhead order from T0, comma-separated; add 'air' for open lattices")
    ap.add_argument("-o", "--out", default="shore.3mf")
    ap.add_argument("--catalogue", default=DEFAULT_CATALOGUE)
    ap.add_argument("--period", type=int, choices=range(8, 65), metavar="8..64", default=GYROID_PERIOD_VOXELS, help="gyroid period in 0.4 mm voxels")
    a = ap.parse_args(argv)
    try:
        with open(a.spec) as f:
            spec = json.load(f)
        with open(a.catalogue) as f:
            cat = json.load(f)
        report = compile_mesh(a.stl, spec, [s.strip() for s in a.materials.split(",")], a.out, cat, a.period)
    except json.JSONDecodeError as e:
        raise SystemExit(f"shore: {a.spec} isn't valid JSON: {e}") from None
    except (OSError, ValueError) as e:
        raise SystemExit(f"shore: {e}") from None
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
