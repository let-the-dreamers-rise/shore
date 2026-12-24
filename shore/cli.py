"""Command line: compile a mesh and a stiffness spec into a U1 multi-toolhead 3MF."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import calibrate, field
from .compiler import GYROID_PERIOD_VOXELS, apply_skin, assign, curves_from_catalogue
from .export3mf import mask_mesh, write_3mf, write_vtk
from .materials import AIR, PETG, PLA, TPU85A, TPU95A
from .meshes import read_mesh
from .voxelize import voxelize

MATERIALS = {m.name: m for m in (AIR, TPU85A, TPU95A, PETG, PLA)}
VOXEL_MM = 0.4
BED_MM = 270.0  # the U1 prints 270 x 270 x 270 mm
DEFAULT_CATALOGUE = os.path.join(os.path.dirname(__file__), "catalogue.json")


def compile_mesh(model: str, spec: dict, ladder_names: list[str], out: str, catalogue: dict,
                 period: int = GYROID_PERIOD_VOXELS, measured: dict[str, float] | None = None, vtk: str | None = None) -> dict:
    """Write the 3MF, and with `vtk` the voxel field too. `measured` holds your own moduli in MPa by filament name."""
    field.check(spec)
    materials, rows = MATERIALS, catalogue["rows"]
    if measured:
        materials = calibrate.check_moduli(measured, MATERIALS)
        rows = calibrate.rescale(rows, json.loads(calibrate.OUT.read_text())["rows"], MATERIALS, materials)
    verts, faces = read_mesh(model)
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
    ladder = sorted((materials[n] for n in ladder_names), key=lambda m: m.modulus)
    centres = [origin[a] + (np.arange(solid.shape[a]) + 0.5) * VOXEL_MM for a in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
    target = field.evaluate(spec, (x, y, z))
    curves = curves_from_catalogue(rows, ladder, period)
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
    write_3mf(out, parts, name=os.path.splitext(os.path.basename(model))[0])
    if vtk:
        heads = np.array([-2] + [toolheads.index(m.name) if m.modulus else -1 for m in ladder])
        write_vtk(vtk, np.where(solid, target, 0), heads[labels + 1], VOXEL_MM, origin)
    reach = curves[0].moduli[1] if ladder[0].modulus == 0 else ladder[0].modulus, ladder[-1].modulus
    wanted, notes = target[solid], []
    for share, word, end, e in ((np.mean(wanted < 0.99 * reach[0]), "softer", "softest", reach[0]),
                                (np.mean(wanted > 1.01 * reach[1]), "stiffer", "stiffest", reach[1])):
        if share > 0:
            notes.append(f"{max(share, 0.001):.1%} of the part should be {word} than these filaments reach, so it gets their {end}, {e:,.1f} MPa.")
    return {"voxels": int(solid.sum()), "parts": report, "notes": notes,
            "target_MPa": [float(target[solid].min()), float(target[solid].max())]}


def _catalogue(path: str) -> dict:
    with open(path) as f:
        try:
            cat = json.load(f)
        except json.JSONDecodeError:
            cat = None
    keys = {"family", "stiff", "soft", "param", "Ez"}
    if not isinstance(cat, dict) or not isinstance(cat.get("rows"), list) or not all(isinstance(r, dict) and keys <= r.keys() for r in cat["rows"]):
        raise ValueError(f"{path} isn't a SHORE catalogue.")
    return cat


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="shore", description=__doc__)
    ap.add_argument("model", help="STL, OBJ or 3MF")
    ap.add_argument("spec", help="JSON stiffness spec (see shore.field)")
    ap.add_argument("-m", "--materials", default="TPU 85A,TPU 95A,PLA", help="filaments in toolhead order from T0, comma-separated; add 'air' for open lattices")
    ap.add_argument("-o", "--out", default="shore.3mf")
    ap.add_argument("--catalogue", default=DEFAULT_CATALOGUE)
    ap.add_argument("--period", type=int, choices=range(8, 65), metavar="8..64", default=GYROID_PERIOD_VOXELS, help="gyroid period in 0.4 mm voxels")
    ap.add_argument("--measured", action="append", default=[], metavar="'TPU 85A=17.2'", help="your filament's modulus in MPa; repeat for more")
    ap.add_argument("--vtk", metavar="FILE", help="also write the stiffness field for ParaView")
    a = ap.parse_args(argv)
    try:
        measured = {}
        for text in a.measured:
            name, _, value = text.partition("=")
            try:
                measured[name.strip()] = float(value)
            except ValueError:
                raise ValueError(f"--measured needs NAME=MPa, not {text!r}.") from None
        with open(a.spec) as f:
            spec = json.load(f)
        cat = _catalogue(a.catalogue)
        report = compile_mesh(a.model, spec, [s.strip() for s in a.materials.split(",")], a.out, cat, a.period, measured, a.vtk)
    except json.JSONDecodeError as e:
        raise SystemExit(f"shore: {a.spec} isn't valid JSON: {e}") from None
    except (OSError, ValueError) as e:
        raise SystemExit(f"shore: {e}") from None
    for note in report.pop("notes"):
        print("note:", note, file=sys.stderr)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
