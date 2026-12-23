"""Write per-material voxel masks as one multi-part object in a Snapmaker Orca / OrcaSlicer 3MF.

Each part carries its toolhead in Metadata/model_settings.config, so the project opens with every
material already on the right head and is printed solid (the microstructure is the geometry).
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
from skimage import measure

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="text/xml"/>
</Types>"""
RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""


# Middle of the U1's printable area (Snapmaker's own profile: x 0.5 to 270.5, y 1 to 271 mm).
BED_CENTRE = (135.5, 136.0)


def mask_mesh(mask: np.ndarray, pitch: float, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Watertight surface of a boolean voxel mask (padded so open borders close), in mm."""
    padded = np.pad(mask.astype(np.float32), 1)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5)
    verts = (verts - 1 + 0.5) * pitch + origin
    return verts, faces[:, ::-1]


def _mesh_xml(oid: int, verts: np.ndarray, faces: np.ndarray) -> str:
    v = "".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in verts)
    t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)
    return f'<object id="{oid}" type="model"><mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>'


def write_3mf(path: str, parts: list[tuple[str, int, np.ndarray, np.ndarray]], name: str = "shore") -> None:
    """parts: (material name, 1-based extruder, verts, faces). Writes one object made of these parts,
    placed on the middle of the bed."""
    lo = np.min([v.min(axis=0) for _, _, v, _ in parts], axis=0)
    hi = np.max([v.max(axis=0) for _, _, v, _ in parts], axis=0)
    shift = (BED_CENTRE[0] - (lo[0] + hi[0]) / 2, BED_CENTRE[1] - (lo[1] + hi[1]) / 2, -lo[2])
    place = "1 0 0 0 1 0 0 0 1 " + " ".join(f"{v:.3f}" for v in shift)
    objs, comps, cfg = [], [], []
    for i, (mat, extruder, verts, faces) in enumerate(parts, start=1):
        objs.append(_mesh_xml(i, verts, faces))
        comps.append(f'<component objectid="{i}"/>')
        cfg.append(f'  <part id="{i}" subtype="normal_part">\n   <metadata key="name" value="{mat}"/>\n'
                   f'   <metadata key="extruder" value="{extruder}"/>\n   <metadata key="sparse_infill_density" value="100%"/>\n  </part>')
    top = len(parts) + 1
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
             f'<metadata name="Application">SHORE</metadata><resources>{"".join(objs)}'
             f'<object id="{top}" type="model"><components>{"".join(comps)}</components></object></resources>'
             f'<build><item objectid="{top}" transform="{place}"/></build></model>')
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                f' <object id="{top}">\n  <metadata key="name" value="{name}"/>\n  <metadata key="extruder" value="{parts[0][1]}"/>\n'
                '  <metadata key="sparse_infill_density" value="100%"/>\n' + "\n".join(cfg) + "\n </object>\n</config>\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", settings)


def write_vtk(path: str, target: np.ndarray, toolhead: np.ndarray, pitch: float, origin: np.ndarray) -> None:
    """Legacy VTK image: per voxel, the stiffness asked for (MPa) and the toolhead (-1 air, -2 outside)."""
    n = [s + 1 for s in target.shape]
    head = ("# vtk DataFile Version 3.0\nSHORE stiffness field\nBINARY\nDATASET STRUCTURED_POINTS\n"
            f"DIMENSIONS {n[0]} {n[1]} {n[2]}\nORIGIN {origin[0]} {origin[1]} {origin[2]}\nSPACING {pitch} {pitch} {pitch}\n"
            f"CELL_DATA {target.size}\nSCALARS target_MPa float 1\nLOOKUP_TABLE default\n")
    with open(path, "wb") as f:
        f.write(head.encode() + target.ravel(order="F").astype(">f4").tobytes())
        f.write(b"\nSCALARS toolhead short 1\nLOOKUP_TABLE default\n" + toolhead.ravel(order="F").astype(">i2").tobytes() + b"\n")
