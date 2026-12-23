"""End-to-end builds: target field -> material voxels -> per-toolhead meshes -> Orca 3MF."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import insole
from .compiler import assign, curves_from_catalogue
from .export3mf import mask_mesh, write_3mf
from .materials import AIR, TPU85A, TPU95A, Material

VOXEL_MM = 0.4


@dataclass
class InsoleResult:
    labels: np.ndarray            # ladder index per voxel, -1 outside
    ladder: list[Material]
    e_map: np.ndarray             # MPa per plan cell
    p_baseline: np.ndarray        # kPa on the flat uniform insole
    p_contour: np.ndarray         # kPa with contour only
    p_shore: np.ndarray           # kPa with contour + graded stiffness
    inside: np.ndarray
    stats: dict = field(default_factory=dict)


def build_insole(catalogue: dict, foot: insole.FootModel, pressure: np.ndarray | None = None,
                 base_mm: float = 6.0, max_contour_mm: float = 8.0,
                 ladder: tuple[Material, ...] = (AIR, TPU85A, TPU95A), period: int = 24) -> InsoleResult:
    nx, ny = int(260 / VOXEL_MM), int(100 / VOXEL_MM)
    inside, h = insole.outline(nx, ny)
    p0 = insole.neuropathic_pressure(inside, h) if pressure is None else pressure
    contour = np.clip(insole.contact_gap(p0, inside, foot), 0, max_contour_mm)
    ladder_l = list(ladder)
    curves = curves_from_catalogue(catalogue["rows"], ladder_l, period)
    e_lo = curves[0].moduli[1]   # softest printable lattice (thinnest allowed sheet)
    e_hi = ladder_l[-1].modulus
    flat = np.where(inside, foot.baseline_modulus, 0.0)
    p_base = insole.forward(p0, inside, foot, flat)
    uniform = np.geomspace(e_lo, e_hi, 12)   # best single printable stiffness, for a fair comparison
    p_cont = min((insole.forward(p0, inside, foot, np.where(inside, eu, 0.0), contour) for eu in uniform),
                 key=lambda p: p.max())
    e_map, p_shore = insole.design(p0, inside, foot, e_lo, e_hi, iterations=300, contour=contour)
    nz = int(np.ceil((base_mm + max_contour_mm) / VOXEL_MM))
    top = np.where(inside, (base_mm + contour) / VOXEL_MM, 0)
    zc = (np.arange(nz) + 0.5)
    solid = inside[:, :, None] & (zc[None, None, :] < top[:, :, None])
    target = np.broadcast_to(e_map[:, :, None], solid.shape)
    labels = assign(solid, target, ladder_l, curves, period)
    skin = solid & ~np.roll(solid, -1, axis=2)          # top voxel layer stays solid for skin contact
    labels[skin & (labels == 0)] = 1
    stats = {"peak_baseline_kPa": float(p_base.max()), "peak_contour_kPa": float(p_cont.max()),
             "peak_shore_kPa": float(p_shore.max()), "mean_kPa": float(p0[inside].mean()),
             "voxels": int(solid.sum()), "softest_MPa": float(e_lo), "stiffest_MPa": float(e_hi)}
    return InsoleResult(labels, ladder_l, e_map, p_base, p_cont, p_shore, inside, stats)


def export_labels(path: str, labels: np.ndarray, ladder: list[Material], extruders: dict[str, int]) -> list[dict]:
    """Mesh every non-air material and write the 3MF; returns per-part triangle counts and volumes."""
    parts, info = [], []
    for k, mat in enumerate(ladder):
        if mat.modulus == 0:
            continue
        mask = labels == k
        if not mask.any():
            continue
        v, f = mask_mesh(mask, VOXEL_MM, np.zeros(3))
        parts.append((mat.name, extruders[mat.name], v, f))
        info.append({"material": mat.name, "extruder": extruders[mat.name], "triangles": int(len(f)),
                     "volume_cm3": float(mask.sum() * VOXEL_MM ** 3 / 1000)})
    write_3mf(path, parts)
    return info


def load_catalogue(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
