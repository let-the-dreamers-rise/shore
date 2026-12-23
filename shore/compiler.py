"""Compile a target stiffness field into a graded multi-material gyroid, one material per U1 toolhead.

Loaded filaments form a stiffness ladder (softest to stiffest, air allowed). A voxel whose target modulus
lies between two neighbouring rungs gets those two materials, arranged as a gyroid sheet whose level is
read from the homogenised catalogue so the cell's effective modulus equals the target. Neighbouring
rungs keep at most two materials in any region, and the gyroid interlaces them for bonding.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import Material

GYROID_PERIOD_VOXELS = 16
MIN_SHEET_VOXELS = 2  # two line widths (0.8 mm): no slice holds single-line islands


def min_level(period: int, sheet_voxels: int = MIN_SHEET_VOXELS) -> float:
    """Smallest gyroid level whose sheet |g| < level is `sheet_voxels` thick: thickness ~ 2 level P / (2 pi * 1.2)."""
    return sheet_voxels * 2 * np.pi * 1.2 / (2 * period)


@dataclass
class Curve:
    """Monotone map gyroid level -> effective z modulus for one (stiff, soft) pair."""
    stiff: Material
    soft: Material
    levels: np.ndarray
    moduli: np.ndarray

    def level_for(self, target: np.ndarray) -> np.ndarray:
        lo, hi = self.moduli[0], self.moduli[-1]
        t = np.clip(target, lo, hi)
        level = np.interp(np.log(t), np.log(self.moduli), self.levels)
        if len(self.levels) > 1:  # between solid soft (level 0) and the thinnest sheet: snap to the nearer one
            thin, e_thin = self.levels[1], self.moduli[1]
            gap = level < thin
            snap_up = np.log(t) > 0.5 * (np.log(lo) + np.log(e_thin))
            level = np.where(gap, np.where(snap_up, thin, 0.0), level)
        return level


def curves_from_catalogue(rows: list[dict], ladder: list[Material], period: int = GYROID_PERIOD_VOXELS) -> list[Curve]:
    """One curve per neighbouring rung pair of the ladder, from catalogue gyroid rows (monotone envelope).

    Levels thinner than two line widths at this period are dropped except for the pure soft phase at level 0, which prints as solid.
    """
    out = []
    for soft, stiff in zip(ladder[:-1], ladder[1:]):
        sel = sorted((r for r in rows if r["family"] == "gyroid" and r["stiff"] == stiff.name and r["soft"] == soft.name),
                     key=lambda r: r["param"])
        sel = [r for r in sel if r["param"] >= min_level(period)]
        if not sel:
            raise ValueError(f"catalogue has no gyroid rows for {stiff.name} in {soft.name}")
        lv = np.array([0.0] + [r["param"] for r in sel] + [2.0])
        ez = np.array([max(soft.modulus, 1e-3)] + [r["Ez"] for r in sel] + [stiff.modulus])
        ez = np.maximum.accumulate(ez)
        keep = np.concatenate([[True], np.diff(ez) > 1e-9 * ez[-1]])
        out.append(Curve(stiff, soft, lv[keep], ez[keep]))
    return out


def gyroid_field(shape: tuple[int, int, int], period: int = GYROID_PERIOD_VOXELS) -> np.ndarray:
    axes = [(np.arange(s) + 0.5) / period * 2 * np.pi for s in shape]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    return np.abs(np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x))


def assign(inside: np.ndarray, target: np.ndarray, ladder: list[Material], curves: list[Curve],
           period: int = GYROID_PERIOD_VOXELS) -> np.ndarray:
    """Per-voxel ladder index (-1 outside the part). `target` is the modulus in MPa per voxel."""
    g = gyroid_field(inside.shape, period)
    moduli = np.array([max(m.modulus, 1e-3) for m in ladder])
    t = np.clip(target, moduli[0], moduli[-1])
    rung = np.clip(np.searchsorted(moduli, t, side="right") - 1, 0, len(ladder) - 2)
    out = np.full(inside.shape, -1, int)
    for k, curve in enumerate(curves):
        sel = inside & (rung == k)
        if not sel.any():
            continue
        level = curve.level_for(t[sel])
        out[sel] = np.where(g[sel] < level, k + 1, k)
    return out


def apply_skin(labels: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Give every boundary voxel left as air (label 0) the softest printed material (label 1).

    A lattice must not open onto the outside, or the slicer sees a porous surface it cannot wall.
    """
    padded = np.pad(solid, 1)
    interior = np.ones_like(solid, dtype=bool)
    for axis in range(3):
        for shift in (-1, 1):
            interior &= np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
    out = labels.copy()
    out[solid & ~interior & (labels == 0)] = 1
    return out
