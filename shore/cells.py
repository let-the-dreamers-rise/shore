"""Printable periodic microstructure families. A cell is an (n, n, n) array: 0 = stiff phase, 1 = soft phase.

Voxels are 0.4 mm cubes (one line width, two 0.2 mm layers), so one voxel is the smallest printable feature.
"""
from __future__ import annotations

import numpy as np

FAMILIES = ("pillar", "plate", "gyroid", "dither")


def pillar(n: int, width: int) -> np.ndarray:
    """Square z-pillars of the stiff phase, `width` voxels wide, one per cell."""
    cell = np.ones((n, n, n), int)
    cell[:width, :width, :] = 0
    return cell


def plate(n: int, thickness: int) -> np.ndarray:
    """Horizontal stiff plates, `thickness` voxels thick, one per cell."""
    cell = np.ones((n, n, n), int)
    cell[:, :, :thickness] = 0
    return cell


def gyroid(n: int, level: float) -> np.ndarray:
    """Gyroid sheet |sin x cos y + sin y cos z + sin z cos x| < level as the stiff phase (interlaced, bicontinuous)."""
    t = (np.arange(n) + 0.5) / n * 2 * np.pi
    x, y, z = np.meshgrid(t, t, t, indexing="ij")
    g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    return np.where(np.abs(g) < level, 0, 1)


def dither(n: int, fraction: float, seed: int = 0) -> np.ndarray:
    """Independent random voxels; the reference that shows why naive dithering is unpredictable."""
    return np.where(np.random.default_rng(seed).random((n, n, n)) < fraction, 0, 1)


def build(family: str, n: int, param: float, seed: int = 0) -> np.ndarray:
    if family == "pillar":
        return pillar(n, int(param))
    if family == "plate":
        return plate(n, int(param))
    if family == "gyroid":
        return gyroid(n, float(param))
    if family == "dither":
        return dither(n, float(param), seed)
    raise ValueError(f"unknown family {family!r}; choose one of {FAMILIES}")


def parameter_sweep(family: str, n: int) -> list[float]:
    if family in ("pillar", "plate"):
        return list(range(1, n))
    if family == "gyroid":
        return [round(v, 3) for v in np.linspace(0.05, 1.45, 15)]
    return [round(v, 3) for v in np.linspace(0.05, 0.95, 10)]
