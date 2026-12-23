"""Dependency-free solid voxelization of a closed triangle mesh, one z-ray per (x, y) column."""
from __future__ import annotations

import numpy as np


# Rays run a hair off the voxel centres, so that none meets a mesh edge head-on and counts it twice.
RAY = (1.7e-5, 2.9e-5)


def voxelize(vertices: np.ndarray, faces: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean occupancy grid and its origin (mm, the min corner) for a closed mesh.

    Solid is where the winding number isn't zero, so overlapping shells stay solid; columns whose faces
    disagree about which way is out fall back to parity."""
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    shape = np.maximum(np.ceil((hi - lo) / pitch).astype(int), 1)
    cx = lo[0] + (np.arange(shape[0]) + 0.5 + RAY[0]) * pitch
    cy = lo[1] + (np.arange(shape[1]) + 0.5 + RAY[1]) * pitch
    cz = lo[2] + (np.arange(shape[2]) + 0.5) * pitch
    hits: list[list[tuple[float, int]]] = [[] for _ in range(shape[0] * shape[1])]
    tri = vertices[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    for t in range(len(faces)):
        xs, ys = tri[t, :, 0], tri[t, :, 1]
        i0, i1 = np.searchsorted(cx, xs.min()), np.searchsorted(cx, xs.max(), side="right")
        j0, j1 = np.searchsorted(cy, ys.min()), np.searchsorted(cy, ys.max(), side="right")
        if i0 >= i1 or j0 >= j1:
            continue
        px, py = np.meshgrid(cx[i0:i1], cy[j0:j1], indexing="ij")
        v0, v1, v2 = a[t], b[t], c[t]
        d = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
        if abs(d) < 1e-12:
            continue
        w0 = ((v1[1] - v2[1]) * (px - v2[0]) + (v2[0] - v1[0]) * (py - v2[1])) / d
        w1 = ((v2[1] - v0[1]) * (px - v2[0]) + (v0[0] - v2[0]) * (py - v2[1])) / d
        w2 = 1 - w0 - w1
        ok = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = w0 * v0[2] + w1 * v1[2] + w2 * v2[2]
        for ii, jj, zz in zip(*np.nonzero(ok), z[ok]):
            hits[(i0 + ii) * shape[1] + (j0 + jj)].append((zz, 1 if d < 0 else -1))
    grid = np.zeros(shape, bool)
    for idx, zs in enumerate(hits):
        if len(zs) < 2:
            continue
        zs.sort(key=lambda hit: hit[0])
        i, j = divmod(idx, shape[1])
        outward = sum(w for _, w in zs) == 0
        wind = 0
        for n, ((z0, w), (z1, _)) in enumerate(zip(zs, zs[1:])):
            wind += w if outward else 1 - 2 * (n % 2)
            if wind:
                grid[i, j] |= (cz >= z0) & (cz <= z1)
    return grid, lo
