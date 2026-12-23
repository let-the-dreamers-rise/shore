"""Periodic voxel finite-element homogenization of multi-material microstructures.

A cell is an (n, n, n) integer array of phase ids. Each phase has a Young's modulus
and Poisson ratio. Six periodic unit-strain load cases give the effective 6x6
stiffness C; the effective modulus along z is 1 / S[2, 2] with S = inv(C).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

_NODES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                   [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)


def _iso_c(e: float, nu: float) -> np.ndarray:
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    mu = e / (2 * (1 + nu))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[np.arange(3), np.arange(3)] = lam + 2 * mu
    c[np.arange(3, 6), np.arange(3, 6)] = mu
    return c


@lru_cache(maxsize=None)
def _b_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Strain-displacement matrices at the 8 Gauss points of a unit hex, and weights."""
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    s = 2 * _NODES - 1
    bs, ws = [], []
    for a in g:
        for b in g:
            for c in g:
                xi = np.array([a, b, c])
                dn = np.stack([
                    s[:, 0] * (1 + s[:, 1] * xi[1]) * (1 + s[:, 2] * xi[2]),
                    s[:, 1] * (1 + s[:, 0] * xi[0]) * (1 + s[:, 2] * xi[2]),
                    s[:, 2] * (1 + s[:, 0] * xi[0]) * (1 + s[:, 1] * xi[1]),
                ], axis=1) / 8.0
                jac = dn.T @ _NODES
                dnx = dn @ np.linalg.inv(jac).T
                bm = np.zeros((6, 24))
                for i in range(8):
                    x, y, z = dnx[i]
                    bm[0, 3 * i], bm[1, 3 * i + 1], bm[2, 3 * i + 2] = x, y, z
                    bm[3, 3 * i], bm[3, 3 * i + 1] = y, x
                    bm[4, 3 * i + 1], bm[4, 3 * i + 2] = z, y
                    bm[5, 3 * i], bm[5, 3 * i + 2] = z, x
                bs.append(bm)
                ws.append(np.linalg.det(jac))
    return np.array(bs), np.array(ws)


def _element_matrices(e: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Element stiffness Ke (24x24) and Fe = sum B^T C w (24x6) for a unit voxel."""
    bs, ws = _b_matrices()
    c = _iso_c(e, nu)
    ke = np.einsum("gij,jk,gkl,g->il", bs.transpose(0, 2, 1), c, bs, ws)
    fe = np.einsum("gij,jk,g->ik", bs.transpose(0, 2, 1), c, ws)
    return ke, fe


def effective_stiffness(cell: np.ndarray, moduli: list[float], poisson: list[float]) -> np.ndarray:
    """Return the effective 6x6 stiffness (Voigt notation, engineering shear) of a periodic cell.

    Phases with modulus 0 (air) are given 1e-6 of the stiffest phase so the system stays solvable.
    """
    n = cell.shape[0]
    if cell.shape != (n, n, n):
        raise ValueError(f"cell must be cubic, got shape {cell.shape}")
    emax = max(moduli)
    mats = [_element_matrices(max(e, 1e-6 * emax), nu) for e, nu in zip(moduli, poisson)]
    idx = np.arange(n)
    ii, jj, kk = np.meshgrid(idx, idx, idx, indexing="ij")
    ii, jj, kk = ii.ravel(), jj.ravel(), kk.ravel()
    off = _NODES.astype(int)
    node = ((ii[:, None] + off[:, 0]) % n) + n * ((jj[:, None] + off[:, 1]) % n) + n * n * ((kk[:, None] + off[:, 2]) % n)
    dofs = (3 * node[:, :, None] + np.arange(3)).reshape(len(ii), 24)
    phase = cell[ii, jj, kk]
    ke_all = np.stack([m[0] for m in mats])[phase]
    fe_all = np.stack([m[1] for m in mats])[phase]
    rows = np.repeat(dofs, 24, axis=1).ravel()
    cols = np.tile(dofs, (1, 24)).ravel()
    ndof = 3 * n ** 3
    k = sp.csr_matrix((ke_all.ravel(), (rows, cols)), shape=(ndof, ndof))
    f = np.zeros((ndof, 6))
    np.add.at(f, dofs.ravel(), fe_all.reshape(-1, 6))
    keep = np.arange(3, ndof)  # pin node 0 to remove rigid translation
    u = np.zeros((ndof, 6))
    solve = spl.factorized(k[keep][:, keep].tocsc())
    for case in range(6):
        u[keep, case] = solve(f[keep, case])
    bs, ws = _b_matrices()
    c_eff = np.zeros((6, 6))
    vol = float(n ** 3)
    for p, (e, nu) in enumerate(zip(moduli, poisson)):
        sel = phase == p
        if not sel.any():
            continue
        c = _iso_c(max(e, 1e-6 * emax), nu)
        ue = u[dofs[sel]]  # (m, 24, 6)
        strain = np.einsum("gij,mjk,g->mik", bs, ue, ws).sum(axis=0) / ws.sum() * ws.sum()
        # mean of (I - B u) over element volume, weighted by C
        c_eff += c @ (np.eye(6) * sel.sum() - strain)
    return c_eff / vol


def modulus_z(cell: np.ndarray, moduli: list[float], poisson: list[float]) -> float:
    """Effective Young's modulus along the build (z) axis, laterally free."""
    s = np.linalg.inv(effective_stiffness(cell, moduli, poisson))
    return float(1.0 / s[2, 2])
