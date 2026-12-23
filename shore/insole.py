"""Pressure-offloading insole: plantar pressure map -> insole stiffness map (Winkler model) -> voxel target field.

Model: at each point the foot's soft tissue (spring k_t = E_t / h_t) sits in series with an insole column
(k_i = E_i / h_i). On a baseline insole of uniform modulus E0, the measured pressure p0(x) fixes each
point's effective gap g(x) under a common foot displacement d. The design picks E_i(x) so that the same
foot, with the same total load, meets an even pressure, clipped to the stiffness range the loaded
filaments can reach. The forward solve then reports the pressure the compiled insole predicts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class FootModel:
    tissue_modulus: float = 1.0      # MPa, tangent modulus of plantar soft tissue at stance loads (assumption, see docs)
    tissue_thickness: float = 12.0   # mm
    insole_thickness: float = 8.0    # mm
    baseline_modulus: float = 1.0    # MPa, the uniform insole the pressure map was measured on
    bottom_out_strain: float = 0.5   # insole compression at which a lattice densifies and stops cushioning


def outline(nx: int, ny: int, length: float = 260.0, width: float = 100.0) -> tuple[np.ndarray, float]:
    """Boolean right-foot insole outline on an nx x ny grid covering length x width mm, and the cell size."""
    h = length / nx
    x = (np.arange(nx) + 0.5) * h / length            # 0 heel -> 1 toe
    y = (np.arange(ny) + 0.5) * h - width / 2          # mm, medial positive
    X, Y = np.meshgrid(x, y, indexing="ij")
    half = width / 2 * (0.62 + 0.38 * np.sin(np.pi * np.clip(X, 0, 1) ** 0.85)) * np.where(X > 0.93, np.sqrt(np.clip((1 - X) / 0.07, 0, 1)), 1)
    half = np.where(X < 0.06, half * np.sqrt(np.clip(X / 0.06, 0, 1)), half)
    lateral_arch = 1 - 0.18 * np.exp(-((X - 0.45) / 0.13) ** 2)
    inside = (Y < half) & (Y > -half * lateral_arch)
    return inside, h


def neuropathic_pressure(inside: np.ndarray, h: float, length: float = 260.0, width: float = 100.0) -> np.ndarray:
    """Illustrative barefoot-like plantar pressure (kPa) with heel, 1st/2nd metatarsal head and hallux peaks."""
    nx, ny = inside.shape
    x = (np.arange(nx) + 0.5) * h / length
    y = (np.arange(ny) + 0.5) * h - width / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    def bump(x0, y0, sx, sy, a):
        return a * np.exp(-((X - x0) / sx) ** 2 - ((Y - y0) / sy) ** 2)
    p = 60 + bump(0.12, 0, 0.07, 18, 320) + bump(0.70, 18, 0.05, 12, 680) + bump(0.70, 2, 0.05, 11, 420) \
        + bump(0.68, -22, 0.05, 10, 220) + bump(0.90, 20, 0.04, 10, 450) + bump(0.48, -28, 0.12, 9, 90)
    return np.where(inside, p, 0.0)


def _k(e: np.ndarray | float, t: float) -> np.ndarray | float:
    return np.asarray(e) / t


def _series(a, b):
    return 1 / (1 / a + 1 / b)


def design(p0: np.ndarray, inside: np.ndarray, foot: FootModel, e_min: float, e_max: float,
           iterations: int = 400, contour: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Insole modulus map (MPa) that evens out pressure within [e_min, e_max], and its predicted pressure (kPa).

    Multiplicative fixed point E <- E * (mean / p)^0.5 on the forward model, starting from a uniform e_max
    insole; it converges to the most even pressure the stiffness range allows.
    """
    e_map = np.where(inside, np.sqrt(e_min * e_max), 0.0)
    gap = baseline_gap(p0, inside, foot, contour)
    for _ in range(iterations):
        p = forward(p0, inside, foot, e_map, gap=gap)
        ratio = np.where(inside & (p > 0), p[inside].mean() / np.where(p > 0, p, 1), 1.0)
        e_map = np.where(inside, np.clip(e_map * ratio ** 0.5, e_min, e_max), 0.0)
    return e_map, forward(p0, inside, foot, e_map, gap=gap)


def _contact_pressure(c: np.ndarray, kt: float, ki: np.ndarray, cap: float) -> np.ndarray:
    """Pressure (MPa) for total compression c (mm) of tissue + insole in series, insole capped at `cap` mm."""
    ks = _series(kt, ki)
    c_star = cap * ki / ks                     # total compression at which the insole bottoms out
    return np.where(c <= c_star, ks * c, ki * cap + kt * (c - c_star))


def baseline_gap(p0: np.ndarray, inside: np.ndarray, foot: FootModel, contour: np.ndarray | None = None) -> np.ndarray:
    """Per-cell gap (mm) to first contact, inverted from the pressure measured on the flat baseline insole.

    `contour` (mm) raises the insole top surface, closing the foot's gap there first.
    """
    kt = _k(foot.tissue_modulus, foot.tissue_thickness)
    cap = foot.bottom_out_strain * foot.insole_thickness
    k0 = _k(foot.baseline_modulus, foot.insole_thickness)
    p = p0[inside] / 1000.0
    lo, hi = np.zeros_like(p), np.full_like(p, 1e3)
    for _ in range(60):
        mid = (lo + hi) / 2
        over = _contact_pressure(mid, kt, np.full_like(p, k0), cap) > p
        hi, lo = np.where(over, mid, hi), np.where(over, lo, mid)
    compress0 = (lo + hi) / 2
    gap = compress0.max() - compress0
    if contour is not None:
        gap = gap - contour[inside]
        gap = gap - gap.min()
    return gap


def forward(p0: np.ndarray, inside: np.ndarray, foot: FootModel, e_map: np.ndarray,
            contour: np.ndarray | None = None, gap: np.ndarray | None = None) -> np.ndarray:
    """Pressure (kPa) the same foot and total load produce on an insole with modulus map e_map."""
    kt = _k(foot.tissue_modulus, foot.tissue_thickness)
    cap = foot.bottom_out_strain * foot.insole_thickness
    if gap is None:
        gap = baseline_gap(p0, inside, foot, contour)
    total = p0[inside].sum() / 1000.0
    ki = _k(e_map[inside], foot.insole_thickness)
    def load(dd):
        return _contact_pressure(np.clip(dd - gap, 0, None), kt, ki, cap).sum() - total
    d = brentq(load, 0, gap.max() + 1e3)
    out = np.zeros(inside.shape)
    out[inside] = _contact_pressure(np.clip(d - gap, 0, None), kt, ki, cap) * 1000.0
    return out

def contact_gap(p0: np.ndarray, inside: np.ndarray, foot: FootModel) -> np.ndarray:
    """Gap (mm) between foot and a flat baseline insole at first contact, inferred from the pressure map.

    A total-contact insole raises its surface by this much so every region meets the foot together.
    """
    kt = _k(foot.tissue_modulus, foot.tissue_thickness)
    k0 = _series(kt, _k(foot.baseline_modulus, foot.insole_thickness))
    p = np.where(inside, p0, 0.0) / 1000.0
    return np.where(inside, (p[inside].max() - p) / k0, 0.0)
