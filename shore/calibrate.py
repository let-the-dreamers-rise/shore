"""Measured filament moduli: a three-point bend test, and a catalogue rescaled to its result.

At a fixed gyroid level and fixed Poisson ratios, Ez / E_soft depends only on the contrast E_stiff / E_soft.
`contrast.json` holds that ratio at five contrasts per level, so new moduli need no new simulation.
A lattice in air scales with its one material.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

from .cells import build, parameter_sweep
from .homogenize import modulus_z
from .materials import PETG, PLA, TPU85A, TPU95A, Material

OUT = Path(__file__).with_name("contrast.json")
GRAVITY = 9.80665
CELL_VOXELS = 12
MAX_FACTOR = 2.0                    # a measured modulus may be half to twice the built-in one


def bend_modulus(mass_g: float, sag_mm: float, span_mm: float, width_mm: float, height_mm: float) -> float:
    """Young's modulus (MPa) from the sag at mid-span under a hung mass: E = F L^3 / (48 sag I)."""
    values = (mass_g, sag_mm, span_mm, width_mm, height_mm)
    if not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError("Every measurement must be a number above 0.")
    if sag_mm > span_mm / 10:
        raise ValueError("The bar sags more than a tenth of the span, where the bending formula stops holding. Use less weight.")
    inertia = width_mm * height_mm ** 3 / 12
    return mass_g / 1000 * GRAVITY * span_mm ** 3 / (48 * sag_mm * inertia)


def check_moduli(measured: dict[str, float], materials: dict[str, Material]) -> dict[str, Material]:
    """The materials with measured moduli in place; raises if one is unknown, implausible or out of order."""
    out = dict(materials)
    for name, e in measured.items():
        if name not in materials or materials[name].modulus == 0:
            raise ValueError(f"No filament is called {name!r}.")
        base = materials[name].modulus
        if not (isinstance(e, (int, float)) and base / MAX_FACTOR <= e <= base * MAX_FACTOR):
            raise ValueError(f"{name}: {e} MPa is outside {base / MAX_FACTOR:.4g} to {base * MAX_FACTOR:.4g} MPa. Check the measurement.")
        out[name] = replace(materials[name], modulus=float(e))
    order = sorted(materials, key=lambda n: materials[n].modulus)
    for soft, stiff in zip(order[:-1], order[1:]):
        if out[soft].modulus >= out[stiff].modulus:
            raise ValueError(f"{soft} can't be as stiff as {stiff}. Check both measurements.")
    return out


def rescale(rows: list[dict], contrast: list[dict], base: dict[str, Material], materials: dict[str, Material]) -> list[dict]:
    """The gyroid rows of a catalogue made with `base`, with Ez for the moduli in `materials`."""
    table = {(r["stiff"], r["soft"], r["param"]): r for r in contrast}
    out = []
    for r in rows:
        if r["family"] != "gyroid":
            continue
        stiff, soft = materials[r["stiff"]].modulus, materials[r["soft"]].modulus
        if soft == 0:
            ez = r["Ez"] * stiff / base[r["stiff"]].modulus
        else:
            t = table[r["stiff"], r["soft"], r["param"]]
            ez = soft * float(np.exp(np.interp(np.log(stiff / soft), np.log(t["contrast"]), np.log(t["ratio"]))))
        out.append({**r, "Ez": ez})
    return out


def _contrast_row(args: tuple[Material, Material, float]) -> dict:
    stiff, soft, level = args
    c0 = stiff.modulus / soft.modulus
    contrasts = sorted({max(1.0, c0 * f) for f in (0.25, 0.5, 1.0, 2.0, 4.0)})
    cell = build("gyroid", CELL_VOXELS, level)
    ratio = [modulus_z(cell, [c, 1.0], [stiff.poisson, soft.poisson]) for c in contrasts]
    return {"stiff": stiff.name, "soft": soft.name, "param": level, "contrast": contrasts, "ratio": ratio}


def main() -> None:
    jobs = [(stiff, soft, level) for stiff, soft in combinations((PLA, PETG, TPU95A, TPU85A), 2)
            for level in parameter_sweep("gyroid", CELL_VOXELS)]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_contrast_row, jobs))
    OUT.write_text(json.dumps({"rows": rows}, separators=(",", ":")))
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
