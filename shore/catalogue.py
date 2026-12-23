"""Build the stiffness catalogue: for each material pair and family, rigid fraction -> effective moduli."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from .cells import FAMILIES, build, parameter_sweep
from .homogenize import effective_stiffness
from .materials import AIR, PETG, PLA, TPU85A, TPU95A, Material

CELL_VOXELS = 12
VOXEL_MM = 0.4
OUT = Path(__file__).with_name("catalogue.json")


def entry(stiff: Material, soft: Material, family: str, param: float, n: int = CELL_VOXELS) -> dict:
    cell = build(family, n, param)
    c = effective_stiffness(cell, [stiff.modulus, soft.modulus], [stiff.poisson, max(soft.poisson, 0.3)])
    s = np.linalg.inv(c)
    return {
        "stiff": stiff.name, "soft": soft.name, "family": family, "param": param,
        "fraction": float((cell == 0).mean()),
        "Ez": float(1 / s[2, 2]), "Ex": float(1 / s[0, 0]), "Gxz": float(1 / s[4, 4]),
    }


def _job(args):
    stiff, soft, fam, p, n = args
    return entry(stiff, soft, fam, p, n)


def build_catalogue(materials: list[Material], n: int = CELL_VOXELS, families: tuple[str, ...] = FAMILIES,
                    pairs: list[tuple[str, str]] | None = None, workers: int = 4) -> list[dict]:
    """Homogenise every (pair, family, parameter); pairs default to all stiff/soft combinations."""
    ordered = sorted(materials, key=lambda m: -m.modulus)
    jobs = []
    for stiff, soft in combinations(ordered, 2):
        if pairs is not None and (stiff.name, soft.name) not in pairs:
            continue
        for fam in families:
            if soft.modulus == 0 and fam in ("plate", "dither"):
                continue  # stiff islands floating in air carry no load
            jobs += [(stiff, soft, fam, p, n) for p in parameter_sweep(fam, n)]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_job, jobs))


def main() -> None:
    mats = [PLA, PETG, TPU95A, TPU85A, AIR]
    rows = build_catalogue(mats, families=("gyroid",))
    rows += build_catalogue(mats, families=("pillar", "plate", "dither"), pairs=[("PLA", "TPU 95A")])
    with open(OUT, "w") as f:
        json.dump({"cell_voxels": CELL_VOXELS, "voxel_mm": VOXEL_MM, "rows": rows}, f, indent=1)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
