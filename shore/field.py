"""Target stiffness fields from a small JSON spec, evaluated at voxel centres (mm).

Spec: {"base": E, "zones": [...]} where each zone is one of
  {"type": "gradient", "axis": "x|y|z", "from": E0, "to": E1}            spans the part's extent on that axis
  {"type": "sphere", "center": [x, y, z], "radius": r, "E": E, "blend": b}
  {"type": "box", "min": [x, y, z], "max": [x, y, z], "E": E, "blend": b}
Later zones win where they overlap, and a gradient covers the whole part, so put it first; `blend` (mm) feathers the edge in log-modulus.
"""
from __future__ import annotations

import numpy as np


def check(spec: dict) -> dict:
    """The spec itself, or a ValueError that says which entry is wrong."""
    def number(v, what: str) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise ValueError(f"{what} needs a number.")
        return v

    def positive(v, what: str) -> None:
        if number(v, what) <= 0:
            raise ValueError(f"{what} must be above 0 MPa.")

    def known(entry: dict, keys: tuple, what: str) -> None:
        for key in entry:
            if key not in keys:
                raise ValueError(f'{what} has an entry "{key}" that SHORE doesn\'t know. It takes {", ".join(keys)}.')

    if not isinstance(spec, dict) or not isinstance(spec.get("zones", []), list):
        raise ValueError('The zones file must look like {"base": 8, "zones": []}.')
    known(spec, ("base", "zones"), "The zones file")
    positive(spec.get("base"), '"base"')
    for n, zone in enumerate(spec.get("zones", []), 1):
        kind = zone.get("type") if isinstance(zone, dict) else None
        if kind == "gradient":
            if zone.get("axis") not in ("x", "y", "z"):
                raise ValueError(f"Zone {n}: the axis must be x, y or z.")
            positive(zone.get("from"), f'Zone {n} "from"')
            positive(zone.get("to"), f'Zone {n} "to"')
            known(zone, ("type", "axis", "from", "to"), f"Zone {n}")
            continue
        if kind not in ("sphere", "box"):
            raise ValueError(f"Zone {n}: the type must be gradient, sphere or box.")
        known(zone, ("type", *(("center", "radius") if kind == "sphere" else ("min", "max")), "E", "blend"), f"Zone {n}")
        for key in ("center",) if kind == "sphere" else ("min", "max"):
            if not isinstance(zone.get(key), list) or len(zone[key]) != 3:
                raise ValueError(f'Zone {n}: "{key}" needs three numbers.')
            for v in zone[key]:
                number(v, f'Zone {n} "{key}"')
        if kind == "sphere" and number(zone.get("radius"), f'Zone {n} "radius"') < 0:
            raise ValueError(f"Zone {n}: the radius can't be negative.")
        if kind == "box" and any(a > b for a, b in zip(zone["min"], zone["max"])):
            raise ValueError(f'Zone {n}: "min" is above "max".')
        positive(zone.get("E"), f'Zone {n} "E"')
        if number(zone.get("blend", 0), f'Zone {n} "blend"') < 0:
            raise ValueError(f"Zone {n}: the blend can't be negative.")
    return spec


def _feather(dist_outside: np.ndarray, blend: float) -> np.ndarray:
    if blend <= 0:
        return (dist_outside <= 0).astype(float)
    return np.clip(1 - dist_outside / blend, 0, 1)


def evaluate(spec: dict, centres: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    x, y, z = centres
    logf = np.full(np.broadcast(x, y, z).shape, np.log(float(spec["base"])))
    for zone in spec.get("zones", []):
        kind = zone["type"]
        if kind == "gradient":
            c = {"x": x, "y": y, "z": z}[zone["axis"]]
            c = np.broadcast_to(c, logf.shape)
            u = (c - c.min()) / max(np.ptp(c), 1e-9)
            logf = np.log(zone["from"]) + u * (np.log(zone["to"]) - np.log(zone["from"]))
        elif kind == "sphere":
            d = np.sqrt((x - zone["center"][0]) ** 2 + (y - zone["center"][1]) ** 2 + (z - zone["center"][2]) ** 2) - zone["radius"]
            w = _feather(d, zone.get("blend", 0.0))
            logf = (1 - w) * logf + w * np.log(zone["E"])
        elif kind == "box":
            lo, hi = np.array(zone["min"]), np.array(zone["max"])
            dx = np.maximum(np.maximum(lo[0] - x, x - hi[0]), 0)
            dy = np.maximum(np.maximum(lo[1] - y, y - hi[1]), 0)
            dz = np.maximum(np.maximum(lo[2] - z, z - hi[2]), 0)
            w = _feather(np.sqrt(dx ** 2 + dy ** 2 + dz ** 2), zone.get("blend", 0.0))
            logf = (1 - w) * logf + w * np.log(zone["E"])
        else:
            raise ValueError(f"unknown zone type {kind!r}; use gradient, sphere or box")
    return np.exp(logf)
