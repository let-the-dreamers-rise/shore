"""Filament elastic properties used by the compiler."""
from __future__ import annotations

from dataclasses import dataclass


def shore_a_to_modulus(shore_a: float) -> float:
    """Young's modulus in MPa from Shore A hardness (Gent 1958 relation), valid roughly 40-95 A."""
    return 0.0981 * (56 + 7.62336 * shore_a) / (0.137505 * (254 - 2.54 * shore_a))


@dataclass(frozen=True)
class Material:
    name: str
    modulus: float  # MPa, printed XY tensile modulus
    poisson: float


PLA = Material("PLA", 3500.0, 0.36)
PETG = Material("PETG", 2000.0, 0.38)
TPU95A = Material("TPU 95A", round(shore_a_to_modulus(95), 1), 0.48)
TPU85A = Material("TPU 85A", round(shore_a_to_modulus(85), 1), 0.48)
AIR = Material("air", 0.0, 0.0)
