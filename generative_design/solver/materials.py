"""Isotropic material properties used by the voxel FEM solver."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Material:
    """Linear-elastic isotropic material in an N-mm unit system.

    Young's modulus is in MPa (N/mm²), and density is in kg/m³.
    """

    name: str
    young_modulus_mpa: float
    poisson_ratio: float
    density_kg_m3: float
    yield_strength_mpa: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Material name must not be empty.")
        values = (
            self.young_modulus_mpa,
            self.poisson_ratio,
            self.density_kg_m3,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Material properties must be finite.")
        if self.young_modulus_mpa <= 0 or self.density_kg_m3 <= 0:
            raise ValueError("Modulus and density must be greater than zero.")
        if not -1 < self.poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must be in the range (-1, 0.5).")
        if self.yield_strength_mpa is not None and (
            not math.isfinite(self.yield_strength_mpa)
            or self.yield_strength_mpa <= 0
        ):
            raise ValueError("Yield strength must be positive and finite.")


def material_preset(name: str) -> Material:
    """Return a fresh material preset for steel, aluminum, PLA, or PETG."""
    presets = {
        "steel": Material("Steel", 210_000.0, 0.30, 7_850.0, 250.0),
        "aluminum": Material("Aluminum", 69_000.0, 0.33, 2_700.0, 275.0),
        "aluminium": Material("Aluminum", 69_000.0, 0.33, 2_700.0, 275.0),
        "pla": Material("PLA", 3_500.0, 0.36, 1_240.0, 50.0),
        "petg": Material("PETG", 2_100.0, 0.38, 1_270.0, 45.0),
    }
    try:
        return presets[name.strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown material preset '{name}'. Choose steel, aluminum, PLA, or PETG."
        ) from exc


def generic_material() -> Material:
    """Return a normalized homogeneous isotropic material for shape optimization."""
    return Material("Generic isotropic", 1.0, 0.3, 1.0)
