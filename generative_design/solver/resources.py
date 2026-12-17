"""Profile-based memory estimates for voxel FEM workloads, not hard limits."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import psutil


GIB = 1024**3
MAX_OPTIMIZER_MEMORY_BYTES = 24 * GIB
MEMORY_WARNING_FRACTION = 0.70
_BASE_MEMORY_BYTES = int(0.1 * GIB)
_ASSEMBLY_CACHE_BYTES_PER_VOXEL = 24 * 24 * 8
_BYTES_PER_VOXEL = {
    "amg": 32 * 1024 + _ASSEMBLY_CACHE_BYTES_PER_VOXEL,
    "direct": 96 * 1024 + _ASSEMBLY_CACHE_BYTES_PER_VOXEL,
}


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated peak usage and available budget for a voxel grid."""

    grid_shape: tuple[int, int, int]
    voxel_count: int
    estimated_peak_bytes: int
    available_bytes: int
    budget_bytes: int
    recommended_voxel_size_mm: float

    @property
    def exceeds_budget(self) -> bool:
        return self.estimated_peak_bytes > self.budget_bytes


def estimate_grid_shape(
    extents_mm: Sequence[float],
    voxel_size_mm: float,
) -> tuple[int, int, int]:
    """Estimate the padded voxel grid used by the mesh voxelizer."""
    if not math.isfinite(voxel_size_mm) or voxel_size_mm <= 0:
        raise ValueError("Voxel size must be positive and finite.")
    if len(extents_mm) != 3 or any(
        not math.isfinite(float(extent)) or float(extent) <= 0
        for extent in extents_mm
    ):
        raise ValueError("Mesh extents must contain three positive finite values.")
    return tuple(
        math.ceil(float(extent) / voxel_size_mm) + 2
        for extent in extents_mm
    )


def estimate_solver_memory(
    grid_shape: tuple[int, int, int],
    voxel_size_mm: float,
    *,
    solver: str = "amg",
    available_bytes: int | None = None,
) -> MemoryEstimate:
    """Estimate peak RSS from profiling and apply the 70%-of-free-RAM rule."""
    if len(grid_shape) != 3 or any(
        isinstance(size, bool) or not isinstance(size, int) or size < 1
        for size in grid_shape
    ):
        raise ValueError("Grid shape must contain three positive integer sizes.")
    if not math.isfinite(voxel_size_mm) or voxel_size_mm <= 0:
        raise ValueError("Voxel size must be positive and finite.")
    if solver not in _BYTES_PER_VOXEL:
        raise ValueError("Solver memory estimate must use 'amg' or 'direct'.")
    available = (
        psutil.virtual_memory().available
        if available_bytes is None
        else available_bytes
    )
    if available < 1:
        raise ValueError("Available memory must be positive.")
    voxel_count = math.prod(grid_shape)
    bytes_per_voxel = _BYTES_PER_VOXEL[solver]
    estimated_peak = _BASE_MEMORY_BYTES + voxel_count * bytes_per_voxel
    budget = optimizer_memory_budget(available)
    safe_voxel_count = maximum_safe_voxel_cells(available, solver=solver)
    scale = max(1.0, (voxel_count / safe_voxel_count) ** (1.0 / 3.0))
    return MemoryEstimate(
        grid_shape=grid_shape,
        voxel_count=voxel_count,
        estimated_peak_bytes=estimated_peak,
        available_bytes=available,
        budget_bytes=budget,
        recommended_voxel_size_mm=voxel_size_mm * scale,
    )


def optimizer_memory_budget(available_bytes: int | None = None) -> int:
    """Return the lower of 24 GiB and 70% of currently available RAM."""
    available = (
        psutil.virtual_memory().available
        if available_bytes is None
        else available_bytes
    )
    if available < 1:
        raise ValueError("Available memory must be positive.")
    return min(MAX_OPTIMIZER_MEMORY_BYTES, int(available * MEMORY_WARNING_FRACTION))


def maximum_safe_voxel_cells(
    available_bytes: int | None = None,
    *,
    solver: str = "amg",
) -> int:
    """Return the voxel limit implied by the conservative memory budget."""
    if solver not in _BYTES_PER_VOXEL:
        raise ValueError("Solver memory estimate must use 'amg' or 'direct'.")
    budget = optimizer_memory_budget(available_bytes)
    return max(
        1,
        (budget - _BASE_MEMORY_BYTES) // _BYTES_PER_VOXEL[solver],
    )
