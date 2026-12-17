"""Density-field and connected-component metrics for topology results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from generative_design.solver.problem import VoxelDomain


@dataclass(frozen=True)
class DensityDiagnostics:
    """Threshold and gray-density statistics over a voxel design domain."""

    design_voxel_count: int
    continuous_volume_fraction: float
    threshold_volume_fraction: float
    gray_voxel_count: int
    gray_fraction: float
    component_sizes_voxels: tuple[int, ...]
    minimum_web_width_voxels: float | None


def analyze_density(
    density: np.ndarray,
    domain: VoxelDomain,
    threshold: float = 0.5,
    gray_range: tuple[float, float] = (0.1, 0.9),
) -> DensityDiagnostics:
    """Measure density fractions, 6-connected components, and web thickness."""
    values = np.asarray(density, dtype=np.float64)
    if values.shape != domain.shape or not np.isfinite(values).all():
        raise ValueError("Density must be finite and match the voxel domain.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Density values must be in the range [0, 1].")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Density threshold must be between zero and one.")
    low, high = gray_range
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("Gray-density bounds must satisfy 0 <= low < high <= 1.")

    design = domain.design_mask
    assert design is not None
    design_values = values[design]
    if design_values.size == 0:
        raise ValueError("Cannot analyze a domain without design voxels.")

    thresholded = domain.solid_mask & (
        ~design | (values >= threshold)
    )
    labels, _ = ndimage.label(
        thresholded, structure=ndimage.generate_binary_structure(3, 1)
    )
    component_sizes = np.bincount(labels.ravel())[1:]
    ordered_sizes = tuple(
        int(size) for size in np.sort(component_sizes)[::-1]
    )

    design_material = design & (values >= threshold)
    web_width = _minimum_medial_width(design_material, domain.spacing_mm)
    gray = (design_values > low) & (design_values < high)
    return DensityDiagnostics(
        design_voxel_count=int(design_values.size),
        continuous_volume_fraction=float(np.mean(design_values)),
        threshold_volume_fraction=float(np.mean(design_values >= threshold)),
        gray_voxel_count=int(np.count_nonzero(gray)),
        gray_fraction=float(np.mean(gray)),
        component_sizes_voxels=ordered_sizes,
        minimum_web_width_voxels=web_width,
    )


def _minimum_medial_width(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> float | None:
    if not mask.any():
        return None
    minimum_spacing = min(spacing_mm)
    sampling = tuple(spacing / minimum_spacing for spacing in spacing_mm)
    distance = ndimage.distance_transform_edt(mask, sampling=sampling)
    skeleton = skeletonize(mask)
    if not skeleton.any():
        return None
    return float(2.0 * np.min(distance[skeleton]))
