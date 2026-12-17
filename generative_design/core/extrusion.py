"""Subvoxel contours and diagnostics for extruded design fields."""

from __future__ import annotations

import math

import manifold3d
import numpy as np
import pyvista as pv
import trimesh
from scipy import ndimage
from skimage.measure import find_contours, points_in_poly
from skimage.morphology import skeletonize

from generative_design.solver.problem import VoxelDomain


def section_metrics(mask: np.ndarray, spacing: tuple[float, float]) -> dict[str, object]:
    """Measure enclosed openings and approximate medial-axis widths in a 2D slice."""
    section = np.asarray(mask, dtype=bool)
    holes = ndimage.binary_fill_holes(section) & ~section
    _, count = ndimage.label(holes)
    widths = 2.0 * ndimage.distance_transform_edt(section, sampling=spacing)[
        skeletonize(section)
    ]
    return {
        "openings": int(count),
        "width_median_mm": float(np.median(widths)) if widths.size else None,
        "width_p10_mm": float(np.percentile(widths, 10)) if widths.size else None,
    }


def mesh_section_metrics(
    mesh: trimesh.Trimesh, domain: VoxelDomain, axis: int, layer: int
) -> dict[str, object]:
    """Sample a watertight mesh on the specified grid-cell-center section."""
    plane = tuple(i for i in range(3) if i != axis)
    shape = tuple(domain.shape[i] for i in plane)
    coordinates = np.indices(shape).reshape(2, -1).T
    points = np.empty((len(coordinates), 3), dtype=np.float64)
    for column, component in enumerate(plane):
        points[:, component] = (
            domain.origin_mm[component]
            + (coordinates[:, column] + 0.5) * domain.spacing_mm[component]
        )
    points[:, axis] = domain.origin_mm[axis] + (layer + 0.5) * domain.spacing_mm[axis]
    surface = pv.wrap(mesh)
    cloud = pv.PolyData(points)
    if hasattr(cloud, "select_interior_points"):
        selection = cloud.select_interior_points(
            surface, method="cell_locator", locator_tolerance=0.0, check_surface=True
        )
        selected = selection["selected_points"]
    else:
        selection = cloud.select_enclosed_points(surface, tolerance=0.0, check_surface=True)
        selected = selection["SelectedPoints"]
    mask = np.asarray(selected, dtype=bool).reshape(shape)
    return section_metrics(mask, tuple(domain.spacing_mm[i] for i in plane))


def _smooth_contour(points: np.ndarray, sigma_mm: float, spacing_mm: float) -> np.ndarray:
    if sigma_mm <= 0 or len(points) < 4:
        return points
    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 0:
        return points
    count = max(8, math.ceil(cumulative[-1] / (spacing_mm * 0.5)))
    positions = np.arange(count) * cumulative[-1] / count
    sampled = np.column_stack([
        np.interp(positions, cumulative, closed[:, axis]) for axis in (0, 1)
    ])
    sigma = sigma_mm * count / cumulative[-1]
    return ndimage.gaussian_filter1d(sampled, sigma=sigma, axis=0, mode="wrap")


def _contour_mask(contours: list[np.ndarray], shape: tuple[int, int],
                  spacing: tuple[float, float], origin: tuple[float, float]) -> np.ndarray:
    coordinates = np.indices(shape).reshape(2, -1).T
    points = np.asarray(origin) + (coordinates + 0.5) * np.asarray(spacing)
    selected = np.zeros(len(points), dtype=bool)
    for contour in contours:
        selected ^= points_in_poly(points, contour)
    return selected.reshape(shape)


def extrude_density_contour(
    density: np.ndarray,
    domain: VoxelDomain,
    axis: int,
    level: float,
    smoothing_voxels: float,
) -> tuple[trimesh.Trimesh, list[dict[str, object]]]:
    """Extract and extrude a constant-axis scalar field; reject nonuniform fields."""
    design = domain.design_mask
    assert design is not None
    counts = design.sum(axis=axis)
    active = counts > 0
    low = np.min(np.where(design, density, np.inf), axis=axis)
    high = np.max(np.where(design, density, -np.inf), axis=axis)
    if np.any((high - low)[active] > 1e-8):
        raise ValueError("Die projizierte Dichte ist entlang der Extrusionsachse nicht konstant.")
    field = np.zeros(counts.shape, dtype=np.float64)
    field[active] = np.sum(np.where(design, density, 0.0), axis=axis)[active] / counts[active]
    plane_axes = tuple(i for i in range(3) if i != axis)
    spacing = tuple(domain.spacing_mm[i] for i in plane_axes)
    origin = tuple(domain.origin_mm[i] for i in plane_axes)
    contours = []
    for contour in find_contours(np.pad(field, 1), level):
        if len(contour) < 4:
            continue
        points = np.asarray(origin) + (contour[:-1] - 0.5) * np.asarray(spacing)
        if len(points) >= 3:
            contours.append(points)
    if not contours:
        raise ValueError("Die Dichte besitzt keine geschlossene Isolinie.")
    thickness_indices = np.flatnonzero(np.any(design, axis=plane_axes))
    start = domain.origin_mm[axis] + thickness_indices[0] * domain.spacing_mm[axis]
    thickness = (thickness_indices[-1] - thickness_indices[0] + 1) * domain.spacing_mm[axis]
    stages = []
    cross = manifold3d.CrossSection(contours, manifold3d.FillRule.EvenOdd)
    if cross.is_empty():
        raise ValueError("Die extrahierten Isolinien ergeben keine gültige Kontur.")
    for name in ("Isolinie", "Konturglättung", "Vereinfachung"):
        if name == "Konturglättung" and smoothing_voxels:
            smoothed = [
                _smooth_contour(points, smoothing_voxels * min(spacing), min(spacing))
                for points in contours
            ]
            cross = manifold3d.CrossSection(smoothed, manifold3d.FillRule.EvenOdd)
        elif name == "Vereinfachung":
            cross = cross.simplify(min(spacing) * 0.1)
        if cross.is_empty():
            raise ValueError(f"{name} hat die gesamte Kontur entfernt.")
        polygons = [np.asarray(polygon) for polygon in cross.to_polygons()]
        mask = _contour_mask(polygons, field.shape, spacing, origin)
        stages.append({
            "stage": name,
            **section_metrics(mask, spacing),
            "volume_mm3": float(cross.area() * thickness),
            "volume_basis": "Extrusion vor Schnitt und Union",
        })
    solid = cross.extrude(float(thickness))
    if solid.status() != manifold3d.Error.NoError:
        raise ValueError(f"Konturextrusion fehlgeschlagen: {solid.status()}")
    raw = solid.to_mesh()
    vertices = np.asarray(raw.vert_properties, dtype=np.float64)[:, :3]
    world = np.empty_like(vertices)
    world[:, plane_axes[0]] = vertices[:, 0]
    world[:, plane_axes[1]] = vertices[:, 1]
    world[:, axis] = vertices[:, 2] + start
    mesh = trimesh.Trimesh(vertices=world, faces=np.asarray(raw.tri_verts), process=True)
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("Konturextrusion ergab kein geschlossenes Volumen.")
    return mesh, stages
