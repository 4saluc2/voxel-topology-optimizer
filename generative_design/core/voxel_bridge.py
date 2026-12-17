"""Conversions between triangle meshes, voxel domains, and replacement meshes."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import permutations, product
from itertools import product

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from trimesh.smoothing import laplacian_calculation

from generative_design.solver.problem import VoxelDomain, node_numbering
from generative_design.core.extrusion import (
    extrude_density_contour, mesh_section_metrics, section_metrics,
)

MAX_VOXEL_CELLS = 10_000


class MeshBridgeError(ValueError):
    """Raised when mesh/voxel conversion or Boolean replacement fails."""


class DisconnectedDesignError(MeshBridgeError):
    """The selected design does not connect the support and load anchors."""


class EmptyDesignError(MeshBridgeError):
    """The selected threshold removes all design material."""


def _stl_precision_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    result = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32).astype(np.float64),
        faces=mesh.faces.copy(),
        process=True,
    )
    result.update_faces(result.nondegenerate_faces())
    result.remove_unreferenced_vertices()
    return result


def voxelize_mesh(
    mesh: trimesh.Trimesh,
    pitch_mm: float,
    max_cells: int = MAX_VOXEL_CELLS,
) -> VoxelDomain:
    """Voxelize and fill a watertight triangle mesh on an axis-aligned grid."""
    if not math.isfinite(pitch_mm) or pitch_mm <= 0:
        raise ValueError("Voxel size must be a positive finite value in millimeters.")
    if (
        isinstance(max_cells, bool)
        or not isinstance(max_cells, (int, np.integer))
        or max_cells < 1
        or max_cells > np.iinfo(np.int64).max
    ):
        raise ValueError("Maximum voxel cell count must be a positive integer.")
    max_cells = int(max_cells)
    if not mesh.is_watertight:
        raise MeshBridgeError("Voxelization requires a watertight input mesh.")
    scaled_extents = mesh.extents / pitch_mm
    if not np.isfinite(scaled_extents).all() or np.any(
        scaled_extents > max_cells
    ):
        raise MeshBridgeError(
            f"Requested grid exceeds the {max_cells:,}-cell limit. "
            "Increase voxel size."
        )
    estimated_shape = tuple(math.ceil(float(axis)) + 2 for axis in scaled_extents)
    estimated_cells = math.prod(estimated_shape)
    if estimated_cells > max_cells:
        raise MeshBridgeError(
            f"Requested grid is estimated at {estimated_cells:,} cells; "
            f"the current solver limit is {max_cells:,}. Increase voxel size "
            "or raise the voxel cell limit."
        )
    try:
        voxels = mesh.voxelized(pitch_mm, method="subdivide").fill()
    except Exception as exc:
        raise MeshBridgeError(f"Could not voxelize the model: {exc}") from exc

    transform = np.asarray(voxels.transform, dtype=np.float64)
    spacing = np.diag(transform[:3, :3])
    if not np.allclose(transform[:3, :3], np.diag(spacing)):
        raise MeshBridgeError("Voxel grid must be axis-aligned.")
    if not np.allclose(spacing, pitch_mm):
        raise MeshBridgeError("Voxelizer returned an unexpected cell spacing.")
    actual_cells = math.prod(int(size) for size in voxels.matrix.shape)
    if actual_cells > max_cells:
        raise MeshBridgeError(
            f"Voxel grid contains {actual_cells:,} cells; "
            f"the current solver limit is {max_cells:,}. Increase voxel size "
            "or raise the voxel cell limit."
        )
    origin = transform[:3, 3] - spacing / 2.0
    try:
        return VoxelDomain(
            solid_mask=np.asarray(voxels.matrix, dtype=bool),
            spacing_mm=tuple(spacing),
            origin_mm=tuple(origin),
        )
    except ValueError as exc:
        raise MeshBridgeError(f"Invalid voxelization result: {exc}") from exc


def selected_faces_to_voxels(
    mesh: trimesh.Trimesh,
    domain: VoxelDomain,
    face_indices: set[int] | frozenset[int],
    depth_mm: float | None = None,
) -> np.ndarray:
    """Select solid voxel cells within ``depth_mm`` of the chosen mesh faces.

    With no depth supplied, a single cell layer is selected using half the
    voxel-cell diagonal. This gives surface-face selections a defined 3D band.
    """
    selected = _validated_face_indices(mesh, face_indices)
    depth = (
        0.5 * float(np.linalg.norm(domain.spacing_mm))
        if depth_mm is None
        else float(depth_mm)
    )
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("Design-space depth must be positive and finite.")
    indices = np.argwhere(domain.solid_mask)
    centers = np.asarray(domain.origin_mm) + (indices + 0.5) * np.asarray(
        domain.spacing_mm
    )
    distances = distances_to_selected_faces(mesh, selected, centers)
    result = np.zeros(domain.shape, dtype=bool)
    result[tuple(indices.T)] = distances <= depth + 1e-9
    return result


def selected_faces_to_node_ids(
    mesh: trimesh.Trimesh,
    domain: VoxelDomain,
    face_indices: set[int] | frozenset[int],
) -> np.ndarray:
    """Map selected triangle vertices and centers to nearby active voxel nodes."""
    selected = _validated_face_indices(mesh, face_indices)
    node_ids, node_points = active_voxel_nodes(domain)
    points = mesh.vertices[mesh.faces[np.asarray(sorted(selected), dtype=np.int64)]]
    points = np.concatenate((points.reshape(-1, 3), mesh.triangles_center[list(selected)]))
    tree = cKDTree(node_points)
    distances, nearest = tree.query(points, workers=-1)
    maximum_distance = float(np.linalg.norm(domain.spacing_mm)) + 1e-9
    if np.any(distances > maximum_distance):
        raise MeshBridgeError(
            "Selected faces could not be mapped to nearby voxel nodes; "
            "try a smaller voxel size."
        )
    return np.unique(node_ids[np.asarray(nearest, dtype=np.int64)])


def voxel_mask_to_mesh(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
) -> trimesh.Trimesh:
    """Reconstruct a closed triangle mesh from occupied voxel cells."""
    occupied = np.asarray(mask, dtype=bool)
    if occupied.ndim != 3 or not occupied.any():
        raise MeshBridgeError("Cannot reconstruct an empty or non-3D voxel mask.")
    spacing = np.asarray(spacing_mm, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Mesh reconstruction requires three positive voxel sizes.")
    padded = np.pad(occupied, 1, mode="constant", constant_values=False)
    try:
        vertices, faces, _, _ = marching_cubes(
            padded.astype(np.float32), level=0.5, spacing=tuple(spacing)
        )
    except (RuntimeError, ValueError) as exc:
        raise MeshBridgeError(f"Marching Cubes failed: {exc}") from exc
    vertices += np.asarray(origin_mm, dtype=np.float64) - 0.5 * spacing
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not result.is_watertight:
        raise MeshBridgeError("Marching Cubes did not produce a watertight mesh.")
    if result.volume < 0:
        result.invert()
    return result


def voxel_field_to_mesh(
    field: np.ndarray,
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
    *,
    level: float = 0.5,
    smoothing_sigma_voxels: float = 0.0,
) -> trimesh.Trimesh:
    """Reconstruct an isosurface from a scalar voxel field."""
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise MeshBridgeError("Cannot reconstruct a non-finite or non-3D voxel field.")
    if not np.isfinite(level):
        raise ValueError("Isosurface level must be finite.")
    if not math.isfinite(smoothing_sigma_voxels) or smoothing_sigma_voxels < 0:
        raise ValueError("Smoothing sigma must be finite and non-negative.")
    if not float(np.min(values)) < level < float(np.max(values)):
        raise MeshBridgeError("The voxel field does not cross the requested isosurface.")

    spacing, origin = _validated_mesh_grid(spacing_mm, origin_mm)
    if smoothing_sigma_voxels:
        values = ndimage.gaussian_filter(
            values,
            sigma=float(smoothing_sigma_voxels),
            mode="constant",
            cval=0.0,
        )
    padded = np.pad(values, 1, mode="constant", constant_values=0.0)
    try:
        vertices, faces, _, _ = marching_cubes(
            padded.astype(np.float32), level=level, spacing=tuple(spacing)
        )
    except (RuntimeError, ValueError) as exc:
        raise MeshBridgeError(f"Marching Cubes failed: {exc}") from exc
    vertices += origin - 0.5 * spacing
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not result.is_watertight:
        raise MeshBridgeError("Marching Cubes did not produce a watertight mesh.")
    if result.volume < 0:
        result.invert()
    return result


def _validated_mesh_grid(
    spacing_mm: tuple[float, float, float],
    origin_mm: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    spacing = np.asarray(spacing_mm, dtype=np.float64)
    origin = np.asarray(origin_mm, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Mesh reconstruction requires three positive voxel sizes.")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Mesh reconstruction requires a finite three-dimensional origin.")
    return spacing, origin


def replace_design_space(
    original_mesh: trimesh.Trimesh,
    domain: VoxelDomain,
    optimized_density: np.ndarray,
    threshold: float = 0.5,
    smoothing_sigma_voxels: float = 0.0,
    minimum_component_voxels: int = 1,
    minimum_hole_voxels: int = 0,
    taubin_iterations: int = 0,
    support_anchor_mask: np.ndarray | None = None,
    load_anchor_mask: np.ndarray | None = None,
    target_volume_fraction: float | None = None,
    target_volume_tolerance: float = 0.005,
    cancel_check: Callable[[], bool] | None = None,
    extrusion_axis: int | None = None,
    minimum_component_fraction: float | None = None,
    taubin_max_volume_loss: float = 0.02,
    _smooth_generated_only: bool = False,
) -> trimesh.Trimesh:
    """Subtract the voxel design region and union its optimized reconstruction.

    Boolean operations use the required Manifold backend. Geometry outside
    the cut remains from the original mesh; the cut itself is voxel-tolerant.
    """
    if not original_mesh.is_watertight:
        raise MeshBridgeError("Boolean replacement requires a watertight original mesh.")
    density = np.asarray(optimized_density, dtype=np.float64)
    if density.shape != domain.shape or not np.isfinite(density).all():
        raise ValueError("Optimized density must be a finite array matching the voxel grid.")
    if np.any((density < 0) | (density > 1)):
        raise ValueError("Optimized densities must be in the range [0, 1].")
    if not math.isfinite(taubin_max_volume_loss) or not 0 <= taubin_max_volume_loss < 1:
        raise ValueError("Taubin maximum volume loss must be finite and in [0, 1).")
    if target_volume_fraction is not None:
        return _match_design_volume(
            original_mesh, domain, density, target_volume_fraction,
            smoothing_sigma_voxels, minimum_component_voxels, minimum_hole_voxels,
            taubin_iterations, support_anchor_mask, load_anchor_mask,
            target_volume_tolerance, cancel_check, extrusion_axis, minimum_component_fraction,
            taubin_max_volume_loss,
        )
    if not 0 <= threshold <= 1:
        raise ValueError("Density threshold must be between zero and one.")
    if not math.isfinite(smoothing_sigma_voxels) or smoothing_sigma_voxels < 0:
        raise ValueError("Smoothing sigma must be finite and non-negative.")
    if extrusion_axis not in (None, 0, 1, 2):
        raise ValueError("Extrusion axis must be 0, 1, 2, or None.")
    if minimum_component_fraction is not None:
        if not math.isfinite(minimum_component_fraction) or not 0 <= minimum_component_fraction <= 1:
            raise ValueError("Relative minimum component size must be between zero and one.")
        minimum_component_voxels = max(
            minimum_component_voxels,
            math.ceil(minimum_component_fraction * np.count_nonzero(
                domain.design_mask & (density >= threshold)
            )),
        )
    if (
        isinstance(taubin_iterations, bool)
        or not isinstance(taubin_iterations, (int, np.integer))
        or taubin_iterations < 0
    ):
        raise ValueError("Taubin smoothing iterations must be a non-negative integer.")
    design_mask = domain.design_mask
    assert design_mask is not None
    component_mask = threshold_design_space(
        density,
        domain,
        threshold,
        minimum_component_voxels=minimum_component_voxels,
        minimum_hole_voxels=0,
        support_anchor_mask=support_anchor_mask,
        load_anchor_mask=load_anchor_mask,
    )
    optimized_mask = component_mask
    if minimum_hole_voxels:
        optimized_mask = threshold_design_space(
            density, domain, threshold,
            minimum_component_voxels=minimum_component_voxels,
            minimum_hole_voxels=minimum_hole_voxels,
            support_anchor_mask=support_anchor_mask,
            load_anchor_mask=load_anchor_mask,
        )
    if not optimized_mask.any():
        raise EmptyDesignError(
            "The optimized design space is empty at this threshold; "
            "use a lower density threshold or a larger volume fraction."
        )
    cut_mesh = voxel_mask_to_mesh(
        design_mask, domain.spacing_mm, domain.origin_mm
    )
    warnings = []
    metric_axis = 1 if extrusion_axis is None else extrusion_axis
    metric_layer = domain.shape[metric_axis] // 2
    plane = tuple(axis for axis in range(3) if axis != metric_axis)
    plane_spacing = tuple(domain.spacing_mm[axis] for axis in plane)
    stages = []
    for label, mask in (
        ("Dichteschwellwert", design_mask & (density >= threshold)),
        (f"Zusammenhang (Minimum {minimum_component_voxels} Voxel)", component_mask),
        (f"Hohlraumfüllung (Maximum {minimum_hole_voxels} Voxel)", optimized_mask),
    ):
        stages.append({
            "stage": label,
            **section_metrics(np.take(mask, metric_layer, axis=metric_axis), plane_spacing),
            "volume_mm3": float(np.count_nonzero(mask) * math.prod(domain.spacing_mm)),
            "volume_basis": "Designvoxel, ohne Erhaltungsgeometrie",
        })

    def warn_changes(before: dict, after: dict) -> None:
        if after["openings"] < before["openings"]:
            warnings.append(f"{after['stage']}: Öffnungen im Schnitt verschwunden oder verbunden.")
        for key, label in (
            ("width_median_mm", "mediane Wandstärke"),
            ("width_p10_mm", "10. Perzentil der Wandstärke"),
        ):
            old, new = before[key], after[key]
            if old is not None and new is not None and old > 0 and new > 1.2 * old:
                warnings.append(f"{after['stage']}: {label} im Schnitt um mehr als 20 % gestiegen.")

    warn_changes(stages[0], stages[1])
    warn_changes(stages[1], stages[2])
    field = np.where(design_mask, density, 0.0)
    if extrusion_axis is not None:
        counts = design_mask.sum(axis=extrusion_axis)
        active = counts > 0
        low = np.min(np.where(design_mask, density, np.inf), axis=extrusion_axis)
        high = np.max(np.where(design_mask, density, -np.inf), axis=extrusion_axis)
        uniform = not np.any((high - low)[active] > 1e-8)
    else:
        uniform = False
    if uniform:
        selected_plane = np.any(optimized_mask, axis=extrusion_axis)
        selected = np.broadcast_to(np.expand_dims(selected_plane, extrusion_axis), domain.shape)
        field[design_mask & selected & (density < threshold)] = 1.0
        field[design_mask & ~selected & (density >= threshold)] = 0.0
        try:
            generated_mesh, contour_stages = extrude_density_contour(
                field, domain, extrusion_axis, threshold, smoothing_sigma_voxels
            )
        except ValueError as exc:
            raise MeshBridgeError(f"Konturextrusion fehlgeschlagen: {exc}") from exc
        warn_changes(stages[-1], contour_stages[0])
        for before, after in zip(contour_stages, contour_stages[1:]):
            warn_changes(before, after)
        stages.extend(contour_stages)
        if taubin_iterations:
            vertices, faces = trimesh.remesh.subdivide_to_size(
                generated_mesh.vertices, generated_mesh.faces,
                3.0 * min(domain.spacing_mm), max_iter=20,
            )
            refined_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
            if not refined_mesh.is_watertight or not np.isclose(
                refined_mesh.volume, generated_mesh.volume, rtol=1e-7, atol=1e-9
            ):
                raise MeshBridgeError("Netzverfeinerung vor Taubin hat das Volumen verändert.")
            generated_mesh = refined_mesh
        mode = "2D-Konturextrusion"
    else:
        if extrusion_axis is not None:
            warnings.append(
                "3D-Fallback: Die projizierte Dichte ist entlang der Extrusionsachse nicht konstant."
            )
        if smoothing_sigma_voxels:
            warnings.append("3D-Fallback: Konturglättung wurde nicht angewendet.")
        field[design_mask & ~optimized_mask & (density >= threshold)] = 0.0
        field[optimized_mask & (density < threshold)] = 1.0
        if np.min(field) < threshold < np.max(field):
            generated_mesh = voxel_field_to_mesh(
                field, domain.spacing_mm, domain.origin_mm, level=threshold
            )
        else:
            generated_mesh = voxel_mask_to_mesh(
                optimized_mask, domain.spacing_mm, domain.origin_mm
            )
        mode = "3D-Isosurface"
        isosurface_stage = {
            "stage": "3D-Isosurface",
            **mesh_section_metrics(generated_mesh, domain, metric_axis, metric_layer),
            "volume_mm3": float(generated_mesh.volume),
            "volume_basis": "Isosurface vor Schnitt und Union",
        }
        warn_changes(stages[-1], isosurface_stage)
        stages.append(isosurface_stage)
    try:
        remainder = trimesh.boolean.difference(
            [original_mesh, cut_mesh], engine="manifold", check_volume=True
        )
    except Exception as exc:
        raise MeshBridgeError(f"Boolean mesh replacement failed: {exc}") from exc

    def combine(candidate: trimesh.Trimesh) -> trimesh.Trimesh:
        try:
            clipped = trimesh.boolean.intersection(
                [candidate, original_mesh], engine="manifold", check_volume=True
            )
            if not isinstance(clipped, trimesh.Trimesh) or not len(clipped.faces):
                raise MeshBridgeError("Optimized geometry does not intersect the original model.")
            components = [clipped]
            if isinstance(remainder, trimesh.Trimesh) and len(remainder.faces):
                components.insert(0, remainder)
            elif remainder is not None and not isinstance(remainder, trimesh.Trimesh):
                components[:0] = list(remainder.geometry.values())
            combined = trimesh.boolean.union(components, engine="manifold", check_volume=True)
        except Exception as exc:
            raise MeshBridgeError(f"Boolean mesh replacement failed: {exc}") from exc
        if not isinstance(combined, trimesh.Trimesh) or len(combined.faces) == 0:
            raise MeshBridgeError("Boolean replacement produced no mesh.")
        return combined

    result = combine(generated_mesh)
    initial_volume = float(result.volume)
    if not math.isfinite(initial_volume) or initial_volume <= 0:
        raise MeshBridgeError("Die generierte Geometrie besitzt kein gültiges Volumen.")
    pre_taubin = {
        "stage": "Boolean vor Taubin",
        **mesh_section_metrics(result, domain, metric_axis, metric_layer),
        "volume_mm3": initial_volume,
        "volume_basis": "Gesamtes Netz inklusive Erhaltungsgeometrie",
    }
    warn_changes(stages[-1], pre_taubin)
    stages.append(pre_taubin)
    laplacian = laplacian_calculation(generated_mesh) if taubin_iterations else None
    initial_result = result
    initial_components = sum(
        component.volume > 0 for component in result.split(only_watertight=False)
    ) if taubin_iterations else 0
    pair_count = (taubin_iterations + 1) // 2
    if taubin_iterations % 2:
        warnings.append(
            f"Taubin: {taubin_iterations} Teilschritte auf {2 * pair_count} "
            "für vollständige Schrittpaare aufgerundet."
        )
    reduced_pairs = 0
    for pair in range(pair_count):
        accepted = False
        start_vertices = np.asarray(generated_mesh.vertices).copy()
        for attempt in range(10):
            if cancel_check is not None and cancel_check():
                from generative_design.solver.simp import OptimizationCancelledError
                raise OptimizationCancelledError("Topology optimization was cancelled.")
            candidate = generated_mesh.copy()
            vertices = start_vertices.copy()
            strength = 0.5 / (2 ** attempt)
            for coefficient in (strength, -strength):
                vertices += coefficient * (laplacian.dot(vertices) - vertices)
            candidate.vertices = vertices
            if not candidate.is_watertight:
                continue
            trial = combine(candidate)
            loss = 1.0 - float(trial.volume) / initial_volume
            if not math.isfinite(loss):
                raise MeshBridgeError("Taubin-Glättung abgebrochen: ungültiges Volumen.")
            if not trial.is_watertight or loss > taubin_max_volume_loss:
                continue
            components = sum(
                component.volume > 0 for component in trial.split(only_watertight=False)
            )
            if components > initial_components:
                continue
            generated_mesh = candidate
            result = trial
            reduced_pairs += int(attempt > 0)
            accepted = True
            break
        if not accepted:
            warnings.append(
                f"Taubin: nach {pair} von {pair_count} Schrittpaaren beendet; "
                "kein weiterer zulässiger Glättungsschritt gefunden."
            )
            break
    if reduced_pairs:
        warnings.append(
            f"Taubin: Glättungsstärke bei {reduced_pairs} Schrittpaaren "
            "zur Einhaltung von Volumen und Zusammenhang reduziert."
        )
    original_volume = float(result.volume)
    stl_result = _stl_precision_mesh(result)
    if not np.isclose(stl_result.volume, original_volume, rtol=1e-6, atol=1e-8):
        raise MeshBridgeError("Die STL-Genauigkeit verändert das Geometrievolumen unzulässig.")
    if stl_result.is_watertight:
        result = stl_result
    elif uniform:
        raise MeshBridgeError("Die Konturgeometrie ist bei STL-Genauigkeit nicht wasserdicht.")
    else:
        warnings.append(
            "Die 3D-Geometrie ist wasserdicht, kann aber durch STL-Rundung undicht werden; "
            "STL-Export vor Verwendung prüfen."
        )
    taubin_change = float(result.volume / initial_volume - 1.0)
    if taubin_change < -taubin_max_volume_loss:
        fallback = _stl_precision_mesh(initial_result)
        if not fallback.is_watertight or float(fallback.volume) / initial_volume < 1 - taubin_max_volume_loss:
            raise MeshBridgeError(
                "STL-Rundung überschreitet die Taubin-Volumengrenze auch ohne Glättung."
            )
        result = fallback
        taubin_change = float(result.volume / initial_volume - 1.0)
        warnings.append("Taubin: wegen STL-Rundung auf den ungeglätteten Zustand zurückgesetzt.")
    if not result.is_watertight:
        raise MeshBridgeError("Boolean replacement produced a non-watertight mesh.")
    if (
        not _smooth_generated_only
        and support_anchor_mask is not None
        and load_anchor_mask is not None
        and sum(component.volume > 0 for component in result.split(only_watertight=False)) != 1
    ):
        warnings.append(
            "Die Geometrie enthält getrennte Materialkörper; "
            "die Verbindung zwischen Lager und Last ist nicht sichergestellt."
        )
    result.metadata["reconstruction_mode"] = mode
    post_taubin = {
        "stage": "Taubin",
        **mesh_section_metrics(result, domain, metric_axis, metric_layer),
        "volume_mm3": float(result.volume),
        "volume_basis": "Gesamtes Netz inklusive Erhaltungsgeometrie",
    }
    warn_changes(pre_taubin, post_taubin)
    stages.append(post_taubin)
    result.metadata["postprocess_stages"] = stages
    result.metadata["postprocess_warnings"] = warnings
    result.metadata["taubin_volume_change"] = taubin_change
    result.metadata["postprocess_section_axis"] = metric_axis
    result.metadata["postprocess_section_layer"] = metric_layer
    return result


def _match_design_volume(
    original_mesh: trimesh.Trimesh,
    domain: VoxelDomain,
    density: np.ndarray,
    target: float,
    smoothing_sigma_voxels: float,
    minimum_component_voxels: int,
    minimum_hole_voxels: int,
    taubin_iterations: int,
    support_anchor_mask: np.ndarray | None,
    load_anchor_mask: np.ndarray | None,
    tolerance: float,
    cancel_check: Callable[[], bool] | None,
    extrusion_axis: int | None,
    minimum_component_fraction: float | None,
    taubin_max_volume_loss: float,
) -> trimesh.Trimesh:
    """Search reconstructed geometry volume while keeping the original remainder."""
    if not math.isfinite(target) or not 0 < target < 1:
        raise ValueError("Target design volume fraction must be between zero and one.")
    if not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("Design volume tolerance must be between zero and one.")
    assert domain.design_mask is not None
    cut = voxel_mask_to_mesh(domain.design_mask, domain.spacing_mm, domain.origin_mm)
    remainder = trimesh.boolean.difference(
        [original_mesh, cut], engine="manifold", check_volume=True
    )
    if remainder is None:
        remainder_volume = 0.0
    elif isinstance(remainder, trimesh.Trimesh):
        remainder_volume = float(remainder.volume) if len(remainder.faces) else 0.0
    else:
        raise MeshBridgeError("Could not measure the preserved geometry volume.")
    design_volume = float(original_mesh.volume) - remainder_volume
    if not math.isfinite(design_volume) or design_volume <= 0:
        raise MeshBridgeError("The intersected design region has no measurable volume.")
    low, high = 0.0, 1.0
    best: tuple[float, trimesh.Trimesh, float, float] | None = None
    for _ in range(20):
        if cancel_check is not None and cancel_check():
            from generative_design.solver.simp import OptimizationCancelledError
            raise OptimizationCancelledError("Topology optimization was cancelled.")
        level = (low + high) / 2.0
        try:
            candidate = replace_design_space(
                original_mesh, domain, density, level,
                smoothing_sigma_voxels, minimum_component_voxels,
                minimum_hole_voxels, taubin_iterations,
                support_anchor_mask, load_anchor_mask,
                extrusion_axis=extrusion_axis,
                minimum_component_fraction=minimum_component_fraction,
                taubin_max_volume_loss=taubin_max_volume_loss,
                cancel_check=cancel_check,
                _smooth_generated_only=True,
            )
        except (DisconnectedDesignError, EmptyDesignError):
            high = level
            continue
        fraction = (float(candidate.volume) - remainder_volume) / design_volume
        error = abs(fraction - target)
        if best is None or error < best[0]:
            best = (error, candidate, fraction, level)
        if error <= tolerance:
            break
        if fraction > target:
            low = level
        else:
            high = level
    if best is None or best[0] > tolerance:
        details = "" if best is None else f" Bestes Ergebnis: {best[2]:.2%}."
        raise MeshBridgeError(
            f"Das Geometrie-Zielvolumen {target:.2%} wurde bei der "
            f"Schwellwertsuche unter Beibehaltung der Lastpfade nicht erreicht."
            f"{details} Toleranz: {tolerance:.2%} des Designraums."
        )
    _, result, achieved, level = best
    if support_anchor_mask is not None and load_anchor_mask is not None:
        material_components = [
            component for component in result.split(only_watertight=False)
            if component.volume > 0
        ]
        if len(material_components) != 1:
            raise MeshBridgeError(
                "The reconstructed geometry has disconnected components; "
                "the requested volume cannot be accepted."
            )
    result.metadata["design_volume_fraction"] = achieved
    result.metadata["design_volume_target"] = target
    result.metadata["design_volume_tolerance"] = tolerance
    result.metadata["design_volume_threshold"] = level
    return result


def threshold_design_space(
    density: np.ndarray,
    domain: VoxelDomain,
    threshold: float = 0.5,
    *,
    minimum_component_voxels: int = 1,
    minimum_hole_voxels: int = 0,
    support_anchor_mask: np.ndarray | None = None,
    load_anchor_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Threshold a density field and retain only reinforced base-connected cells."""
    values = np.asarray(density, dtype=np.float64)
    if values.shape != domain.shape or not np.isfinite(values).all():
        raise ValueError("Density must be finite and match the voxel grid.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Density values must be in the range [0, 1].")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Density threshold must be between zero and one.")
    design_mask = domain.design_mask
    assert design_mask is not None
    selected = design_mask & (values >= threshold)
    selected = _reinforce_design_connections(
        selected, domain.solid_mask, design_mask
    )
    selected = _keep_base_connected_components(
        selected, domain.solid_mask, design_mask
    )
    return _clean_design_mask(
        selected,
        design_mask,
        domain.solid_mask,
        minimum_component_voxels,
        minimum_hole_voxels,
        support_anchor_mask,
        load_anchor_mask,
    )


def _clean_design_mask(
    mask: np.ndarray,
    design_mask: np.ndarray,
    solid_mask: np.ndarray,
    minimum_component_voxels: int,
    minimum_hole_voxels: int,
    support_anchor_mask: np.ndarray | None,
    load_anchor_mask: np.ndarray | None,
) -> np.ndarray:
    if (
        isinstance(minimum_component_voxels, bool)
        or not isinstance(minimum_component_voxels, (int, np.integer))
        or minimum_component_voxels < 1
    ):
        raise ValueError("Minimum component size must be a positive voxel count.")
    if (
        isinstance(minimum_hole_voxels, bool)
        or not isinstance(minimum_hole_voxels, (int, np.integer))
        or minimum_hole_voxels < 0
    ):
        raise ValueError("Minimum hole size must be a non-negative voxel count.")

    result = np.asarray(mask, dtype=bool).copy()
    structure = ndimage.generate_binary_structure(3, 1)
    labels, component_count = ndimage.label(result, structure=structure)
    if component_count:
        component_sizes = np.bincount(labels.ravel(), minlength=component_count + 1)
        keep = component_sizes >= int(minimum_component_voxels)
        keep[0] = False
        if support_anchor_mask is not None or load_anchor_mask is not None:
            support = _validated_anchor_mask(support_anchor_mask, result.shape)
            load = _validated_anchor_mask(load_anchor_mask, result.shape)
            if support is not None and load is not None:
                connected_material = (solid_mask & ~design_mask) | result
                connected_labels, _ = ndimage.label(
                    connected_material, structure=structure
                )
                support_labels = np.unique(connected_labels[support & connected_material])
                load_labels = np.unique(connected_labels[load & connected_material])
                linked_labels = np.intersect1d(
                    support_labels[support_labels != 0],
                    load_labels[load_labels != 0],
                )
                if support_labels.size and load_labels.size and not linked_labels.size:
                    raise DisconnectedDesignError(
                        "The thresholded design has no connected material path "
                        "between the selected supports and loads."
                    )
                if linked_labels.size:
                    result &= np.isin(connected_labels, linked_labels)
                    labels, component_count = ndimage.label(result, structure=structure)
                    component_sizes = np.bincount(
                        labels.ravel(), minlength=component_count + 1
                    )
                    keep = component_sizes >= int(minimum_component_voxels)
                    keep[0] = False
            anchored = np.zeros(component_count + 1, dtype=bool)
            for anchors in (support, load):
                if anchors is not None:
                    anchor_labels = np.unique(labels[anchors & result])
                    anchored[anchor_labels[anchor_labels != 0]] = True
            keep |= anchored
        result &= keep[labels]

    if minimum_hole_voxels == 0 or not result.any():
        return result
    void = design_mask & ~result
    hole_labels, hole_count = ndimage.label(void, structure=structure)
    if not hole_count:
        return result
    hole_sizes = np.bincount(hole_labels.ravel(), minlength=hole_count + 1)
    open_to_exterior = ndimage.binary_dilation(
        ~solid_mask, structure=structure
    ) | _grid_boundary_mask(result.shape)
    open_labels = np.unique(hole_labels[open_to_exterior & void])
    fill = (hole_sizes <= int(minimum_hole_voxels))
    fill[0] = False
    fill[open_labels] = False
    result |= fill[hole_labels] & void
    return result


def _validated_anchor_mask(
    mask: np.ndarray | None,
    expected_shape: tuple[int, int, int],
) -> np.ndarray | None:
    if mask is None:
        return None
    values = np.asarray(mask, dtype=bool)
    if values.shape != expected_shape:
        raise ValueError("Anchor masks must match the voxel grid.")
    return values


def _grid_boundary_mask(shape: tuple[int, int, int]) -> np.ndarray:
    boundary = np.zeros(shape, dtype=bool)
    for axis, size in enumerate(shape):
        for index in {0, size - 1}:
            selector = [slice(None)] * 3
            selector[axis] = index
            boundary[tuple(selector)] = True
    return boundary


def _bridge_diagonal_connections(
    mask: np.ndarray, solid_mask: np.ndarray, design_mask: np.ndarray
) -> np.ndarray:
    """Bridge only diagonal components that are one voxel from retained material."""
    occupied = np.asarray(mask, dtype=bool)
    bridged = occupied.copy()
    base = solid_mask & ~design_mask
    face_structure = ndimage.generate_binary_structure(3, 1)

    while True:
        labels, component_count = ndimage.label(bridged, structure=face_structure)
        if component_count == 0:
            return bridged
        base_boundary = design_mask & ndimage.binary_dilation(
            base, structure=face_structure
        )
        attached_labels = np.unique(labels[base_boundary & bridged])
        attached_labels = attached_labels[attached_labels != 0]
        attached = np.isin(labels, attached_labels)
        reference = base | attached
        if not reference.any():
            return bridged

        bridged_labels: set[int] = set()
        for point in np.argwhere(bridged & ~attached):
            component_label = int(labels[tuple(point)])
            if component_label in bridged_labels:
                continue
            for offset in product((-1, 0, 1), repeat=3):
                axes = [axis for axis, step in enumerate(offset) if step]
                if len(axes) < 2:
                    continue
                target = point + np.asarray(offset, dtype=np.int64)
                if np.any(target < 0) or np.any(target >= np.asarray(mask.shape)):
                    continue
                if not reference[tuple(target)]:
                    continue
                for order in permutations(axes):
                    current = point.copy()
                    path: list[tuple[int, int, int]] = []
                    valid_path = True
                    for axis in order[:-1]:
                        current[axis] += offset[axis]
                        cell = tuple(int(value) for value in current)
                        if design_mask[cell]:
                            path.append(cell)
                        elif not solid_mask[cell]:
                            valid_path = False
                            break
                    if valid_path and path:
                        for cell in path:
                            bridged[cell] = True
                        bridged_labels.add(component_label)
                        break
                if component_label in bridged_labels:
                    break
        if not bridged_labels:
            return bridged


def _reinforce_design_connections(
    mask: np.ndarray, solid_mask: np.ndarray, design_mask: np.ndarray
) -> np.ndarray:
    """Bridge diagonal voxel contacts without deleting occupied design cells."""
    return _bridge_diagonal_connections(mask, solid_mask, design_mask)


def _keep_base_connected_components(
    mask: np.ndarray, solid_mask: np.ndarray, design_mask: np.ndarray
) -> np.ndarray:
    """Keep 6-connected design components that touch retained, non-design solid."""
    structure = ndimage.generate_binary_structure(3, 1)
    labels, component_count = ndimage.label(mask, structure=structure)
    if component_count == 0:
        return np.zeros_like(mask, dtype=bool)

    non_design_solid = solid_mask & ~design_mask
    base_boundary = design_mask & ndimage.binary_dilation(
        non_design_solid, structure=structure
    )
    if not base_boundary.any():
        return mask

    attached_labels = np.unique(labels[base_boundary & mask])
    attached_labels = attached_labels[attached_labels != 0]
    if attached_labels.size:
        return np.isin(labels, attached_labels)

    component_sizes = np.bincount(labels.ravel(), minlength=component_count + 1)
    component_sizes[0] = 0
    largest_label = int(np.argmax(component_sizes))
    return labels == largest_label


def _validated_face_indices(
    mesh: trimesh.Trimesh, face_indices: set[int] | frozenset[int]
) -> np.ndarray:
    selected = np.asarray(sorted(face_indices), dtype=np.int64)
    if selected.size == 0:
        raise ValueError("Select at least one mesh face.")
    if np.any(selected < 0) or np.any(selected >= len(mesh.faces)):
        raise IndexError("A selected face index is outside the mesh.")
    return selected


def distances_to_selected_faces(
    mesh: trimesh.Trimesh, selected: np.ndarray, points: np.ndarray
) -> np.ndarray:
    triangles = mesh.triangles[selected]
    tree = cKDTree(triangles.mean(axis=1))
    candidate_count = min(8, len(triangles))
    distances = np.empty(len(points), dtype=np.float64)
    chunk_size = 8192
    for start in range(0, len(points), chunk_size):
        end = min(start + chunk_size, len(points))
        _, candidates = tree.query(points[start:end], k=candidate_count, workers=-1)
        candidates = np.asarray(candidates, dtype=np.int64).reshape(end - start, -1)
        candidate_triangles = triangles[candidates].reshape(-1, 3, 3)
        candidate_points = np.repeat(points[start:end], candidate_count, axis=0)
        closest = trimesh.triangles.closest_point(candidate_triangles, candidate_points)
        pair_distances = np.linalg.norm(
            (closest - candidate_points).reshape(end - start, candidate_count, 3),
            axis=2,
        )
        distances[start:end] = np.min(pair_distances, axis=1)
    return distances


def active_voxel_nodes(domain: VoxelDomain) -> tuple[np.ndarray, np.ndarray]:
    """Return node IDs and world coordinates used by active solid voxels."""
    node_mask = np.zeros(
        tuple(size + 1 for size in domain.shape), dtype=bool
    )
    for offset in (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ):
        slices = tuple(
            slice(offset[axis], offset[axis] + domain.shape[axis])
            for axis in range(3)
        )
        node_mask[slices] |= domain.solid_mask
    indices = np.argwhere(node_mask)
    grid = node_numbering(domain.shape)
    points = np.asarray(domain.origin_mm) + indices * np.asarray(domain.spacing_mm)
    return grid[tuple(indices.T)], points
