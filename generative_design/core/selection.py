"""Geometry helpers for interactive surface selection."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
import math

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def connected_face_group(
    mesh: trimesh.Trimesh,
    seed_face: int,
    *,
    normal_tolerance_degrees: float = 10.0,
    plane_tolerance_ratio: float = 0.01,
) -> set[int]:
    """Return adjacent faces in the same approximately planar surface patch."""
    if not 0 <= seed_face < len(mesh.faces):
        raise IndexError(f"Face index {seed_face} is outside the model.")

    seed_normal = mesh.face_normals[seed_face]
    seed_center = mesh.triangles_center[seed_face]
    mesh_scale = float(np.linalg.norm(mesh.extents))
    plane_tolerance = mesh_scale * plane_tolerance_ratio
    minimum_normal_dot = float(np.cos(np.deg2rad(normal_tolerance_degrees)))
    adjacency: list[list[int]] = [[] for _ in mesh.faces]
    for first, second in mesh.face_adjacency:
        adjacency[int(first)].append(int(second))
        adjacency[int(second)].append(int(first))

    group = {seed_face}
    pending = deque([seed_face])
    while pending:
        face_index = pending.popleft()
        for neighbor in adjacency[face_index]:
            if neighbor in group:
                continue
            normal_dot = abs(float(np.dot(mesh.face_normals[neighbor], seed_normal)))
            if not np.isfinite(normal_dot) or normal_dot < minimum_normal_dot:
                continue
            offset = abs(float(np.dot(mesh.triangles_center[neighbor] - seed_center, seed_normal)))
            if offset > plane_tolerance:
                continue
            group.add(neighbor)
            pending.append(neighbor)
    return group


def connected_smooth_face_group(
    mesh: trimesh.Trimesh,
    seed_face: int,
    *,
    normal_tolerance_degrees: float = 60.0,
) -> set[int]:
    """Return a connected smooth patch, such as the inside wall of a hole."""
    if not 0 <= seed_face < len(mesh.faces):
        raise IndexError(f"Face index {seed_face} is outside the model.")

    minimum_normal_dot = float(np.cos(np.deg2rad(normal_tolerance_degrees)))
    adjacency: list[list[int]] = [[] for _ in mesh.faces]
    for first, second in mesh.face_adjacency:
        adjacency[int(first)].append(int(second))
        adjacency[int(second)].append(int(first))

    group = {seed_face}
    pending = deque([seed_face])
    while pending:
        face_index = pending.popleft()
        for neighbor in adjacency[face_index]:
            if neighbor in group:
                continue
            normal_dot = abs(
                float(np.dot(mesh.face_normals[neighbor], mesh.face_normals[face_index]))
            )
            if np.isfinite(normal_dot) and normal_dot >= minimum_normal_dot:
                group.add(neighbor)
                pending.append(neighbor)
    return group


def selected_bore_diameters(
    mesh: trimesh.Trimesh, face_groups: Iterable[Iterable[int]]
) -> tuple[float, ...]:
    """Estimate diameters of clearly cylindrical inward-facing selected patches."""
    diameters: list[float] = []
    adjacency = mesh.face_adjacency
    for group in face_groups:
        faces = np.asarray(sorted(set(group)), dtype=np.int64)
        if not faces.size:
            continue
        if faces[0] < 0 or faces[-1] >= len(mesh.faces):
            raise IndexError("A selected face is outside the mesh.")
        lookup = np.full(len(mesh.faces), -1, dtype=np.int64)
        lookup[faces] = np.arange(faces.size)
        edges = lookup[adjacency]
        edges = edges[np.all(edges >= 0, axis=1)]
        graph = coo_matrix(
            (np.ones(2 * len(edges)), (
                np.concatenate((edges[:, 0], edges[:, 1])),
                np.concatenate((edges[:, 1], edges[:, 0])),
            )),
            shape=(faces.size, faces.size),
        ).tocsr()
        _, labels = connected_components(graph, directed=False)
        for label in np.flatnonzero(np.bincount(labels) >= 12):
            diameter = _cylindrical_bore_diameter(mesh, faces[labels == label])
            if diameter is not None:
                diameters.append(diameter)
    return tuple(diameters)


def _cylindrical_bore_diameter(
    mesh: trimesh.Trimesh, faces: np.ndarray
) -> float | None:
    if faces.size < 12:
        return None
    normals = mesh.face_normals[faces]
    areas = mesh.area_faces[faces]
    if np.sum(areas) <= 0:
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(
        (normals * areas[:, None]).T @ normals / np.sum(areas)
    )
    if eigenvalues[1] <= 0 or eigenvalues[0] > 0.35 * eigenvalues[1]:
        return None
    axis = eigenvectors[:, 0]
    transverse_faces = faces[np.abs(normals @ axis) < 0.1]
    if transverse_faces.size < 12:
        return None
    reference = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, reference)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    vertices = mesh.vertices[np.unique(mesh.faces[transverse_faces])]
    projected = np.column_stack((vertices @ u, vertices @ v))
    origin = np.mean(projected, axis=0)
    shifted = projected - origin
    fit = np.column_stack((2 * shifted, np.ones(len(shifted))))
    coefficients, _, rank, _ = np.linalg.lstsq(
        fit, np.sum(shifted * shifted, axis=1), rcond=None
    )
    if rank != 3:
        return None
    center = origin + coefficients[:2]
    centers = mesh.triangles_center[transverse_faces]
    radial = np.column_stack((centers @ u, centers @ v)) - center
    radii = np.linalg.norm(radial, axis=1)
    if np.any(radii <= np.finfo(float).eps):
        return None
    normals_2d = np.column_stack(
        (mesh.face_normals[transverse_faces] @ u, mesh.face_normals[transverse_faces] @ v)
    )
    inward = np.sum(normals_2d * radial, axis=1) / radii < -0.9
    if np.count_nonzero(inward) < 12:
        return None
    inner_radii = radii[inward]
    radius = float(np.mean(inner_radii))
    if radius <= 0 or np.max(np.abs(inner_radii - radius)) > 0.03 * radius:
        return None
    angles = np.sort(np.arctan2(radial[inward, 1], radial[inward, 0]))
    gaps = np.diff(np.concatenate((angles, [angles[0] + 2 * math.pi])))
    if np.max(gaps) > math.pi / 2:
        return None
    inner_vertices = mesh.vertices[np.unique(mesh.faces[transverse_faces[inward]])]
    inner_projected = np.column_stack((inner_vertices @ u, inner_vertices @ v))
    vertex_radii = np.linalg.norm(inner_projected - center, axis=1)
    return 2.0 * float(np.mean(vertex_radii))


def point_in_polygon(point: tuple[float, float], polygon: np.ndarray) -> bool:
    """Return whether a 2D point lies inside a polygon."""
    x, y = point
    inside = False
    previous_x, previous_y = polygon[-1]
    for current_x, current_y in polygon:
        if (current_y > y) != (previous_y > y):
            crossing_x = (previous_x - current_x) * (
                (y - current_y) / (previous_y - current_y)
            ) + current_x
            if x < crossing_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside
