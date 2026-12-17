"""Triangle mesh refinement while preserving source-face correspondence."""

from __future__ import annotations

import math

import numpy as np
import trimesh


class MeshRefinementError(ValueError):
    """Raised when a mesh cannot be subdivided to the requested edge length."""


def subdivide_mesh(
    mesh: trimesh.Trimesh, maximum_edge_length: float
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Subdivide long triangle edges and return each child face's source index."""
    try:
        edge_limit = float(maximum_edge_length)
    except (TypeError, ValueError) as exc:
        raise MeshRefinementError(
            "Maximum edge length must be a positive finite number."
        ) from exc
    if not math.isfinite(edge_limit) or edge_limit <= 0:
        raise MeshRefinementError("Maximum edge length must be positive and finite.")
    if len(mesh.faces) == 0:
        raise MeshRefinementError("Cannot refine a mesh without faces.")

    try:
        vertices, faces, source_faces = trimesh.remesh.subdivide_to_size(
            mesh.vertices,
            mesh.faces,
            max_edge=edge_limit,
            return_index=True,
        )
    except ValueError as exc:
        raise MeshRefinementError(
            f"Could not subdivide mesh to {edge_limit:g} mm: {exc}"
        ) from exc

    refined = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not np.isfinite(refined.vertices).all():
        raise MeshRefinementError("Refinement produced non-finite vertex coordinates.")
    return refined, np.asarray(source_faces, dtype=np.int64)
