"""Import supported CAD and polygon-mesh files as triangle meshes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

SUPPORTED_EXTENSIONS = {".stl", ".obj", ".step", ".stp"}


class MeshLoadError(ValueError):
    """Raised when a model cannot be imported as a triangle mesh."""


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Load an STL, OBJ, or STEP file into a single triangular mesh.

    STEP support is optional and requires CadQuery to be installed. The
    Duplicate vertices are merged without changing triangle order. This is
    needed for indexed surface meshes such as STL to represent shared edges.
    """
    source = Path(path).expanduser()
    extension = source.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise MeshLoadError(
            f"Unsupported file type '{source.suffix}'. Supported types: {supported}."
        )
    if not source.is_file():
        raise MeshLoadError(f"File does not exist: {source}")

    if extension in {".step", ".stp"}:
        mesh = _load_step(source)
    else:
        mesh = _load_triangle_mesh(source)

    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise MeshLoadError(f"No triangle geometry found in '{source.name}'.")
    if not np.isfinite(mesh.vertices).all():
        raise MeshLoadError(f"'{source.name}' contains non-finite vertex coordinates.")
    return mesh


def _load_triangle_mesh(source: Path) -> trimesh.Trimesh:
    try:
        loaded = trimesh.load(source, force="mesh", process=False)
    except Exception as exc:
        raise MeshLoadError(f"Could not load '{source.name}': {exc}") from exc
    if not isinstance(loaded, trimesh.Trimesh):
        raise MeshLoadError(f"'{source.name}' did not contain a triangle mesh.")
    loaded.merge_vertices()
    return loaded


def _load_step(source: Path) -> trimesh.Trimesh:
    try:
        import cadquery as cq
    except ImportError as exc:
        raise MeshLoadError(
            "STEP import requires the optional 'cadquery' package. "
            "Install it with 'pip install cadquery'."
        ) from exc

    try:
        shape = cq.importers.importStep(str(source)).val()
        vertices, faces = shape.tessellate(0.1)
        mesh = trimesh.Trimesh(
            vertices=np.asarray([vertex.toTuple() for vertex in vertices]),
            faces=np.asarray(faces, dtype=np.int64),
            process=False,
        )
        # STEP tessellation duplicates vertices along boundaries between faces.
        mesh.merge_vertices()
    except Exception as exc:
        raise MeshLoadError(f"Could not tessellate STEP file '{source.name}': {exc}") from exc
    return mesh
