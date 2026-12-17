"""Export triangle meshes to polygon-mesh files or faceted STEP solids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


class MeshExportError(ValueError):
    """Raised when a mesh cannot be exported to the requested format."""


def export_mesh(mesh: trimesh.Trimesh, path: str | Path) -> Path:
    """Export a mesh as STL, OBJ, or a faceted STEP solid."""
    destination = Path(path).expanduser()
    extension = destination.suffix.lower()
    if extension not in {".stl", ".obj", ".step", ".stp"}:
        raise MeshExportError(
            "Unsupported export format. Choose STL, OBJ, STEP, or STP."
        )
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise MeshExportError("Cannot export an empty mesh.")
    if not np.isfinite(mesh.vertices).all():
        raise MeshExportError("Cannot export a mesh with non-finite coordinates.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if extension in {".stl", ".obj"}:
        try:
            mesh.export(destination, file_type=extension[1:])
        except (OSError, ValueError, TypeError) as exc:
            raise MeshExportError(f"Could not export mesh: {exc}") from exc
        return destination

    _export_faceted_step(mesh, destination)
    return destination


def _export_faceted_step(mesh: trimesh.Trimesh, destination: Path) -> None:
    if not mesh.is_watertight:
        raise MeshExportError(
            "STEP export requires a watertight mesh. Export as STL or OBJ instead."
        )
    try:
        import cadquery as cq
        from OCP.BRepBuilderAPI import (
            BRepBuilderAPI_MakeFace,
            BRepBuilderAPI_MakePolygon,
            BRepBuilderAPI_Sewing,
        )
        from OCP.gp import gp_Pnt
    except ImportError as exc:
        raise MeshExportError(
            "STEP export requires the optional 'cadquery' package. "
            "Install it with 'pip install cadquery'."
        ) from exc

    try:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        sewing = BRepBuilderAPI_Sewing(1e-7)
        for face_indices in mesh.faces:
            polygon = BRepBuilderAPI_MakePolygon()
            for vertex_index in face_indices:
                point = vertices[int(vertex_index)]
                polygon.Add(gp_Pnt(float(point[0]), float(point[1]), float(point[2])))
            polygon.Close()
            sewing.Add(BRepBuilderAPI_MakeFace(polygon.Wire()).Face())
        sewing.Perform()
        shell = cq.Shape.cast(sewing.SewedShape())
        if not isinstance(shell, cq.Shell):
            raise MeshExportError("STEP export did not produce a closed surface shell.")
        solid = cq.Solid.makeSolid(shell)
        if not solid.isValid():
            raise MeshExportError("STEP export produced an invalid faceted solid.")
        cq.exporters.export(solid, str(destination), exportType="STEP")
    except MeshExportError:
        raise
    except Exception as exc:
        raise MeshExportError(f"Could not create faceted STEP solid: {exc}") from exc
