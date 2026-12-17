"""Tests for supported triangle-mesh imports."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import trimesh

from generative_design.io.mesh_loader import MeshLoadError, load_mesh


@pytest.mark.parametrize("extension", [".stl", ".obj"])
def test_loads_triangle_mesh_formats(tmp_path: Path, extension: str) -> None:
    source = tmp_path / f"box{extension}"
    trimesh.creation.box().export(source)

    mesh = load_mesh(source)

    assert len(mesh.faces) > 0
    assert len(mesh.vertices) > 0


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(MeshLoadError, match="Unsupported file type"):
        load_mesh(tmp_path / "model.3mf")


def test_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(MeshLoadError, match="File does not exist"):
        load_mesh(tmp_path / "missing.stl")


def test_step_import_welds_duplicate_boundary_vertices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tetrahedron_vertices = np.asarray(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=float
    )
    tetrahedron_faces = np.asarray(
        [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)], dtype=np.int64
    )
    tessellated_vertices = np.concatenate(
        [tetrahedron_vertices[face] for face in tetrahedron_faces]
    )
    tessellated_faces = np.arange(12, dtype=np.int64).reshape(-1, 3)

    class Vertex:
        def __init__(self, point: np.ndarray) -> None:
            self._point = point

        def toTuple(self) -> tuple[float, float, float]:
            return tuple(self._point)

    class Shape:
        def val(self) -> "Shape":
            return self

        def tessellate(self, _tolerance: float):
            return [Vertex(point) for point in tessellated_vertices], tessellated_faces

    cadquery = ModuleType("cadquery")
    cadquery.importers = SimpleNamespace(
        importStep=lambda _path: Shape()
    )
    monkeypatch.setitem(sys.modules, "cadquery", cadquery)
    source = tmp_path / "closed.step"
    source.write_text("test", encoding="utf-8")

    mesh = load_mesh(source)

    assert mesh.is_watertight
    assert len(mesh.faces) == len(tetrahedron_faces)
    assert np.allclose(mesh.triangles, tessellated_vertices[tessellated_faces])
