"""Tests for polygon-mesh and STEP export."""

from pathlib import Path

import pytest
import trimesh

from generative_design.io.mesh_export import MeshExportError, export_mesh
from generative_design.io.mesh_loader import load_mesh


@pytest.mark.parametrize("extension", [".stl", ".obj"])
def test_mesh_export_round_trip(tmp_path: Path, extension: str) -> None:
    mesh = trimesh.creation.box()
    destination = tmp_path / f"box{extension}"

    export_mesh(mesh, destination)
    loaded = load_mesh(destination)

    assert destination.is_file()
    assert len(loaded.faces) == len(mesh.faces)
    assert loaded.is_watertight


def test_step_export_round_trip_as_faceted_solid(tmp_path: Path) -> None:
    pytest.importorskip("cadquery")
    mesh = trimesh.creation.box()
    destination = tmp_path / "box.step"

    export_mesh(mesh, destination)
    loaded = load_mesh(destination)

    assert loaded.is_watertight
    assert loaded.volume == pytest.approx(mesh.volume)


def test_step_export_rejects_non_watertight_mesh(tmp_path: Path) -> None:
    mesh = trimesh.creation.box()
    mesh.update_faces(range(len(mesh.faces) - 1))

    with pytest.raises(MeshExportError, match="watertight"):
        export_mesh(mesh, tmp_path / "open.step")


def test_mesh_export_rejects_unknown_extension(tmp_path: Path) -> None:
    with pytest.raises(MeshExportError, match="Unsupported export format"):
        export_mesh(trimesh.creation.box(), tmp_path / "box.3mf")
