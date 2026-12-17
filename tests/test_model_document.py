"""Tests for model state and triangle selection."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from generative_design.core import (
    ModelDocument,
    MeshRefinementError,
    Study,
    connected_face_group,
    connected_smooth_face_group,
    point_in_polygon,
    subdivide_mesh,
)


def test_selection_toggles_faces_and_returns_mask() -> None:
    document = ModelDocument()
    mesh = trimesh.creation.box()
    document.set_mesh(mesh, Path("box.stl"))

    document.toggle_face(0)
    document.toggle_face(2)
    assert document.selected_faces == frozenset({0, 2})
    assert document.selection_mask().tolist() == [
        index in {0, 2} for index in range(len(mesh.faces))
    ]

    document.toggle_face(0)
    assert document.selected_faces == frozenset({2})


def test_loading_new_mesh_clears_old_selection() -> None:
    document = ModelDocument()
    document.set_mesh(trimesh.creation.box(), Path("first.stl"))
    document.toggle_face(0)

    document.set_mesh(trimesh.creation.icosphere(), Path("second.obj"))

    assert document.selected_faces == frozenset()
    assert document.source_path == Path("second.obj")


def test_selection_rejects_out_of_range_face() -> None:
    document = ModelDocument()
    document.set_mesh(trimesh.creation.box(), Path("box.stl"))

    with pytest.raises(IndexError):
        document.toggle_face(len(document.mesh.faces))


def test_selection_requires_loaded_model() -> None:
    with pytest.raises(RuntimeError):
        ModelDocument().toggle_face(0)


def test_connected_face_group_selects_coplanar_neighbors_only() -> None:
    mesh = trimesh.creation.box()

    group = connected_face_group(mesh, 0)

    assert len(group) == 2
    assert 0 in group
    assert all(
        abs(float(mesh.face_normals[index] @ mesh.face_normals[0])) > 0.99
        for index in group
    )


def test_connected_face_group_rejects_invalid_seed() -> None:
    mesh = trimesh.creation.box()

    with pytest.raises(IndexError):
        connected_face_group(mesh, len(mesh.faces))


def test_connected_smooth_face_group_selects_cylinder_wall() -> None:
    mesh = trimesh.creation.cylinder(radius=1, height=2, sections=8)
    side_faces = set(np.flatnonzero(np.abs(mesh.face_normals[:, 2]) < 0.5))
    seed_face = min(side_faces)

    group = connected_smooth_face_group(mesh, seed_face)

    assert group == side_faces


def test_point_in_polygon_classifies_lasso_points() -> None:
    polygon = np.asarray([(0, 0), (10, 0), (10, 10), (0, 10)])

    assert point_in_polygon((5, 5), polygon)
    assert not point_in_polygon((12, 5), polygon)


def test_subdivision_preserves_closed_mesh_and_source_face_mapping() -> None:
    mesh = trimesh.creation.box(extents=(2, 2, 2))

    refined, source_faces = subdivide_mesh(mesh, maximum_edge_length=0.75)

    edge_lengths = np.linalg.norm(
        refined.vertices[refined.edges_unique[:, 0]]
        - refined.vertices[refined.edges_unique[:, 1]],
        axis=1,
    )
    assert len(refined.faces) > len(mesh.faces)
    assert source_faces.shape == (len(refined.faces),)
    assert source_faces.min() >= 0
    assert source_faces.max() < len(mesh.faces)
    assert edge_lengths.max() <= 0.75 + 1e-9
    assert refined.is_watertight
    assert refined.volume == pytest.approx(mesh.volume)


@pytest.mark.parametrize("edge_limit", [0, -1, float("nan"), "invalid"])
def test_subdivision_rejects_invalid_edge_limit(edge_limit) -> None:
    with pytest.raises(MeshRefinementError, match="positive.*finite"):
        subdivide_mesh(trimesh.creation.box(), edge_limit)


def test_study_remap_expands_roles_and_conditions_to_child_faces() -> None:
    study = Study(3)
    study.add_design_space({0})
    study.add_preserve({1})
    study.add_fixed_constraint({2})
    study.add_force({0}, 10, (1, 0, 0))
    mapping = np.asarray([0, 0, 1, 2, 2])

    refined = study.remap_faces(mapping)

    assert refined.face_count == 5
    assert refined.design_space_faces == frozenset({0, 1})
    assert refined.preserve_faces == frozenset({2})
    assert refined.conditions[0].faces == frozenset({3, 4})
    assert refined.conditions[1].faces == frozenset({0, 1})
