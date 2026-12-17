"""Tests for persisted face assignments."""

import json

import numpy as np
import pytest
import trimesh

from generative_design.core import Study, subdivide_mesh
from generative_design.io.mesh_loader import load_mesh
from generative_design.io.study_file import (
    load_study_assignment,
    mesh_geometry_hash,
    save_study_assignment,
)


def test_study_assignment_round_trip_preserves_faces_and_load_directions(tmp_path):
    model_path = tmp_path / "model.stl"
    assignment_path = tmp_path / "setup.femstudy.json"
    source_mesh = trimesh.creation.box()
    source_mesh.export(model_path)
    mesh, _ = subdivide_mesh(
        load_mesh(model_path), maximum_edge_length=0.5
    )
    study = Study(len(mesh.faces))
    study.add_design_space({0, 2})
    study.add_preserve({3})
    study.add_fixed_constraint({4, 5})
    study.add_force({6}, 125, (0, -2, 0), "Vertical")
    study.add_pressure({7}, 0.75, "Pressure")
    study.add_torque({8}, 20, (0, 0, 1), "Vertical")
    study.add_radial_bearing_load({9}, 50, (0, 0, 1), (1, 0, 0), "Bearing")

    save_study_assignment(
        assignment_path,
        model_path,
        mesh,
        study,
        max_face_edge_mm=0.5,
    )
    loaded = load_study_assignment(assignment_path)

    assert loaded.model_path == model_path
    assert loaded.geometry_hash == mesh_geometry_hash(mesh)
    assert loaded.study.design_space_faces == study.design_space_faces
    assert loaded.study.preserve_faces == study.preserve_faces
    assert loaded.study.conditions == study.conditions
    assert loaded.max_face_edge_mm == 0.5
    recreated_mesh, _ = subdivide_mesh(
        load_mesh(model_path), loaded.max_face_edge_mm
    )
    assert mesh_geometry_hash(recreated_mesh) == loaded.geometry_hash


def test_load_rejects_face_indices_outside_saved_model(tmp_path):
    model = trimesh.creation.box()
    assignment_path = tmp_path / "setup.json"
    payload = {
        "format_version": 1,
        "model": {
            "path": "model.stl",
            "face_count": len(model.faces),
            "geometry_hash": mesh_geometry_hash(model),
        },
        "study": {
            "design_space_faces": [len(model.faces)],
            "preserve_faces": [],
            "conditions": [],
        },
    }
    assignment_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(IndexError):
        load_study_assignment(assignment_path)


def test_empty_study_assignment_round_trips(tmp_path):
    model_path = tmp_path / "model.stl"
    assignment_path = tmp_path / "empty.femstudy.json"
    mesh = trimesh.creation.box()
    mesh.export(model_path)

    save_study_assignment(assignment_path, model_path, mesh, Study(len(mesh.faces)))
    loaded = load_study_assignment(assignment_path)

    assert loaded.study.design_space_faces == frozenset()
    assert loaded.study.preserve_faces == frozenset()
    assert loaded.study.conditions == ()


def test_legacy_load_conditions_default_to_first_load_case(tmp_path):
    model = trimesh.creation.box()
    assignment_path = tmp_path / "legacy.json"
    payload = {
        "format_version": 1,
        "model": {
            "path": "model.stl",
            "face_count": len(model.faces),
            "geometry_hash": mesh_geometry_hash(model),
        },
        "study": {
            "design_space_faces": [],
            "preserve_faces": [],
            "conditions": [
                {
                    "type": "force",
                    "faces": [0],
                    "magnitude": 100,
                    "direction": [0, -1, 0],
                }
            ],
        },
    }
    assignment_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_study_assignment(assignment_path)

    assert loaded.study.conditions[0].load_case == "Lastfall 1"


def test_geometry_hash_changes_when_mesh_geometry_changes():
    first = trimesh.creation.box()
    second = first.copy()
    second.vertices[0, 0] += 0.25

    assert mesh_geometry_hash(first) != mesh_geometry_hash(second)
