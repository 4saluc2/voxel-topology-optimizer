"""Persistence for face-based study assignments."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from generative_design.core.study import (
    FixedConstraint,
    ForceLoad,
    PressureLoad,
    RadialBearingLoad,
    Study,
    TorqueLoad,
)

_FORMAT_VERSION = 1


@dataclass(frozen=True)
class StudyAssignment:
    """A study together with the model geometry it belongs to."""

    model_path: Path
    geometry_hash: str
    study: Study
    max_face_edge_mm: float | None = None


def mesh_geometry_hash(mesh: trimesh.Trimesh) -> str:
    """Return a stable hash for the ordered vertices and triangle indices."""
    digest = hashlib.sha256()
    vertices = np.asarray(mesh.vertices, dtype="<f8", order="C")
    faces = np.asarray(mesh.faces, dtype="<i8", order="C")
    digest.update(np.asarray(vertices.shape, dtype="<u8").tobytes())
    digest.update(vertices.tobytes())
    digest.update(np.asarray(faces.shape, dtype="<u8").tobytes())
    digest.update(faces.tobytes())
    return digest.hexdigest()


def save_study_assignment(
    path: str | Path,
    model_path: str | Path,
    mesh: trimesh.Trimesh,
    study: Study,
    max_face_edge_mm: float | None = None,
) -> None:
    """Save face roles and conditions linked to a specific mesh."""
    if study.face_count != len(mesh.faces):
        raise ValueError("Study face count does not match the model.")
    if max_face_edge_mm is not None:
        if isinstance(max_face_edge_mm, bool):
            raise ValueError("Maximum face edge length must be positive and finite.")
        try:
            max_face_edge_mm = float(max_face_edge_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Maximum face edge length must be positive and finite."
            ) from exc
        if not math.isfinite(max_face_edge_mm) or max_face_edge_mm <= 0:
            raise ValueError("Maximum face edge length must be positive and finite.")

    destination = Path(path).expanduser()
    source = Path(model_path).expanduser().resolve()
    try:
        stored_model_path = os.path.relpath(source, destination.parent.resolve())
    except ValueError:
        stored_model_path = str(source)

    payload = {
        "format_version": _FORMAT_VERSION,
        "model": {
            "path": stored_model_path,
            "face_count": len(mesh.faces),
            "geometry_hash": mesh_geometry_hash(mesh),
            "max_face_edge_mm": max_face_edge_mm,
        },
        "study": study_to_dict(study),
    }
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_study_assignment(path: str | Path) -> StudyAssignment:
    """Load and validate a saved study and its associated model reference."""
    source = Path(path).expanduser()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Study assignment is not valid UTF-8 JSON: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("format_version") != _FORMAT_VERSION:
        raise ValueError("Unsupported or invalid study assignment format.")
    model_info = payload.get("model")
    study_info = payload.get("study")
    if not isinstance(model_info, dict) or not isinstance(study_info, dict):
        raise ValueError("Study assignment is missing model or study data.")

    model_name = model_info.get("path")
    face_count = model_info.get("face_count")
    geometry_hash = model_info.get("geometry_hash")
    max_face_edge_mm = model_info.get("max_face_edge_mm")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Study assignment has no model path.")
    if not isinstance(face_count, int) or isinstance(face_count, bool) or face_count < 1:
        raise ValueError("Study assignment has an invalid model face count.")
    if not isinstance(geometry_hash, str) or len(geometry_hash) != 64:
        raise ValueError("Study assignment has an invalid model geometry hash.")
    if max_face_edge_mm is not None and (
        isinstance(max_face_edge_mm, bool)
        or not isinstance(max_face_edge_mm, (int, float))
        or not math.isfinite(max_face_edge_mm)
        or max_face_edge_mm <= 0
    ):
        raise ValueError("Study assignment has an invalid face refinement setting.")

    model_path = Path(model_name)
    if not model_path.is_absolute():
        model_path = source.parent / model_path

    study = study_from_dict(face_count, study_info)

    return StudyAssignment(
        model_path.resolve(),
        geometry_hash,
        study,
        None if max_face_edge_mm is None else float(max_face_edge_mm),
    )


def study_to_dict(study: Study) -> dict[str, Any]:
    """Serialize a face-based study to JSON-compatible data."""
    return {
        "design_space_faces": sorted(study.design_space_faces),
        "preserve_faces": sorted(study.preserve_faces),
        "conditions": [_condition_to_dict(item) for item in study.conditions],
    }


def study_from_dict(face_count: int, value: Any) -> Study:
    """Rebuild and validate a face-based study from JSON-compatible data."""
    if not isinstance(value, dict):
        raise ValueError("Study data must be an object.")
    study = Study(face_count)
    design_faces = _read_faces(value.get("design_space_faces"), "design-space")
    preserve_faces = _read_faces(value.get("preserve_faces"), "preserve")
    if design_faces:
        study.add_design_space(design_faces)
    if preserve_faces:
        study.add_preserve(preserve_faces)
    conditions = value.get("conditions")
    if not isinstance(conditions, list):
        raise ValueError("Study conditions must be a list.")
    for condition in conditions:
        _add_condition(study, condition)
    return study


def _read_faces(value: Any, label: str) -> set[int]:
    if not isinstance(value, list) or any(
        not isinstance(index, int) or isinstance(index, bool) or index < 0
        for index in value
    ):
        raise ValueError(f"Invalid {label} face indices.")
    return set(value)


def _condition_to_dict(condition) -> dict[str, Any]:
    if isinstance(condition, FixedConstraint):
        return {"type": "fixed", "faces": sorted(condition.faces)}
    if isinstance(condition, ForceLoad):
        return {
            "type": "force",
            "faces": sorted(condition.faces),
            "magnitude": condition.magnitude,
            "direction": list(condition.direction),
            "load_case": condition.load_case,
        }
    if isinstance(condition, RadialBearingLoad):
        return {
            "type": "radial_force",
            "faces": sorted(condition.faces),
            "magnitude": condition.magnitude,
            "axis": list(condition.axis),
            "direction": list(condition.direction),
            "load_case": condition.load_case,
        }
    if isinstance(condition, PressureLoad):
        return {
            "type": "pressure",
            "faces": sorted(condition.faces),
            "magnitude": condition.magnitude,
            "load_case": condition.load_case,
        }
    if isinstance(condition, TorqueLoad):
        return {
            "type": "torque",
            "faces": sorted(condition.faces),
            "magnitude": condition.magnitude,
            "direction": list(condition.direction),
            "load_case": condition.load_case,
        }
    raise TypeError(f"Unsupported study condition: {type(condition).__name__}")


def _add_condition(study: Study, value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError("Each study condition must be an object.")
    kind = value.get("type")
    faces = _read_faces(value.get("faces"), "condition")
    if kind == "fixed":
        study.add_fixed_constraint(faces)
    elif kind == "force":
        study.add_force(
            faces,
            value.get("magnitude"),
            _read_vector(value.get("direction")),
            value.get("load_case", "Lastfall 1"),
        )
    elif kind == "radial_force":
        study.add_radial_bearing_load(
            faces,
            value.get("magnitude"),
            _read_vector(value.get("axis")),
            _read_vector(value.get("direction")),
            value.get("load_case", "Lastfall 1"),
        )
    elif kind == "pressure":
        study.add_pressure(
            faces, value.get("magnitude"), value.get("load_case", "Lastfall 1")
        )
    elif kind == "torque":
        study.add_torque(
            faces,
            value.get("magnitude"),
            _read_vector(value.get("direction")),
            value.get("load_case", "Lastfall 1"),
        )
    else:
        raise ValueError(f"Unknown study condition type: {kind!r}.")


def _read_vector(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("A condition direction must have three components.")
    try:
        return tuple(float(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("A condition direction must contain numbers.") from exc
