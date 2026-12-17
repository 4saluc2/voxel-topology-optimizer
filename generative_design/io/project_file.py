"""Self-contained persistence for complete optimization projects."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import numpy as np
import trimesh

from generative_design.core.study import Study
from generative_design.io.study_file import (
    mesh_geometry_hash,
    study_from_dict,
    study_to_dict,
)
from generative_design.solver.diagnostics import DensityDiagnostics
from generative_design.solver.simp import IterationProgress, OptimizationResult

_FORMAT_VERSION = 1


@dataclass(frozen=True)
class ProjectVariant:
    """A saved result mesh and its optimization and verification metrics."""

    name: str
    mesh: trimesh.Trimesh
    result: OptimizationResult
    solver_seconds: float
    voxel_grid_shape: tuple[int, int, int]
    voxel_size_mm: tuple[float, float, float]
    verification: OptimizationResult | None = None


@dataclass(frozen=True)
class DesignProject:
    """Complete, portable state of a model-based optimization project."""

    mesh: trimesh.Trimesh
    source_path: str | None
    study: Study
    selected_faces: frozenset[int]
    face_refinement_mm: float | None
    settings: dict[str, Any]
    variants: tuple[ProjectVariant, ...]
    selected_variant_index: int


def save_project(
    path: str | Path,
    mesh: trimesh.Trimesh,
    source_path: str | Path | None,
    study: Study,
    selected_faces: set[int] | frozenset[int],
    face_refinement_mm: float | None,
    settings: dict[str, Any],
    variants: tuple[ProjectVariant, ...] | list[ProjectVariant],
    selected_variant_index: int = -1,
) -> None:
    """Write model, study, GUI settings, variants, and metrics to one archive."""
    if study.face_count != len(mesh.faces):
        raise ValueError("Study face count does not match the project model.")
    if any(index < 0 or index >= len(mesh.faces) for index in selected_faces):
        raise ValueError("A selected face is outside the project model.")
    if face_refinement_mm is not None and (
        not math.isfinite(face_refinement_mm) or face_refinement_mm <= 0
    ):
        raise ValueError("Face refinement length must be positive and finite.")
    if selected_variant_index < -1 or selected_variant_index >= len(variants):
        raise ValueError("Selected project variant index is invalid.")

    arrays: dict[str, np.ndarray] = {}
    manifest = {
        "format_version": _FORMAT_VERSION,
        "model": {
            "source_path": None if source_path is None else str(source_path),
            "geometry_hash": mesh_geometry_hash(mesh),
            "vertices": _store_array(arrays, "model.vertices", mesh.vertices),
            "faces": _store_array(arrays, "model.faces", mesh.faces),
        },
        "study": study_to_dict(study),
        "selected_faces": sorted(selected_faces),
        "face_refinement_mm": face_refinement_mm,
        "settings": settings,
        "selected_variant_index": selected_variant_index,
        "variants": [
            _variant_to_dict(variant, index, arrays)
            for index, variant in enumerate(variants)
        ],
    }

    payload = BytesIO()
    np.savez_compressed(payload, **arrays)
    destination = Path(path).expanduser()
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(
            temporary_path, mode="w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr(
                "project.json",
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            )
            archive.writestr("arrays.npz", payload.getvalue())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_project(path: str | Path) -> DesignProject:
    """Read and validate a complete optimization project archive."""
    source = Path(path).expanduser()
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            manifest = json.loads(archive.read("project.json").decode("utf-8"))
            arrays_bytes = archive.read("arrays.npz")
    except (
        OSError,
        KeyError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
    ) as exc:
        raise ValueError(f"Project file is invalid or incomplete: {exc}") from exc

    if not isinstance(manifest, dict) or manifest.get("format_version") != _FORMAT_VERSION:
        raise ValueError("Unsupported or invalid project format.")
    model_data = manifest.get("model")
    if not isinstance(model_data, dict):
        raise ValueError("Project file has no model data.")
    settings = manifest.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("Project settings must be an object.")
    variants_data = manifest.get("variants")
    if not isinstance(variants_data, list):
        raise ValueError("Project variants must be a list.")

    try:
        arrays_archive = np.load(BytesIO(arrays_bytes), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Project array data is invalid: {exc}") from exc
    try:
        with arrays_archive as arrays:
            mesh = _load_mesh(model_data, arrays, "model")
            if mesh_geometry_hash(mesh) != model_data.get("geometry_hash"):
                raise ValueError("Project model geometry failed its integrity check.")
            study = study_from_dict(len(mesh.faces), manifest.get("study"))
            selected_faces = frozenset(
                _read_face_indices(manifest.get("selected_faces"), len(mesh.faces))
            )
            refinement = manifest.get("face_refinement_mm")
            if refinement is not None and (
                isinstance(refinement, bool)
                or not isinstance(refinement, (int, float))
                or not math.isfinite(refinement)
                or refinement <= 0
            ):
                raise ValueError("Project has an invalid face refinement length.")
            variants = tuple(
                _variant_from_dict(value, arrays)
                for value in variants_data
            )
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Project metadata is incomplete or invalid: {exc}") from exc
    selected_variant_index = manifest.get("selected_variant_index")
    if (
        not isinstance(selected_variant_index, int)
        or isinstance(selected_variant_index, bool)
        or selected_variant_index < -1
        or selected_variant_index >= len(variants)
    ):
        raise ValueError("Project selected variant index is invalid.")
    source_path = model_data.get("source_path")
    if source_path is not None and not isinstance(source_path, str):
        raise ValueError("Project source path must be a string or null.")
    return DesignProject(
        mesh=mesh,
        source_path=source_path,
        study=study,
        selected_faces=selected_faces,
        face_refinement_mm=None if refinement is None else float(refinement),
        settings=settings,
        variants=variants,
        selected_variant_index=selected_variant_index,
    )


def _postprocess_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    if "postprocess_stages" not in metadata:
        return None
    stages = metadata["postprocess_stages"]
    warnings = metadata.get("postprocess_warnings")
    mode = metadata.get("reconstruction_mode")
    change = metadata.get("taubin_volume_change")
    axis = metadata.get("postprocess_section_axis")
    layer = metadata.get("postprocess_section_layer")
    if (
        not isinstance(stages, list)
        or not isinstance(warnings, list)
        or not all(isinstance(item, str) for item in warnings)
        or not isinstance(mode, str)
        or isinstance(change, bool)
        or not isinstance(change, (int, float))
        or not math.isfinite(change)
        or isinstance(axis, bool) or axis not in (0, 1, 2)
        or isinstance(layer, bool) or not isinstance(layer, int) or layer < 0
    ):
        raise ValueError("Project variant has invalid postprocessing metrics.")
    for stage in stages:
        if (
            not isinstance(stage, dict)
            or not isinstance(stage.get("stage"), str)
            or not isinstance(stage.get("volume_basis"), str)
            or isinstance(stage.get("openings"), bool)
            or not isinstance(stage.get("openings"), int)
            or stage["openings"] < 0
        ):
            raise ValueError("Project variant has invalid postprocessing stages.")
        for key in ("volume_mm3", "width_median_mm", "width_p10_mm"):
            number = stage.get(key)
            if number is None and key != "volume_mm3":
                continue
            if (
                isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or number < 0
            ):
                raise ValueError("Project variant has invalid postprocessing measurements.")
    return {
        "postprocess_stages": stages,
        "postprocess_warnings": warnings,
        "reconstruction_mode": mode,
        "taubin_volume_change": float(change),
        "postprocess_section_axis": axis,
        "postprocess_section_layer": layer,
    }


def _variant_to_dict(
    variant: ProjectVariant,
    index: int,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    prefix = f"variant.{index}"
    geometry_keys = (
        "design_volume_fraction", "design_volume_target",
        "design_volume_tolerance", "design_volume_threshold",
    )
    geometry_volume = (
        {key: float(variant.mesh.metadata[key]) for key in geometry_keys}
        if all(key in variant.mesh.metadata for key in geometry_keys)
        else None
    )
    postprocess = _postprocess_metadata(variant.mesh.metadata)
    return {
        "index": index,
        "name": variant.name,
        "vertices": _store_array(arrays, f"{prefix}.vertices", variant.mesh.vertices),
        "faces": _store_array(arrays, f"{prefix}.faces", variant.mesh.faces),
        "solver_seconds": variant.solver_seconds,
        "voxel_grid_shape": list(variant.voxel_grid_shape),
        "voxel_size_mm": list(variant.voxel_size_mm),
        "geometry_volume": geometry_volume,
        "postprocess": postprocess,
        "result": _result_to_dict(variant.result, f"{prefix}.result", arrays),
        "verification": (
            None
            if variant.verification is None
            else _result_to_dict(
                variant.verification, f"{prefix}.verification", arrays
            )
        ),
    }


def _variant_from_dict(value: Any, arrays: Any) -> ProjectVariant:
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ValueError("Project contains an invalid variant.")
    index = value.get("index")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("Project variant has an invalid array index.")
    prefix = f"variant.{index}"
    mesh = _load_mesh(value, arrays, prefix)
    geometry_volume = value.get("geometry_volume")
    if geometry_volume is not None:
        keys = (
            "design_volume_fraction", "design_volume_target",
            "design_volume_tolerance", "design_volume_threshold",
        )
        if not isinstance(geometry_volume, dict) or any(
            isinstance(geometry_volume.get(key), bool)
            or not isinstance(geometry_volume.get(key), (int, float))
            or not math.isfinite(geometry_volume[key])
            or not 0 <= geometry_volume[key] <= 1
            for key in keys
        ):
            raise ValueError("Project variant has invalid geometry volume metrics.")
        mesh.metadata.update({key: float(geometry_volume[key]) for key in keys})
    postprocess = value.get("postprocess")
    if postprocess is not None:
        if not isinstance(postprocess, dict):
            raise ValueError("Project variant has invalid postprocessing metrics.")
        validated = _postprocess_metadata(postprocess)
        if validated is None:
            raise ValueError("Project variant has invalid postprocessing metrics.")
        mesh.metadata.update(validated)
    result = _result_from_dict(value.get("result"), f"{prefix}.result", arrays)
    verification_data = value.get("verification")
    verification = (
        None
        if verification_data is None
        else _result_from_dict(
            verification_data, f"{prefix}.verification", arrays
        )
    )
    shape = _read_integer_tuple(value.get("voxel_grid_shape"), 3, "voxel grid shape")
    voxel_size = _read_numeric_tuple(value.get("voxel_size_mm"), 3, "voxel size")
    if any(item == 0 for item in shape) or any(item <= 0 for item in voxel_size):
        raise ValueError("Project variant has invalid voxel dimensions.")
    seconds = value.get("solver_seconds")
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("Project variant has invalid solver timing.")
    return ProjectVariant(
        name=value["name"],
        mesh=mesh,
        result=result,
        solver_seconds=float(seconds),
        voxel_grid_shape=(shape[0], shape[1], shape[2]),
        voxel_size_mm=tuple(float(item) for item in voxel_size),
        verification=verification,
    )


def _result_to_dict(
    result: OptimizationResult,
    prefix: str,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    scalar_fields = (
        "compliance",
        "volume_fraction",
        "mass_kg",
        "maximum_displacement_mm",
        "maximum_von_mises_mpa",
        "iterations",
        "converged",
        "load_case_compliances",
        "solid_volume_mm3",
        "solver_name",
        "active_dof_count",
        "free_dof_count",
        "linear_solver_iterations",
        "projection_beta",
        "material_yield_strength_mpa",
        "maximum_von_mises_mpa_masked",
        "stress_excluded_element_count",
    )
    value = {name: getattr(result, name) for name in scalar_fields}
    value.update(
        density=_store_array(arrays, f"{prefix}.density", result.density),
        displacement=_store_array(
            arrays, f"{prefix}.displacement", result.displacement
        ),
        case_displacements=_store_array(
            arrays, f"{prefix}.case_displacements", result.case_displacements
        ),
        filtered_density=(
            None
            if result.filtered_density is None
            else _store_array(
                arrays, f"{prefix}.filtered_density", result.filtered_density
            )
        ),
        density_diagnostics=(
            None
            if result.density_diagnostics is None
            else {
                name: getattr(result.density_diagnostics, name)
                for name in (
                    "design_voxel_count",
                    "continuous_volume_fraction",
                    "threshold_volume_fraction",
                    "gray_voxel_count",
                    "gray_fraction",
                    "component_sizes_voxels",
                    "minimum_web_width_voxels",
                )
            }
        ),
        history=[
            _progress_to_dict(progress, f"{prefix}.history.{index}", arrays)
            for index, progress in enumerate(result.history)
        ],
    )
    return value


def _result_from_dict(value: Any, prefix: str, arrays: Any) -> OptimizationResult:
    if not isinstance(value, dict):
        raise ValueError("Project variant has invalid optimization metrics.")
    diagnostics_data = value.get("density_diagnostics")
    diagnostics = (
        None
        if diagnostics_data is None
        else DensityDiagnostics(
            design_voxel_count=int(diagnostics_data["design_voxel_count"]),
            continuous_volume_fraction=float(
                diagnostics_data["continuous_volume_fraction"]
            ),
            threshold_volume_fraction=float(
                diagnostics_data["threshold_volume_fraction"]
            ),
            gray_voxel_count=int(diagnostics_data["gray_voxel_count"]),
            gray_fraction=float(diagnostics_data["gray_fraction"]),
            component_sizes_voxels=tuple(
                int(item) for item in diagnostics_data["component_sizes_voxels"]
            ),
            minimum_web_width_voxels=(
                None
                if diagnostics_data["minimum_web_width_voxels"] is None
                else float(diagnostics_data["minimum_web_width_voxels"])
            ),
        )
    )
    history_data = value.get("history")
    if not isinstance(history_data, list):
        raise ValueError("Project optimization history must be a list.")
    filtered_key = value.get("filtered_density")
    return OptimizationResult(
        density=_load_array(arrays, value.get("density")),
        displacement=_load_array(arrays, value.get("displacement")),
        compliance=float(value["compliance"]),
        volume_fraction=float(value["volume_fraction"]),
        mass_kg=float(value["mass_kg"]),
        maximum_displacement_mm=float(value["maximum_displacement_mm"]),
        maximum_von_mises_mpa=float(value["maximum_von_mises_mpa"]),
        iterations=int(value["iterations"]),
        converged=bool(value["converged"]),
        history=tuple(
            _progress_from_dict(item, f"{prefix}.history.{index}", arrays)
            for index, item in enumerate(history_data)
        ),
        case_displacements=_load_array(arrays, value.get("case_displacements")),
        load_case_compliances=tuple(
            float(item) for item in value["load_case_compliances"]
        ),
        solid_volume_mm3=float(value["solid_volume_mm3"]),
        solver_name=str(value["solver_name"]),
        active_dof_count=int(value["active_dof_count"]),
        free_dof_count=int(value["free_dof_count"]),
        linear_solver_iterations=int(value["linear_solver_iterations"]),
        density_diagnostics=diagnostics,
        filtered_density=(
            None if filtered_key is None else _load_array(arrays, filtered_key)
        ),
        projection_beta=float(value["projection_beta"]),
        material_yield_strength_mpa=(
            None
            if value["material_yield_strength_mpa"] is None
            else float(value["material_yield_strength_mpa"])
        ),
        maximum_von_mises_mpa_masked=(
            None
            if value["maximum_von_mises_mpa_masked"] is None
            else float(value["maximum_von_mises_mpa_masked"])
        ),
        stress_excluded_element_count=int(value["stress_excluded_element_count"]),
    )


def _progress_to_dict(
    progress: IterationProgress,
    prefix: str,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    return {
        "iteration": progress.iteration,
        "maximum_iterations": progress.maximum_iterations,
        "compliance": progress.compliance,
        "volume_fraction": progress.volume_fraction,
        "maximum_displacement_mm": progress.maximum_displacement_mm,
        "maximum_von_mises_mpa": progress.maximum_von_mises_mpa,
        "maximum_design_change": progress.maximum_design_change,
        "projection_beta": progress.projection_beta,
        "phase": progress.phase,
        "linear_solver": progress.linear_solver,
        "linear_solver_iterations": progress.linear_solver_iterations,
        "linear_solver_tolerance": progress.linear_solver_tolerance,
        "relative_compliance_change": progress.relative_compliance_change,
        "maximum_von_mises_mpa_masked": progress.maximum_von_mises_mpa_masked,
        "density_snapshot": (
            None
            if progress.density_snapshot is None
            else _store_array(
                arrays, f"{prefix}.density_snapshot", progress.density_snapshot
            )
        ),
        "grid_spacing_mm": progress.grid_spacing_mm,
        "grid_origin_mm": progress.grid_origin_mm,
    }


def _progress_from_dict(value: Any, prefix: str, arrays: Any) -> IterationProgress:
    if not isinstance(value, dict):
        raise ValueError("Project contains invalid optimization history.")
    snapshot_key = value.get("density_snapshot")
    return IterationProgress(
        iteration=int(value["iteration"]),
        maximum_iterations=int(value["maximum_iterations"]),
        compliance=float(value["compliance"]),
        volume_fraction=float(value["volume_fraction"]),
        maximum_displacement_mm=float(value["maximum_displacement_mm"]),
        maximum_von_mises_mpa=float(value["maximum_von_mises_mpa"]),
        maximum_design_change=float(value["maximum_design_change"]),
        projection_beta=float(value["projection_beta"]),
        phase=str(value["phase"]),
        linear_solver=str(value["linear_solver"]),
        linear_solver_iterations=int(value["linear_solver_iterations"]),
        linear_solver_tolerance=(
            None
            if value["linear_solver_tolerance"] is None
            else float(value["linear_solver_tolerance"])
        ),
        relative_compliance_change=(
            None
            if value["relative_compliance_change"] is None
            else float(value["relative_compliance_change"])
        ),
        maximum_von_mises_mpa_masked=(
            None
            if value["maximum_von_mises_mpa_masked"] is None
            else float(value["maximum_von_mises_mpa_masked"])
        ),
        density_snapshot=(
            None if snapshot_key is None else _load_array(arrays, snapshot_key)
        ),
        grid_spacing_mm=_optional_numeric_tuple(value.get("grid_spacing_mm")),
        grid_origin_mm=_optional_numeric_tuple(value.get("grid_origin_mm")),
    )


def _store_array(
    arrays: dict[str, np.ndarray], name: str, value: np.ndarray
) -> str:
    arrays[name] = np.asarray(value)
    return name


def _load_array(arrays: Any, name: Any) -> np.ndarray:
    if not isinstance(name, str) or name not in arrays:
        raise ValueError("Project is missing a required numeric array.")
    value = np.asarray(arrays[name])
    if value.dtype.hasobject or not np.issubdtype(value.dtype, np.number):
        raise ValueError("Project numeric arrays must not contain object data.")
    return value.copy()


def _load_mesh(value: dict[str, Any], arrays: Any, prefix: str) -> trimesh.Trimesh:
    vertices = _load_array(arrays, value.get("vertices"))
    faces = _load_array(arrays, value.get("faces"))
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Project mesh vertices have an invalid shape.")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Project mesh faces have an invalid shape.")
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"Project {prefix} mesh is empty.")
    if not np.isfinite(vertices).all():
        raise ValueError(f"Project {prefix} mesh vertices are not finite.")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError(f"Project {prefix} mesh has invalid face indices.")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _read_face_indices(value: Any, face_count: int) -> set[int]:
    if not isinstance(value, list) or any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or index >= face_count
        for index in value
    ):
        raise ValueError("Project has invalid selected face indices.")
    return set(value)


def _read_numeric_tuple(value: Any, length: int, label: str) -> tuple[float, ...]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            for item in value
        )
    ):
        raise ValueError(f"Project {label} is invalid.")
    return tuple(float(item) for item in value)


def _read_integer_tuple(value: Any, length: int, label: str) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 1
            for item in value
        )
    ):
        raise ValueError(f"Project {label} is invalid.")
    return tuple(value)


def _optional_numeric_tuple(
    value: Any,
) -> tuple[float, float, float] | None:
    if value is None:
        return None
    values = _read_numeric_tuple(value, 3, "grid coordinates")
    return values[0], values[1], values[2]
