"""End-to-end topology optimization and replacement of a selected mesh region."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable
import math
import time

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from generative_design.core.study import (
    FixedConstraint,
    ForceLoad,
    PressureLoad,
    RadialBearingLoad,
    Study,
    TorqueLoad,
)
from generative_design.core.voxel_bridge import (
    MAX_VOXEL_CELLS,
    MeshBridgeError,
    active_voxel_nodes,
    distances_to_selected_faces,
    replace_design_space,
    selected_faces_to_voxels,
    voxelize_mesh,
)
from generative_design.solver.materials import Material
from generative_design.ml.coarse_to_fine import CoarseToFinePredictor
from generative_design.solver.problem import (
    TOProblem,
    TopologyProblem,
    VoxelDomain,
    node_dofs,
    node_numbering,
)
from generative_design.solver.simp import (
    IterationProgress,
    OptimizationCancelledError,
    OptimizationOptions,
    OptimizationResult,
    SIMPOptimizer,
)

AUTO_COARSE_TO_FINE_MIN_VOXELS = 50_000


@dataclass(frozen=True)
class MeshOptimizationVariant:
    """One density result, its reconstructed mesh, and solver elapsed time."""

    name: str
    mesh: trimesh.Trimesh
    optimization: OptimizationResult
    solver_seconds: float
    verification: OptimizationResult | None = None


@dataclass(frozen=True)
class MeshOptimizationResult:
    """Voxel result and Boolean-replaced mesh produced from one study."""

    mesh: trimesh.Trimesh
    voxel_domain: VoxelDomain
    optimization: OptimizationResult
    variants: tuple[MeshOptimizationVariant, ...] = ()
    solver_seconds: float = 0.0
    verification: OptimizationResult | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolutionStudyEntry:
    """Solver and discretization metrics for one requested voxel pitch."""

    voxel_size_mm: float
    grid_shape: tuple[int, int, int] | None = None
    free_dof_count: int = 0
    solver_name: str = ""
    linear_solver_iterations: int = 0
    compliance: float | None = None
    optimization_iterations: int = 0
    converged: bool = False
    elapsed_seconds: float = 0.0
    error: str | None = None
    volume_fraction: float | None = None
    density_iou: float | None = None
    iou_reference_pitch_mm: float | None = None


def build_topology_problem(
    mesh: trimesh.Trimesh,
    study: Study,
    voxel_domain: VoxelDomain,
    material: Material,
    design_depth_mm: float,
    *,
    extrusion_axis: int | None = None,
) -> TopologyProblem:
    """Map selected surface faces and study conditions onto a voxel FEM grid."""
    if study.face_count != len(mesh.faces):
        raise ValueError("Study face indices do not match the loaded mesh.")
    design_mask = selected_faces_to_voxels(
        mesh, voxel_domain, study.design_space_faces, design_depth_mm
    )
    if study.preserve_faces:
        preserve_mask = selected_faces_to_voxels(
            mesh, voxel_domain, study.preserve_faces, design_depth_mm
        )
        design_mask &= ~preserve_mask
    if not design_mask.any():
        raise MeshBridgeError(
            "No design voxels were found. Increase design depth or reduce voxel size."
        )

    domain = VoxelDomain(
        voxel_domain.solid_mask,
        voxel_domain.spacing_mm,
        design_mask,
        voxel_domain.origin_mm,
    )
    active_node_ids, active_node_points = active_voxel_nodes(domain)
    node_tree = cKDTree(active_node_points)
    force_size = int(np.prod(np.asarray(domain.shape) + 1)) * 3
    force_vectors: dict[str, np.ndarray] = {}
    fixed_nodes: set[int] = set()

    for condition in study.conditions:
        if isinstance(condition, FixedConstraint):
            mapped = _map_surface_faces_to_nodes(
                mesh, domain, condition.faces, active_node_ids, active_node_points, node_tree
            )
            fixed_nodes.update(int(node) for node in mapped)
        elif isinstance(condition, ForceLoad):
            force_vector = force_vectors.setdefault(
                condition.load_case, np.zeros(force_size, dtype=np.float64)
            )
            _apply_force_load(
                mesh,
                condition,
                domain,
                active_node_ids,
                active_node_points,
                node_tree,
                force_vector,
            )
        elif isinstance(condition, RadialBearingLoad):
            force_vector = force_vectors.setdefault(
                condition.load_case, np.zeros(force_size, dtype=np.float64)
            )
            _apply_radial_bearing_load(
                mesh,
                condition,
                domain,
                active_node_ids,
                node_tree,
                force_vector,
            )
        elif isinstance(condition, PressureLoad):
            force_vector = force_vectors.setdefault(
                condition.load_case, np.zeros(force_size, dtype=np.float64)
            )
            _apply_pressure_load(
                mesh,
                condition,
                domain,
                active_node_ids,
                active_node_points,
                node_tree,
                force_vector,
            )
        elif isinstance(condition, TorqueLoad):
            force_vector = force_vectors.setdefault(
                condition.load_case, np.zeros(force_size, dtype=np.float64)
            )
            _apply_torque_load(
                mesh,
                condition,
                domain,
                active_node_ids,
                active_node_points,
                node_tree,
                force_vector,
            )

    if not fixed_nodes:
        raise ValueError("Add at least one fixed support before running optimization.")
    if not force_vectors:
        raise ValueError("Add at least one force, pressure, or torque load.")
    geometry_reason = (
        _extrusion_surface_reason(mesh, study, extrusion_axis)
        if extrusion_axis is not None else None
    )
    return TopologyProblem(
        domain=domain,
        material=material,
        fixed_dofs=node_dofs(np.asarray(sorted(fixed_nodes))),
        force_vector=np.stack(tuple(force_vectors.values())),
        load_case_names=tuple(force_vectors),
        extrusion_uniform_load_axes=(
            (extrusion_axis,)
            if extrusion_axis is not None
            and geometry_reason is None
            and _has_uniform_extruded_surface_loads(study, extrusion_axis)
            else ()
        ),
        extrusion_uniform_support_axes=(
            (extrusion_axis,) if extrusion_axis is not None and geometry_reason is None else ()
        ),
        extrusion_thickness_mm=tuple(
            float(mesh.extents[axis]) if axis == extrusion_axis and geometry_reason is None else None
            for axis in range(3)
        ),
        extrusion_geometry_reasons=tuple(
            geometry_reason if axis == extrusion_axis else None for axis in range(3)
        ),
    )


def _has_uniform_extruded_surface_loads(study: Study, axis: int) -> bool:
    loads = [item for item in study.conditions if not isinstance(item, FixedConstraint)]
    return bool(loads) and all(
        isinstance(item, ForceLoad) and abs(item.direction[axis]) <= 1e-10
        for item in loads
    )


def _extrusion_surface_reason(mesh: trimesh.Trimesh, study: Study, axis: int) -> str | None:
    """Conservatively check that condition faces are extruded through the full body."""
    extent = float(mesh.extents[axis])
    tolerance = max(float(np.max(mesh.extents)), 1.0) * 1e-7
    if extent <= tolerance:
        return "Bauteil hat keine ausreichende Extrusionstiefe"
    minimum, maximum = mesh.bounds[:, axis]
    axial_normals = np.abs(mesh.face_normals[:, axis])
    if np.any((axial_normals > 1e-7) & (axial_normals < 1 - 1e-7)):
        return "Originalgeometrie ist kein prismatischer Extrusionskörper"
    cap_faces = np.flatnonzero(axial_normals >= 1 - 1e-7)
    if not len(cap_faces):
        return "Originalgeometrie besitzt keine durchgehenden Stirnflächen"
    caps = mesh.triangles[cap_faces, :, axis]
    if not np.all(
        np.all(np.abs(caps - minimum) <= tolerance, axis=1)
        | np.all(np.abs(caps - maximum) <= tolerance, axis=1)
    ):
        return "Originalgeometrie ist über die Extrusionsrichtung nicht konstant"
    for condition in study.conditions:
        faces = np.asarray(sorted(condition.faces), dtype=np.int64)
        if np.any(np.abs(mesh.face_normals[faces, axis]) > 1e-7):
            return "Lager- oder Lastflächen sind nicht parallel zur Extrusionsrichtung"
        triangles = mesh.faces[faces]
        edges = np.sort(np.concatenate(
            (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
        ), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        if np.any(counts > 2):
            return "Lager- oder Lastflächen besitzen nichtmannigfaltige Kanten"
        boundary = mesh.vertices[unique[counts == 1]]
        if not len(boundary):
            return "Lager- oder Lastflächen besitzen keinen geeigneten Rand"
        axial = boundary[:, :, axis]
        transverse = np.delete(boundary[:, 1] - boundary[:, 0], axis, axis=1)
        parallel = np.linalg.norm(transverse, axis=1) <= tolerance
        at_minimum = np.all(np.abs(axial - minimum) <= tolerance, axis=1)
        at_maximum = np.all(np.abs(axial - maximum) <= tolerance, axis=1)
        if not np.all(parallel | at_minimum | at_maximum):
            return "Lager- oder Lastflächen verlaufen nicht durchgehend über die Dicke"
        if (
            abs(float(np.min(axial)) - minimum) > tolerance
            or abs(float(np.max(axial)) - maximum) > tolerance
        ):
            return "Lager- oder Lastflächen verlaufen nicht durchgehend über die Dicke"
    return None


def optimize_mesh_region(
    mesh: trimesh.Trimesh,
    study: Study,
    voxel_size_mm: float,
    design_depth_mm: float,
    material: Material,
    options: OptimizationOptions,
    progress_callback: Callable[[IterationProgress], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    *,
    max_voxel_cells: int = MAX_VOXEL_CELLS,
    smoothing_sigma_voxels: float = 0.0,
    coarse_to_fine: bool = False,
    coarse_to_fine_start: bool | None = None,
    coarse_scale: float = 0.5,
    refinement_iterations: int | None = None,
    minimum_component_voxels: int = 1,
    minimum_component_fraction: float | None = None,
    minimum_hole_voxels: int = 0,
    taubin_iterations: int = 0,
    taubin_max_volume_loss: float = 0.02,
    match_geometry_volume: bool = False,
    geometry_volume_tolerance: float = 0.005,
) -> MeshOptimizationResult:
    """Voxelize, solve, and Boolean-replace the selected mesh design-space band."""
    domain = voxelize_mesh(mesh, voxel_size_mm, max_cells=max_voxel_cells)
    if cancel_check is not None and cancel_check():
        raise OptimizationCancelledError("Topology optimization was cancelled.")
    problem = build_topology_problem(
        mesh, study, domain, material, design_depth_mm,
        extrusion_axis=options.extrusion_axis if options.extrusion_2d else None,
    )
    support_anchor_mask, load_anchor_mask = _condition_anchor_masks(problem)
    use_coarse_start = _should_use_coarse_to_fine_start(
        int(np.count_nonzero(domain.solid_mask)),
        coarse_to_fine_start,
    )
    warnings = []
    if coarse_to_fine:
        to_problem = TOProblem(
            domain=problem.domain,
            material=problem.material,
            fixed_dofs=problem.fixed_dofs,
            force_vector=problem.force_vector,
            volume_fraction=options.volume_fraction,
            load_case_names=problem.load_case_names,
            load_case_weights=problem.load_case_weights,
            extrusion_uniform_load_axes=problem.extrusion_uniform_load_axes,
            extrusion_uniform_support_axes=problem.extrusion_uniform_support_axes,
            extrusion_thickness_mm=problem.extrusion_thickness_mm,
            extrusion_geometry_reasons=problem.extrusion_geometry_reasons,
        )
        predictor = CoarseToFinePredictor(
            coarse_scale=coarse_scale,
            solver_options=replace(
                options,
                max_iterations=min(options.max_iterations, 30),
            ),
            progress_callback=_phase_progress_callback(
                progress_callback,
                "Grobraster-SIMP",
                0,
                min(options.max_iterations, 30)
                + (refinement_iterations or options.max_iterations)
                + options.max_iterations,
            ),
            cancel_check=cancel_check,
        )
        coarse_iterations = min(options.max_iterations, 30)
        fine_options = (
            options
            if refinement_iterations is None
            else replace(options, max_iterations=refinement_iterations)
        )
        total_iterations = (
            coarse_iterations
            + fine_options.max_iterations
            + options.max_iterations
        )
        prediction_started = time.perf_counter()
        initial_density = predictor.predict(to_problem)
        prediction_seconds = time.perf_counter() - prediction_started
        if cancel_check is not None and cancel_check():
            raise OptimizationCancelledError("Topology optimization was cancelled.")

        evaluation_started = time.perf_counter()
        raw_result = SIMPOptimizer(options).evaluate_density(
            to_problem, initial_density
        )
        raw_evaluation_seconds = time.perf_counter() - evaluation_started

        refinement_started = time.perf_counter()
        optimization = SIMPOptimizer(fine_options).solve(
            to_problem,
            progress_callback=_phase_progress_callback(
                progress_callback,
                "Verfeinerung",
                coarse_iterations,
                total_iterations,
            ),
            cancel_check=cancel_check,
            initial_density=initial_density,
        )
        refinement_seconds = time.perf_counter() - refinement_started
        if cancel_check is not None and cancel_check():
            raise OptimizationCancelledError("Topology optimization was cancelled.")

        reference_started = time.perf_counter()
        reference_optimization = SIMPOptimizer(options).solve(
            to_problem,
            progress_callback=_phase_progress_callback(
                progress_callback,
                "SIMP-Referenz",
                coarse_iterations + fine_options.max_iterations,
                total_iterations,
            ),
            cancel_check=cancel_check,
        )
        reference_seconds = time.perf_counter() - reference_started
        if cancel_check is not None and cancel_check():
            raise OptimizationCancelledError("Topology optimization was cancelled.")

        raw_geometry_density = _geometry_density(raw_result)
        refined_geometry_density = _geometry_density(optimization)
        reference_geometry_density = _geometry_density(reference_optimization)
        try:
            raw_mesh = replace_design_space(
                mesh,
                problem.domain,
                raw_geometry_density,
                smoothing_sigma_voxels=smoothing_sigma_voxels,
                minimum_component_voxels=minimum_component_voxels,
                minimum_component_fraction=minimum_component_fraction,
                minimum_hole_voxels=minimum_hole_voxels,
                taubin_iterations=taubin_iterations,
                taubin_max_volume_loss=taubin_max_volume_loss,
                support_anchor_mask=support_anchor_mask,
                load_anchor_mask=load_anchor_mask,
                target_volume_fraction=options.volume_fraction if match_geometry_volume else None,
                target_volume_tolerance=geometry_volume_tolerance,
                cancel_check=cancel_check,
                extrusion_axis=options.extrusion_axis,
            )
        except MeshBridgeError as exc:
            raw_mesh = None
            warnings.append(f"Coarse-Rohvorschlag konnte nicht rekonstruiert werden: {exc}")
        refined_mesh = replace_design_space(
            mesh,
            problem.domain,
            _geometry_density(optimization),
            smoothing_sigma_voxels=smoothing_sigma_voxels,
            minimum_component_voxels=minimum_component_voxels,
            minimum_component_fraction=minimum_component_fraction,
            minimum_hole_voxels=minimum_hole_voxels,
            taubin_iterations=taubin_iterations,
            taubin_max_volume_loss=taubin_max_volume_loss,
            support_anchor_mask=support_anchor_mask,
            load_anchor_mask=load_anchor_mask,
            target_volume_fraction=options.volume_fraction if match_geometry_volume else None,
            target_volume_tolerance=geometry_volume_tolerance,
            cancel_check=cancel_check,
            extrusion_axis=options.extrusion_axis,
        )
        reference_mesh = replace_design_space(
            mesh,
            problem.domain,
            _geometry_density(reference_optimization),
            smoothing_sigma_voxels=smoothing_sigma_voxels,
            minimum_component_voxels=minimum_component_voxels,
            minimum_component_fraction=minimum_component_fraction,
            minimum_hole_voxels=minimum_hole_voxels,
            taubin_iterations=taubin_iterations,
            taubin_max_volume_loss=taubin_max_volume_loss,
            support_anchor_mask=support_anchor_mask,
            load_anchor_mask=load_anchor_mask,
            target_volume_fraction=options.volume_fraction if match_geometry_volume else None,
            target_volume_tolerance=geometry_volume_tolerance,
            cancel_check=cancel_check,
            extrusion_axis=options.extrusion_axis,
        )
        raw_verification_seconds = 0.0
        raw_variants = ()
        if raw_mesh is not None:
            verification_started = time.perf_counter()
            raw_verification = _verify_reconstructed_mesh(
                mesh, raw_mesh, study, voxel_size_mm, design_depth_mm,
                material, options, max_voxel_cells,
            )
            raw_verification_seconds = time.perf_counter() - verification_started
            raw_variants = (MeshOptimizationVariant(
                "Coarse-Rohvorschlag", raw_mesh, raw_result,
                prediction_seconds + raw_evaluation_seconds + raw_verification_seconds,
                raw_verification,
            ),)
        verification_started = time.perf_counter()
        refined_verification = _verify_reconstructed_mesh(
            mesh,
            refined_mesh,
            study,
            voxel_size_mm,
            design_depth_mm,
            material,
            options,
            max_voxel_cells,
        )
        refined_verification_seconds = time.perf_counter() - verification_started
        verification_started = time.perf_counter()
        reference_verification = _verify_reconstructed_mesh(
            mesh,
            reference_mesh,
            study,
            voxel_size_mm,
            design_depth_mm,
            material,
            options,
            max_voxel_cells,
        )
        reference_verification_seconds = time.perf_counter() - verification_started
        variants = raw_variants + (
            MeshOptimizationVariant(
                "Coarse-to-Fine verfeinert",
                refined_mesh,
                optimization,
                prediction_seconds
                + refinement_seconds
                + refined_verification_seconds,
                refined_verification,
            ),
            MeshOptimizationVariant(
                "SIMP-Referenz",
                reference_mesh,
                reference_optimization,
                reference_seconds + reference_verification_seconds,
                reference_verification,
            ),
        )
        result_mesh = refined_mesh
        solver_seconds = (
            prediction_seconds
            + raw_evaluation_seconds
            + refinement_seconds
            + reference_seconds
            + raw_verification_seconds
            + refined_verification_seconds
            + reference_verification_seconds
        )
        verification_result = refined_verification
    else:
        solve_started = time.perf_counter()
        if use_coarse_start:
            to_problem = TOProblem(
                domain=problem.domain,
                material=problem.material,
                fixed_dofs=problem.fixed_dofs,
                force_vector=problem.force_vector,
                volume_fraction=options.volume_fraction,
                load_case_names=problem.load_case_names,
                load_case_weights=problem.load_case_weights,
                extrusion_uniform_load_axes=problem.extrusion_uniform_load_axes,
                extrusion_uniform_support_axes=problem.extrusion_uniform_support_axes,
                extrusion_thickness_mm=problem.extrusion_thickness_mm,
                extrusion_geometry_reasons=problem.extrusion_geometry_reasons,
            )
            coarse_iterations = min(options.max_iterations, 30)
            total_iterations = coarse_iterations + options.max_iterations
            predictor = CoarseToFinePredictor(
                coarse_scale=coarse_scale,
                solver_options=replace(
                    options,
                    max_iterations=coarse_iterations,
                ),
                progress_callback=_phase_progress_callback(
                    progress_callback,
                    "Automatischer Grobraster-Start",
                    0,
                    total_iterations,
                ),
                cancel_check=cancel_check,
            )
            initial_density = predictor.predict(to_problem)
            if cancel_check is not None and cancel_check():
                raise OptimizationCancelledError(
                    "Topology optimization was cancelled."
                )
            optimization = SIMPOptimizer(options).solve(
                problem,
                progress_callback=_phase_progress_callback(
                    progress_callback,
                    "Feinraster-Verfeinerung",
                    coarse_iterations,
                    total_iterations,
                ),
                cancel_check=cancel_check,
                initial_density=initial_density,
            )
        else:
            optimization = SIMPOptimizer(options).solve(
                problem,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
        solver_seconds = time.perf_counter() - solve_started
        if cancel_check is not None and cancel_check():
            raise OptimizationCancelledError("Topology optimization was cancelled.")
        result_mesh = replace_design_space(
            mesh,
            problem.domain,
            _geometry_density(optimization),
            smoothing_sigma_voxels=smoothing_sigma_voxels,
            minimum_component_voxels=minimum_component_voxels,
            minimum_component_fraction=minimum_component_fraction,
            minimum_hole_voxels=minimum_hole_voxels,
            taubin_iterations=taubin_iterations,
            taubin_max_volume_loss=taubin_max_volume_loss,
            support_anchor_mask=support_anchor_mask,
            load_anchor_mask=load_anchor_mask,
            target_volume_fraction=options.volume_fraction if match_geometry_volume else None,
            target_volume_tolerance=geometry_volume_tolerance,
            cancel_check=cancel_check,
            extrusion_axis=options.extrusion_axis,
        )
        verification_started = time.perf_counter()
        verification_result = _verify_reconstructed_mesh(
            mesh,
            result_mesh,
            study,
            voxel_size_mm,
            design_depth_mm,
            material,
            options,
            max_voxel_cells,
        )
        solver_seconds += time.perf_counter() - verification_started
        variants = ()

    if cancel_check is not None and cancel_check():
        raise OptimizationCancelledError("Topology optimization was cancelled.")
    return MeshOptimizationResult(
        result_mesh,
        problem.domain,
        optimization,
        variants,
        solver_seconds,
        verification_result,
        tuple(warnings),
    )


def _should_use_coarse_to_fine_start(
    solid_voxel_count: int,
    requested: bool | None,
) -> bool:
    if requested is not None:
        return requested
    return solid_voxel_count >= AUTO_COARSE_TO_FINE_MIN_VOXELS


def compare_resolutions(
    mesh: trimesh.Trimesh,
    study: Study,
    design_depth_mm: float,
    material: Material,
    options: OptimizationOptions,
    *,
    voxel_sizes_mm: tuple[float, ...] = (2.0, 1.5, 1.0),
    filter_radius_mm: float,
    max_voxel_cells: int = MAX_VOXEL_CELLS,
    progress_callback: Callable[[IterationProgress], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[ResolutionStudyEntry, ...]:
    """Run the same study at several voxel pitches with AMG/warm-start enabled."""
    if not voxel_sizes_mm or any(
        not math.isfinite(pitch) or pitch <= 0 for pitch in voxel_sizes_mm
    ):
        raise ValueError("Resolution study pitches must be positive finite values.")
    if not math.isfinite(filter_radius_mm) or filter_radius_mm <= 0:
        raise ValueError("Filter radius must be positive and finite.")
    entries: list[ResolutionStudyEntry] = []
    masks: dict[int, tuple[np.ndarray, VoxelDomain]] = {}
    for pitch_index, pitch in enumerate(voxel_sizes_mm):
        if cancel_check is not None and cancel_check():
            raise OptimizationCancelledError("Resolution study was cancelled.")
        started = time.perf_counter()
        try:
            domain = voxelize_mesh(mesh, pitch, max_cells=max_voxel_cells)
            problem = build_topology_problem(
                mesh, study, domain, material, design_depth_mm,
                extrusion_axis=options.extrusion_axis if options.extrusion_2d else None,
            )
            resolution_options = replace(
                options,
                filter_radius=filter_radius_mm / pitch,
                linear_solver="auto",
                linear_solver_warm_start=True,
            )
            callback = _phase_progress_callback(
                progress_callback,
                f"Auflösung {pitch:g} mm",
                pitch_index * options.max_iterations,
                len(voxel_sizes_mm) * options.max_iterations,
            )
            result = SIMPOptimizer(resolution_options).solve(
                problem,
                progress_callback=callback,
                cancel_check=cancel_check,
            )
            entries.append(
                ResolutionStudyEntry(
                    voxel_size_mm=pitch,
                    grid_shape=domain.shape,
                    free_dof_count=result.free_dof_count,
                    solver_name=result.solver_name,
                    linear_solver_iterations=result.linear_solver_iterations,
                    compliance=result.compliance,
                    optimization_iterations=result.iterations,
                    converged=result.converged,
                    elapsed_seconds=time.perf_counter() - started,
                    volume_fraction=result.volume_fraction,
                )
            )
            masks[pitch_index] = (
                problem.domain.design_mask & (_geometry_density(result) >= 0.5),
                problem.domain,
            )
        except OptimizationCancelledError:
            raise
        except (MeshBridgeError, ValueError, RuntimeError) as exc:
            entries.append(
                ResolutionStudyEntry(
                    voxel_size_mm=pitch,
                    elapsed_seconds=time.perf_counter() - started,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    if masks:
        reference_index = min(masks, key=lambda index: entries[index].voxel_size_mm)
        reference_mask, reference_domain = masks[reference_index]
        for index, (mask, domain) in masks.items():
            entries[index] = replace(
                entries[index],
                density_iou=_density_mask_iou(mask, domain, reference_mask, reference_domain),
                iou_reference_pitch_mm=entries[reference_index].voxel_size_mm,
            )
    return tuple(entries)


def _density_mask_iou(
    mask: np.ndarray,
    domain: VoxelDomain,
    reference_mask: np.ndarray,
    reference_domain: VoxelDomain,
) -> float:
    """Compare thresholded design fields at the reference grid's cell centers."""
    coordinates = np.indices(reference_domain.shape, dtype=np.float64)
    for axis in range(3):
        centers = (
            reference_domain.origin_mm[axis]
            + (coordinates[axis] + 0.5) * reference_domain.spacing_mm[axis]
        )
        coordinates[axis] = (
            (centers - domain.origin_mm[axis]) / domain.spacing_mm[axis] - 0.5
        )
    sampled = ndimage.map_coordinates(
        mask.astype(np.uint8), coordinates, order=0, mode="grid-constant", cval=0
    ).astype(bool)
    union = np.count_nonzero(sampled | reference_mask)
    return float(np.count_nonzero(sampled & reference_mask) / union) if union else 1.0


def _geometry_density(result: OptimizationResult) -> np.ndarray:
    """Use the projected field shown in the iteration preview."""
    return result.density


def _verify_reconstructed_mesh(
    original_mesh: trimesh.Trimesh,
    reconstructed_mesh: trimesh.Trimesh,
    study: Study,
    voxel_size_mm: float,
    design_depth_mm: float,
    material: Material,
    options: OptimizationOptions,
    max_voxel_cells: int,
) -> OptimizationResult:
    """Re-voxelize the final mesh, remap conditions, and solve its full-solid FEM."""
    final_domain = voxelize_mesh(
        reconstructed_mesh, voxel_size_mm, max_cells=max_voxel_cells
    )
    final_problem = build_topology_problem(
        original_mesh,
        study,
        final_domain,
        material,
        design_depth_mm,
    )
    return SIMPOptimizer(options).evaluate_density(
        final_problem, final_domain.solid_mask.astype(np.float64)
    )


def _condition_anchor_masks(
    problem: TopologyProblem,
) -> tuple[np.ndarray, np.ndarray]:
    domain = problem.domain
    node_grid = node_numbering(domain.shape)
    support_nodes = np.unique(problem.fixed_dofs // 3)
    loaded_dofs = np.flatnonzero(np.any(problem.force_vector != 0, axis=0))
    load_nodes = np.unique(loaded_dofs // 3)
    support_node_mask = np.isin(node_grid, support_nodes)
    load_node_mask = np.isin(node_grid, load_nodes)
    support_cells = np.zeros(domain.shape, dtype=bool)
    load_cells = np.zeros(domain.shape, dtype=bool)
    corner_offsets = (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    )
    for offset in corner_offsets:
        slices = tuple(
            slice(offset[axis], offset[axis] + domain.shape[axis])
            for axis in range(3)
        )
        support_cells |= support_node_mask[slices]
        load_cells |= load_node_mask[slices]
    return (
        support_cells & domain.solid_mask,
        load_cells & domain.solid_mask,
    )


def _phase_progress_callback(
    callback: Callable[[IterationProgress], None] | None,
    phase: str,
    iteration_offset: int,
    total_iterations: int,
) -> Callable[[IterationProgress], None] | None:
    if callback is None:
        return None

    def report(progress: IterationProgress) -> None:
        callback(
            replace(
                progress,
                iteration=iteration_offset + progress.iteration,
                maximum_iterations=total_iterations,
                phase=phase,
            )
        )

    return report


def _map_surface_faces_to_nodes(
    mesh: trimesh.Trimesh,
    domain: VoxelDomain,
    faces: frozenset[int],
    node_ids: np.ndarray,
    node_points: np.ndarray,
    node_tree,
) -> np.ndarray:
    face_indices = np.asarray(sorted(faces), dtype=np.int64)
    distances = distances_to_selected_faces(mesh, face_indices, node_points)
    tolerance = 0.5 * float(np.linalg.norm(domain.spacing_mm)) + 1e-9
    mapped = node_ids[distances <= tolerance]
    if mapped.size == 0:
        raise MeshBridgeError(
            "Selected support or torque faces do not reach any voxel nodes; "
            "try a smaller voxel size."
        )
    return mapped


def _triangle_node_sets(
    mesh: trimesh.Trimesh,
    faces: np.ndarray,
    node_ids: np.ndarray,
    node_tree: cKDTree,
    domain: VoxelDomain,
) -> list[np.ndarray]:
    triangles = mesh.triangles[faces]
    spacing = min(domain.spacing_mm)
    divisions = np.maximum(
        1,
        np.ceil(
            np.max(
                np.linalg.norm(
                    triangles - np.roll(triangles, shift=1, axis=1), axis=2
                ),
                axis=1,
            )
            / spacing
        ).astype(np.int64),
    )
    sample_points: list[np.ndarray] = []
    sample_counts: list[int] = []
    for triangle, count in zip(triangles, divisions):
        weights = [
            (1.0 - i / count - j / count, i / count, j / count)
            for i in range(count + 1)
            for j in range(count + 1 - i)
        ]
        points = np.asarray(weights) @ triangle
        sample_points.extend(points)
        sample_counts.append(len(points))

    distances, nearest = node_tree.query(
        np.asarray(sample_points), workers=-1
    )
    if np.any(distances > np.linalg.norm(domain.spacing_mm) + 1e-9):
        raise MeshBridgeError(
            "Selected load faces do not map to nearby voxel nodes; "
            "try a smaller voxel size."
        )
    mapped = node_ids[np.asarray(nearest, dtype=np.int64)]
    node_sets = []
    offset = 0
    for count in sample_counts:
        node_sets.append(np.unique(mapped[offset : offset + count]))
        offset += count
    return node_sets


def _apply_force_load(
    mesh: trimesh.Trimesh,
    load: ForceLoad,
    domain: VoxelDomain,
    node_ids: np.ndarray,
    node_points: np.ndarray,
    node_tree,
    force_vector: np.ndarray,
) -> None:
    faces = np.asarray(sorted(load.faces), dtype=np.int64)
    areas = mesh.area_faces[faces]
    total_area = float(np.sum(areas))
    if total_area <= 0:
        raise MeshBridgeError("Force faces have zero total area.")
    mapped = _triangle_node_sets(mesh, faces, node_ids, node_tree, domain)
    direction = np.asarray(load.direction)
    for face_offset, nodes in enumerate(mapped):
        share = (
            load.magnitude
            * areas[face_offset]
            / total_area
            / len(nodes)
            * direction
        )
        _accumulate_nodal_forces(force_vector, nodes, share[None, :])


def _apply_radial_bearing_load(
    mesh: trimesh.Trimesh,
    load: RadialBearingLoad,
    domain: VoxelDomain,
    node_ids: np.ndarray,
    node_tree,
    force_vector: np.ndarray,
) -> None:
    faces = np.asarray(sorted(load.faces), dtype=np.int64)
    points = mesh.triangles_center[faces]
    areas = mesh.area_faces[faces]
    axis = np.asarray(load.axis, dtype=np.float64)
    direction = np.asarray(load.direction, dtype=np.float64)
    reference = np.array((1.0, 0.0, 0.0))
    if abs(float(np.dot(axis, reference))) > 0.9:
        reference = np.array((0.0, 1.0, 0.0))
    basis_u = np.cross(axis, reference)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(axis, basis_u)
    projected = np.column_stack((points @ basis_u, points @ basis_v))
    x, y = projected.T
    fit_matrix = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    center_x, center_y, _ = np.linalg.lstsq(
        fit_matrix, x * x + y * y, rcond=None
    )[0]
    axial_coordinate = float(np.mean(points @ axis))
    center = center_x * basis_u + center_y * basis_v + axial_coordinate * axis
    axial_offsets = points @ axis - axial_coordinate
    radial = points - center - axial_offsets[:, None] * axis
    radii = np.linalg.norm(radial, axis=1)
    mean_radius = float(np.mean(radii))
    if (
        not np.isfinite(mean_radius)
        or mean_radius <= 1e-9
        or float(np.std(radii)) > 0.35 * mean_radius
    ):
        raise MeshBridgeError(
            "Radial bearing loads require faces from one cylindrical hole wall."
        )
    radial_directions = -radial / radii[:, None]
    alignment = radial_directions @ direction
    loaded_half = alignment > 1e-6
    if not np.any(loaded_half):
        raise MeshBridgeError(
            "No selected hole-wall faces lie on the requested loaded half."
        )
    weights = areas * np.maximum(alignment, 0.0)
    projected_resultant = float(
        np.sum(weights[:, None] * radial_directions, axis=0) @ direction
    )
    if not math.isfinite(projected_resultant) or projected_resultant <= 1e-12:
        raise MeshBridgeError("Radial bearing load has no usable resultant.")
    scale = load.magnitude / projected_resultant
    mapped = _triangle_node_sets(mesh, faces, node_ids, node_tree, domain)
    for face_offset, nodes in enumerate(mapped):
        if not loaded_half[face_offset]:
            continue
        face_force = (
            radial_directions[face_offset]
            * weights[face_offset]
            * scale
        )
        _accumulate_nodal_forces(
            force_vector, nodes, (face_force / len(nodes))[None, :]
        )


def _apply_pressure_load(
    mesh: trimesh.Trimesh,
    load: PressureLoad,
    domain: VoxelDomain,
    node_ids: np.ndarray,
    node_points: np.ndarray,
    node_tree,
    force_vector: np.ndarray,
) -> None:
    faces = np.asarray(sorted(load.faces), dtype=np.int64)
    areas = mesh.area_faces[faces]
    mapped = _triangle_node_sets(mesh, faces, node_ids, node_tree, domain)
    normals = mesh.face_normals[faces]
    for face_offset, nodes in enumerate(mapped):
        share = (
            load.magnitude
            * areas[face_offset]
            / len(nodes)
            * normals[face_offset]
        )
        _accumulate_nodal_forces(force_vector, nodes, share[None, :])


def _apply_torque_load(
    mesh: trimesh.Trimesh,
    load: TorqueLoad,
    domain: VoxelDomain,
    node_ids: np.ndarray,
    node_points: np.ndarray,
    node_tree,
    force_vector: np.ndarray,
) -> None:
    nodes = _map_surface_faces_to_nodes(
        mesh, domain, load.faces, node_ids, node_points, node_tree
    )
    point_lookup = {int(node): point for node, point in zip(node_ids, node_points)}
    points = np.asarray([point_lookup[int(node)] for node in nodes])
    axis = np.asarray(load.direction, dtype=np.float64)
    center = points.mean(axis=0)
    radial = points - center
    radial -= (radial @ axis)[:, None] * axis
    denominator = float(np.sum(radial * radial))
    if denominator <= 1e-12:
        raise MeshBridgeError("Mapped torque faces do not span a lever arm.")
    forces = np.cross(axis, radial) * (load.magnitude / denominator)
    _accumulate_nodal_forces(
        force_vector,
        nodes[:, None],
        forces[:, None, :],
    )


def _accumulate_nodal_forces(
    force_vector: np.ndarray, mapped_nodes: np.ndarray, forces: np.ndarray
) -> None:
    nodes = np.asarray(mapped_nodes, dtype=np.int64).reshape(-1)
    values = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
    for axis in range(3):
        np.add.at(force_vector, nodes * 3 + axis, values[:, axis])
