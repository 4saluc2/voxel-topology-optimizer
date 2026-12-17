"""Vectorized hexahedral FEM and SIMP density-based topology optimization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable
import math
import warnings

import numpy as np
from scipy import fft, ndimage, signal
from scipy.sparse import csc_matrix, coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, cg, splu

from generative_design.solver.diagnostics import DensityDiagnostics, analyze_density
from generative_design.solver.direct import PardisoUnavailableError, ReusablePardiso
from generative_design.solver.materials import Material
from generative_design.solver.problem import TOProblem, TopologyProblem
from generative_design.solver.resources import optimizer_memory_budget


class OptimizationCancelledError(RuntimeError):
    """Raised when an optimizer cancellation callback requests a stop."""


@dataclass(frozen=True)
class OptimizationOptions:
    """SIMP and density-filter settings."""

    volume_fraction: float = 0.35
    penalization: float = 3.0
    filter_radius: float = 1.5
    max_iterations: int = 80
    tolerance: float = 0.01
    move_limit: float = 0.2
    minimum_density: float = 0.001
    minimum_stiffness: float = 1e-9
    projection_threshold: float = 0.5
    projection_beta_start: float = 1.0
    projection_beta_max: float = 8.0
    projection_beta_interval: int = 15
    projection_beta_factor: float = 1.5
    adaptive_move_limit: bool = True
    move_limit_shrink: float = 0.7
    move_limit_grow: float = 1.1
    minimum_move_limit_fraction: float = 0.02
    keep_best_iterate: bool = True
    direct_solver_dof_limit: int = 200_000
    direct_solver_symmetric: bool = False
    linear_solver: str = "auto"
    linear_solver_warm_start: bool = True
    linear_solver_tolerance: float = 1e-8
    linear_solver_initial_tolerance: float = 1e-4
    linear_solver_adaptive_tolerance: bool = True
    linear_solver_max_iterations: int = 2_000
    intermediate_result_interval: int = 0
    extrusion_axis: int | None = None
    extrusion_2d: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.volume_fraction < 1:
            raise ValueError("Volume fraction must be between zero and one.")
        if self.penalization < 1 or not math.isfinite(self.penalization):
            raise ValueError("SIMP penalization must be finite and at least one.")
        if self.filter_radius <= 0 or not math.isfinite(self.filter_radius):
            raise ValueError("Filter radius must be positive and finite.")
        if self.max_iterations < 1 or self.projection_beta_interval < 1:
            raise ValueError("Iteration limits must be positive.")
        if self.intermediate_result_interval < 0:
            raise ValueError("Intermediate-result interval must not be negative.")
        if self.tolerance <= 0 or not math.isfinite(self.tolerance):
            raise ValueError("Convergence tolerance must be positive and finite.")
        if not 0 < self.move_limit <= 1:
            raise ValueError("Move limit must be in the range (0, 1].")
        if not 0 < self.minimum_density < self.volume_fraction:
            raise ValueError(
                "Minimum density must be positive and lower than volume fraction."
            )
        if not 0 < self.minimum_stiffness < 1:
            raise ValueError("Minimum stiffness must be in the range (0, 1).")
        if not 0 < self.projection_threshold < 1:
            raise ValueError("Projection threshold must be between zero and one.")
        if (
            self.projection_beta_start <= 0
            or self.projection_beta_max < self.projection_beta_start
            or not math.isfinite(self.projection_beta_start)
            or not math.isfinite(self.projection_beta_max)
        ):
            raise ValueError("Projection beta values must be positive and ordered.")
        if self.direct_solver_dof_limit < 0:
            raise ValueError("Direct solver DOF limit must not be negative.")
        if self.projection_beta_factor <= 1 or not math.isfinite(
            self.projection_beta_factor
        ):
            raise ValueError("Projection beta factor must be finite and above one.")
        if not 0 < self.move_limit_shrink < 1 or self.move_limit_grow < 1:
            raise ValueError(
                "Move-limit shrink must be in (0, 1) and grow at least one."
            )
        if not 0 < self.minimum_move_limit_fraction <= 1:
            raise ValueError("Minimum move-limit fraction must be in (0, 1].")
        if self.linear_solver not in {"auto", "jacobi", "amg"}:
            raise ValueError("Linear solver must be 'auto', 'jacobi', or 'amg'.")
        if self.extrusion_axis not in {None, 0, 1, 2}:
            raise ValueError("Extrusion axis must be None, 0, 1, or 2.")
        if (
            self.linear_solver_tolerance <= 0
            or not math.isfinite(self.linear_solver_tolerance)
            or self.linear_solver_tolerance >= 1
        ):
            raise ValueError(
                "Linear solver tolerance must be positive, finite, and below one."
            )
        if (
            self.linear_solver_initial_tolerance < self.linear_solver_tolerance
            or not math.isfinite(self.linear_solver_initial_tolerance)
            or self.linear_solver_initial_tolerance >= 1
        ):
            raise ValueError(
                "Initial linear solver tolerance must be finite, below one, "
                "and no stricter than the final tolerance."
            )
        if self.linear_solver_max_iterations < 1:
            raise ValueError("Linear solver iteration limit must be positive.")


@dataclass(frozen=True)
class IterationProgress:
    """Metrics reported after one completed optimization iteration."""

    iteration: int
    maximum_iterations: int
    compliance: float
    volume_fraction: float
    maximum_displacement_mm: float
    maximum_von_mises_mpa: float
    maximum_design_change: float
    projection_beta: float
    phase: str = ""
    linear_solver: str = ""
    linear_solver_iterations: int = 0
    linear_solver_tolerance: float | None = None
    relative_compliance_change: float | None = None
    maximum_von_mises_mpa_masked: float | None = None
    density_snapshot: np.ndarray | None = None
    grid_spacing_mm: tuple[float, float, float] | None = None
    grid_origin_mm: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class OptimizationResult:
    """Final density field, displacement solution, and convergence metrics."""

    density: np.ndarray
    displacement: np.ndarray
    compliance: float
    volume_fraction: float
    mass_kg: float
    maximum_displacement_mm: float
    maximum_von_mises_mpa: float
    iterations: int
    converged: bool
    history: tuple[IterationProgress, ...]
    case_displacements: np.ndarray
    load_case_compliances: tuple[float, ...]
    solid_volume_mm3: float
    solver_name: str = ""
    active_dof_count: int = 0
    free_dof_count: int = 0
    linear_solver_iterations: int = 0
    density_diagnostics: DensityDiagnostics | None = None
    filtered_density: np.ndarray | None = None
    projection_beta: float = 1.0
    material_yield_strength_mpa: float | None = None
    maximum_von_mises_mpa_masked: float | None = None
    stress_excluded_element_count: int = 0
    restored_iteration: int | None = None


class SIMPOptimizer:
    """Compliance-minimizing SIMP solver over a structured voxel domain."""

    def __init__(self, options: OptimizationOptions | None = None) -> None:
        self.options = options or OptimizationOptions()

    def evaluate_density(
        self,
        problem: TopologyProblem,
        density: np.ndarray,
    ) -> OptimizationResult:
        """Evaluate one density field by FEM without performing SIMP updates."""
        options = self.options
        volume_fraction = (
            problem.volume_fraction
            if isinstance(problem, TOProblem)
            else options.volume_fraction
        )
        if options.minimum_density >= volume_fraction:
            raise ValueError(
                "Minimum density must be lower than the problem volume fraction."
            )
        design = problem.domain.design_mask
        assert design is not None
        seed = _validated_density_array(density, problem.domain.shape)
        evaluated_density = np.zeros(problem.domain.shape, dtype=np.float64)
        evaluated_density[problem.domain.solid_mask & ~design] = 1.0
        evaluated_density[design] = seed[design]

        fem = _HexahedralSystem(problem, options)
        displacement, compliance, _, case_compliances = fem.solve(evaluated_density)
        density_diagnostics = analyze_density(evaluated_density, problem.domain)
        maximum_displacement, maximum_stress, masked_stress = fem.response_metrics(
            evaluated_density, displacement
        )
        volume_fraction = float(np.mean(evaluated_density[design]))
        element_volume_mm3 = math.prod(problem.domain.spacing_mm)
        solid_volume_mm3 = (
            float(np.sum(evaluated_density[problem.domain.solid_mask]))
            * element_volume_mm3
        )
        mass_kg = (
            solid_volume_mm3
            * 1e-9
            * problem.material.density_kg_m3
        )
        case_displacements = np.moveaxis(
            displacement.reshape(
                tuple(size + 1 for size in problem.domain.shape)
                + (3, problem.force_vector.shape[0])
            ),
            -1,
            0,
        )
        return OptimizationResult(
            density=evaluated_density,
            displacement=case_displacements[0],
            compliance=compliance,
            volume_fraction=volume_fraction,
            mass_kg=mass_kg,
            maximum_displacement_mm=maximum_displacement,
            maximum_von_mises_mpa=maximum_stress,
            maximum_von_mises_mpa_masked=masked_stress,
            stress_excluded_element_count=int(np.count_nonzero(fem.singular_element_mask)),
            iterations=0,
            converged=False,
            history=(),
            case_displacements=case_displacements,
            load_case_compliances=tuple(float(value) for value in case_compliances),
            solid_volume_mm3=solid_volume_mm3,
            solver_name=fem.solver_name,
            active_dof_count=fem.used_dofs.size,
            free_dof_count=fem.free_dofs.size,
            linear_solver_iterations=fem.last_linear_solver_iterations,
            density_diagnostics=density_diagnostics,
            filtered_density=evaluated_density.copy(),
            material_yield_strength_mpa=problem.material.yield_strength_mpa,
        )

    def solve(
        self,
        problem: TopologyProblem,
        progress_callback: Callable[[IterationProgress], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        *,
        initial_density: np.ndarray | None = None,
    ) -> OptimizationResult:
        """Optimize design-cell densities subject to a volume-fraction limit.

        ``cancel_check`` is polled once before each FEM solve. Raising from a
        progress callback also stops the solve and is propagated to the caller.
        ``initial_density`` is a full-grid field; only its design-space values
        are optimized, while solid cells outside that space remain preserved.
        For ``TOProblem``, its volume fraction overrides the options value.
        """
        options = self.options
        domain = problem.domain
        design = domain.design_mask
        assert design is not None
        volume_fraction = (
            problem.volume_fraction
            if isinstance(problem, TOProblem)
            else options.volume_fraction
        )
        if options.minimum_density >= volume_fraction:
            raise ValueError(
                "Minimum density must be lower than the problem volume fraction."
            )
        design_count = int(np.count_nonzero(design))
        target_volume = volume_fraction * design_count

        plane_reason = None
        if options.extrusion_axis is not None and options.extrusion_2d:
            from generative_design.solver.plane_stress import (
                PlaneStressSystem,
                plane_stress_ineligibility,
            )

            plane_reason = plane_stress_ineligibility(problem, options.extrusion_axis)
            fem = (
                PlaneStressSystem(problem, options)
                if plane_reason is None
                else _HexahedralSystem(problem, options, cache_assembly=True)
            )
        else:
            fem = _HexahedralSystem(problem, options, cache_assembly=True)

        def reported_solver() -> str:
            if plane_reason is not None:
                return f"3D (2D nicht geeignet: {plane_reason}) / {fem.solver_name}"
            return fem.solver_name

        kernel = _density_filter_kernel(options.filter_radius)
        if options.extrusion_axis is not None and options.extrusion_2d and plane_reason is None:
            center = kernel.shape[options.extrusion_axis] // 2
            indices = np.arange(kernel.shape[options.extrusion_axis])
            shape = [1, 1, 1]
            shape[options.extrusion_axis] = len(indices)
            kernel = kernel * (indices.reshape(shape) == center)
        filter_weights = ndimage.convolve(
            design.astype(np.float64), kernel, mode="constant", cval=0.0
        )
        filter_weights = np.maximum(filter_weights, np.finfo(float).eps)
        variables = np.zeros(domain.shape, dtype=np.float64)
        if initial_density is None:
            variables[design] = volume_fraction
        else:
            seed = _validated_density_array(initial_density, domain.shape)
            variables[design] = seed[design]
        variables = _enforce_extrusion(
            variables, design, options.extrusion_axis
        )
        beta = options.projection_beta_start
        history: list[IterationProgress] = []
        converged = False
        stable_iterations = 0
        previous_compliance: float | None = None
        base_move = options.move_limit
        move = np.full(domain.shape, base_move, dtype=np.float64)
        previous_delta: np.ndarray | None = None
        iterations_at_beta = 0
        variables_beta: float | None = None
        best_compliance: float | None = None
        best_variables: np.ndarray | None = None
        best_iteration = 0
        multiplier_hint: float | None = None
        load_case_count = problem.force_vector.shape[0]
        final_displacement = np.zeros(
            (fem.dof_count, load_case_count), dtype=np.float64
        )
        final_density = np.zeros(domain.shape, dtype=np.float64)
        final_filtered_density = np.zeros(domain.shape, dtype=np.float64)
        final_case_compliances = np.zeros(load_case_count, dtype=np.float64)
        total_linear_solver_iterations = 0

        for iteration in range(1, options.max_iterations + 1):
            if cancel_check is not None and cancel_check():
                raise OptimizationCancelledError("Topology optimization was cancelled.")

            filtered, projected, projection_derivative = _project_density(
                variables, design, filter_weights, kernel, beta, options
            )
            density = np.zeros(domain.shape, dtype=np.float64)
            density[domain.solid_mask & ~design] = 1.0
            density[design] = projected[design]
            (
                displacement,
                compliance,
                element_energy,
                case_compliances,
            ) = fem.solve(
                density,
                relative_tolerance=_iteration_solver_tolerance(
                    iteration, options
                ),
            )
            total_linear_solver_iterations += fem.last_linear_solver_iterations

            dc_drho = np.zeros(domain.shape, dtype=np.float64)
            dc_drho[design] = (
                -options.penalization
                * (1.0 - options.minimum_stiffness)
                * np.maximum(projected[design], options.minimum_density)
                ** (options.penalization - 1.0)
                * element_energy[design]
            )
            dc_dx = _filter_gradient(
                dc_drho * projection_derivative, design, filter_weights, kernel
            )
            dv_dx = _filter_gradient(
                projection_derivative, design, filter_weights, kernel
            )
            dc_dx = _aggregate_extrusion_gradient(
                dc_dx, design, options.extrusion_axis
            )
            dv_dx = _aggregate_extrusion_gradient(
                dv_dx, design, options.extrusion_axis
            )

            updated, multiplier_hint = _optimality_criteria_update(
                variables,
                design,
                dc_dx,
                dv_dx,
                target_volume,
                design_count,
                beta,
                filter_weights,
                kernel,
                options,
                move,
                multiplier_hint,
            )
            updated = _enforce_extrusion(
                updated, design, options.extrusion_axis
            )
            delta = updated - variables
            delta[~design] = 0.0
            change = float(np.max(np.abs(delta[design])))
            # Only evaluations whose variables were volume-matched at this beta
            # are comparable; the first evaluation after a beta jump is not.
            if (
                options.keep_best_iterate
                and variables_beta == beta
                and (best_compliance is None or compliance < best_compliance)
            ):
                best_compliance = compliance
                best_variables = variables.copy()
                best_iteration = iteration
            if options.adaptive_move_limit:
                if previous_delta is not None:
                    flipped = delta * previous_delta < 0.0
                    steady = delta * previous_delta > 0.0
                    move = np.where(flipped, move * options.move_limit_shrink, move)
                    move = np.where(
                        steady,
                        np.minimum(move * options.move_limit_grow, base_move),
                        move,
                    )
                    move = np.maximum(
                        move, base_move * options.minimum_move_limit_fraction
                    )
                previous_delta = delta
            variables = updated
            variables_beta = beta

            final_displacement = displacement
            final_density = density
            final_case_compliances = case_compliances
            maximum_displacement, maximum_stress, masked_stress = fem.response_metrics(
                density, displacement
            )
            current_volume_fraction = float(np.mean(projected[design]))
            relative_compliance_change = (
                None
                if previous_compliance is None
                else abs(compliance - previous_compliance)
                / max(abs(previous_compliance), np.finfo(float).eps)
            )
            progress = IterationProgress(
                iteration=iteration,
                maximum_iterations=options.max_iterations,
                compliance=compliance,
                volume_fraction=current_volume_fraction,
                maximum_displacement_mm=maximum_displacement,
                maximum_von_mises_mpa=maximum_stress,
                maximum_design_change=change,
                projection_beta=beta,
                linear_solver=reported_solver(),
                linear_solver_iterations=fem.last_linear_solver_iterations,
                linear_solver_tolerance=fem.last_linear_solver_tolerance,
                relative_compliance_change=relative_compliance_change,
                maximum_von_mises_mpa_masked=masked_stress,
                density_snapshot=(
                    density.copy()
                    if options.intermediate_result_interval
                    and iteration % options.intermediate_result_interval == 0
                    else None
                ),
                grid_spacing_mm=(
                    domain.spacing_mm
                    if options.intermediate_result_interval
                    and iteration % options.intermediate_result_interval == 0
                    else None
                ),
                grid_origin_mm=(
                    domain.origin_mm
                    if options.intermediate_result_interval
                    and iteration % options.intermediate_result_interval == 0
                    else None
                ),
            )
            history.append(progress)
            if progress_callback is not None:
                progress_callback(progress)

            if (
                change < options.tolerance
                and relative_compliance_change is not None
                and relative_compliance_change < options.tolerance
                and beta >= options.projection_beta_max
            ):
                stable_iterations += 1
                if stable_iterations >= 3:
                    converged = True
                    break
            else:
                stable_iterations = 0
            previous_compliance = compliance

            iterations_at_beta += 1
            if beta < options.projection_beta_max and iterations_at_beta >= (
                options.projection_beta_interval
            ):
                settled = (
                    relative_compliance_change is not None
                    and relative_compliance_change < 3.0 * options.tolerance
                )
                if settled or iterations_at_beta >= 2 * options.projection_beta_interval:
                    beta = min(
                        beta * options.projection_beta_factor,
                        options.projection_beta_max,
                    )
                    iterations_at_beta = 0
                    best_compliance = None
                    best_variables = None
                    if options.adaptive_move_limit:
                        move = np.maximum(move, 0.5 * base_move)

        final_filtered_density, final_projected, _ = _project_density(
            variables, design, filter_weights, kernel, beta, options
        )
        final_density = np.zeros(domain.shape, dtype=np.float64)
        final_density[domain.solid_mask & ~design] = 1.0
        final_density[design] = final_projected[design]
        (
            final_displacement,
            compliance,
            _,
            final_case_compliances,
        ) = fem.solve(final_density)
        total_linear_solver_iterations += fem.last_linear_solver_iterations
        restored_iteration: int | None = None
        if (
            not converged
            and best_variables is not None
            and best_compliance is not None
            and best_compliance < compliance
        ):
            variables = best_variables
            restored_iteration = best_iteration
            final_filtered_density, final_projected, _ = _project_density(
                variables, design, filter_weights, kernel, beta, options
            )
            final_density = np.zeros(domain.shape, dtype=np.float64)
            final_density[domain.solid_mask & ~design] = 1.0
            final_density[design] = final_projected[design]
            (
                final_displacement,
                compliance,
                _,
                final_case_compliances,
            ) = fem.solve(final_density)
            total_linear_solver_iterations += fem.last_linear_solver_iterations
        if (
            not np.isfinite(final_filtered_density).all()
            or np.any(final_filtered_density < -1e-9)
            or np.any(final_filtered_density > 1.0 + 1e-9)
        ):
            raise ValueError("Filtered density is outside [0, 1] beyond numerical tolerance.")
        np.clip(final_filtered_density, 0.0, 1.0, out=final_filtered_density)
        maximum_displacement, maximum_stress, masked_stress = fem.response_metrics(
            final_density, final_displacement
        )
        volume_fraction = float(np.mean(final_density[design]))
        if progress_callback is not None and options.intermediate_result_interval:
            progress_callback(replace(
                history[-1],
                compliance=compliance,
                volume_fraction=volume_fraction,
                maximum_displacement_mm=maximum_displacement,
                maximum_von_mises_mpa=maximum_stress,
                maximum_von_mises_mpa_masked=masked_stress,
                projection_beta=beta,
                density_snapshot=final_density.copy(),
                grid_spacing_mm=domain.spacing_mm,
                grid_origin_mm=domain.origin_mm,
            ))
        element_volume_mm3 = getattr(fem, "element_volume_mm3", math.prod(domain.spacing_mm))
        mass_kg = (
            float(np.sum(final_density[domain.solid_mask]))
            * element_volume_mm3
            * 1e-9
            * problem.material.density_kg_m3
        )
        solid_volume_mm3 = (
            float(np.sum(final_density[domain.solid_mask])) * element_volume_mm3
        )
        case_displacements = np.moveaxis(
            final_displacement.reshape(
                tuple(size + 1 for size in domain.shape) + (3, load_case_count)
            ),
            -1,
            0,
        )
        return OptimizationResult(
            density=final_density,
            displacement=case_displacements[0],
            compliance=compliance,
            volume_fraction=volume_fraction,
            mass_kg=mass_kg,
            maximum_displacement_mm=maximum_displacement,
            maximum_von_mises_mpa=maximum_stress,
            maximum_von_mises_mpa_masked=masked_stress,
            stress_excluded_element_count=int(np.count_nonzero(fem.singular_element_mask)),
            restored_iteration=restored_iteration,
            iterations=len(history),
            converged=converged,
            history=tuple(history),
            case_displacements=case_displacements,
            load_case_compliances=tuple(float(value) for value in final_case_compliances),
            solid_volume_mm3=solid_volume_mm3,
            solver_name=reported_solver(),
            active_dof_count=fem.used_dofs.size,
            free_dof_count=fem.free_dofs.size,
            linear_solver_iterations=total_linear_solver_iterations,
            density_diagnostics=analyze_density(final_filtered_density, domain),
            filtered_density=final_filtered_density,
            projection_beta=beta,
            material_yield_strength_mpa=problem.material.yield_strength_mpa,
        )


class _HexahedralSystem:
    """Cached structured-hex connectivity and sparse stiffness assembly."""

    _LOCAL_NODES = (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    )

    def __init__(
        self, problem: TopologyProblem, options: OptimizationOptions, *,
        cache_assembly: bool = False,
    ) -> None:
        self.problem = problem
        self.options = options
        domain = problem.domain
        self.dof_count = int(np.prod(np.asarray(domain.shape) + 1)) * 3
        nodes = np.arange(self.dof_count // 3, dtype=np.int64).reshape(
            tuple(size + 1 for size in domain.shape)
        )
        element_nodes = np.stack(
            [
                nodes[
                    offset[0] : offset[0] + domain.shape[0],
                    offset[1] : offset[1] + domain.shape[1],
                    offset[2] : offset[2] + domain.shape[2],
                ]
                for offset in self._LOCAL_NODES
            ],
            axis=-1,
        ).reshape(-1, 8)
        self.active_flat_indices = np.flatnonzero(domain.solid_mask.ravel())
        active_nodes = element_nodes[self.active_flat_indices]
        self.element_dofs = (
            active_nodes[:, :, None] * 3 + np.arange(3, dtype=np.int64)
        ).reshape(-1, 24)
        self.used_dofs = np.unique(self.element_dofs)
        loaded_dofs = np.flatnonzero(
            np.any(problem.force_vector != 0, axis=0)
        )
        condition_dofs = np.union1d(problem.fixed_dofs, loaded_dofs)
        self.singular_element_mask = np.any(
            np.isin(self.element_dofs, condition_dofs), axis=1
        )
        fixed = np.intersect1d(problem.fixed_dofs, self.used_dofs)
        self.free_dofs = np.setdiff1d(self.used_dofs, fixed, assume_unique=True)
        self.solver_name = ""
        self.last_linear_solver_iterations = 0
        self.last_linear_solver_tolerance: float | None = None
        self._direct: ReusablePardiso | None = None
        self._direct_unavailable = False
        self._cache_assembly = cache_assembly
        self._assembly_pattern: csc_matrix | None = None
        self._assembly_scatter: np.ndarray | None = None
        self._previous_solutions = np.zeros(
            (self.free_dofs.size, problem.force_vector.shape[0]),
            dtype=np.float64,
        )
        if self.free_dofs.size == 0:
            raise ValueError("All active voxel degrees of freedom are fixed.")
        if np.setdiff1d(loaded_dofs, self.used_dofs).size:
            raise ValueError("A force is applied to a node outside the solid domain.")
        if np.any(~np.any(problem.force_vector[:, self.free_dofs] != 0, axis=1)):
            raise ValueError("Every load case must load at least one free degree of freedom.")

        node_shape = tuple(size + 1 for size in domain.shape)
        node_coordinates = np.column_stack(
            np.unravel_index(self.free_dofs // 3, node_shape)
        ).astype(np.float64)
        node_coordinates *= np.asarray(domain.spacing_mm)
        node_coordinates -= np.mean(node_coordinates, axis=0)
        coordinate_scale = max(
            float(np.max(np.abs(node_coordinates))), np.finfo(float).eps
        )
        x, y, z = (
            node_coordinates[:, axis] / coordinate_scale
            for axis in range(3)
        )
        components = self.free_dofs % 3
        self.rigid_body_modes = np.zeros((self.free_dofs.size, 6), dtype=np.float64)
        self.rigid_body_modes[:, 0] = components == 0
        self.rigid_body_modes[:, 1] = components == 1
        self.rigid_body_modes[:, 2] = components == 2
        self.rigid_body_modes[:, 3] = np.where(components == 1, -z, 0.0)
        self.rigid_body_modes[:, 3] += np.where(components == 2, y, 0.0)
        self.rigid_body_modes[:, 4] = np.where(components == 0, z, 0.0)
        self.rigid_body_modes[:, 4] -= np.where(components == 2, x, 0.0)
        self.rigid_body_modes[:, 5] = np.where(components == 0, -y, 0.0)
        self.rigid_body_modes[:, 5] += np.where(components == 1, x, 0.0)
        self._amg_free_positions = np.searchsorted(self.used_dofs, self.free_dofs)
        self._amg_fixed_positions = np.setdiff1d(
            np.arange(self.used_dofs.size), self._amg_free_positions,
            assume_unique=True,
        )
        self.element_stiffness = _hex_element_stiffness(
            problem.material, domain.spacing_mm
        )
        self._stiffness_flat = self.element_stiffness.ravel()
        self._center_b = _strain_displacement_matrix(
            domain.spacing_mm, 0.0, 0.0, 0.0
        )
        self._constitutive = _constitutive_matrix(problem.material)

    def solve(
        self,
        density: np.ndarray,
        *,
        relative_tolerance: float | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Assemble and solve one linear-elastic displacement state."""
        options = self.options
        self.last_linear_solver_iterations = 0
        self.last_linear_solver_tolerance = None
        tolerance = (
            options.linear_solver_tolerance
            if relative_tolerance is None
            else relative_tolerance
        )
        if not math.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("Relative solver tolerance must be finite and in (0, 1).")
        active_density = density.ravel()[self.active_flat_indices]
        stiffness_scale = options.minimum_stiffness + (
            1.0 - options.minimum_stiffness
        ) * np.power(active_density, options.penalization)
        values = (stiffness_scale[:, None] * self._stiffness_flat).ravel()
        load_case_count = self.problem.force_vector.shape[0]
        displacement = np.zeros(
            (self.dof_count, load_case_count), dtype=np.float64
        )
        if self._assembly_pattern is None:
            index_dtype = (
                np.int32
                if self.dof_count <= np.iinfo(np.int32).max
                else np.int64
            )
            element_indices = self.element_dofs.astype(index_dtype, copy=False)
            rows = np.repeat(element_indices, 24, axis=1).ravel()
            columns = np.tile(element_indices, (1, 24)).ravel()
            stiffness = coo_matrix(
                (values, (rows, columns)),
                shape=(self.dof_count, self.dof_count),
            ).tocsc()
            reduced_stiffness = stiffness[self.free_dofs, :][:, self.free_dofs]
            del rows, columns, stiffness, element_indices
            if self._cache_assembly:
                self._prepare_assembly_cache(reduced_stiffness)
        else:
            assert self._assembly_scatter is not None
            reduced_stiffness = self._assembly_pattern
            reduced_stiffness.data[:] = np.bincount(
                self._assembly_scatter, weights=values,
                minlength=reduced_stiffness.nnz + 1,
            )[:-1]
        right_hand_sides = self.problem.force_vector[:, self.free_dofs].T
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                use_direct = (
                    options.linear_solver == "auto"
                    and self.free_dofs.size <= options.direct_solver_dof_limit
                )
                if use_direct:
                    solved = self._solve_direct(
                        reduced_stiffness, right_hand_sides
                    )
                    if solved.ndim == 1:
                        solved = solved[:, None]
                else:
                    diagonal = reduced_stiffness.diagonal()
                    if np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0):
                        raise RuntimeError(
                            "Voxel FEM stiffness matrix has a non-positive diagonal."
                        )
                    preconditioner = self._build_preconditioner(
                        reduced_stiffness, diagonal, options.linear_solver
                    )
                    primary_solver_name = self.solver_name
                    solved = np.empty_like(right_hand_sides)
                    for case_index, right_hand_side in enumerate(
                        right_hand_sides.T
                    ):
                        iteration_count = 0

                        def count_iteration(_solution) -> None:
                            nonlocal iteration_count
                            iteration_count += 1

                        solution, info = cg(
                            reduced_stiffness,
                            right_hand_side,
                            M=preconditioner,
                            rtol=tolerance,
                            atol=0.0,
                            maxiter=options.linear_solver_max_iterations,
                            x0=(
                                self._previous_solutions[:, case_index]
                                if options.linear_solver_warm_start
                                else None
                            ),
                            callback=count_iteration,
                        )
                        self.last_linear_solver_iterations += iteration_count
                        if info != 0 and primary_solver_name == "AMG-PCG":
                            fallback = diags(1.0 / diagonal, format="csc")
                            fallback_count = 0

                            def count_fallback_iteration(_solution) -> None:
                                nonlocal fallback_count
                                fallback_count += 1

                            fallback_solution, fallback_info = cg(
                                reduced_stiffness,
                                right_hand_side,
                                M=fallback,
                                rtol=tolerance,
                                atol=0.0,
                                maxiter=options.linear_solver_max_iterations,
                                x0=solution,
                                callback=count_fallback_iteration,
                            )
                            self.last_linear_solver_iterations += fallback_count
                            if fallback_info == 0:
                                solution = fallback_solution
                                self.solver_name = "Jacobi-PCG (AMG fallback)"
                            else:
                                case_name = self.problem.load_case_names[case_index]
                                raise RuntimeError(
                                    f"Conjugate gradient did not converge for "
                                    f"{case_name!r}: AMG-PCG stopped with status "
                                    f"{info} after "
                                    f"{options.linear_solver_max_iterations} "
                                    f"iterations; Jacobi-PCG fallback stopped with "
                                    f"status {fallback_info} after "
                                    f"{options.linear_solver_max_iterations} "
                                    "iterations."
                                )
                        if info != 0:
                            if primary_solver_name != "AMG-PCG":
                                case_name = self.problem.load_case_names[case_index]
                                raise RuntimeError(
                                    f"Conjugate gradient did not converge for "
                                    f"{case_name!r} after "
                                    f"{options.linear_solver_max_iterations} "
                                    f"iterations (status {info}; solver "
                                    f"{primary_solver_name})."
                                )
                        solved[:, case_index] = solution
                    self._previous_solutions[:] = solved
                    self.last_linear_solver_tolerance = tolerance
                displacement[self.free_dofs, :] = solved
            except MatrixRankWarning as exc:
                raise RuntimeError(
                    "Voxel FEM system is singular; check that the model is connected "
                    "and adequately constrained."
                ) from exc
        if not np.isfinite(displacement).all():
            raise RuntimeError(
                "Voxel FEM produced non-finite displacements; check supports and loads."
            )

        element_displacement = displacement[self.element_dofs]
        energy = np.einsum(
            "eik,ij,ejk,k->e",
            element_displacement,
            self.element_stiffness,
            element_displacement,
            self.problem.load_case_weights,
            optimize=True,
        )
        case_compliance = np.einsum(
            "ik,ik->k", self.problem.force_vector.T, displacement
        )
        compliance = float(
            np.dot(self.problem.load_case_weights, case_compliance)
        )
        element_energy = np.zeros(density.size, dtype=np.float64)
        element_energy[self.active_flat_indices] = energy
        return (
            displacement,
            compliance,
            element_energy.reshape(density.shape),
            case_compliance,
        )

    def _prepare_assembly_cache(self, pattern: csc_matrix) -> None:
        """Map element contributions to a fixed reduced CSC sparsity pattern."""
        pattern.sum_duplicates()
        pattern.sort_indices()
        free_count = self.free_dofs.size
        element_count = self.element_dofs.shape[0]
        cache_peak_bytes = (
            element_count * 24 * 24 * 8
            + pattern.nnz * 24
            + element_count * 24 * 8
            + self.dof_count * 8
            + 512 * 24 * 24 * 32
        )
        budget = optimizer_memory_budget()
        if cache_peak_bytes > budget:
            raise MemoryError(
                f"CSC assembly cache needs approximately {cache_peak_bytes / 1024**3:.2f} GiB "
                f"of additional memory, exceeding the current {budget / 1024**3:.2f} GiB "
                "budget. Increase the voxel size or free memory before retrying."
            )
        lookup = np.full(self.dof_count, -1, dtype=np.int64)
        lookup[self.free_dofs] = np.arange(free_count, dtype=np.int64)
        free_elements = lookup[self.element_dofs]
        columns = np.repeat(
            np.arange(free_count, dtype=np.int64), np.diff(pattern.indptr)
        )
        ordered_keys = columns * free_count + pattern.indices
        scatter = np.full(
            element_count * 24 * 24, pattern.nnz, dtype=np.int64
        )
        for start in range(0, element_count, 512):
            stop = min(start + 512, element_count)
            chunk = free_elements[start:stop]
            rows = np.repeat(chunk, 24, axis=1).ravel()
            cols = np.tile(chunk, (1, 24)).ravel()
            valid = (rows >= 0) & (cols >= 0)
            keys = cols[valid] * free_count + rows[valid]
            indices = np.searchsorted(ordered_keys, keys)
            if np.any(indices >= pattern.nnz) or not np.array_equal(
                ordered_keys[indices], keys
            ):
                raise RuntimeError("Could not map element entries to the CSC pattern.")
            scatter[start * 576:stop * 576][valid] = indices
        self._assembly_pattern = pattern
        self._assembly_scatter = scatter

    def _solve_direct(
        self, matrix: csc_matrix, right_hand_sides: np.ndarray
    ) -> np.ndarray:
        """Solve with a reused PARDISO factorization; fall back to SciPy ``splu``."""
        modes = [self.options.direct_solver_symmetric, False]
        if not modes[0]:
            modes = [False]
        for symmetric in ([] if self._direct_unavailable else modes):
            if self._direct is not None and self._direct.symmetric != symmetric:
                continue
            try:
                if self._direct is None:
                    self._direct = ReusablePardiso(symmetric=symmetric)
                solved = self._direct.solve(matrix, right_hand_sides)
            except PardisoUnavailableError as exc:
                warnings.warn(
                    f"PARDISO ({'SPD' if symmetric else 'LU'}) failed: {exc}; "
                    f"falling back to {'PARDISO LU' if symmetric else 'SciPy splu'}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                if self._direct is not None:
                    self._direct.close()
                self._direct = None
                if not symmetric:
                    self._direct_unavailable = True
                continue
            self.solver_name = self._direct.name
            return solved
        factorization = splu(matrix)
        self.solver_name = "Sparse direct (SciPy splu)"
        return factorization.solve(right_hand_sides)

    def _build_preconditioner(
        self,
        stiffness: csc_matrix,
        diagonal: np.ndarray,
        solver: str,
    ) -> csc_matrix | LinearOperator:
        if solver in {"auto", "amg"}:
            try:
                import pyamg
            except ImportError as exc:
                if solver == "amg":
                    raise RuntimeError(
                        "AMG was selected but pyamg is not installed."
                    ) from exc
                warnings.warn(
                    "pyamg is unavailable; falling back to Jacobi-PCG.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                free = self._amg_free_positions
                fixed = self._amg_fixed_positions
                size = self.used_dofs.size
                reduced = stiffness.tocoo()
                blocked = coo_matrix(
                    (
                        np.concatenate((reduced.data, np.full(fixed.size, diagonal.mean()))),
                        (
                            np.concatenate((free[reduced.row], fixed)),
                            np.concatenate((free[reduced.col], fixed)),
                        ),
                    ),
                    shape=(size, size),
                ).tobsr(blocksize=(3, 3))
                modes = np.zeros((size, 6), dtype=np.float64)
                modes[free] = self.rigid_body_modes
                settings: dict[str, Any] = {}
                if self.options.extrusion_axis is not None and size >= 10_000:
                    settings = {
                        "smooth": ("energy", {"krylov": "cg", "maxiter": 2, "degree": 1}),
                        "presmoother": ("block_gauss_seidel", {"sweep": "symmetric"}),
                        "postsmoother": ("block_gauss_seidel", {"sweep": "symmetric"}),
                        "max_coarse": 500,
                    }
                hierarchy = pyamg.smoothed_aggregation_solver(blocked, B=modes, **settings)
                block_preconditioner = hierarchy.aspreconditioner(cycle="V")

                def apply_preconditioner(vector: np.ndarray) -> np.ndarray:
                    expanded = np.zeros(size, dtype=np.float64)
                    expanded[free] = vector
                    return (block_preconditioner @ expanded)[free]

                self.solver_name = "AMG-PCG"
                return LinearOperator(
                    stiffness.shape, matvec=apply_preconditioner, dtype=np.float64
                )

        self.solver_name = "Jacobi-PCG"
        return diags(1.0 / diagonal, format="csc")

    def response_metrics(
        self, density: np.ndarray, displacement: np.ndarray
    ) -> tuple[float, float, float | None]:
        """Return maximum nodal displacement and solid-element von Mises stress."""
        case_count = displacement.shape[1]
        node_displacement = displacement.reshape(-1, 3, case_count)
        maximum_displacement = float(
            np.max(np.linalg.norm(node_displacement, axis=1))
        )
        element_displacement = displacement[self.element_dofs]
        strain = np.einsum(
            "si,eic->esc", self._center_b, element_displacement
        )
        stress = np.einsum("ij,ejc->eic", self._constitutive, strain)
        active_density = density.ravel()[self.active_flat_indices]
        effective_stiffness = self.options.minimum_stiffness + (
            1.0 - self.options.minimum_stiffness
        ) * np.power(active_density, self.options.penalization)
        stress *= effective_stiffness[:, None, None]
        xx, yy, zz, yz, xz, xy = (stress[:, axis, :] for axis in range(6))
        von_mises = np.sqrt(
            0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
            + 3.0 * (xy**2 + xz**2 + yz**2)
        )
        maximum_stress = float(np.max(von_mises)) if von_mises.size else 0.0
        unmasked = von_mises[~self.singular_element_mask]
        masked_stress = float(np.max(unmasked)) if unmasked.size else None
        return maximum_displacement, maximum_stress, masked_stress


def _validated_density_array(
    density: np.ndarray,
    expected_shape: tuple[int, int, int],
) -> np.ndarray:
    try:
        seed = np.asarray(density, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Initial density must be a finite voxel array.") from exc
    if seed.shape != expected_shape:
        raise ValueError(
            f"Initial density shape must match the voxel grid {expected_shape}."
        )
    if not np.isfinite(seed).all() or np.any((seed < 0) | (seed > 1)):
        raise ValueError("Initial density values must be finite and in [0, 1].")
    return seed


def _iteration_solver_tolerance(
    iteration: int,
    options: OptimizationOptions,
) -> float:
    """Interpolate logarithmically from the early to final CG tolerance."""
    if not options.linear_solver_adaptive_tolerance:
        return options.linear_solver_tolerance
    progress = min(
        1.0,
        max(0.0, (iteration - 1) / max(1, options.max_iterations - 1)),
    )
    initial_log = math.log10(options.linear_solver_initial_tolerance)
    final_log = math.log10(options.linear_solver_tolerance)
    return 10 ** (initial_log + progress * (final_log - initial_log))


def _constitutive_matrix(material: Material) -> np.ndarray:
    young = material.young_modulus_mpa
    poisson = material.poisson_ratio
    shear = young / (2.0 * (1.0 + poisson))
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    matrix = np.zeros((6, 6), dtype=np.float64)
    matrix[:3, :3] = lame
    matrix[np.arange(3), np.arange(3)] += 2.0 * shear
    matrix[3:, 3:] = np.eye(3) * shear
    return matrix


def _strain_displacement_matrix(
    spacing: tuple[float, float, float], xi: float, eta: float, zeta: float
) -> np.ndarray:
    derivatives = []
    for sx, sy, sz in _HexahedralSystem._LOCAL_NODES:
        sx, sy, sz = 2 * sx - 1, 2 * sy - 1, 2 * sz - 1
        derivatives.append(
            (
                sx * (1.0 + sy * eta) * (1.0 + sz * zeta) / (4.0 * spacing[0]),
                sy * (1.0 + sx * xi) * (1.0 + sz * zeta) / (4.0 * spacing[1]),
                sz * (1.0 + sx * xi) * (1.0 + sy * eta) / (4.0 * spacing[2]),
            )
        )
    b = np.zeros((6, 24), dtype=np.float64)
    for node, (dx, dy, dz) in enumerate(derivatives):
        ux, uy, uz = 3 * node, 3 * node + 1, 3 * node + 2
        b[0, ux] = dx
        b[1, uy] = dy
        b[2, uz] = dz
        b[3, uy], b[3, uz] = dz, dy
        b[4, ux], b[4, uz] = dz, dx
        b[5, ux], b[5, uy] = dy, dx
    return b


def _hex_element_stiffness(
    material: Material, spacing: tuple[float, float, float]
) -> np.ndarray:
    constitutive = _constitutive_matrix(material)
    stiffness = np.zeros((24, 24), dtype=np.float64)
    gauss = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    determinant_jacobian = math.prod(spacing) / 8.0
    for xi in gauss:
        for eta in gauss:
            for zeta in gauss:
                b = _strain_displacement_matrix(spacing, xi, eta, zeta)
                stiffness += b.T @ constitutive @ b * determinant_jacobian
    return stiffness


def _density_filter_kernel(radius: float) -> np.ndarray:
    support = int(math.ceil(radius) - 1)
    coordinates = np.arange(-support, support + 1, dtype=np.float64)
    x, y, z = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    kernel = np.maximum(0.0, radius - np.sqrt(x * x + y * y + z * z))
    if not kernel.any():
        return np.ones((1, 1, 1), dtype=np.float64)
    return kernel


def _filter_convolve(
    values: np.ndarray,
    kernel: np.ndarray,
    filter_weights: np.ndarray | None = None,
) -> np.ndarray:
    positive = kernel[kernel > 0]
    padded_cells = math.prod(
        fft.next_fast_len(size + width - 1, real=True)
        for size, width in zip(values.shape, kernel.shape)
    )
    use_fft = (
        positive.size >= 100
        and padded_cells * 48 <= 64 * 1024**2
        and positive.size > 0
        and float(np.min(positive)) > 1e-8 * float(np.sum(positive))
    )
    if not use_fft:
        return ndimage.convolve(values, kernel, mode="constant", cval=0.0)
    result = signal.fftconvolve(values, kernel, mode="same")
    if filter_weights is not None:
        result[filter_weights <= np.finfo(float).eps] = 0.0
    return result


def _project_density(
    variables: np.ndarray,
    design: np.ndarray,
    filter_weights: np.ndarray,
    kernel: np.ndarray,
    beta: float,
    options: OptimizationOptions,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    filtered = _filter_convolve(variables * design, kernel, filter_weights) / filter_weights
    threshold = options.projection_threshold
    denominator = math.tanh(beta * threshold) + math.tanh(beta * (1.0 - threshold))
    argument = beta * (filtered - threshold)
    projected = (
        math.tanh(beta * threshold) + np.tanh(argument)
    ) / denominator
    derivative = beta * (1.0 - np.tanh(argument) ** 2) / denominator
    projected[~design] = 0.0
    derivative[~design] = 0.0
    filtered = _enforce_extrusion(filtered, design, options.extrusion_axis)
    projected = _enforce_extrusion(projected, design, options.extrusion_axis)
    derivative = _enforce_extrusion(derivative, design, options.extrusion_axis)
    return filtered, projected, derivative


def _enforce_extrusion(
    values: np.ndarray,
    design: np.ndarray,
    axis: int | None,
) -> np.ndarray:
    if axis is None:
        return values
    moved_values = np.moveaxis(values, axis, -1)
    moved_design = np.moveaxis(design, axis, -1)
    counts = np.sum(moved_design, axis=-1, keepdims=True)
    means = np.sum(
        np.where(moved_design, moved_values, 0.0), axis=-1, keepdims=True
    ) / np.maximum(counts, 1)
    return np.moveaxis(np.where(moved_design, means, moved_values), -1, axis)


def _aggregate_extrusion_gradient(
    gradient: np.ndarray,
    design: np.ndarray,
    axis: int | None,
) -> np.ndarray:
    if axis is None:
        return gradient
    moved_gradient = np.moveaxis(gradient, axis, -1)
    moved_design = np.moveaxis(design, axis, -1)
    sums = np.sum(
        np.where(moved_design, moved_gradient, 0.0), axis=-1, keepdims=True
    )
    return np.moveaxis(np.where(moved_design, sums, 0.0), -1, axis)


def _filter_gradient(
    gradient: np.ndarray,
    design: np.ndarray,
    filter_weights: np.ndarray,
    kernel: np.ndarray,
) -> np.ndarray:
    filtered = _filter_convolve(
        np.where(design, gradient / filter_weights, 0.0),
        kernel,
    )
    filtered[~design] = 0.0
    return filtered


def _optimality_criteria_update(
    variables: np.ndarray,
    design: np.ndarray,
    objective_gradient: np.ndarray,
    volume_gradient: np.ndarray,
    target_volume: float,
    design_count: int,
    beta: float,
    filter_weights: np.ndarray,
    kernel: np.ndarray,
    options: OptimizationOptions,
    move: np.ndarray | None = None,
    multiplier_hint: float | None = None,
) -> tuple[np.ndarray, float]:
    """Optimality-criteria update; returns the new variables and the multiplier.

    The volume constraint is met by a bracketed false-position search on the
    Lagrange multiplier. ``multiplier_hint`` (the previous result) keeps the
    bracket tight so only a handful of filter evaluations are needed.
    """
    ratio = np.maximum(-objective_gradient[design], 1e-30) / np.maximum(
        volume_gradient[design], 1e-12
    )
    old = variables[design]
    move_values = options.move_limit if move is None else move[design]
    lower_bound = np.maximum(options.minimum_density, old - move_values)
    upper_bound = np.minimum(1.0, old + move_values)

    def candidate(multiplier: float) -> np.ndarray:
        updated = variables.copy()
        updated[design] = np.clip(
            old * np.sqrt(ratio / multiplier), lower_bound, upper_bound
        )
        return updated

    def excess(multiplier: float) -> float:
        _, projected, _ = _project_density(
            candidate(multiplier), design, filter_weights, kernel, beta, options
        )
        return float(np.sum(projected[design])) - target_volume

    accepted_excess = 1e-11 * target_volume
    multiplier = multiplier_hint if multiplier_hint and multiplier_hint > 0 else 1.0
    value = excess(multiplier)
    low: float | None = None
    low_value = 0.0
    if value > 0:
        low, low_value = multiplier, value
        while True:
            multiplier *= 2.0
            value = excess(multiplier)
            if value <= 0:
                break
            low, low_value = multiplier, value
            if multiplier >= 1e30:
                raise RuntimeError("Could not satisfy the requested volume fraction.")
    high, high_value = multiplier, value
    if low is None:
        for _ in range(60):
            trial = high * 0.5
            trial_value = excess(trial)
            if trial_value > 0:
                low, low_value = trial, trial_value
                break
            high, high_value = trial, trial_value

    if low is not None:
        for _ in range(80):
            if -high_value <= accepted_excess or high - low <= 1e-13 * high:
                break
            width = high - low
            trial = high - high_value * width / (high_value - low_value)
            trial = min(max(trial, low + 0.1 * width), high - 0.1 * width)
            trial_value = excess(trial)
            if trial_value > 0:
                low, low_value = trial, trial_value
            else:
                high, high_value = trial, trial_value

    if high_value > 1e-6 * design_count:
        raise RuntimeError("Could not satisfy the requested volume fraction.")
    return candidate(high), high
