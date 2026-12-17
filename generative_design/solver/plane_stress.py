"""Plane-stress FEM for strictly prismatic extrusion problems."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, splu

from generative_design.solver.direct import PardisoUnavailableError, ReusablePardiso
from generative_design.solver.problem import TopologyProblem

if TYPE_CHECKING:
    from generative_design.solver.simp import OptimizationOptions


def plane_stress_ineligibility(problem: TopologyProblem, axis: int) -> str | None:
    """Return a reason why reduction would change the prescribed 3D problem."""
    domain = problem.domain
    for mask, label in ((domain.solid_mask, "Material"), (domain.design_mask, "Designraum")):
        assert mask is not None
        layers = np.moveaxis(mask, axis, 0)
        if not np.all(layers == layers[0]):
            return f"{label} ist über die Extrusionsrichtung nicht konstant"
    if problem.extrusion_geometry_reasons[axis] is not None:
        return problem.extrusion_geometry_reasons[axis]

    node_shape = tuple(size + 1 for size in domain.shape)
    fixed = np.zeros(math.prod(node_shape) * 3, dtype=bool)
    fixed[problem.fixed_dofs] = True
    fixed = np.moveaxis(fixed.reshape(*node_shape, 3), axis, 0)
    if axis not in problem.extrusion_uniform_support_axes and not np.all(fixed == fixed[0]):
        return "Lagerung verläuft nicht durchgehend über die Extrusionsrichtung"

    forces = problem.force_vector.reshape((-1, *node_shape, 3))
    forces = np.moveaxis(forces, axis + 1, 1)
    scale = np.max(np.abs(forces), axis=tuple(range(1, forces.ndim)), keepdims=True)
    if np.any(np.abs(forces[..., axis]) > np.squeeze(scale, axis=-1) * 1e-10):
        return "Last besitzt eine Komponente in Extrusionsrichtung"
    weights = np.ones(forces.shape[1], dtype=np.float64)
    weights[[0, -1]] = 0.5
    expected = forces.sum(axis=1, keepdims=True) * (
        weights.reshape((1, -1) + (1,) * (forces.ndim - 2)) / weights.sum()
    )
    if (
        axis not in problem.extrusion_uniform_load_axes
        and np.any(np.abs(forces - expected) > scale * 1e-8)
    ):
        return "Last ist nicht gleichmäßig über die Extrusionsrichtung verteilt"
    return None


def _quad_matrices(
    young: float, poisson: float, spacing: tuple[float, float], thickness: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    constitutive = young / (1.0 - poisson**2) * np.array(
        [[1.0, poisson, 0.0], [poisson, 1.0, 0.0], [0.0, 0.0, (1.0 - poisson) / 2.0]]
    )
    nodes = ((-1, -1), (1, -1), (1, 1), (-1, 1))

    def strain_matrix(xi: float, eta: float) -> np.ndarray:
        b = np.zeros((3, 8))
        for index, (sx, sy) in enumerate(nodes):
            dx = sx * (1.0 + sy * eta) / (2.0 * spacing[0])
            dy = sy * (1.0 + sx * xi) / (2.0 * spacing[1])
            b[0, 2 * index] = dx
            b[1, 2 * index + 1] = dy
            b[2, 2 * index] = dy
            b[2, 2 * index + 1] = dx
        return b

    stiffness = np.zeros((8, 8))
    for xi in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
        for eta in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
            b = strain_matrix(xi, eta)
            stiffness += b.T @ constitutive @ b * spacing[0] * spacing[1] * thickness / 4
    return stiffness, strain_matrix(0, 0), constitutive


class PlaneStressSystem:
    """Plane-stress system with displacements extruded onto the original grid."""

    def __init__(self, problem: TopologyProblem, options: OptimizationOptions) -> None:
        assert options.extrusion_axis is not None
        self.problem, self.options = problem, options
        self.axis = options.extrusion_axis
        self.in_plane = tuple(axis for axis in range(3) if axis != self.axis)
        domain = problem.domain
        self.layer_count = domain.shape[self.axis]
        self.plane_shape = tuple(domain.shape[axis] for axis in self.in_plane)
        self.node_shape = tuple(size + 1 for size in self.plane_shape)
        full_node_shape = tuple(size + 1 for size in domain.shape)
        self.dof_count = math.prod(full_node_shape) * 3
        self.plane_nodes = np.moveaxis(
            np.arange(self.dof_count // 3).reshape(full_node_shape), self.axis, 0
        ).reshape(self.layer_count + 1, -1)
        nodes = np.arange(math.prod(self.node_shape)).reshape(self.node_shape)
        local_nodes = np.stack(
            (nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]),
            axis=-1,
        ).reshape(-1, 4)
        solid = np.take(domain.solid_mask, 0, axis=self.axis)
        self.active_flat_indices = np.flatnonzero(solid.ravel())
        self.element_dofs = (
            2 * local_nodes[self.active_flat_indices, :, None] + np.arange(2)
        ).reshape(-1, 8)
        self.used_dofs = np.unique(self.element_dofs)
        full_fixed = np.zeros(self.dof_count, dtype=bool)
        full_fixed[problem.fixed_dofs] = True
        all_fixed = full_fixed.reshape(-1, 3)[self.plane_nodes][:, :, self.in_plane]
        fixed_nodes = (
            np.any(all_fixed, axis=0)
            if self.axis in problem.extrusion_uniform_support_axes
            else all_fixed[0]
        )
        self.free_dofs = np.setdiff1d(self.used_dofs, np.flatnonzero(fixed_nodes.ravel()))
        if not self.free_dofs.size:
            raise ValueError("All active plane-stress degrees of freedom are fixed.")
        full_force = problem.force_vector.reshape(problem.force_vector.shape[0], -1, 3)
        plane_force = full_force[:, self.plane_nodes, :].sum(axis=1)
        self.force = plane_force[:, :, self.in_plane].reshape(problem.force_vector.shape[0], -1)
        if np.any(~np.any(self.force[:, self.free_dofs] != 0, axis=1)):
            raise ValueError("Every plane-stress load case must load a free degree of freedom.")
        condition_dofs = np.union1d(
            np.flatnonzero(fixed_nodes.ravel()), np.flatnonzero(np.any(self.force != 0, axis=0))
        )
        self.singular_element_mask = np.any(np.isin(self.element_dofs, condition_dofs), axis=1)
        spacing = tuple(domain.spacing_mm[axis] for axis in self.in_plane)
        thickness = problem.extrusion_thickness_mm[self.axis]
        if thickness is None:
            thickness = domain.spacing_mm[self.axis] * self.layer_count
        self.element_volume_mm3 = spacing[0] * spacing[1] * thickness / self.layer_count
        self.element_stiffness, self._center_b, self._constitutive = _quad_matrices(
            problem.material.young_modulus_mpa, problem.material.poisson_ratio, spacing, thickness
        )
        self._previous_solutions = np.zeros((self.free_dofs.size, self.force.shape[0]))
        coordinates = np.column_stack(
            np.unravel_index(self.free_dofs // 2, self.node_shape)
        ).astype(np.float64) * spacing
        coordinates -= np.mean(coordinates, axis=0)
        coordinates /= max(float(np.max(np.abs(coordinates))), np.finfo(float).eps)
        component = self.free_dofs % 2
        self._modes = np.column_stack((
            component == 0,
            component == 1,
            np.where(component == 0, -coordinates[:, 1], coordinates[:, 0]),
        )).astype(np.float64)
        self._direct: ReusablePardiso | None = None
        self._direct_unavailable = False
        self._label = (
            "2D plane stress (Lager und Flächenlast über Dicke projiziert)"
            if self.axis in problem.extrusion_uniform_load_axes
            or self.axis in problem.extrusion_uniform_support_axes
            else "2D plane stress"
        )
        self.solver_name = ""
        self.last_linear_solver_iterations = 0
        self.last_linear_solver_tolerance: float | None = None

    def solve(
        self, density: np.ndarray, *, relative_tolerance: float | None = None
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        options = self.options
        tolerance = options.linear_solver_tolerance if relative_tolerance is None else relative_tolerance
        if not math.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("Relative solver tolerance must be finite and in (0, 1).")
        plane_density = np.take(density, 0, axis=self.axis).ravel()[self.active_flat_indices]
        scale = options.minimum_stiffness + (1 - options.minimum_stiffness) * plane_density**options.penalization
        values = (scale[:, None] * self.element_stiffness.ravel()).ravel()
        rows = np.repeat(self.element_dofs, 8, axis=1).ravel()
        columns = np.tile(self.element_dofs, (1, 8)).ravel()
        size = math.prod(self.node_shape) * 2
        matrix = coo_matrix((values, (rows, columns)), shape=(size, size)).tocsc()
        reduced = matrix[self.free_dofs, :][:, self.free_dofs]
        rhs = self.force[:, self.free_dofs].T
        self.last_linear_solver_iterations = 0
        self.last_linear_solver_tolerance = None
        use_direct = options.linear_solver == "auto" and self.free_dofs.size <= options.direct_solver_dof_limit
        if use_direct:
            solution = None
            if not self._direct_unavailable:
                try:
                    if self._direct is None:
                        self._direct = ReusablePardiso()
                    solution = self._direct.solve(reduced, rhs)
                    self.solver_name = self._label + " / " + self._direct.name
                except PardisoUnavailableError as exc:
                    warnings.warn(f"2D PARDISO failed: {exc}; falling back to SciPy splu.", RuntimeWarning)
                    if self._direct is not None:
                        self._direct.close()
                    self._direct = None
                    self._direct_unavailable = True
            if solution is None:
                solution = splu(reduced).solve(rhs)
                self.solver_name = self._label + " / Sparse direct (SciPy splu)"
        else:
            diagonal = reduced.diagonal()
            if np.any(~np.isfinite(diagonal)) or np.any(diagonal <= 0):
                raise RuntimeError("Plane-stress stiffness matrix has a non-positive diagonal.")
            if options.linear_solver in {"auto", "amg"}:
                try:
                    import pyamg
                except ImportError as exc:
                    if options.linear_solver == "amg":
                        raise RuntimeError("AMG was selected but pyamg is not installed.") from exc
                    warnings.warn("pyamg is unavailable; using Jacobi-PCG.", RuntimeWarning)
                    preconditioner = diags(1.0 / diagonal)
                    self.solver_name = self._label + " / Jacobi-PCG"
                else:
                    hierarchy = pyamg.smoothed_aggregation_solver(reduced.tocsr(), B=self._modes)
                    preconditioner = hierarchy.aspreconditioner(cycle="V")
                    self.solver_name = self._label + " / AMG-PCG"
            else:
                preconditioner = diags(1.0 / diagonal)
                self.solver_name = self._label + " / Jacobi-PCG"
            uses_amg = self.solver_name == self._label + " / AMG-PCG"
            solution = np.empty_like(rhs)
            for case, vector in enumerate(rhs.T):
                iterations = 0

                def count(_value) -> None:
                    nonlocal iterations
                    iterations += 1

                result, info = cg(
                    reduced, vector, M=preconditioner, rtol=tolerance, atol=0,
                    maxiter=options.linear_solver_max_iterations,
                    x0=self._previous_solutions[:, case] if options.linear_solver_warm_start else None,
                    callback=count,
                )
                self.last_linear_solver_iterations += iterations
                if info != 0 and uses_amg:
                    fallback_iterations = 0

                    def count_fallback(_value) -> None:
                        nonlocal fallback_iterations
                        fallback_iterations += 1

                    fallback, fallback_info = cg(
                        reduced, vector, M=diags(1.0 / diagonal), rtol=tolerance, atol=0,
                        maxiter=options.linear_solver_max_iterations, x0=result,
                        callback=count_fallback,
                    )
                    self.last_linear_solver_iterations += fallback_iterations
                    if fallback_info == 0:
                        result, info = fallback, 0
                        self.solver_name = self._label + " / Jacobi-PCG (AMG fallback)"
                    else:
                        raise RuntimeError(
                            f"Plane-stress CG did not converge for "
                            f"{self.problem.load_case_names[case]!r}: AMG status {info} "
                            f"after {iterations} iterations; Jacobi status {fallback_info} "
                            f"after {fallback_iterations} iterations."
                        )
                if info != 0:
                    raise RuntimeError(
                        f"Plane-stress CG did not converge for {self.problem.load_case_names[case]!r} "
                        f"(status {info}, {iterations} iterations)."
                    )
                solution[:, case] = result
            self._previous_solutions[:] = solution
            self.last_linear_solver_tolerance = tolerance
        if solution.ndim == 1:
            solution = solution[:, None]
        if not np.isfinite(solution).all():
            raise RuntimeError("Plane-stress FEM produced non-finite displacements.")
        plane_displacement = np.zeros((size, rhs.shape[1]))
        plane_displacement[self.free_dofs] = solution
        full_displacement = np.zeros((self.dof_count, rhs.shape[1]))
        for component, axis in enumerate(self.in_plane):
            full_displacement[(3 * self.plane_nodes + axis).ravel()] = np.tile(
                plane_displacement[component::2], (self.layer_count + 1, 1)
            )
        element_displacement = plane_displacement[self.element_dofs]
        energy = np.einsum(
            "eik,ij,ejk,k->e", element_displacement, self.element_stiffness,
            element_displacement, self.problem.load_case_weights, optimize=True,
        ) / self.layer_count
        plane_energy = np.zeros(math.prod(self.plane_shape))
        plane_energy[self.active_flat_indices] = energy
        energy_3d = np.broadcast_to(
            np.expand_dims(plane_energy.reshape(self.plane_shape), self.axis),
            self.problem.domain.shape,
        ).copy()
        cases = np.einsum("ik,ik->k", self.force.T, plane_displacement)
        return full_displacement, float(self.problem.load_case_weights @ cases), energy_3d, cases

    def response_metrics(
        self, density: np.ndarray, displacement: np.ndarray
    ) -> tuple[float, float, float | None]:
        full = displacement.reshape(-1, 3, displacement.shape[1])
        maximum_displacement = float(np.max(np.linalg.norm(full, axis=1)))
        plane = full[self.plane_nodes[0]][:, self.in_plane, :].reshape(-1, displacement.shape[1])
        strain = np.einsum("si,eic->esc", self._center_b, plane[self.element_dofs])
        stress = np.einsum("ij,ejc->eic", self._constitutive, strain)
        rho = np.take(density, 0, axis=self.axis).ravel()[self.active_flat_indices]
        stress *= (
            self.options.minimum_stiffness
            + (1 - self.options.minimum_stiffness) * rho**self.options.penalization
        )[:, None, None]
        xx, yy, xy = (stress[:, axis, :] for axis in range(3))
        von_mises = np.sqrt(np.maximum(xx * xx - xx * yy + yy * yy + 3 * xy * xy, 0))
        solid = rho >= 0.5
        maximum = float(np.max(von_mises[solid])) if solid.any() else 0.0
        masked = solid & ~self.singular_element_mask
        return maximum_displacement, maximum, float(np.max(von_mises[masked])) if masked.any() else None
