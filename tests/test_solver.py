"""Tests for voxel FEM, SIMP optimization, and material presets."""

import numpy as np
import pytest

from generative_design.solver import (
    DensityDiagnostics,
    Material,
    OptimizationCancelledError,
    OptimizationOptions,
    SIMPOptimizer,
    TopologyProblem,
    VoxelDomain,
    make_cantilever_problem,
    material_preset,
    analyze_density,
)
from generative_design.solver.simp import (
    _HexahedralSystem,
    _density_filter_kernel,
    _filter_gradient,
    _optimality_criteria_update,
    _project_density,
)
import generative_design.solver.simp as simp_module
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def _small_options(**overrides) -> OptimizationOptions:
    values = {
        "volume_fraction": 0.5,
        "filter_radius": 1.5,
        "max_iterations": 5,
        "tolerance": 0.01,
    }
    values.update(overrides)
    return OptimizationOptions(**values)


def test_voxel_domain_rejects_design_outside_solid() -> None:
    solid = np.ones((2, 2, 2), dtype=bool)
    design = solid.copy()
    solid[0, 0, 0] = False

    with pytest.raises(ValueError, match="contained"):
        VoxelDomain(solid, (1, 1, 1), design)


def test_material_presets_include_printable_polymers() -> None:
    assert material_preset("steel").young_modulus_mpa == 210_000
    assert material_preset("aluminum").density_kg_m3 == 2_700
    assert material_preset("PLA").poisson_ratio < 0.5
    assert material_preset("PETG").young_modulus_mpa > 0
    assert material_preset("steel").yield_strength_mpa == 250
    assert material_preset("aluminum").yield_strength_mpa == 275


def test_material_rejects_invalid_poisson_ratio() -> None:
    with pytest.raises(ValueError, match="Poisson"):
        Material("Invalid", 100, 0.5, 1000)

    with pytest.raises(ValueError, match="Yield strength"):
        Material("Invalid yield", 100, 0.3, 1000, 0)


def test_density_diagnostics_reports_threshold_gray_and_components() -> None:
    domain = VoxelDomain(np.ones((3, 3, 3), dtype=bool), (1, 1, 1))
    density = np.zeros(domain.shape)
    density[0, 0, 0] = 1.0
    density[1, 1, 1] = 1.0
    density[1, 1, 2] = 0.5

    report = analyze_density(density, domain)

    assert isinstance(report, DensityDiagnostics)
    assert report.continuous_volume_fraction == pytest.approx(2.5 / 27)
    assert report.threshold_volume_fraction == pytest.approx(3 / 27)
    assert report.gray_voxel_count == 1
    assert report.gray_fraction == pytest.approx(1 / 27)
    assert report.component_sizes_voxels == (2, 1)
    assert report.minimum_web_width_voxels is not None


def test_extrusion_constraint_keeps_density_constant_along_selected_axis() -> None:
    problem = make_cantilever_problem((6, 3, 3))
    result = SIMPOptimizer(
        _small_options(max_iterations=2, extrusion_axis=2)
    ).solve(problem)

    assert result.filtered_density is not None
    assert np.allclose(np.ptp(result.filtered_density, axis=2), 0.0, atol=1e-12)
    assert np.allclose(np.ptp(result.density, axis=2), 0.0, atol=1e-12)


def _prismatic_tension_problem() -> TopologyProblem:
    shape = (8, 2, 4)
    domain = VoxelDomain(np.ones(shape, dtype=bool), (0.5, 1.0, 0.5))
    nodes = np.arange(np.prod(np.asarray(shape) + 1)).reshape(
        tuple(size + 1 for size in shape)
    )
    fixed = np.concatenate((
        (3 * nodes[0, :, :]).ravel(),
        (3 * nodes[0, :, 0] + 1).ravel(),
        (3 * nodes[0, :, 0] + 2).ravel(),
    ))
    force = np.zeros(nodes.size * 3)
    along_thickness = np.array([0.5, 1.0, 0.5])
    along_height = np.array([0.5, 1.0, 1.0, 1.0, 0.5])
    weights = np.outer(along_thickness, along_height)
    force[3 * nodes[-1].ravel()] = 100.0 * weights.ravel() / weights.sum()
    return TopologyProblem(domain, Material("Test", 1000, 0.3, 1000), fixed, force)


def test_plane_stress_matches_uniform_tension_and_density_gradient() -> None:
    from dataclasses import replace
    from generative_design.solver.plane_stress import (
        PlaneStressSystem, plane_stress_ineligibility,
    )

    problem = _prismatic_tension_problem()
    options = _small_options(extrusion_axis=1, linear_solver_tolerance=1e-10)
    assert plane_stress_ineligibility(problem, 1) is None
    system = PlaneStressSystem(problem, options)
    displacement, compliance, energy, _ = system.solve(np.ones(problem.domain.shape))
    # F=100, length=4, cross section=2*2, E=1000.
    assert compliance == pytest.approx(10.0, rel=1e-10)
    assert system.response_metrics(np.ones(problem.domain.shape), displacement)[1] == pytest.approx(25.0)
    thinner = replace(problem, extrusion_thickness_mm=(None, 1.0, None))
    assert PlaneStressSystem(thinner, options).solve(np.ones(problem.domain.shape))[1] == pytest.approx(20.0)
    density = np.full(problem.domain.shape, 0.7)
    _, compliance, energy, _ = system.solve(density)
    derivative = -3 * (1 - options.minimum_stiffness) * 0.7**2 * energy[3, :, 2].sum()
    density[3, :, 2] += 1e-6
    perturbed = system.solve(density)[1]
    assert (perturbed - compliance) / 1e-6 == pytest.approx(derivative, rel=1e-4)


def test_plane_stress_multiload_matches_3d_and_iterative_solver() -> None:
    from generative_design.solver.plane_stress import PlaneStressSystem

    base = _prismatic_tension_problem()
    problem = TopologyProblem(
        base.domain, base.material, base.fixed_dofs,
        np.vstack((base.force_vector, 2 * base.force_vector)),
    )
    density = np.ones(problem.domain.shape)
    options = _small_options(extrusion_axis=1, linear_solver_tolerance=1e-10)
    direct = PlaneStressSystem(problem, options).solve(density)
    iterative = PlaneStressSystem(
        problem, _small_options(extrusion_axis=1, linear_solver="amg",
                                linear_solver_tolerance=1e-10)
    ).solve(density)
    reference_3d = _HexahedralSystem(problem, options).solve(density)
    assert iterative[1] == pytest.approx(direct[1], rel=1e-8)
    assert iterative[3] == pytest.approx(direct[3], rel=1e-8)
    assert direct[1] == pytest.approx(reference_3d[1], rel=0.005)


def test_plane_stress_requires_prismatic_domain_and_through_thickness_conditions() -> None:
    from generative_design.solver.plane_stress import plane_stress_ineligibility

    problem = _prismatic_tension_problem()
    solid = problem.domain.solid_mask.copy()
    solid[3, 0, 2] = False
    non_prismatic = TopologyProblem(
        VoxelDomain(solid, problem.domain.spacing_mm), problem.material,
        problem.fixed_dofs, problem.force_vector,
    )
    assert "Material" in plane_stress_ineligibility(non_prismatic, 1)

    force = problem.force_vector.copy()
    force[0, -2] = 1.0
    out_of_plane = TopologyProblem(problem.domain, problem.material, problem.fixed_dofs, force)
    assert "Komponente" in plane_stress_ineligibility(out_of_plane, 1)

    fixed = problem.fixed_dofs[:-1]
    discontinuous = TopologyProblem(problem.domain, problem.material, fixed, problem.force_vector)
    assert "Lagerung" in plane_stress_ineligibility(discontinuous, 1)

    force = problem.force_vector.copy()
    force[0, -3] *= 2
    uneven = TopologyProblem(problem.domain, problem.material, problem.fixed_dofs, force)
    assert "gleichmäßig" in plane_stress_ineligibility(uneven, 1)


def test_optimizer_uses_plane_stress_or_reports_3d_fallback() -> None:
    problem = _prismatic_tension_problem()
    options = _small_options(max_iterations=2, extrusion_axis=1, extrusion_2d=True)
    plane = SIMPOptimizer(options).solve(problem)
    assert plane.solver_name.startswith("2D plane stress")
    assert np.allclose(np.ptp(plane.density, axis=1), 0)
    assert plane.free_dof_count < _HexahedralSystem(problem, options).free_dofs.size
    force = problem.force_vector.copy()
    force[0, -2] = 1.0
    fallback = SIMPOptimizer(options).solve(
        TopologyProblem(problem.domain, problem.material, problem.fixed_dofs, force)
    )
    assert "2D nicht geeignet" in fallback.solver_name
    assert "Komponente" in fallback.solver_name


def test_cantilever_solve_has_finite_response_and_respects_supports() -> None:
    problem = make_cantilever_problem((8, 2, 2))
    result = SIMPOptimizer(_small_options()).solve(problem)

    assert result.compliance > 0
    assert result.maximum_displacement_mm > 0
    assert result.maximum_von_mises_mpa > 0
    assert np.isfinite(result.displacement).all()
    assert np.allclose(result.displacement[0], 0)
    assert result.density.shape == problem.domain.shape
    assert result.volume_fraction == pytest.approx(0.5, abs=1e-6)
    assert result.mass_kg > 0
    assert result.solver_name.startswith("PARDISO (MKL") or result.solver_name == (
        "Sparse direct (SciPy splu)"
    )
    assert result.free_dof_count > 0
    assert result.active_dof_count >= result.free_dof_count
    assert result.density_diagnostics is not None
    assert result.maximum_von_mises_mpa_masked is not None
    assert result.stress_excluded_element_count > 0


def test_preconditioned_conjugate_gradient_matches_direct_solution() -> None:
    problem = make_cantilever_problem((6, 2, 2))
    density = np.ones(problem.domain.shape)
    direct, direct_compliance, _, _ = _HexahedralSystem(
        problem, _small_options(direct_solver_dof_limit=2_000)
    ).solve(density)
    iterative_system = _HexahedralSystem(
        problem,
        _small_options(
            direct_solver_dof_limit=0,
            linear_solver="amg",
            linear_solver_tolerance=1e-10,
        ),
    )
    iterative, iterative_compliance, _, _ = iterative_system.solve(density)

    assert iterative == pytest.approx(direct, rel=1e-8, abs=1e-11)
    assert iterative_compliance == pytest.approx(direct_compliance, rel=1e-8)
    assert iterative_system.solver_name == "AMG-PCG"
    assert iterative_system.last_linear_solver_iterations > 0


def test_block_amg_preserves_partially_fixed_nodes_and_multiple_loads() -> None:
    base = make_cantilever_problem((6, 3, 2))
    forces = np.vstack((base.force_vector, 2 * base.force_vector))
    extra_fixed_dof = next(
        dof for dof in range(base.force_vector.shape[1])
        if dof not in base.fixed_dofs and not np.any(forces[:, dof])
    )
    problem = TopologyProblem(
        base.domain, base.material, np.append(base.fixed_dofs, extra_fixed_dof), forces
    )
    density = np.linspace(0.25, 1.0, np.prod(base.domain.shape)).reshape(base.domain.shape)
    direct = _HexahedralSystem(problem, _small_options())
    iterative = _HexahedralSystem(
        problem, _small_options(linear_solver="amg", linear_solver_tolerance=1e-10)
    )
    expected, expected_compliance, _, expected_cases = direct.solve(density)
    actual, compliance, _, cases = iterative.solve(density)
    assert actual == pytest.approx(expected, rel=1e-7, abs=1e-10)
    assert compliance == pytest.approx(expected_compliance, rel=1e-7)
    assert cases == pytest.approx(expected_cases, rel=1e-7)
    assert actual[extra_fixed_dof] == pytest.approx([0.0, 0.0])


def test_sparse_assembly_matches_reference_solution() -> None:
    problem = make_cantilever_problem((4, 2, 2))
    options = _small_options(
        direct_solver_dof_limit=0,
        linear_solver="amg",
    )
    system = _HexahedralSystem(problem, options)
    density = np.linspace(0.2, 0.9, problem.domain.solid_mask.size).reshape(
        problem.domain.shape
    )
    active_density = density.ravel()[system.active_flat_indices]
    stiffness_scale = options.minimum_stiffness + (
        1.0 - options.minimum_stiffness
    ) * active_density**options.penalization
    reference_values = (
        stiffness_scale[:, None] * system._stiffness_flat
    ).ravel()
    element_indices = system.element_dofs
    rows = np.repeat(element_indices, 24, axis=1).ravel()
    columns = np.tile(element_indices, (1, 24)).ravel()
    reference_stiffness = coo_matrix(
        (reference_values, (rows, columns)),
        shape=(system.dof_count, system.dof_count),
    ).tocsc()
    reference_reduced = reference_stiffness[system.free_dofs, :][
        :, system.free_dofs
    ]
    expected = splu(reference_reduced).solve(
        problem.force_vector[:, system.free_dofs].T
    )
    actual, _, _, _ = system.solve(density)
    actual_again, _, _, _ = system.solve(density * 0.9)

    assert actual[system.free_dofs] == pytest.approx(expected, rel=1e-8, abs=1e-11)
    assert np.isfinite(actual_again).all()


def test_cached_assembly_matches_multiple_density_fields_and_load_cases(monkeypatch) -> None:
    base = make_cantilever_problem((4, 2, 2))
    forces = np.vstack((base.force_vector, 2 * base.force_vector))
    extra_fixed_dof = next(
        dof for dof in range(forces.shape[1])
        if dof not in base.fixed_dofs and not np.any(forces[:, dof])
    )
    problem = TopologyProblem(
        base.domain, base.material, np.append(base.fixed_dofs, extra_fixed_dof), forces
    )
    density = np.linspace(0.2, 0.9, base.domain.solid_mask.size).reshape(base.domain.shape)
    densities = (density, density * 0.9, np.flip(density, axis=0).copy())
    reference = _HexahedralSystem(problem, _small_options())
    expected = [reference.solve(field) for field in densities]
    cached = _HexahedralSystem(problem, _small_options(), cache_assembly=True)
    calls = []
    original_coo = simp_module.coo_matrix

    def tracked_coo(*args, **kwargs):
        calls.append(True)
        return original_coo(*args, **kwargs)

    monkeypatch.setattr(simp_module, "coo_matrix", tracked_coo)
    for field, expected_result in zip(densities, expected):
        actual = cached.solve(field)
        for value, reference_value in zip(actual, expected_result):
            assert value == pytest.approx(reference_value, rel=1e-8, abs=1e-11)
    assert len(calls) == 1


def test_cached_assembly_reports_insufficient_memory(monkeypatch) -> None:
    monkeypatch.setattr(simp_module, "optimizer_memory_budget", lambda: 1)
    problem = make_cantilever_problem((4, 2, 2))
    system = _HexahedralSystem(problem, _small_options(), cache_assembly=True)
    with pytest.raises(MemoryError, match="CSC assembly cache.*voxel size"):
        system.solve(np.ones(problem.domain.shape))


def test_pardiso_reuses_the_analysis_and_matches_the_reference_solution() -> None:
    problem = make_cantilever_problem((8, 3, 3))
    rng = np.random.default_rng(5)
    results = {}
    for symmetric in (True, False):
        system = _HexahedralSystem(
            problem, _small_options(direct_solver_symmetric=symmetric)
        )
        displacements = []
        for _ in range(3):
            density = np.clip(
                0.5 + 0.3 * rng.standard_normal(problem.domain.shape), 0.001, 1.0
            )
            displacements.append((density, system.solve(density)[0]))
        results[symmetric] = (system, displacements)
        if system.solver_name.startswith("PARDISO"):
            assert system._direct is not None
            assert system._direct.analysis_count == 1
            assert system._direct.factorization_count == 3
    for density, displacement in results[True][1]:
        expected = _HexahedralSystem(
            problem, _small_options(direct_solver_dof_limit=0, linear_solver="amg",
                                    linear_solver_tolerance=1e-12)
        ).solve(density)[0]
        assert displacement == pytest.approx(expected, rel=1e-6, abs=1e-10)


def test_direct_solver_falls_back_to_splu_when_pardiso_fails(monkeypatch) -> None:
    from generative_design.solver import direct

    def broken(self, matrix, rhs):
        raise direct.PardisoUnavailableError("simulated MKL failure")

    monkeypatch.setattr(direct.ReusablePardiso, "solve", broken)
    problem = make_cantilever_problem((6, 2, 2))
    system = _HexahedralSystem(problem, _small_options())

    with pytest.warns(RuntimeWarning, match="simulated MKL failure"):
        displacement, compliance, _, _ = system.solve(np.ones(problem.domain.shape))

    assert system.solver_name == "Sparse direct (SciPy splu)"
    assert np.isfinite(displacement).all() and compliance > 0


def test_pardiso_solves_multiple_rhs_and_reanalyzes_changed_pattern() -> None:
    from scipy.sparse import csc_matrix
    from generative_design.solver.direct import ReusablePardiso

    solver = ReusablePardiso(symmetric=False)
    rhs = np.array([[1.0, 2.0], [3.0, -1.0], [4.0, 0.0]])
    matrices = [
        csc_matrix([[4.0, 1.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]]),
        csc_matrix([[6.0, 2.0, 0.0], [1.0, 4.0, 1.0], [0.0, 2.0, 4.0]]),
        csc_matrix([[6.0, 2.0, 1.0], [1.0, 4.0, 1.0], [0.0, 2.0, 4.0]]),
    ]
    try:
        for matrix in matrices:
            assert solver.solve(matrix, rhs) == pytest.approx(
                np.linalg.solve(matrix.toarray(), rhs), rel=1e-11, abs=1e-11
            )
        assert solver.analysis_count == 2
        assert solver.factorization_count == 3
    finally:
        solver.close()
        solver.close()


def test_pardiso_rejects_bad_inputs_before_native_call() -> None:
    from scipy.sparse import csc_matrix
    from generative_design.solver.direct import ReusablePardiso

    solver = ReusablePardiso(symmetric=True)
    try:
        with pytest.raises(ValueError, match="symmetric"):
            solver.solve(csc_matrix([[2.0, 1.0], [0.0, 2.0]]), np.ones(2))
        with pytest.raises(ValueError, match="empty"):
            solver.solve(csc_matrix([[2.0, 0.0], [0.0, 0.0]]), np.ones(2))
        with pytest.raises(ValueError, match="dimensions"):
            solver.solve(csc_matrix(np.eye(2)), np.ones(3))
    finally:
        solver.close()


def test_adaptive_cg_tolerance_tightens_and_final_compliance_stays_accurate() -> None:
    problem = make_cantilever_problem((6, 2, 2))
    adaptive_progress = []
    adaptive_options = _small_options(
        max_iterations=4,
        direct_solver_dof_limit=0,
        linear_solver="amg",
        linear_solver_tolerance=1e-8,
        linear_solver_initial_tolerance=1e-4,
    )
    adaptive = SIMPOptimizer(adaptive_options).solve(
        problem, progress_callback=adaptive_progress.append
    )
    fixed = SIMPOptimizer(
        _small_options(
            max_iterations=4,
            direct_solver_dof_limit=0,
            linear_solver="amg",
            linear_solver_adaptive_tolerance=False,
            linear_solver_tolerance=1e-8,
        )
    ).solve(problem)

    tolerances = [step.linear_solver_tolerance for step in adaptive_progress]
    assert tolerances[0] == pytest.approx(1e-4)
    assert tolerances[-1] == pytest.approx(1e-8)
    assert all(
        earlier >= later
        for earlier, later in zip(tolerances, tolerances[1:])
    )
    assert adaptive.compliance == pytest.approx(fixed.compliance, rel=0.01)


def test_amg_nonconvergence_retries_with_jacobi(monkeypatch) -> None:
    import generative_design.solver.simp as simp_module

    problem = make_cantilever_problem((6, 2, 2))
    original_cg = simp_module.cg
    call_count = 0

    def fail_amg_once(matrix, rhs, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return np.zeros_like(rhs), 1
        return original_cg(matrix, rhs, **kwargs)

    monkeypatch.setattr(simp_module, "cg", fail_amg_once)
    system = _HexahedralSystem(
        problem,
        _small_options(
            direct_solver_dof_limit=0,
            linear_solver="amg",
            linear_solver_tolerance=1e-10,
        ),
    )

    _, compliance, _, _ = system.solve(np.ones(problem.domain.shape))

    assert compliance > 0
    assert call_count == 2
    assert system.solver_name == "Jacobi-PCG (AMG fallback)"


def test_conjugate_gradient_reports_non_convergence() -> None:
    problem = make_cantilever_problem((8, 3, 2))
    options = _small_options(
        direct_solver_dof_limit=0,
        linear_solver_tolerance=1e-14,
        linear_solver_max_iterations=1,
    )

    with pytest.raises(RuntimeError, match="Conjugate gradient did not converge"):
        _HexahedralSystem(problem, options).solve(np.ones(problem.domain.shape))


def test_linear_fem_scales_displacement_and_compliance_with_force() -> None:
    options = _small_options(max_iterations=1)
    optimizer = SIMPOptimizer(options)
    unit_load = optimizer.solve(
        make_cantilever_problem((4, 2, 2), force_newtons=100)
    )
    double_load = optimizer.solve(
        make_cantilever_problem((4, 2, 2), force_newtons=200)
    )

    assert double_load.maximum_displacement_mm == pytest.approx(
        2 * unit_load.maximum_displacement_mm
    )
    assert double_load.compliance == pytest.approx(4 * unit_load.compliance)


def test_optimizer_solves_load_cases_separately_and_weights_them_equally() -> None:
    single_case = make_cantilever_problem((4, 2, 2), force_newtons=100)
    problem = TopologyProblem(
        domain=single_case.domain,
        material=single_case.material,
        fixed_dofs=single_case.fixed_dofs,
        force_vector=np.stack(
            (single_case.force_vector[0], 2 * single_case.force_vector[0])
        ),
        load_case_names=("Load A", "Load B"),
    )

    result = SIMPOptimizer(_small_options(max_iterations=1)).solve(problem)

    assert result.load_case_compliances[1] == pytest.approx(
        4 * result.load_case_compliances[0], rel=1e-8
    )
    assert result.compliance == pytest.approx(
        np.mean(result.load_case_compliances), rel=1e-8
    )
    assert result.case_displacements[1] == pytest.approx(
        2 * result.case_displacements[0], rel=1e-8
    )


def test_simp_objective_and_volume_gradients_match_finite_differences() -> None:
    single_case = make_cantilever_problem((4, 2, 2))
    problem = TopologyProblem(
        domain=single_case.domain,
        material=single_case.material,
        fixed_dofs=single_case.fixed_dofs,
        force_vector=np.stack(
            (single_case.force_vector[0], 1.5 * single_case.force_vector[0])
        ),
        load_case_names=("Load A", "Load B"),
    )
    options = _small_options(
        max_iterations=1,
        projection_beta_start=2,
        projection_beta_max=2,
    )
    system = _HexahedralSystem(problem, options)
    design = problem.domain.design_mask
    kernel = _density_filter_kernel(options.filter_radius)
    filter_weights = ndimage.convolve(
        design.astype(float), kernel, mode="constant", cval=0
    )
    variables = np.full(problem.domain.shape, 0.4)

    def evaluate(candidate):
        _, projected, projection_derivative = _project_density(
            candidate, design, filter_weights, kernel, 2, options
        )
        _, compliance, energy, _ = system.solve(projected)
        density_gradient = np.zeros(problem.domain.shape)
        density_gradient[design] = (
            -options.penalization
            * (1 - options.minimum_stiffness)
            * np.maximum(projected[design], options.minimum_density)
            ** (options.penalization - 1)
            * energy[design]
        )
        objective_gradient = _filter_gradient(
            density_gradient * projection_derivative,
            design,
            filter_weights,
            kernel,
        )
        volume_gradient = _filter_gradient(
            projection_derivative, design, filter_weights, kernel
        )
        return compliance, objective_gradient, volume_gradient, projected.sum()

    cell = tuple(np.argwhere(design)[3])
    step = 1e-5
    higher = variables.copy()
    lower = variables.copy()
    higher[cell] += step
    lower[cell] -= step
    center_result = evaluate(variables)
    objective_difference = (evaluate(higher)[0] - evaluate(lower)[0]) / (2 * step)
    volume_difference = (evaluate(higher)[3] - evaluate(lower)[3]) / (2 * step)

    assert center_result[1][cell] == pytest.approx(objective_difference, rel=1e-5)
    assert center_result[2][cell] == pytest.approx(volume_difference, rel=1e-5)


def test_homogeneous_young_modulus_does_not_change_optimized_topology() -> None:
    from generative_design.solver import Material

    base_problem = make_cantilever_problem((4, 2, 2))
    scaled_material = Material(
        "Scaled", 100, base_problem.material.poisson_ratio, 1000
    )
    scaled_problem = type(base_problem)(
        base_problem.domain,
        scaled_material,
        base_problem.fixed_dofs,
        base_problem.force_vector,
    )
    options = _small_options(max_iterations=3)

    base_result = SIMPOptimizer(options).solve(base_problem)
    scaled_result = SIMPOptimizer(options).solve(scaled_problem)

    assert scaled_result.density == pytest.approx(base_result.density, abs=1e-10)


def test_non_design_solid_cells_remain_at_full_density() -> None:
    original = make_cantilever_problem((6, 2, 2))
    design = np.zeros(original.domain.shape, dtype=bool)
    design[2:, :, :] = True
    domain = VoxelDomain(
        original.domain.solid_mask, original.domain.spacing_mm, design
    )
    problem = TopologyProblem(
        domain, original.material, original.fixed_dofs, original.force_vector
    )

    result = SIMPOptimizer(_small_options(max_iterations=2)).solve(problem)

    assert np.all(result.density[:2] == 1)
    assert np.mean(result.density[design]) == pytest.approx(0.5, abs=1e-6)


def test_optimizer_reports_iteration_progress() -> None:
    problem = make_cantilever_problem((6, 2, 2))
    progress = []
    result = SIMPOptimizer(_small_options(max_iterations=2)).solve(
        problem, progress_callback=progress.append
    )

    assert result.iterations == 2
    assert [step.iteration for step in progress] == [1, 2]
    assert all(step.density_snapshot is None for step in progress)


def test_optimizer_emits_density_snapshots_at_configured_interval() -> None:
    problem = make_cantilever_problem((6, 2, 2))
    progress = []
    options = _small_options(max_iterations=2, intermediate_result_interval=2)

    result = SIMPOptimizer(options).solve(problem, progress_callback=progress.append)

    assert progress[0].density_snapshot is None
    snapshot = progress[1].density_snapshot
    assert snapshot is not None
    assert snapshot.shape == problem.domain.shape
    assert progress[1].grid_spacing_mm == problem.domain.spacing_mm
    assert progress[1].grid_origin_mm == problem.domain.origin_mm
    assert np.array_equal(progress[-1].density_snapshot, result.density)


def test_optimizer_convergence_requires_compliance_and_density_stability() -> None:
    problem = make_cantilever_problem((4, 2, 2))
    result = SIMPOptimizer(
        _small_options(
            max_iterations=12,
            tolerance=0.5,
            projection_beta_start=1.0,
            projection_beta_max=1.0,
        )
    ).solve(problem)

    assert result.converged
    assert result.iterations < 12
    assert result.history[0].relative_compliance_change is None
    assert all(
        step.relative_compliance_change is not None
        and step.relative_compliance_change < 0.5
        and step.maximum_design_change < 0.5
        for step in result.history[-3:]
    )


def test_fft_density_filter_matches_direct_filter_at_boundaries(monkeypatch) -> None:
    rng = np.random.default_rng(42)
    shape = (19, 9, 13)
    design = rng.random(shape) > 0.6
    design[:7, :, :] = False
    kernel = _density_filter_kernel(4.0)
    weights = np.maximum(
        ndimage.convolve(design.astype(float), kernel, mode="constant", cval=0),
        np.finfo(float).eps,
    )
    variables = rng.random(shape)
    gradient = rng.normal(size=shape)
    options = _small_options(filter_radius=4.0)
    calls = []
    original_fft = simp_module.signal.fftconvolve

    def tracked_fft(*args, **kwargs):
        calls.append(True)
        return original_fft(*args, **kwargs)

    monkeypatch.setattr(simp_module.signal, "fftconvolve", tracked_fft)
    filtered, _, _ = _project_density(variables, design, weights, kernel, 2.0, options)
    expected = ndimage.convolve(
        variables * design, kernel, mode="constant", cval=0
    ) / weights
    assert filtered == pytest.approx(expected, abs=1e-10)
    expected_gradient = ndimage.convolve(
        np.where(design, gradient / weights, 0), kernel, mode="constant", cval=0
    )
    expected_gradient[~design] = 0
    assert _filter_gradient(gradient, design, weights, kernel) == pytest.approx(
        expected_gradient, abs=1e-10
    )
    assert len(calls) == 2


def test_density_filter_avoids_fft_for_nearly_zero_kernel_weights(monkeypatch) -> None:
    kernel = _density_filter_kernel(np.sqrt(24) + 1e-12)
    assert np.count_nonzero(kernel) >= 100
    values = np.ones((9, 9, 9))
    expected = ndimage.convolve(values, kernel, mode="constant", cval=0)

    def unexpected_fft(*args, **kwargs):
        raise AssertionError("FFT must not amplify nearly-zero kernel weights")

    monkeypatch.setattr(simp_module.signal, "fftconvolve", unexpected_fft)
    assert simp_module._filter_convolve(values, kernel) == pytest.approx(expected)


def test_density_filter_uses_direct_convolution_for_thin_2d_kernel(monkeypatch) -> None:
    kernel = _density_filter_kernel(4.0)
    kernel[:, :3, :] = 0
    kernel[:, 4:, :] = 0
    values = np.ones((19, 3, 9))
    expected = ndimage.convolve(values, kernel, mode="constant", cval=0)

    def unexpected_fft(*args, **kwargs):
        raise AssertionError("A small 2D kernel should use direct convolution")

    monkeypatch.setattr(simp_module.signal, "fftconvolve", unexpected_fft)
    assert simp_module._filter_convolve(values, kernel) == pytest.approx(expected)


@pytest.mark.parametrize("overshoot", [1e-12, 1e-4])
def test_optimizer_handles_only_roundoff_sized_filtered_density_overshoot(
    monkeypatch, overshoot
) -> None:
    original_projection = simp_module._project_density

    def projection_with_overshoot(*args, **kwargs):
        filtered, projected, derivative = original_projection(*args, **kwargs)
        filtered.flat[0] = 1.0 + overshoot
        return filtered, projected, derivative

    monkeypatch.setattr(simp_module, "_project_density", projection_with_overshoot)
    optimizer = SIMPOptimizer(_small_options(max_iterations=1))
    problem = make_cantilever_problem((4, 2, 2))
    if overshoot > 1e-9:
        with pytest.raises(ValueError, match="beyond numerical tolerance"):
            optimizer.solve(problem)
    else:
        result = optimizer.solve(problem)
        assert result.filtered_density.flat[0] == 1.0


def test_compliance_plateau_does_not_hide_unstable_densities(monkeypatch) -> None:
    import generative_design.solver.simp as simp

    original_solve = simp._HexahedralSystem.solve

    def constant_compliance(self, *args, **kwargs):
        displacement, _, energy, cases = original_solve(self, *args, **kwargs)
        return displacement, 1.0, energy, np.ones_like(cases)

    def oscillating_update(variables, design, *args):
        updated = variables.copy()
        updated[design] += -0.05 if variables[design][0] > 0.5 else 0.05
        return updated, None

    monkeypatch.setattr(simp._HexahedralSystem, "solve", constant_compliance)
    monkeypatch.setattr(simp, "_optimality_criteria_update", oscillating_update)
    result = SIMPOptimizer(_small_options(
        max_iterations=7,
        tolerance=0.01,
        projection_beta_start=1.0,
        projection_beta_max=1.0,
    )).solve(make_cantilever_problem((4, 2, 2)))

    assert not result.converged
    assert result.iterations == 7
    assert all(step.maximum_design_change > 0.01 for step in result.history)


def test_optimizer_can_be_cancelled_before_solving() -> None:
    problem = make_cantilever_problem((6, 2, 2))

    with pytest.raises(OptimizationCancelledError):
        SIMPOptimizer(_small_options()).solve(problem, cancel_check=lambda: True)


def test_options_reject_volume_fraction_below_minimum_density() -> None:
    with pytest.raises(ValueError, match="lower than volume fraction"):
        OptimizationOptions(volume_fraction=0.0005)


def test_optimality_update_meets_volume_and_reuses_multiplier_hint(monkeypatch) -> None:
    rng = np.random.default_rng(3)
    shape = (14, 6, 3)
    design = np.ones(shape, dtype=bool)
    options = _small_options(filter_radius=2.0)
    kernel = _density_filter_kernel(options.filter_radius)
    weights = ndimage.convolve(design.astype(float), kernel, mode="constant", cval=0.0)
    variables = np.full(shape, 0.4)
    objective_gradient = -rng.uniform(0.5, 2.0, shape)
    volume_gradient = np.ones(shape)
    target = 0.4 * design.sum()
    original = simp_module._project_density
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(simp_module, "_project_density", counting)
    arguments = (
        variables,
        design,
        objective_gradient,
        volume_gradient,
        target,
        int(design.sum()),
        2.0,
        weights,
        kernel,
        options,
    )

    updated, multiplier = _optimality_criteria_update(*arguments)
    calls_without_hint = len(calls)
    calls.clear()
    _optimality_criteria_update(*arguments, None, multiplier)

    _, projected, _ = original(updated, design, weights, kernel, 2.0, options)
    assert projected[design].sum() <= target
    assert projected[design].sum() == pytest.approx(target, rel=1e-9)
    assert len(calls) < calls_without_hint
    assert len(calls) <= 8


def test_adaptive_move_limit_and_best_iterate_remove_the_late_oscillation() -> None:
    problem = make_cantilever_problem((20, 10, 2))
    common = {
        "volume_fraction": 0.35,
        "filter_radius": 2.0,
        "max_iterations": 100,
        "move_limit": 0.1,
        "projection_beta_start": 1.0,
        "projection_beta_max": 8.0,
        "projection_beta_interval": 6,
        "tolerance": 1e-12,
    }
    legacy = SIMPOptimizer(
        OptimizationOptions(
            **common,
            projection_beta_factor=2.0,
            adaptive_move_limit=False,
            keep_best_iterate=False,
        )
    ).solve(problem)
    improved = SIMPOptimizer(OptimizationOptions(**common)).solve(problem)

    def tail_spread(result) -> float:
        tail = [step.compliance for step in result.history[-12:]]
        return (max(tail) - min(tail)) / min(tail)

    assert tail_spread(legacy) > 0.05
    assert tail_spread(improved) < 0.2 * tail_spread(legacy)
    assert improved.compliance < legacy.compliance
    assert improved.volume_fraction == pytest.approx(0.35, abs=1e-6)
