"""Tests for model-independent initial density predictors."""

import numpy as np
import pytest

from generative_design.ml import TOProblem, UniformPredictor
from generative_design.solver import (
    OptimizationOptions,
    SIMPOptimizer,
    VoxelDomain,
    make_cantilever_problem,
)


def _to_problem(volume_fraction: float = 0.4) -> TOProblem:
    base = make_cantilever_problem((4, 2, 2))
    solid = base.domain.solid_mask.copy()
    solid[2, 0, 0] = False
    design = solid.copy()
    design[0, 0, 0] = False
    domain = VoxelDomain(solid, base.domain.spacing_mm, design)
    return TOProblem(
        domain=domain,
        material=base.material,
        fixed_dofs=base.fixed_dofs,
        force_vector=base.force_vector,
        volume_fraction=volume_fraction,
    )


def test_uniform_predictor_obeys_design_preserve_and_void_masks() -> None:
    problem = _to_problem()

    density = UniformPredictor().predict(problem)

    assert density.shape == problem.domain.shape
    assert np.all(density[problem.design_space_mask] == pytest.approx(0.4))
    assert np.all(density[problem.preserve_mask] == 1)
    assert np.all(density[~problem.voxel_grid] == 0)
    assert problem.supports is problem.fixed_dofs
    assert problem.loads is problem.force_vector


def test_to_problem_volume_fraction_controls_simp_target() -> None:
    problem = _to_problem(volume_fraction=0.4)
    options = OptimizationOptions(
        volume_fraction=0.65,
        max_iterations=5,
        projection_beta_start=1,
        projection_beta_max=1,
    )

    result = SIMPOptimizer(options).solve(
        problem,
        initial_density=UniformPredictor().predict(problem),
    )

    assert result.volume_fraction == pytest.approx(0.4, abs=1e-6)


def test_simp_uses_the_supplied_density_as_its_initial_design(monkeypatch) -> None:
    import generative_design.solver.simp as simp

    problem = _to_problem()
    options = OptimizationOptions(
        volume_fraction=0.4,
        max_iterations=1,
        projection_beta_start=1,
        projection_beta_max=1,
    )
    seed = UniformPredictor().predict(problem)
    seed[problem.design_space_mask] = np.linspace(
        0.1, 0.7, np.count_nonzero(problem.design_space_mask)
    )
    observed_variables = []
    original_project = simp._project_density

    def record_initial_variables(variables, *args):
        observed_variables.append(variables.copy())
        return original_project(variables, *args)

    monkeypatch.setattr(simp, "_project_density", record_initial_variables)

    SIMPOptimizer(options).solve(problem, initial_density=seed)

    assert np.array_equal(
        observed_variables[0][problem.design_space_mask],
        seed[problem.design_space_mask],
    )


@pytest.mark.parametrize(
    ("seed", "message"),
    [
        (np.zeros((2, 2, 2)), "shape must match"),
        (np.full((4, 2, 2), np.nan), "finite and in"),
        (np.full((4, 2, 2), 1.1), "finite and in"),
    ],
)
def test_simp_rejects_invalid_initial_density(seed, message) -> None:
    problem = _to_problem()
    options = OptimizationOptions(max_iterations=1)

    with pytest.raises(ValueError, match=message):
        SIMPOptimizer(options).solve(problem, initial_density=seed)


def test_default_start_matches_uniform_predictor_for_legacy_problem() -> None:
    base = make_cantilever_problem((4, 2, 2))
    problem = TOProblem(
        domain=base.domain,
        material=base.material,
        fixed_dofs=base.fixed_dofs,
        force_vector=base.force_vector,
        volume_fraction=0.5,
    )
    options = OptimizationOptions(
        volume_fraction=0.5,
        max_iterations=3,
        projection_beta_start=1,
        projection_beta_max=1,
    )
    optimizer = SIMPOptimizer(options)

    default_result = optimizer.solve(base)
    predicted_result = optimizer.solve(
        problem,
        initial_density=UniformPredictor().predict(problem),
    )

    assert predicted_result.density == pytest.approx(default_result.density)
    assert predicted_result.compliance == pytest.approx(default_result.compliance)
