"""Tests for coarse-grid density prediction."""

import numpy as np
import pytest

from generative_design.ml import CoarseToFinePredictor, TOProblem
from generative_design.ml.coarse_to_fine import _coarsen_problem
from generative_design.solver import (
    OptimizationOptions,
    make_cantilever_problem,
    VoxelDomain,
)


def _problem() -> TOProblem:
    base = make_cantilever_problem((8, 4, 4))
    solid = base.domain.solid_mask.copy()
    solid[3, 1, 1] = False
    design = solid.copy()
    design[:2, :, :] = False
    domain = VoxelDomain(solid, base.domain.spacing_mm, design)
    return TOProblem(
        domain=domain,
        material=base.material,
        fixed_dofs=base.fixed_dofs,
        force_vector=np.stack(
            (base.force_vector[0], 2 * base.force_vector[0])
        ),
        load_case_names=("Down", "Heavy"),
        volume_fraction=0.4,
    )


def _coarse_solver_options() -> OptimizationOptions:
    return OptimizationOptions(
        volume_fraction=0.35,
        max_iterations=2,
        projection_beta_start=1,
        projection_beta_max=1,
    )


def test_coarsening_preserves_load_case_resultants_and_masks() -> None:
    problem = _problem()

    coarse = _coarsen_problem(problem, (4, 2, 2))
    fine_resultants = problem.force_vector.reshape(2, -1, 3).sum(axis=1)
    coarse_resultants = coarse.force_vector.reshape(2, -1, 3).sum(axis=1)

    assert coarse.domain.shape == (4, 2, 2)
    assert coarse.domain.spacing_mm == pytest.approx((10, 10, 10))
    assert coarse.volume_fraction == pytest.approx(problem.volume_fraction)
    assert coarse.load_case_names == problem.load_case_names
    assert coarse_resultants == pytest.approx(fine_resultants)
    assert coarse.design_space_mask.any()
    assert coarse.preserve_mask.any()
    assert coarse.supports.size > 0


def test_coarse_to_fine_predictor_upsamples_and_restores_fine_constraints() -> None:
    problem = _problem()
    predictor = CoarseToFinePredictor(
        coarse_scale=0.5,
        solver_options=_coarse_solver_options(),
    )

    density = predictor.predict(problem)

    assert density.shape == problem.domain.shape
    assert np.isfinite(density).all()
    assert np.all((density >= 0) & (density <= 1))
    assert np.all(density[~problem.voxel_grid] == 0)
    assert np.all(density[problem.preserve_mask] == 1)
    assert float(np.mean(density[problem.design_space_mask])) == pytest.approx(
        problem.volume_fraction, abs=1e-10
    )


@pytest.mark.parametrize("scale", [0, -0.5, 1.1, float("nan")])
def test_coarse_predictor_rejects_invalid_scales(scale) -> None:
    with pytest.raises(ValueError, match="Coarse scale"):
        CoarseToFinePredictor(coarse_scale=scale)
