"""Density predictors that can provide initial fields to the SIMP solver."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from generative_design.solver.problem import TOProblem


class DensityPredictor(ABC):
    """Interface for creating a full-grid initial density field."""

    @abstractmethod
    def predict(self, problem: TOProblem) -> np.ndarray:
        """Return a density array with the same shape as the voxel grid."""


class UniformPredictor(DensityPredictor):
    """Create the standard uniform SIMP starting density."""

    def predict(self, problem: TOProblem) -> np.ndarray:
        density = np.zeros(problem.domain.shape, dtype=np.float64)
        design_mask = problem.design_space_mask
        density[problem.preserve_mask] = 1.0
        density[design_mask] = problem.volume_fraction
        return density
