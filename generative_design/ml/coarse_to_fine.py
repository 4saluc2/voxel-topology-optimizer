"""Coarse SIMP density prediction for initializing fine-grid optimization."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Callable

import numpy as np
from scipy import ndimage

from generative_design.ml.predictor import DensityPredictor
from generative_design.solver.problem import (
    TOProblem,
    VoxelDomain,
    node_numbering,
)
from generative_design.solver.simp import (
    IterationProgress,
    OptimizationOptions,
    SIMPOptimizer,
)


class CoarseToFinePredictor(DensityPredictor):
    """Optimize on a reduced voxel grid and upsample the resulting density."""

    def __init__(
        self,
        coarse_scale: float = 0.5,
        solver_options: OptimizationOptions | None = None,
        progress_callback: Callable[[IterationProgress], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        if isinstance(coarse_scale, bool):
            raise ValueError("Coarse scale must be finite and in (0, 1].")
        try:
            scale = float(coarse_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError("Coarse scale must be finite and in (0, 1].") from exc
        if not math.isfinite(scale) or not 0 < scale <= 1:
            raise ValueError("Coarse scale must be finite and in (0, 1].")
        self.coarse_scale = scale
        self.solver_options = solver_options or OptimizationOptions(
            max_iterations=30
        )
        self.progress_callback = progress_callback
        self.cancel_check = cancel_check

    def predict(self, problem: TOProblem) -> np.ndarray:
        """Return a fine-grid starting density derived from a coarse SIMP run."""
        coarse_shape = tuple(
            max(1, int(math.floor(size * self.coarse_scale)))
            for size in problem.domain.shape
        )
        coarse_problem = _coarsen_problem(problem, coarse_shape)
        options = replace(
            self.solver_options,
            volume_fraction=problem.volume_fraction,
        )
        coarse_result = SIMPOptimizer(options).solve(
            coarse_problem,
            progress_callback=self.progress_callback,
            cancel_check=self.cancel_check,
        )

        upsampled = ndimage.zoom(
            coarse_result.density,
            tuple(
                fine_size / coarse_size
                for fine_size, coarse_size in zip(
                    problem.domain.shape, coarse_shape
                )
            ),
            order=1,
            mode="nearest",
            prefilter=False,
            grid_mode=True,
        )
        if upsampled.shape != problem.domain.shape:
            raise RuntimeError(
                "Coarse density resampling produced an unexpected voxel shape."
            )

        design_mask = problem.design_space_mask
        density = np.zeros(problem.domain.shape, dtype=np.float64)
        density[problem.preserve_mask] = 1.0
        density[design_mask] = np.clip(upsampled[design_mask], 0.0, 1.0)
        _renormalize_design_volume(
            density, design_mask, problem.volume_fraction
        )
        return density


def _coarsen_problem(
    problem: TOProblem,
    coarse_shape: tuple[int, int, int],
) -> TOProblem:
    fine_shape = problem.domain.shape
    fine_cells = np.indices(fine_shape, dtype=np.int64).reshape(3, -1).T
    coarse_cells = np.floor(
        (fine_cells + 0.5)
        * (np.asarray(coarse_shape, dtype=np.float64) / fine_shape)
    ).astype(np.int64)
    coarse_cells = np.minimum(coarse_cells, np.asarray(coarse_shape) - 1)
    coarse_flat_indices = np.ravel_multi_index(coarse_cells.T, coarse_shape)

    solid_mask = np.zeros(coarse_shape, dtype=bool)
    design_mask = np.zeros(coarse_shape, dtype=bool)
    np.logical_or.at(
        solid_mask.ravel(), coarse_flat_indices, problem.domain.solid_mask.ravel()
    )
    np.logical_or.at(
        design_mask.ravel(), coarse_flat_indices, problem.design_space_mask.ravel()
    )
    spacing = tuple(
        extent / cells
        for extent, cells in zip(
            np.asarray(fine_shape) * problem.domain.spacing_mm,
            coarse_shape,
        )
    )
    coarse_domain = VoxelDomain(
        solid_mask,
        spacing,
        design_mask,
        problem.domain.origin_mm,
    )

    fine_node_shape = tuple(size + 1 for size in fine_shape)
    coarse_node_shape = tuple(size + 1 for size in coarse_shape)
    fine_node_coordinates = np.indices(
        fine_node_shape, dtype=np.int64
    ).reshape(3, -1).T
    coarse_node_coordinates = np.floor(
        fine_node_coordinates
        * (np.asarray(coarse_shape, dtype=np.float64) / fine_shape)
        + 0.5
    ).astype(np.int64)
    coarse_node_coordinates = np.minimum(
        coarse_node_coordinates, np.asarray(coarse_shape)
    )
    coarse_node_ids = node_numbering(coarse_shape)[
        tuple(coarse_node_coordinates.T)
    ]

    fixed_nodes = problem.fixed_dofs // 3
    fixed_components = problem.fixed_dofs % 3
    coarse_fixed_dofs = np.unique(
        coarse_node_ids[fixed_nodes] * 3 + fixed_components
    )

    case_count = problem.force_vector.shape[0]
    fine_node_count = int(np.prod(fine_node_shape))
    coarse_node_count = int(np.prod(coarse_node_shape))
    fine_loads = problem.force_vector.reshape(case_count, fine_node_count, 3)
    coarse_loads = np.zeros(
        (case_count, coarse_node_count, 3), dtype=np.float64
    )
    for case_index in range(case_count):
        np.add.at(coarse_loads[case_index], coarse_node_ids, fine_loads[case_index])

    return TOProblem(
        domain=coarse_domain,
        material=problem.material,
        fixed_dofs=coarse_fixed_dofs,
        force_vector=coarse_loads.reshape(case_count, -1),
        volume_fraction=problem.volume_fraction,
        load_case_names=problem.load_case_names,
        load_case_weights=problem.load_case_weights,
        extrusion_uniform_load_axes=problem.extrusion_uniform_load_axes,
        extrusion_uniform_support_axes=problem.extrusion_uniform_support_axes,
        extrusion_thickness_mm=problem.extrusion_thickness_mm,
        extrusion_geometry_reasons=problem.extrusion_geometry_reasons,
    )


def _renormalize_design_volume(
    density: np.ndarray,
    design_mask: np.ndarray,
    target_volume_fraction: float,
) -> None:
    """Shift and clip design densities until their mean matches the target."""
    values = density[design_mask]
    lower, upper = -1.0, 1.0
    for _ in range(64):
        offset = (lower + upper) / 2.0
        if float(np.mean(np.clip(values + offset, 0.0, 1.0))) < target_volume_fraction:
            lower = offset
        else:
            upper = offset
    density[design_mask] = np.clip(
        values + (lower + upper) / 2.0,
        0.0,
        1.0,
    )
