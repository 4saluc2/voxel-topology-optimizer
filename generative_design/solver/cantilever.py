"""Reusable voxel cantilever beam test problem."""

from __future__ import annotations

import numpy as np

from generative_design.solver.materials import Material, material_preset
from generative_design.solver.problem import (
    TopologyProblem,
    VoxelDomain,
    node_dofs,
    node_numbering,
)


def make_cantilever_problem(
    cell_shape: tuple[int, int, int] = (16, 4, 4),
    spacing_mm: tuple[float, float, float] = (5.0, 5.0, 5.0),
    force_newtons: float = 100.0,
    material: Material | None = None,
) -> TopologyProblem:
    """Build a solid rectangular beam fixed at x=0 and loaded at x=L.

    The force resultant is split evenly over all nodes on the free end face
    and points in the negative y direction.
    """
    if not np.isfinite(force_newtons) or force_newtons <= 0:
        raise ValueError("Cantilever force must be a positive finite value.")
    domain = VoxelDomain(
        solid_mask=np.ones(cell_shape, dtype=bool),
        spacing_mm=spacing_mm,
    )
    nodes = node_numbering(cell_shape)
    fixed_nodes = nodes[0, :, :]
    loaded_nodes = nodes[-1, :, :].reshape(-1)
    fixed_dofs = node_dofs(fixed_nodes)
    force_vector = np.zeros(nodes.size * 3, dtype=np.float64)
    force_vector[loaded_nodes * 3 + 1] = -force_newtons / loaded_nodes.size
    return TopologyProblem(
        domain=domain,
        material=material or material_preset("aluminum"),
        fixed_dofs=fixed_dofs,
        force_vector=force_vector,
    )
