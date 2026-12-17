"""Voxel finite-element and topology-optimization solvers."""

from generative_design.solver.cantilever import make_cantilever_problem
from generative_design.solver.materials import (
    Material,
    generic_material,
    material_preset,
)
from generative_design.solver.diagnostics import DensityDiagnostics, analyze_density
from generative_design.solver.problem import TOProblem, TopologyProblem, VoxelDomain
from generative_design.solver.simp import (
    IterationProgress,
    OptimizationCancelledError,
    OptimizationOptions,
    OptimizationResult,
    SIMPOptimizer,
)

__all__ = [
    "IterationProgress",
    "DensityDiagnostics",
    "Material",
    "OptimizationCancelledError",
    "OptimizationOptions",
    "OptimizationResult",
    "SIMPOptimizer",
    "TOProblem",
    "TopologyProblem",
    "VoxelDomain",
    "generic_material",
    "make_cantilever_problem",
    "material_preset",
    "analyze_density",
]
