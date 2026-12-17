"""Model-independent density prediction interfaces."""

from generative_design.ml.coarse_to_fine import CoarseToFinePredictor
from generative_design.ml.predictor import DensityPredictor, UniformPredictor
from generative_design.solver.problem import TOProblem

__all__ = [
    "CoarseToFinePredictor",
    "DensityPredictor",
    "TOProblem",
    "UniformPredictor",
]
