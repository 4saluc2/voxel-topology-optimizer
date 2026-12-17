"""Compare uniform and coarse-to-fine starts on small 3D FEM examples."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import sys
import time
from typing import TextIO

import numpy as np

from generative_design.ml import CoarseToFinePredictor, TOProblem, UniformPredictor
from generative_design.solver.cantilever import make_cantilever_problem
from generative_design.solver.materials import generic_material
from generative_design.solver.problem import VoxelDomain
from generative_design.solver.simp import (
    IterationProgress,
    OptimizationOptions,
    OptimizationResult,
    SIMPOptimizer,
)


_CSV_FIELDS = (
    "problem",
    "method",
    "linear_solver",
    "total_simp_iterations",
    "coarse_iterations",
    "fine_iterations",
    "seconds",
    "compliance",
    "volume_fraction",
    "free_dof_count",
    "linear_solver_iterations",
    "converged",
)


def _cantilever_problem() -> TOProblem:
    base = make_cantilever_problem(
        cell_shape=(16, 4, 4),
        material=generic_material(),
    )
    return TOProblem(
        domain=base.domain,
        material=base.material,
        fixed_dofs=base.fixed_dofs,
        force_vector=base.force_vector,
        volume_fraction=0.35,
        load_case_names=base.load_case_names,
        load_case_weights=base.load_case_weights,
    )


def _bracket_problem() -> TOProblem:
    base = make_cantilever_problem(
        cell_shape=(12, 6, 6),
        material=generic_material(),
    )
    solid_mask = np.ones(base.domain.shape, dtype=bool)
    design_mask = solid_mask.copy()
    design_mask[:2, :, :] = False
    domain = VoxelDomain(
        solid_mask=solid_mask,
        spacing_mm=base.domain.spacing_mm,
        design_mask=design_mask,
    )
    vertical_force = base.force_vector[0]
    second_force = np.zeros_like(vertical_force)
    second_force.reshape(-1, 3)[:, 2] = vertical_force.reshape(-1, 3)[:, 1]
    return TOProblem(
        domain=domain,
        material=base.material,
        fixed_dofs=base.fixed_dofs,
        force_vector=np.stack((vertical_force, second_force)),
        volume_fraction=0.35,
        load_case_names=("Vertikal", "Seitlich"),
        load_case_weights=np.asarray((0.5, 0.5)),
    )


def _record_result(
    problem_name: str,
    method: str,
    result: OptimizationResult,
    elapsed_seconds: float,
    *,
    coarse_iterations: int = 0,
    linear_solver: str = "automatisch",
) -> dict[str, object]:
    return {
        "problem": problem_name,
        "method": method,
        "linear_solver": linear_solver,
        "total_simp_iterations": coarse_iterations + result.iterations,
        "coarse_iterations": coarse_iterations,
        "fine_iterations": result.iterations,
        "seconds": f"{elapsed_seconds:.6f}",
        "compliance": f"{result.compliance:.9g}",
        "volume_fraction": f"{result.volume_fraction:.6f}",
        "free_dof_count": result.free_dof_count,
        "linear_solver_iterations": result.linear_solver_iterations,
        "converged": result.converged,
    }


def _benchmark_initializers(
    problem_name: str,
    problem: TOProblem,
    options: OptimizationOptions,
    refinement_iterations: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    uniform = UniformPredictor()

    started = time.perf_counter()
    uniform_density = uniform.predict(problem)
    uniform_result = SIMPOptimizer(
        replace(options, max_iterations=refinement_iterations)
    ).solve(problem, initial_density=uniform_density)
    rows.append(
        _record_result(
            problem_name,
            "Uniform-Start",
            uniform_result,
            time.perf_counter() - started,
        )
    )

    coarse_progress: list[IterationProgress] = []
    coarse_predictor = CoarseToFinePredictor(
        coarse_scale=0.5,
        solver_options=replace(
            options,
            max_iterations=min(options.max_iterations, 30),
        ),
        progress_callback=coarse_progress.append,
    )
    started = time.perf_counter()
    initial_density = coarse_predictor.predict(problem)
    coarse_iterations = len(coarse_progress)
    fine_result = SIMPOptimizer(
        replace(options, max_iterations=refinement_iterations)
    ).solve(problem, initial_density=initial_density)
    rows.append(
        _record_result(
            problem_name,
            "Coarse-to-Fine-Start",
            fine_result,
            time.perf_counter() - started,
            coarse_iterations=coarse_iterations,
        )
    )

    started = time.perf_counter()
    reference = SIMPOptimizer(options).solve(problem)
    rows.append(
        _record_result(
            problem_name,
            "SIMP-Referenz",
            reference,
            time.perf_counter() - started,
        )
    )
    return rows


def _benchmark_linear_solvers(
    problem: TOProblem,
    options: OptimizationOptions,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    initial_density = UniformPredictor().predict(problem)
    short_options = replace(options, max_iterations=min(options.max_iterations, 5))
    solver_configurations = (
        ("Sparse direct", "auto", 10_000),
        ("Jacobi-PCG", "jacobi", 0),
        ("AMG-PCG", "amg", 0),
    )
    for solver_name, solver, direct_limit in solver_configurations:
        solver_options = replace(
            short_options,
            direct_solver_dof_limit=direct_limit,
            linear_solver=solver,
        )
        started = time.perf_counter()
        result = SIMPOptimizer(solver_options).solve(
            problem, initial_density=initial_density
        )
        rows.append(
            _record_result(
                "Cantilever (Backendtest)",
                solver_name,
                result,
                time.perf_counter() - started,
                linear_solver=solver_name,
            )
        )
    return rows


def run_benchmark(
    iterations: int = 80,
    refinement_iterations: int = 15,
    compare_linear_solvers: bool = False,
) -> list[dict[str, object]]:
    """Run the built-in initializer and optional linear-solver comparisons."""
    if iterations < 1:
        raise ValueError("Iterations must be at least one.")
    if not 1 <= refinement_iterations <= iterations:
        raise ValueError("Refinement iterations must be between 1 and iterations.")

    options = OptimizationOptions(
        volume_fraction=0.35,
        max_iterations=iterations,
        filter_radius=1.5,
        move_limit=0.1,
        projection_beta_start=1.0,
        projection_beta_max=8.0,
        projection_beta_interval=10,
    )
    cases = (
        ("Cantilever", _cantilever_problem()),
        ("Halterung mit Preserve-Zone und zwei Lastfaellen", _bracket_problem()),
    )
    rows = [
        row
        for problem_name, problem in cases
        for row in _benchmark_initializers(
            problem_name,
            problem,
            options,
            refinement_iterations,
        )
    ]
    if compare_linear_solvers:
        rows.extend(_benchmark_linear_solvers(cases[0][1], options))
    return rows


def write_csv(rows: list[dict[str, object]], output: TextIO = sys.stdout) -> None:
    """Write benchmark rows as CSV to the selected text stream."""
    writer = csv.DictWriter(output, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--refinement-iterations", type=int, default=15)
    parser.add_argument(
        "--compare-linear-solvers",
        action="store_true",
        help="Also compare sparse direct, Jacobi-PCG, and AMG-PCG on the cantilever.",
    )
    args = parser.parse_args()
    write_csv(
        run_benchmark(
            iterations=args.iterations,
            refinement_iterations=args.refinement_iterations,
            compare_linear_solvers=args.compare_linear_solvers,
        )
    )


if __name__ == "__main__":
    main()
