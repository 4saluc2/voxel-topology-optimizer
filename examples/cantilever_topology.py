"""Console SIMP optimization of a voxelized cantilever beam."""

from generative_design.solver import (
    IterationProgress,
    OptimizationOptions,
    SIMPOptimizer,
    make_cantilever_problem,
)


def report_progress(progress: IterationProgress) -> None:
    """Print a concise status line every five iterations."""
    if progress.iteration == 1 or progress.iteration % 5 == 0:
        print(
            f"Iteration {progress.iteration:3d}: "
            f"compliance={progress.compliance:.4g} N·mm, "
            f"volume={progress.volume_fraction:.1%}, "
            f"change={progress.maximum_design_change:.3f}"
        )


def main() -> None:
    """Solve a small compliance-minimizing cantilever example."""
    problem = make_cantilever_problem(cell_shape=(16, 4, 4))
    result = SIMPOptimizer(
        OptimizationOptions(
            volume_fraction=0.35,
            filter_radius=1.5,
            max_iterations=50,
            tolerance=0.015,
            move_limit=0.05,
            projection_beta_start=1.0,
            projection_beta_max=1.0,
        )
    ).solve(problem, progress_callback=report_progress)
    print(
        f"Finished after {result.iterations} iterations "
        f"({'converged' if result.converged else 'iteration limit'})."
    )
    print(f"Compliance: {result.compliance:.4g} N·mm")
    print(f"Design volume fraction: {result.volume_fraction:.1%}")
    print(f"Estimated mass: {result.mass_kg:.6f} kg")
    print(f"Maximum displacement: {result.maximum_displacement_mm:.4g} mm")
    print(f"Maximum effective von Mises stress: {result.maximum_von_mises_mpa:.4g} MPa")


if __name__ == "__main__":
    main()
