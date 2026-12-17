"""Benchmark one SIMP iteration across representative voxel-grid sizes."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import TextIO

import psutil

from generative_design.solver.cantilever import make_cantilever_problem
from generative_design.solver.materials import generic_material
from generative_design.solver.resources import estimate_solver_memory
from generative_design.solver.simp import OptimizationOptions, SIMPOptimizer


@dataclass(frozen=True)
class BenchmarkCase:
    voxel_count: int
    shape: tuple[int, int, int]


CASES = (
    BenchmarkCase(30_000, (100, 30, 10)),
    BenchmarkCase(100_000, (100, 50, 20)),
    BenchmarkCase(300_000, (150, 50, 40)),
    BenchmarkCase(500_000, (200, 50, 50)),
)
SOLVERS = ("direct", "amg")
CSV_FIELDS = (
    "voxel_count",
    "grid",
    "solver",
    "status",
    "free_dofs",
    "iterations",
    "seconds_per_iteration",
    "peak_rss_gib",
    "linear_solver_iterations",
    "compliance",
    "volume_fraction",
    "details",
)


def _estimated_free_dofs(shape: tuple[int, int, int]) -> int:
    node_shape = tuple(size + 1 for size in shape)
    node_count = math.prod(node_shape)
    fixed_face_nodes = math.prod((1, node_shape[1], node_shape[2]))
    return 3 * (node_count - fixed_face_nodes)


def _sample_peak_rss(stop: threading.Event, peak: list[int]) -> None:
    process = psutil.Process()
    while not stop.wait(0.05):
        peak[0] = max(peak[0], process.memory_info().rss)


def _run_case(
    case: BenchmarkCase,
    solver: str,
    *,
    iterations: int,
    direct_max_dofs: int,
    force_memory: bool,
) -> dict[str, object]:
    estimated_free_dofs = _estimated_free_dofs(case.shape)
    estimate = estimate_solver_memory(case.shape, 1.0, solver=solver)
    row: dict[str, object] = {
        "voxel_count": case.voxel_count,
        "grid": "x".join(map(str, case.shape)),
        "solver": solver,
        "status": "skipped",
        "free_dofs": estimated_free_dofs,
        "iterations": 0,
        "seconds_per_iteration": "",
        "peak_rss_gib": "",
        "linear_solver_iterations": "",
        "compliance": "",
        "volume_fraction": "",
        "details": "",
    }
    if estimate.exceeds_budget and not force_memory:
        row["details"] = (
            f"memory estimate {estimate.estimated_peak_bytes / 1024**3:.2f} GiB "
            f"exceeds budget {estimate.budget_bytes / 1024**3:.2f} GiB"
        )
        return row
    if solver == "direct" and estimated_free_dofs > direct_max_dofs:
        row["details"] = (
            f"direct run skipped above --direct-max-dofs={direct_max_dofs:,}"
        )
        return row

    problem = make_cantilever_problem(
        case.shape,
        material=generic_material(),
    )
    options = OptimizationOptions(
        volume_fraction=0.35,
        max_iterations=iterations,
        filter_radius=2.0,
        direct_solver_dof_limit=direct_max_dofs if solver == "direct" else 0,
        linear_solver="auto" if solver == "direct" else "amg",
        linear_solver_warm_start=True,
    )
    stop = threading.Event()
    peak = [psutil.Process().memory_info().rss]
    monitor = threading.Thread(
        target=_sample_peak_rss,
        args=(stop, peak),
        daemon=True,
    )
    monitor.start()
    started = time.perf_counter()
    try:
        result = SIMPOptimizer(options).solve(problem)
    finally:
        stop.set()
        monitor.join()
        peak[0] = max(peak[0], psutil.Process().memory_info().rss)
    elapsed = time.perf_counter() - started
    row.update(
        status="completed",
        free_dofs=result.free_dof_count,
        iterations=result.iterations,
        seconds_per_iteration=f"{elapsed / max(1, result.iterations):.6f}",
        peak_rss_gib=f"{peak[0] / 1024**3:.4f}",
        linear_solver_iterations=result.linear_solver_iterations,
        compliance=f"{result.compliance:.9g}",
        volume_fraction=f"{result.volume_fraction:.6f}",
        details=f"{result.solver_name}; total={elapsed:.6f}s",
    )
    return row


def run_benchmark(
    *,
    iterations: int = 1,
    solvers: tuple[str, ...] = SOLVERS,
    direct_max_dofs: int = 120_000,
    force_memory: bool = False,
) -> list[dict[str, object]]:
    """Run the selected cases; risky direct or over-budget cases are skipped."""
    if iterations < 1:
        raise ValueError("Iterations must be at least one.")
    if direct_max_dofs < 0:
        raise ValueError("Direct DOF limit must not be negative.")
    if not solvers or any(solver not in SOLVERS for solver in solvers):
        raise ValueError("Select one or both supported solvers: direct, amg.")
    rows = []
    for case in CASES:
        for solver in solvers:
            command = [
                sys.executable,
                "-m",
                "examples.benchmark_solver_performance",
                "--_case",
                str(case.voxel_count),
                "--_solver",
                solver,
                "--iterations",
                str(iterations),
                "--direct-max-dofs",
                str(direct_max_dofs),
            ]
            if force_memory:
                command.append("--force-memory")
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                check=True,
                text=True,
            )
            if completed.stderr:
                sys.stderr.write(completed.stderr)
            rows.append(json.loads(completed.stdout))
    return rows


def write_csv(rows: list[dict[str, object]], output: TextIO = sys.stdout) -> None:
    """Write all benchmark records as CSV."""
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument(
        "--solvers",
        choices=("all", "direct", "amg"),
        default="all",
    )
    parser.add_argument(
        "--direct-max-dofs",
        type=int,
        default=120_000,
        help="Skip sparse-direct runs above this DOF count (default: 120000).",
    )
    parser.add_argument(
        "--force-memory",
        action="store_true",
        help="Run cases above the estimated RAM budget; use only with ample RAM.",
    )
    parser.add_argument(
        "--_case",
        type=int,
        choices=[case.voxel_count for case in CASES],
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--_solver", choices=SOLVERS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._case is not None:
        if args._solver is None:
            parser.error("--_solver is required with --_case")
        case = next(case for case in CASES if case.voxel_count == args._case)
        row = _run_case(
            case,
            args._solver,
            iterations=args.iterations,
            direct_max_dofs=args.direct_max_dofs,
            force_memory=args.force_memory,
        )
        print(json.dumps(row))
        return
    solvers = SOLVERS if args.solvers == "all" else (args.solvers,)
    write_csv(
        run_benchmark(
            iterations=args.iterations,
            solvers=solvers,
            direct_max_dofs=args.direct_max_dofs,
            force_memory=args.force_memory,
        )
    )


if __name__ == "__main__":
    main()
