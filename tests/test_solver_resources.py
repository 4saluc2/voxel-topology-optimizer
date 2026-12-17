"""Tests for voxel-FEM resource estimates and numerical thread setup."""

import os

from generative_design.runtime import (
    _THREAD_ENVIRONMENT_VARIABLES,
    configure_numerical_threads,
)
from generative_design.solver.resources import (
    estimate_grid_shape,
    estimate_solver_memory,
    maximum_safe_voxel_cells,
)


def test_grid_shape_matches_voxelizer_padding() -> None:
    assert estimate_grid_shape((10.1, 4.0, 2.0), 2.0) == (8, 4, 3)


def test_memory_estimate_warns_and_recommends_coarser_voxels() -> None:
    estimate = estimate_solver_memory(
        (100, 100, 100),
        1.0,
        available_bytes=1024**3,
    )

    assert estimate.exceeds_budget
    assert estimate.estimated_peak_bytes > estimate.budget_bytes
    assert estimate.recommended_voxel_size_mm > 1.0
    assert maximum_safe_voxel_cells(1024**3) < 100_000


def test_small_memory_estimate_stays_within_budget() -> None:
    estimate = estimate_solver_memory(
        (10, 10, 10),
        1.0,
        available_bytes=8 * 1024**3,
    )

    assert not estimate.exceeds_budget


def test_direct_solver_estimate_accounts_for_factorization_memory() -> None:
    amg = estimate_solver_memory(
        (100, 30, 10),
        1.0,
        solver="amg",
        available_bytes=8 * 1024**3,
    )
    direct = estimate_solver_memory(
        (100, 30, 10),
        1.0,
        solver="direct",
        available_bytes=8 * 1024**3,
    )

    assert direct.estimated_peak_bytes > amg.estimated_peak_bytes
    assert direct.recommended_voxel_size_mm >= amg.recommended_voxel_size_mm


def test_direct_estimate_warns_for_measured_cantilever_peak() -> None:
    estimate = estimate_solver_memory(
        (100, 50, 20),
        5.0,
        solver="direct",
        available_bytes=int(12.5 * 1024**3),
    )

    assert estimate.estimated_peak_bytes > 8.4562 * 1024**3
    assert estimate.exceeds_budget


def test_direct_estimate_covers_measured_cubic_grid_peak() -> None:
    estimate = estimate_solver_memory(
        (40, 40, 40),
        5.0,
        solver="direct",
        available_bytes=8 * 1024**3,
    )

    assert estimate.estimated_peak_bytes > 5.5273 * 1024**3
    assert estimate.exceeds_budget


def test_thread_configuration_uses_physical_core_limit(monkeypatch) -> None:
    monkeypatch.setattr(
        "generative_design.runtime.psutil.cpu_count",
        lambda logical: 16 if logical else 8,
    )

    thread_count = configure_numerical_threads()

    assert thread_count == 8
    assert all(
        os.environ[name] == "8"
        for name in _THREAD_ENVIRONMENT_VARIABLES
    )
