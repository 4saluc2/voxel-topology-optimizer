"""Runtime configuration that must be applied before NumPy/SciPy imports."""

from __future__ import annotations

import os

import psutil


_THREAD_ENVIRONMENT_VARIABLES = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_numerical_threads() -> int:
    """Limit numerical libraries to the machine's physical core count."""
    logical_cores = psutil.cpu_count(logical=True) or 1
    physical_cores = psutil.cpu_count(logical=False) or max(1, logical_cores - 2)
    thread_count = max(1, min(physical_cores, logical_cores - 2 or 1))
    for variable in _THREAD_ENVIRONMENT_VARIABLES:
        os.environ[variable] = str(thread_count)
    return thread_count
