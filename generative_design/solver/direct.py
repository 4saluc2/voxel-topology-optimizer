"""Direct sparse solve with a PARDISO factorization that is reused across iterations.

SIMP changes only the values of the stiffness matrix; its sparsity pattern is
fixed. The symbolic analysis (reordering, elimination tree) therefore has to be
done once, and each iteration only needs the numeric factorization and the
triangular solves. ``pypardiso.spsolve`` redoes the analysis for every new
matrix, so this module drives the MKL phases (11, 22, 33) directly.

For a symmetric positive-definite matrix only the upper triangle is handed to
MKL (matrix type 2, Cholesky), which roughly halves memory and factorization
time. A general (type 11, LU) mode is kept as a fallback.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix


class PardisoUnavailableError(RuntimeError):
    """Raised when PARDISO cannot be used for the given matrix."""


class ReusablePardiso:
    """PARDISO solver caching its symbolic analysis for a fixed sparsity pattern."""

    def __init__(self, symmetric: bool = False) -> None:
        self._allocated = False
        try:
            from pypardiso import PyPardisoSolver
            from pypardiso.pardiso_wrapper import PyPardisoError
            self._solver = PyPardisoSolver(mtype=2 if symmetric else 11)
        except (ImportError, OSError) as exc:  # depends on the environment
            raise PardisoUnavailableError(f"PARDISO could not be loaded: {exc}") from exc
        self._pardiso_error = PyPardisoError
        self.symmetric = symmetric
        self._indptr: np.ndarray | None = None
        self._indices: np.ndarray | None = None
        self._positions: np.ndarray | None = None
        self._matrix: csr_matrix | None = None
        self._dummy_rhs: np.ndarray | None = None
        self.analysis_count = 0
        self.factorization_count = 0

    @property
    def name(self) -> str:
        kind = "SPD" if self.symmetric else "LU"
        return f"PARDISO (MKL, {kind}, Analyse wiederverwendet)"

    def solve(self, matrix: csc_matrix, rhs: np.ndarray) -> np.ndarray:
        """Solve ``matrix @ x = rhs`` for a symmetric ``matrix`` (one or more columns)."""
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("The system matrix must be square.")
        if not isinstance(matrix, csc_matrix) or matrix.dtype != np.float64:
            raise TypeError("The system matrix must be a float64 CSC matrix.")
        if matrix.shape[0] == 0 or np.any(np.diff(matrix.indptr) == 0):
            raise ValueError("The system matrix must not have empty columns.")
        if matrix.shape[0] >= np.iinfo(np.int32).max or matrix.nnz >= np.iinfo(np.int32).max:
            raise ValueError("The system matrix exceeds PARDISO's 32-bit index limit.")
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        if not matrix.has_sorted_indices:
            matrix.sort_indices()
        if self.symmetric:
            difference = matrix - matrix.T
            if difference.nnz and np.max(np.abs(difference.data)) > (
                1e-12 * max(1.0, np.max(np.abs(matrix.data)))
            ):
                raise ValueError("SPD PARDISO requires a symmetric matrix.")
        right_hand_side = np.asfortranarray(rhs, dtype=np.float64)
        if right_hand_side.ndim == 1:
            right_hand_side = right_hand_side[:, None]
        if (
            right_hand_side.ndim != 2
            or right_hand_side.shape[0] != matrix.shape[0]
            or right_hand_side.shape[1] == 0
            or not np.isfinite(right_hand_side).all()
            or not np.isfinite(matrix.data).all()
        ):
            raise ValueError("Matrix and right-hand sides must have valid dimensions and finite values.")
        if not self._same_pattern(matrix):
            self._analyze(matrix)
        assert self._matrix is not None and self._dummy_rhs is not None
        data = matrix.data if self._positions is None else matrix.data[self._positions]
        self._matrix.data[:] = data

        try:
            self._solver.set_phase(22)
            self._solver._call_pardiso(self._matrix, self._dummy_rhs)
            self.factorization_count += 1
            self._solver.set_iparm(12, 0 if self.symmetric else 1)
            self._solver.set_phase(33)
            solution = self._solver._call_pardiso(self._matrix, right_hand_side)
        except self._pardiso_error as exc:
            raise PardisoUnavailableError(f"PARDISO factorization or solve failed: {exc}") from exc
        if not np.isfinite(solution).all():
            raise PardisoUnavailableError("PARDISO returned non-finite values.")
        return solution

    def close(self) -> None:
        """Release the factorization held inside MKL."""
        if self._allocated:
            try:
                self._solver.free_memory(everything=True)
            except self._pardiso_error as exc:
                raise PardisoUnavailableError(f"Could not release PARDISO memory: {exc}") from exc
            self._allocated = False
        self._indptr = self._indices = self._positions = self._matrix = None

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        try:
            self.close()
        except (PardisoUnavailableError, OSError) as exc:
            warnings.warn(f"Could not release PARDISO memory: {exc}", ResourceWarning)

    def _same_pattern(self, matrix: csc_matrix) -> bool:
        return (
            self._indptr is not None
            and self._indices is not None
            and matrix.indptr.shape == self._indptr.shape
            and matrix.indices.shape == self._indices.shape
            and np.array_equal(matrix.indptr, self._indptr)
            and np.array_equal(matrix.indices, self._indices)
        )

    def _analyze(self, matrix: csc_matrix) -> None:
        """Build the CSR structure MKL sees and run the symbolic analysis once."""
        if self._allocated:
            self.close()
        size = matrix.shape[0]
        indptr = matrix.indptr.astype(np.int32)
        indices = matrix.indices.astype(np.int32)
        # A symmetric matrix stored as CSC is the same matrix read as CSR.
        if self.symmetric:
            rows = np.repeat(np.arange(size, dtype=np.int32), np.diff(indptr))
            keep = indices >= rows
            positions = np.flatnonzero(keep)
            counts = np.bincount(rows[keep], minlength=size)
            upper_indptr = np.zeros(size + 1, dtype=np.int32)
            np.cumsum(counts, out=upper_indptr[1:])
            upper_indices = indices[keep]
            if (
                np.any(np.diff(upper_indptr) == 0)
                or upper_indices.size < size
                or not np.array_equal(
                    upper_indices[upper_indptr[:-1]],
                    np.arange(size, dtype=np.int32),
                )
            ):
                raise PardisoUnavailableError(
                    "Every row needs a stored diagonal entry for the SPD mode."
                )
        else:
            positions = None
            upper_indptr, upper_indices = indptr, indices
        self._positions = positions
        self._matrix = csr_matrix(
            (
                (matrix.data if positions is None else matrix.data[positions]).copy(),
                upper_indices,
                upper_indptr,
            ),
            shape=matrix.shape,
        )
        self._indptr = matrix.indptr.copy()
        self._indices = matrix.indices.copy()
        self._dummy_rhs = np.zeros((size, 1), dtype=np.float64, order="F")
        # CSC interpreted as CSR is the transpose; request a transposed solve
        # for the general (potentially non-symmetric) LU case.
        self._solver.set_iparm(12, 0 if self.symmetric else 1)
        self._solver.set_phase(11)
        self._allocated = True
        try:
            self._solver._call_pardiso(self._matrix, self._dummy_rhs)
        except self._pardiso_error as exc:
            self.close()
            raise PardisoUnavailableError(f"PARDISO symbolic analysis failed: {exc}") from exc
        self.analysis_count += 1
