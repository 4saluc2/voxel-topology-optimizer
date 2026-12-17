"""Voxel-domain and boundary-condition types for the FEM solver."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from generative_design.solver.materials import Material


@dataclass(frozen=True)
class VoxelDomain:
    """Regular voxel grid, with active solid cells and optimizable cells."""

    solid_mask: np.ndarray
    spacing_mm: tuple[float, float, float]
    design_mask: np.ndarray | None = None
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        solid = np.asarray(self.solid_mask, dtype=bool).copy()
        if solid.ndim != 3 or any(size < 1 for size in solid.shape):
            raise ValueError("Voxel domain must be a non-empty 3D array.")
        if not solid.any():
            raise ValueError("Voxel domain must contain at least one solid cell.")

        spacing = tuple(float(value) for value in self.spacing_mm)
        if (
            len(spacing) != 3
            or not all(math.isfinite(value) and value > 0 for value in spacing)
        ):
            raise ValueError("Voxel spacing must contain three positive finite values.")
        origin = tuple(float(value) for value in self.origin_mm)
        if len(origin) != 3 or not all(math.isfinite(value) for value in origin):
            raise ValueError("Voxel origin must contain three finite values.")

        design = (
            solid.copy()
            if self.design_mask is None
            else np.asarray(self.design_mask, dtype=bool).copy()
        )
        if design.shape != solid.shape:
            raise ValueError("Design mask must have the same shape as the solid mask.")
        if np.any(design & ~solid):
            raise ValueError("Design cells must be contained in the solid domain.")
        if not design.any():
            raise ValueError("Voxel domain must contain at least one design cell.")

        solid.setflags(write=False)
        design.setflags(write=False)
        object.__setattr__(self, "solid_mask", solid)
        object.__setattr__(self, "design_mask", design)
        object.__setattr__(self, "spacing_mm", spacing)
        object.__setattr__(self, "origin_mm", origin)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the number of cells along the x, y, and z axes."""
        return self.solid_mask.shape


@dataclass(frozen=True)
class TopologyProblem:
    """One voxel domain, isotropic material, fixed degrees of freedom, and loads."""

    domain: VoxelDomain
    material: Material
    fixed_dofs: np.ndarray
    force_vector: np.ndarray
    load_case_names: tuple[str, ...] | None = None
    load_case_weights: np.ndarray | None = None
    extrusion_uniform_load_axes: tuple[int, ...] = ()
    extrusion_uniform_support_axes: tuple[int, ...] = ()
    extrusion_thickness_mm: tuple[float | None, float | None, float | None] = (
        None, None, None,
    )
    extrusion_geometry_reasons: tuple[str | None, str | None, str | None] = (
        None, None, None,
    )

    def __post_init__(self) -> None:
        node_count = int(np.prod(np.asarray(self.domain.shape) + 1))
        dof_count = node_count * 3
        raw_fixed = np.asarray(self.fixed_dofs).reshape(-1)
        if not np.issubdtype(raw_fixed.dtype, np.integer):
            try:
                numeric_fixed = raw_fixed.astype(np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("Fixed degrees of freedom must be integers.") from exc
            if not np.isfinite(numeric_fixed).all() or np.any(
                numeric_fixed != np.floor(numeric_fixed)
            ):
                raise ValueError("Fixed degrees of freedom must be integers.")
        fixed = raw_fixed.astype(np.int64, copy=True)
        force = np.asarray(self.force_vector, dtype=np.float64)
        if force.ndim == 1:
            force = force.reshape(1, -1)
        elif force.ndim != 2 or force.shape[0] == 0:
            raise ValueError("Force vectors must contain one or more load cases.")
        force = force.copy()
        if force.shape[1] != dof_count:
            raise ValueError(
                f"Each load case must contain {dof_count} force entries."
            )
        if not np.isfinite(force).all():
            raise ValueError("Force vector must contain only finite values.")
        if np.any(~np.any(force != 0, axis=1)):
            raise ValueError("Each load case must contain a non-zero force.")
        if fixed.size == 0:
            raise ValueError("At least one fixed degree of freedom is required.")
        if np.any(fixed < 0) or np.any(fixed >= dof_count):
            raise IndexError("A fixed degree of freedom is outside the voxel grid.")
        fixed = np.unique(fixed)
        free_mask = np.ones(dof_count, dtype=bool)
        free_mask[fixed] = False
        if np.any(~np.any(force[:, free_mask] != 0, axis=1)):
            raise ValueError("Each load case must load at least one free degree of freedom.")

        if self.load_case_names is None:
            names = tuple(f"Lastfall {index + 1}" for index in range(force.shape[0]))
        else:
            if (
                len(self.load_case_names) != force.shape[0]
                or any(
                    not isinstance(name, str) or not name.strip()
                    for name in self.load_case_names
                )
            ):
                raise ValueError("Load case names must match the load vectors.")
            names = tuple(name.strip() for name in self.load_case_names)
            if len(set(names)) != len(names):
                raise ValueError("Load case names must be unique.")
        if self.load_case_weights is None:
            weights = np.full(force.shape[0], 1.0 / force.shape[0])
        else:
            weights = np.asarray(
                self.load_case_weights, dtype=np.float64
            ).reshape(-1).copy()
            if (
                weights.size != force.shape[0]
                or not np.isfinite(weights).all()
                or np.any(weights <= 0)
            ):
                raise ValueError("Load case weights must be positive finite values.")
            weights /= weights.max()
            weights /= weights.sum()
        fixed.setflags(write=False)
        force.setflags(write=False)
        weights.setflags(write=False)
        uniform_axes = tuple(self.extrusion_uniform_load_axes)
        support_axes = tuple(self.extrusion_uniform_support_axes)
        if any(
            isinstance(axis, bool) or axis not in (0, 1, 2)
            for axis in (*uniform_axes, *support_axes)
        ):
            raise ValueError("Uniform extrusion load axes must be 0, 1, or 2.")
        geometry_reasons = tuple(self.extrusion_geometry_reasons)
        if len(geometry_reasons) != 3 or any(
            reason is not None and not isinstance(reason, str) for reason in geometry_reasons
        ):
            raise ValueError("Extrusion geometry reasons must contain three optional strings.")
        thickness = tuple(self.extrusion_thickness_mm)
        if len(thickness) != 3 or any(
            value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
            )
            for value in thickness
        ):
            raise ValueError("Extrusion thickness must contain three optional positive values.")
        object.__setattr__(self, "fixed_dofs", fixed)
        object.__setattr__(self, "force_vector", force)
        object.__setattr__(self, "load_case_names", names)
        object.__setattr__(self, "load_case_weights", weights)
        object.__setattr__(self, "extrusion_uniform_load_axes", uniform_axes)
        object.__setattr__(self, "extrusion_uniform_support_axes", support_axes)
        object.__setattr__(self, "extrusion_thickness_mm", thickness)
        object.__setattr__(self, "extrusion_geometry_reasons", geometry_reasons)


@dataclass(frozen=True)
class TOProblem(TopologyProblem):
    """Solver problem plus the target volume fraction used by predictors."""

    volume_fraction: float = 0.35

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.volume_fraction, bool):
            raise ValueError("Volume fraction must be between zero and one.")
        try:
            volume_fraction = float(self.volume_fraction)
        except (TypeError, ValueError) as exc:
            raise ValueError("Volume fraction must be between zero and one.") from exc
        if not math.isfinite(volume_fraction) or not 0 < volume_fraction < 1:
            raise ValueError("Volume fraction must be between zero and one.")
        object.__setattr__(self, "volume_fraction", volume_fraction)

    @property
    def voxel_grid(self) -> np.ndarray:
        """Return the solid-cell occupancy mask."""
        return self.domain.solid_mask

    @property
    def design_space_mask(self) -> np.ndarray:
        """Return the cells that may change density during optimization."""
        assert self.domain.design_mask is not None
        return self.domain.design_mask

    @property
    def preserve_mask(self) -> np.ndarray:
        """Return solid cells outside the design space, which stay fully solid."""
        preserve = self.domain.solid_mask & ~self.design_space_mask
        preserve.setflags(write=False)
        return preserve

    @property
    def supports(self) -> np.ndarray:
        """Return constrained global degrees of freedom."""
        return self.fixed_dofs

    @property
    def loads(self) -> np.ndarray:
        """Return the per-load-case global force vectors."""
        return self.force_vector


def node_numbering(cell_shape: tuple[int, int, int]) -> np.ndarray:
    """Return structured node IDs with shape ``(nx+1, ny+1, nz+1)``."""
    if len(cell_shape) != 3 or any(size < 1 for size in cell_shape):
        raise ValueError("Cell shape must contain three positive dimensions.")
    return np.arange(np.prod(np.asarray(cell_shape) + 1), dtype=np.int64).reshape(
        tuple(size + 1 for size in cell_shape)
    )


def node_dofs(
    node_ids: np.ndarray, axes: tuple[int, ...] = (0, 1, 2)
) -> np.ndarray:
    """Expand node IDs to the requested translational DOF indices."""
    if not axes or any(axis not in (0, 1, 2) for axis in axes):
        raise ValueError("DOF axes must be a non-empty subset of (0, 1, 2).")
    nodes = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    return (nodes[:, None] * 3 + np.asarray(axes, dtype=np.int64)).reshape(-1)
