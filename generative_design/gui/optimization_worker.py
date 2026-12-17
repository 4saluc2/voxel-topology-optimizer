"""Background worker for mesh-based topology optimization."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QThread, Signal
import trimesh

from generative_design.core.pipeline import (
    MeshOptimizationResult,
    ResolutionStudyEntry,
    compare_resolutions,
    optimize_mesh_region,
)
from generative_design.core.study import Study
from generative_design.core.voxel_bridge import (
    MAX_VOXEL_CELLS,
    MeshBridgeError,
    voxel_field_to_mesh,
)
from generative_design.solver.materials import Material
from generative_design.solver.simp import (
    IterationProgress,
    OptimizationCancelledError,
    OptimizationOptions,
)


class ResolutionStudyWorker(QThread):
    """Run a voxel-resolution study away from the GUI thread."""

    progress = Signal(object)
    result_ready = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        study: Study,
        design_depth_mm: float,
        filter_radius_mm: float,
        material: Material,
        options: OptimizationOptions,
        max_voxel_cells: int,
        voxel_sizes_mm: tuple[float, ...] = (2.0, 1.5, 1.0),
    ) -> None:
        super().__init__()
        self._mesh = mesh
        self._study = study
        self._design_depth_mm = design_depth_mm
        self._filter_radius_mm = filter_radius_mm
        self._material = material
        self._options = options
        self._max_voxel_cells = max_voxel_cells
        self._voxel_sizes_mm = voxel_sizes_mm

    def run(self) -> None:
        try:
            results: tuple[ResolutionStudyEntry, ...] = compare_resolutions(
                self._mesh,
                self._study,
                self._design_depth_mm,
                self._material,
                self._options,
                filter_radius_mm=self._filter_radius_mm,
                max_voxel_cells=self._max_voxel_cells,
                voxel_sizes_mm=self._voxel_sizes_mm,
                progress_callback=self.progress.emit,
                cancel_check=self.isInterruptionRequested,
            )
        except OptimizationCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.result_ready.emit(results)


class StudyOptimizationWorker(QThread):
    """Run the voxel/SIMP/mesh-replacement pipeline outside the GUI thread."""

    progress = Signal(object)
    preview_ready = Signal(object)
    preview_failed = Signal(str)
    result_ready = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        study: Study,
        voxel_size_mm: float,
        design_depth_mm: float,
        material: Material,
        options: OptimizationOptions,
        max_voxel_cells: int = MAX_VOXEL_CELLS,
        smoothing_sigma_voxels: float = 0.0,
        coarse_to_fine: bool = False,
        coarse_to_fine_start: bool | None = None,
        coarse_scale: float = 0.5,
        refinement_iterations: int | None = None,
        minimum_component_voxels: int = 1,
        minimum_component_fraction: float | None = None,
        minimum_hole_voxels: int = 0,
        taubin_iterations: int = 0,
        match_geometry_volume: bool = False,
        geometry_volume_tolerance: float = 0.005,
        taubin_max_volume_loss: float = 0.02,
    ) -> None:
        super().__init__()
        self._mesh = mesh
        self._study = study
        self._voxel_size_mm = voxel_size_mm
        self._design_depth_mm = design_depth_mm
        self._material = material
        self._options = options
        self._max_voxel_cells = max_voxel_cells
        self._smoothing_sigma_voxels = smoothing_sigma_voxels
        self._coarse_to_fine = coarse_to_fine
        self._coarse_to_fine_start = coarse_to_fine_start
        self._coarse_scale = coarse_scale
        self._refinement_iterations = refinement_iterations
        self._minimum_component_voxels = minimum_component_voxels
        self._minimum_component_fraction = minimum_component_fraction
        self._minimum_hole_voxels = minimum_hole_voxels
        self._taubin_iterations = taubin_iterations
        self._taubin_max_volume_loss = taubin_max_volume_loss
        self._match_geometry_volume = match_geometry_volume
        self._geometry_volume_tolerance = geometry_volume_tolerance

    def run(self) -> None:
        """Compute the optimized replacement and emit a UI-safe result."""
        try:
            def report_progress(progress: IterationProgress) -> None:
                if (
                    progress.density_snapshot is not None
                    and progress.grid_spacing_mm is not None
                    and progress.grid_origin_mm is not None
                ):
                    density = progress.density_snapshot
                    if float(density.min()) < 0.5 < float(density.max()):
                        try:
                            preview = voxel_field_to_mesh(
                                density,
                                progress.grid_spacing_mm,
                                progress.grid_origin_mm,
                            )
                            try:
                                preview = trimesh.boolean.intersection(
                                    [preview, self._mesh], engine="manifold", check_volume=True
                                )
                            except (ValueError, RuntimeError) as exc:
                                raise MeshBridgeError(
                                    f"Prozessansicht konnte nicht auf das Original begrenzt werden: {exc}"
                                ) from exc
                            if not isinstance(preview, trimesh.Trimesh) or not len(preview.faces):
                                raise MeshBridgeError(
                                    "Die Prozessansicht schneidet die Originalgeometrie nicht."
                                )
                            preview.metadata["preview_phase"] = progress.phase or "SIMP"
                            preview.metadata["preview_iteration"] = progress.iteration
                        except MeshBridgeError as exc:
                            self.preview_failed.emit(str(exc))
                        else:
                            self.preview_ready.emit(preview)
                    progress = replace(progress, density_snapshot=None)
                self.progress.emit(progress)

            result: MeshOptimizationResult = optimize_mesh_region(
                self._mesh,
                self._study,
                self._voxel_size_mm,
                self._design_depth_mm,
                self._material,
                self._options,
                progress_callback=report_progress,
                cancel_check=self.isInterruptionRequested,
                max_voxel_cells=self._max_voxel_cells,
                smoothing_sigma_voxels=self._smoothing_sigma_voxels,
                coarse_to_fine=self._coarse_to_fine,
                coarse_to_fine_start=self._coarse_to_fine_start,
                coarse_scale=self._coarse_scale,
                refinement_iterations=self._refinement_iterations,
                minimum_component_voxels=self._minimum_component_voxels,
                minimum_component_fraction=self._minimum_component_fraction,
                minimum_hole_voxels=self._minimum_hole_voxels,
                taubin_iterations=self._taubin_iterations,
                taubin_max_volume_loss=self._taubin_max_volume_loss,
                match_geometry_volume=self._match_geometry_volume,
                geometry_volume_tolerance=self._geometry_volume_tolerance,
            )
        except OptimizationCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.result_ready.emit(result)
