"""Tests for optimization-pipeline execution choices."""

import numpy as np
import pytest
import trimesh

from generative_design.core.pipeline import (
    _density_mask_iou, _extrusion_surface_reason, _should_use_coarse_to_fine_start,
    build_topology_problem,
)
from generative_design.core.selection import selected_bore_diameters
from generative_design.core.study import Study
from generative_design.core.voxel_bridge import voxelize_mesh
from generative_design.solver import (
    SIMPOptimizer, OptimizationOptions, VoxelDomain, generic_material,
)


def test_geometry_uses_projected_density_shown_in_preview() -> None:
    from types import SimpleNamespace
    from generative_design.core.pipeline import _geometry_density

    projected = np.array([0.9])
    result = SimpleNamespace(density=projected, filtered_density=np.array([0.4]))
    assert _geometry_density(result) is projected


def test_worker_clips_and_labels_density_preview(monkeypatch) -> None:
    import generative_design.gui.optimization_worker as worker_module
    from generative_design.solver.simp import IterationProgress

    mesh = trimesh.creation.box(extents=(4, 4, 4))
    density = np.zeros((8, 8, 8))
    density[1:7, 1:7, 1:7] = 1.0
    step = IterationProgress(
        3, 10, 1.0, 0.4, 0.0, 0.0, 0.1, 1.0,
        phase="SIMP-Referenz", density_snapshot=density,
        grid_spacing_mm=(1, 1, 1), grid_origin_mm=(-4, -4, -4),
    )

    def run_pipeline(*args, progress_callback, **kwargs):
        progress_callback(step)
        return None

    monkeypatch.setattr(worker_module, "optimize_mesh_region", run_pipeline)
    worker = worker_module.StudyOptimizationWorker(
        mesh, Study(len(mesh.faces)), 1.0, 1.0, generic_material(), OptimizationOptions()
    )
    previews, failures, reports = [], [], []
    worker.preview_ready.connect(previews.append)
    worker.preview_failed.connect(failures.append)
    worker.progress.connect(reports.append)
    worker.run()
    assert not failures
    assert len(previews) == 1
    assert np.allclose(previews[0].bounds, mesh.bounds)
    assert previews[0].metadata["preview_phase"] == "SIMP-Referenz"
    assert previews[0].metadata["preview_iteration"] == 3
    assert reports[0].density_snapshot is None


def test_worker_forwards_taubin_volume_limit(monkeypatch) -> None:
    import generative_design.gui.optimization_worker as worker_module

    calls = []
    monkeypatch.setattr(
        worker_module, "optimize_mesh_region",
        lambda *args, **kwargs: calls.append(kwargs) or None,
    )
    mesh = trimesh.creation.box()
    worker = worker_module.StudyOptimizationWorker(
        mesh, Study(len(mesh.faces)), 1.0, 1.0, generic_material(), OptimizationOptions(),
        taubin_max_volume_loss=0.035,
    )
    worker.run()
    assert calls[0]["taubin_max_volume_loss"] == 0.035


def test_variant_selection_requires_volume_and_finite_compliance() -> None:
    from types import SimpleNamespace
    from generative_design.gui.main_window import _best_compliant_variant

    def variant(compliance, density_volume, geometry_volume):
        return SimpleNamespace(
            result=SimpleNamespace(compliance=compliance, volume_fraction=density_volume),
            mesh=SimpleNamespace(metadata={"design_volume_fraction": geometry_volume}),
        )

    variants = [variant(20, 0.4, 0.401), variant(10, 0.4, 0.399)]
    assert _best_compliant_variant(variants, 0.4, 0.005) == 1
    variants[1] = variant(10, 0.4, 0.42)
    assert _best_compliant_variant(variants, 0.4, 0.005) == 0
    variants[0] = variant(float("nan"), 0.4, 0.4)
    assert _best_compliant_variant(variants, 0.4, 0.005) is None


def test_gui_selects_final_variant_when_raw_reconstruction_is_missing(monkeypatch) -> None:
    from types import SimpleNamespace
    import generative_design.gui.main_window as gui

    def item(name, compliance):
        return SimpleNamespace(
            name=name,
            mesh=SimpleNamespace(metadata={"design_volume_fraction": 0.4, "design_volume_threshold": 0.5}),
            optimization=SimpleNamespace(
                compliance=compliance, volume_fraction=0.4, converged=False,
                density_diagnostics=None, iterations=10, free_dof_count=100,
                solver_name="test", solid_volume_mm3=1.0,
            ),
            solver_seconds=1.0, verification=None,
        )

    class Selector:
        def __init__(self):
            self.selected = None

        def addItem(self, *args):
            pass

        def setCurrentIndex(self, index):
            self.selected = index

    selector = Selector()
    warnings, messages = [], []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *args: messages.append(args))
    window = SimpleNamespace(
        document=SimpleNamespace(mesh=object()),
        _fields={"maximum_voxel_cells": SimpleNamespace(text=lambda: "1000")},
        _read_number=lambda key: {
            "voxel_size_mm": 1.0, "volume_percent": 40.0,
            "geometry_volume_tolerance": 0.5,
        }[key],
        _variants=[], _variant_selector=selector,
        _compare_button=SimpleNamespace(setEnabled=lambda value: None),
        _update_voxel_grid_summary=lambda: None, _display_mesh=lambda: None,
        _close_progress_dialog=lambda: None,
        statusBar=lambda: SimpleNamespace(showMessage=lambda message: None),
    )
    result = SimpleNamespace(
        voxel_domain=SimpleNamespace(shape=(10, 4, 4), spacing_mm=(1, 1, 1)),
        variants=(item("Coarse-to-Fine verfeinert", 20), item("SIMP-Referenz", 10)),
        solver_seconds=2.0, warnings=("Rohvorschlag fehlgeschlagen",),
    )
    gui.MainWindow._optimization_succeeded(window, result)
    assert selector.selected == 2
    assert "SIMP-Referenz" in window._variants[selector.selected - 1].name
    assert warnings and "Rohvorschlag fehlgeschlagen" in warnings[0][2]
    assert messages and "Ausgewählt" in messages[0][2]


def test_material_presets_display_actual_values_and_preserve_custom_values() -> None:
    from types import SimpleNamespace
    from generative_design.gui.main_window import MainWindow

    class Field:
        def __init__(self, value):
            self.value = value
            self.enabled = False

        def text(self):
            return self.value

        def setText(self, value):
            self.value = value

        def setEnabled(self, value):
            self.enabled = value

    selector = SimpleNamespace(value="custom")
    selector.currentData = lambda: selector.value
    fields = {
        key: Field(value) for key, value in zip(
            ("custom_young", "custom_poisson", "custom_density", "custom_yield"),
            ("1800", "0.3", "1000", "40"),
        )
    }
    window = SimpleNamespace(_fields=fields, _material_selector=selector)
    MainWindow._update_material_controls(window)
    selector.value = "pla"
    MainWindow._update_material_controls(window)
    assert [field.text() for field in fields.values()] == ["3500", "0.36", "1240", "50"]
    assert not fields["custom_young"].enabled
    selector.value = "custom"
    MainWindow._update_material_controls(window)
    assert [field.text() for field in fields.values()] == ["1800", "0.3", "1000", "40"]
    assert fields["custom_young"].enabled


def test_coarse_to_fine_auto_threshold_and_explicit_override() -> None:
    assert not _should_use_coarse_to_fine_start(49_999, None)
    assert _should_use_coarse_to_fine_start(50_000, None)
    assert not _should_use_coarse_to_fine_start(80_000, False)
    assert _should_use_coarse_to_fine_start(1, True)


def test_density_iou_resamples_cell_centers_in_world_coordinates() -> None:
    coarse = VoxelDomain(np.ones((2, 1, 1), dtype=bool), (2, 2, 2))
    fine = VoxelDomain(np.ones((4, 2, 2), dtype=bool), (1, 1, 1))
    coarse_mask = np.zeros(coarse.shape, dtype=bool)
    coarse_mask[0] = True
    fine_mask = np.zeros(fine.shape, dtype=bool)
    fine_mask[:2] = True
    assert _density_mask_iou(coarse_mask, coarse, fine_mask, fine) == 1
    fine_mask[0] = False
    assert _density_mask_iou(coarse_mask, coarse, fine_mask, fine) == 0.5


def test_selected_bore_diameter_rejects_outer_cylinders_and_flat_faces() -> None:
    ring = trimesh.creation.annulus(r_min=3, r_max=4, height=12, sections=64)
    diameters = selected_bore_diameters(ring, [range(len(ring.faces))])
    assert diameters == pytest.approx((6.0,), rel=0.01)

    cylinder = trimesh.creation.cylinder(radius=4, height=12, sections=64)
    assert selected_bore_diameters(cylinder, [range(len(cylinder.faces))]) == ()
    box = trimesh.creation.box(extents=(10, 10, 10))
    assert selected_bore_diameters(box, [range(len(box.faces))]) == ()


def test_selected_bore_rejects_incomplete_or_invalid_faces() -> None:
    ring = trimesh.creation.annulus(r_min=3, r_max=4, height=12, sections=64)
    centers = ring.triangles_center
    small_patch = np.flatnonzero((centers[:, 0] > 0) & (centers[:, 1] > 0))
    assert selected_bore_diameters(ring, [small_patch]) == ()
    with pytest.raises(IndexError):
        selected_bore_diameters(ring, [{len(ring.faces)}])


def test_gui_warns_only_for_underresolved_detected_bores(monkeypatch) -> None:
    from types import SimpleNamespace
    from generative_design.gui.main_window import MainWindow, QMessageBox

    ring = trimesh.creation.annulus(r_min=3, r_max=4, height=12, sections=64)
    window = SimpleNamespace(
        study=SimpleNamespace(
            conditions=[SimpleNamespace(faces=frozenset(range(len(ring.faces))))]
        )
    )
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    MainWindow._warn_bore_resolution(window, ring, 2.0)
    assert len(warnings) == 1
    assert "3.0 Voxel" in warnings[0][2]
    MainWindow._warn_bore_resolution(window, ring, 1.0)
    assert len(warnings) == 1


def test_memory_preflight_accounts_for_direct_solver_with_inactive_nodes(monkeypatch) -> None:
    from types import SimpleNamespace
    import generative_design.gui.main_window as gui

    estimates = []

    def estimate(shape, voxel_size, *, solver):
        estimates.append(solver)
        return SimpleNamespace(voxel_count=100, exceeds_budget=False)

    monkeypatch.setattr(gui, "estimate_grid_shape", lambda *args: (10, 10, 10))
    monkeypatch.setattr(gui, "estimate_solver_memory", estimate)
    mesh = SimpleNamespace(extents=(10, 10, 10))
    assert gui.MainWindow._confirm_memory_preflight(None, mesh, (1.0,), 1000, 100)
    assert gui.MainWindow._confirm_memory_preflight(None, mesh, (1.0,), 1000, 0)
    assert estimates == ["direct", "amg"]


def test_memory_preflight_warns_for_measured_direct_cantilever(monkeypatch) -> None:
    from types import SimpleNamespace
    import generative_design.gui.main_window as gui
    import generative_design.solver.resources as resources

    warnings = []
    monkeypatch.setattr(gui, "estimate_grid_shape", lambda *args: (100, 50, 20))
    monkeypatch.setattr(
        resources.psutil, "virtual_memory",
        lambda: SimpleNamespace(available=int(12.5 * 1024**3)),
    )
    monkeypatch.setattr(
        gui.QMessageBox, "warning",
        lambda *args: warnings.append(args) or gui.QMessageBox.StandardButton.No,
    )
    mesh = SimpleNamespace(extents=(500, 250, 100))

    assert not gui.MainWindow._confirm_memory_preflight(None, mesh, (5.0,), 100_000, 500_000)
    assert "9.7 GiB" in warnings[0][2]
    assert gui.MainWindow._confirm_memory_preflight(None, mesh, (5.0,), 100_000, 0)
    assert len(warnings) == 1


def test_loading_older_project_resets_new_opt_in_settings() -> None:
    from types import SimpleNamespace
    from generative_design.gui.main_window import MainWindow

    class CheckBox:
        def __init__(self) -> None:
            self.checked = True

        def setChecked(self, value: bool) -> None:
            self.checked = value

    class Field:
        def __init__(self) -> None:
            self.value = "2"

        def setText(self, value: str) -> None:
            self.value = value

    window = SimpleNamespace(
        _interaction_mode=None, _voxel_limit_preset=None,
        _extrusion_constraint=None, _material_selector=None,
        _extrusion_2d_checkbox=CheckBox(), _match_geometry_volume=CheckBox(),
        _resolution_include_fine=CheckBox(),
        _fields={
            "geometry_volume_tolerance": Field(), "minimum_component_percent": Field(),
            "taubin_max_volume_loss_percent": Field(),
        },
        _update_coarse_to_fine_controls=lambda: None,
        _update_material_controls=lambda: None,
    )
    MainWindow._apply_project_settings(window, {})
    assert not window._extrusion_2d_checkbox.checked
    assert not window._match_geometry_volume.checked
    assert not window._resolution_include_fine.checked
    assert window._fields["geometry_volume_tolerance"].value == "0.5"
    assert window._fields["minimum_component_percent"].value == "0.05"
    assert window._fields["taubin_max_volume_loss_percent"].value == "2"
    MainWindow._apply_project_settings(
        window, {"fields": {"taubin_max_volume_loss_percent": "3.5"}}
    )
    assert window._fields["taubin_max_volume_loss_percent"].value == "3.5"
    MainWindow._apply_project_settings(window, {})
    assert window._fields["taubin_max_volume_loss_percent"].value == "2"


def test_voxel_preset_is_custom_when_ram_capped_or_loaded_limit_differs(monkeypatch) -> None:
    from types import SimpleNamespace
    import generative_design.gui.main_window as gui

    class Preset:
        def __init__(self):
            self.index = 3

        def currentData(self):
            return 500_000 if self.index == 3 else None

        def findData(self, value):
            return 3 if value == 500_000 else 0

        def setCurrentIndex(self, value):
            self.index = value

        def setToolTip(self, value):
            pass

    class Field:
        def __init__(self, value=""):
            self.value = value

        def text(self):
            return self.value

        def setText(self, value):
            self.value = value

    preset, field = Preset(), Field()
    window = SimpleNamespace(
        _voxel_limit_preset=preset, _fields={"maximum_voxel_cells": field},
        _tip=lambda *args: " ".join(args),
    )
    monkeypatch.setattr(gui, "maximum_safe_voxel_cells", lambda: 333_565)
    gui.MainWindow._apply_voxel_limit_preset(window)
    assert preset.index == 0
    assert field.text() == "333565"

    window._interaction_mode = window._extrusion_constraint = window._material_selector = None
    window._fields.update(
        geometry_volume_tolerance=Field(), minimum_component_percent=Field(),
        taubin_max_volume_loss_percent=Field(),
    )
    window._extrusion_2d_checkbox = SimpleNamespace(setChecked=lambda value: None)
    window._match_geometry_volume = SimpleNamespace(setChecked=lambda value: None)
    window._resolution_include_fine = SimpleNamespace(setChecked=lambda value: None)
    window._update_coarse_to_fine_controls = lambda: None
    window._update_material_controls = lambda: None
    gui.MainWindow._apply_project_settings(window, {
        "combos": {"voxel_limit_preset": 500_000},
        "fields": {"maximum_voxel_cells": "333565"},
    })
    assert preset.index == 0
    assert field.text() == "333565"


def test_experiment_index_ignores_non_run_metrics(tmp_path, monkeypatch) -> None:
    import json
    from examples import run_study_experiment

    run = tmp_path / "study" / "pitch_1mm"
    other = tmp_path / "study" / "reconstruction"
    run.mkdir(parents=True)
    other.mkdir()
    (run / "summary.json").write_text(json.dumps({
        "iterations": 1, "max_iterations": 2, "converged": False,
        "compliance_final": 3.0, "tail20_compliance_spread_percent": 0.0,
        "total_seconds": 1.0, "gray_fraction_projected_0.1_0.9": 0.5,
    }))
    (other / "summary.json").write_text('{"geometry": 1}')
    monkeypatch.setattr(run_study_experiment, "RESULTS_ROOT", tmp_path)
    run_study_experiment.rebuild_index()
    index = (tmp_path / "INDEX.md").read_text(encoding="utf-8")
    assert "pitch_1mm" in index
    assert "reconstruction" not in index


def test_prismatic_surface_load_uses_2d_but_partial_face_falls_back() -> None:
    mesh = trimesh.creation.box(extents=(10, 2, 4))
    support = set(map(int, np.flatnonzero(mesh.face_normals[:, 0] < -0.9)))
    loaded = set(map(int, np.flatnonzero(mesh.face_normals[:, 0] > 0.9)))
    domain = voxelize_mesh(mesh, 1.0, max_cells=10_000)
    options = OptimizationOptions(
        extrusion_axis=1, extrusion_2d=True, max_iterations=2, volume_fraction=0.5
    )
    results = []
    for selected in (loaded, {min(loaded)}):
        study = Study(len(mesh.faces))
        study.add_design_space(set(range(len(mesh.faces))))
        study.add_fixed_constraint(support)
        study.add_force(selected, 100, (1, 0, 0))
        problem = build_topology_problem(
            mesh, study, domain, generic_material(), 10.0, extrusion_axis=1
        )
        results.append(SIMPOptimizer(options).solve(problem))
    assert results[0].solver_name.startswith("2D plane stress")
    assert "projiziert" in results[0].solver_name
    assert "2D nicht geeignet" in results[1].solver_name
    assert "nicht durchgehend" in results[1].solver_name

    wedge = mesh.copy()
    wedge.vertices[wedge.vertices[:, 1] > 0, 0] += 1
    assert "kein prismatischer" in _extrusion_surface_reason(wedge, study, 1)
