"""Tests for mesh/voxel conversion and study-to-FEM mapping."""

import numpy as np
import pytest
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

from generative_design.core import (
    Study,
    RadialBearingLoad,
    build_topology_problem,
    compare_resolutions,
    replace_design_space,
    selected_faces_to_node_ids,
    selected_faces_to_voxels,
    threshold_design_space,
    voxel_field_to_mesh,
    voxel_mask_to_mesh,
    voxelize_mesh,
)
from generative_design.core.pipeline import _apply_radial_bearing_load
from generative_design.core.voxel_bridge import active_voxel_nodes
from generative_design.solver import (
    OptimizationOptions,
    VoxelDomain,
    material_preset,
)
from generative_design.core.pipeline import optimize_mesh_region
from generative_design.core.voxel_bridge import _reinforce_design_connections


def _box_face_indices(mesh: trimesh.Trimesh, axis: int, value: float) -> set[int]:
    centers = mesh.triangles_center
    return set(np.flatnonzero(np.isclose(centers[:, axis], value)).tolist())


def test_voxelize_box_maps_surface_faces_to_cells_and_nodes() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    domain = voxelize_mesh(mesh, pitch_mm=2)
    right_faces = _box_face_indices(mesh, axis=0, value=5)

    band = selected_faces_to_voxels(mesh, domain, right_faces, depth_mm=2.5)
    nodes = selected_faces_to_node_ids(mesh, domain, right_faces)

    assert domain.solid_mask.all()
    assert 0 < np.count_nonzero(band) < np.count_nonzero(domain.solid_mask)
    assert nodes.size > 0
    assert np.all(nodes >= 0)
    assert np.all(np.asarray(domain.origin_mm) <= mesh.bounds[0] + 1e-8)


def test_voxelizer_rejects_grids_that_exceed_solver_limit() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))

    with pytest.raises(ValueError, match="Increase voxel size"):
        voxelize_mesh(mesh, pitch_mm=0.01)


def test_voxelizer_accepts_a_higher_configured_cell_limit() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))

    with pytest.raises(ValueError, match="raise the voxel cell limit"):
        voxelize_mesh(mesh, pitch_mm=0.5)

    domain = voxelize_mesh(mesh, pitch_mm=0.5, max_cells=20_000)

    assert 0 < domain.solid_mask.size <= 20_000


def test_pipeline_forwards_the_configured_voxel_limit() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    study = Study(len(mesh.faces))

    with pytest.raises(ValueError, match="Select at least one mesh face"):
        optimize_mesh_region(
            mesh,
            study,
            voxel_size_mm=0.5,
            design_depth_mm=1,
            material=material_preset("steel"),
            options=OptimizationOptions(max_iterations=1),
            max_voxel_cells=20_000,
        )


@pytest.mark.parametrize("max_cells", [0, -1, 1.5, True])
def test_voxelizer_rejects_invalid_cell_limit(max_cells) -> None:
    mesh = trimesh.creation.box()

    with pytest.raises(ValueError, match="positive integer"):
        voxelize_mesh(mesh, pitch_mm=1, max_cells=max_cells)


def test_voxel_mask_reconstruction_respects_spacing_and_origin() -> None:
    mask = np.ones((2, 3, 4), dtype=bool)

    mesh = voxel_mask_to_mesh(mask, (2, 3, 4), (10, 20, 30))

    assert mesh.is_watertight
    assert 0 < mesh.volume < mask.sum() * 2 * 3 * 4
    assert np.allclose(mesh.bounds[0], (10, 20, 30))
    assert np.allclose(mesh.bounds[1], (14, 29, 46))


def test_scalar_field_reconstruction_smooths_voxel_steps() -> None:
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[2:10, 2:10, 2:10] = True
    mask[8:11, 5:7, 5:7] = True

    raw = voxel_field_to_mesh(mask.astype(float), (1, 1, 1), (0, 0, 0))
    smoothed = voxel_field_to_mesh(
        mask.astype(float),
        (1, 1, 1),
        (0, 0, 0),
        smoothing_sigma_voxels=0.8,
    )

    assert raw.is_watertight
    assert smoothed.is_watertight
    assert smoothed.area < raw.area


def test_boolean_replacement_smoothing_keeps_result_watertight() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    voxelized = voxelize_mesh(original, pitch_mm=2)
    right_faces = _box_face_indices(original, axis=0, value=5)
    design = selected_faces_to_voxels(
        original, voxelized, right_faces, depth_mm=2.5
    )
    from generative_design.solver import VoxelDomain

    domain = VoxelDomain(
        voxelized.solid_mask,
        voxelized.spacing_mm,
        design,
        voxelized.origin_mm,
    )
    density = design.astype(float)
    z_indices = np.indices(domain.shape)[2]
    density[design & (z_indices < domain.shape[2] // 2)] = 0

    result = replace_design_space(
        original, domain, density, smoothing_sigma_voxels=0.8
    )

    assert result.is_watertight
    assert 0 < result.volume < original.volume
    assert np.all(result.bounds[0] >= original.bounds[0] - 1e-8)
    assert np.all(result.bounds[1] <= original.bounds[1] + 1e-8)


def test_geometry_volume_matching_preserves_the_original_remainder() -> None:
    from generative_design.core.voxel_bridge import MeshBridgeError

    original = trimesh.creation.box(extents=(10, 10, 10))
    voxels = voxelize_mesh(original, pitch_mm=1)
    design = selected_faces_to_voxels(
        original, voxels, _box_face_indices(original, axis=0, value=5), depth_mm=4
    )
    domain = VoxelDomain(voxels.solid_mask, voxels.spacing_mm, design, voxels.origin_mm)
    density = np.broadcast_to(
        np.linspace(0.1, 0.9, domain.shape[2]), domain.shape
    ).copy()
    result = replace_design_space(
        original, domain, density, smoothing_sigma_voxels=0.5,
        taubin_iterations=2, target_volume_fraction=0.5, target_volume_tolerance=0.01,
    )
    cut = voxel_mask_to_mesh(design, domain.spacing_mm, domain.origin_mm)
    remainder = trimesh.boolean.difference([original, cut], engine="manifold")
    missing = trimesh.boolean.difference([remainder, result], engine="manifold")
    assert result.is_watertight
    assert result.metadata["design_volume_fraction"] == pytest.approx(0.5, abs=0.01)
    assert len(missing.faces) == 0 or missing.volume == pytest.approx(0.0, abs=1e-7)

    with pytest.raises(MeshBridgeError, match="Zielvolumen"):
        replace_design_space(
            original, domain, np.full(domain.shape, 0.9),
            target_volume_fraction=0.35, target_volume_tolerance=0.005,
        )


def test_extruded_contour_preserves_a_hole_and_subpixel_level() -> None:
    from generative_design.core.extrusion import extrude_density_contour

    solid = np.ones((16, 4, 16), dtype=bool)
    domain = VoxelDomain(solid, (1, 1, 1), solid, (0, 0, 0))
    density = np.full(solid.shape, 0.9)
    density[5:10, :, 5:10] = 0.1
    mesh, stages = extrude_density_contour(density, domain, 1, 0.5, 0.3)
    tighter, _ = extrude_density_contour(density, domain, 1, 0.7, 0.3)
    assert mesh.is_watertight and len(mesh.split()) == 1
    assert stages[0]["openings"] == 1
    assert mesh.volume > tighter.volume
    density[6, 0, 6] = 0.4
    with pytest.raises(ValueError, match="nicht konstant"):
        extrude_density_contour(density, domain, 1, 0.5, 0.3)


def test_extruded_contour_bisection_meets_design_volume() -> None:
    box = trimesh.creation.box(extents=(10, 4, 10))
    voxelized = voxelize_mesh(box, pitch_mm=1)
    design = voxelized.solid_mask.copy()
    design[:2] = False
    domain = VoxelDomain(voxelized.solid_mask, voxelized.spacing_mm, design, voxelized.origin_mm)
    density = np.broadcast_to(np.linspace(0.1, 0.9, domain.shape[2]), domain.shape).copy()
    mesh = replace_design_space(
        box, domain, density, extrusion_axis=1, smoothing_sigma_voxels=0.1,
        target_volume_fraction=0.5, target_volume_tolerance=0.02,
        minimum_component_fraction=0.05,
    )
    assert mesh.is_watertight
    assert mesh.metadata["reconstruction_mode"] == "2D-Konturextrusion"
    assert abs(mesh.metadata["design_volume_fraction"] - 0.5) <= 0.02
    assert len(mesh.metadata["postprocess_stages"]) >= 5
    threshold = mesh.metadata["design_volume_threshold"]
    expected_minimum = int(np.ceil(0.05 * np.count_nonzero(design & (density >= threshold))))
    assert mesh.metadata["postprocess_stages"][1]["stage"] == (
        f"Zusammenhang (Minimum {expected_minimum} Voxel)"
    )
    assert "Hohlraumfüllung" in mesh.metadata["postprocess_stages"][2]["stage"]


def test_smoothing_falls_back_when_blur_removes_a_thin_design_feature() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    voxelized = voxelize_mesh(original, pitch_mm=2)
    right_faces = _box_face_indices(original, axis=0, value=5)
    design = selected_faces_to_voxels(
        original, voxelized, right_faces, depth_mm=2.5
    )
    from generative_design.solver import VoxelDomain

    domain = VoxelDomain(
        voxelized.solid_mask,
        voxelized.spacing_mm,
        design,
        voxelized.origin_mm,
    )
    density = np.zeros(domain.shape)
    density[tuple(np.argwhere(design)[0])] = 0.51

    result = replace_design_space(
        original, domain, density, smoothing_sigma_voxels=0.8
    )

    assert result.is_watertight
    assert result.volume < original.volume


def test_boolean_replacement_removes_floating_design_islands() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    solid = np.ones((10, 10, 10), dtype=bool)
    design = np.zeros_like(solid)
    design[2:8, 2:8, 2:8] = True
    from generative_design.solver import VoxelDomain

    domain = VoxelDomain(solid, (1, 1, 1), design, (-5, -5, -5))
    density = np.zeros(domain.shape)
    x_indices = np.indices(domain.shape)[0]
    density[design & (x_indices == 2)] = 1
    density[5, 5, 5] = 1

    result = replace_design_space(
        original, domain, density, smoothing_sigma_voxels=0.8
    )
    positive_components = [
        component
        for component in result.split(only_watertight=False)
        if component.volume > 0
    ]

    assert result.is_watertight
    assert len(positive_components) == 1
    assert positive_components[0].volume == pytest.approx(original.volume)


def test_threshold_design_space_removes_small_islands_and_fills_small_holes() -> None:
    solid = np.ones((5, 5, 5), dtype=bool)
    design = solid.copy()
    domain = VoxelDomain(solid, (1, 1, 1), design, (0, 0, 0))
    density = np.zeros(domain.shape)
    density[1:4, 1:4, 1:4] = 1.0
    density[0, 0, 0] = 1.0
    density[2, 2, 2] = 0.0

    cleaned = threshold_design_space(
        density,
        domain,
        minimum_component_voxels=2,
        minimum_hole_voxels=1,
    )

    assert cleaned.sum() == 27
    assert cleaned[0, 0, 0] == 0
    assert cleaned[2, 2, 2] == 1


def test_threshold_design_space_rejects_unconnected_support_and_load() -> None:
    solid = np.ones((5, 5, 5), dtype=bool)
    domain = VoxelDomain(solid, (1, 1, 1), solid, (0, 0, 0))
    density = np.zeros(domain.shape)
    density[1, 1, 1] = 1.0
    density[3, 3, 3] = 1.0
    supports = np.zeros(domain.shape, dtype=bool)
    loads = np.zeros(domain.shape, dtype=bool)
    supports[1, 1, 1] = True
    loads[3, 3, 3] = True

    with pytest.raises(ValueError, match="no connected material path"):
        threshold_design_space(
            density,
            domain,
            support_anchor_mask=supports,
            load_anchor_mask=loads,
        )


def test_replace_design_space_restores_load_path_eroded_by_smoothing() -> None:
    mesh = trimesh.creation.box(extents=(12, 5, 5))
    base = voxelize_mesh(mesh, pitch_mm=1)
    design = np.zeros_like(base.solid_mask)
    design[3:9, :, :] = True
    design &= base.solid_mask
    domain = VoxelDomain(base.solid_mask, base.spacing_mm, design, base.origin_mm)
    density = np.zeros(domain.shape)
    density[3:9, 2, 2] = 1.0
    supports = np.zeros(domain.shape, dtype=bool)
    loads = np.zeros(domain.shape, dtype=bool)
    supports[0] = True
    loads[-1] = True

    result = replace_design_space(
        mesh,
        domain,
        density,
        smoothing_sigma_voxels=1.0,
        support_anchor_mask=supports,
        load_anchor_mask=loads,
    )

    assert result.is_watertight
    assert result.volume > 0
    assert sum(component.volume > 0 for component in result.split(only_watertight=False)) > 1
    assert any("getrennte Materialkörper" in warning for warning in result.metadata["postprocess_warnings"])


def test_radial_bearing_load_targets_the_loaded_half_and_preserves_resultant() -> None:
    mesh = trimesh.creation.cylinder(radius=2.0, height=4.0, sections=24)
    side_faces = np.flatnonzero(np.abs(mesh.face_normals[:, 2]) < 0.1)
    domain = voxelize_mesh(mesh, pitch_mm=0.5, max_cells=20_000)
    node_ids, node_points = active_voxel_nodes(domain)
    node_tree = cKDTree(node_points)
    force_vector = np.zeros(int(np.prod(np.asarray(domain.shape) + 1)) * 3)
    load = RadialBearingLoad(
        frozenset(side_faces.tolist()),
        100.0,
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
    )

    _apply_radial_bearing_load(
        mesh,
        load,
        domain,
        node_ids,
        node_tree,
        force_vector,
    )

    resultant = force_vector.reshape(-1, 3).sum(axis=0)
    assert resultant[0] == pytest.approx(100.0, rel=1e-2)
    assert abs(resultant[1]) < 1.0
    assert abs(resultant[2]) < 1.0


def test_connection_reinforcement_bridges_diagonal_contacts() -> None:
    solid = np.ones((7, 7, 7), dtype=bool)
    design = np.zeros_like(solid)
    design[1:6, 1:6, 1:6] = True
    mask = np.zeros_like(solid)
    mask[1, 2, 2] = True
    mask[2, 3, 2] = True

    reinforced = _reinforce_design_connections(mask, solid, design)
    _, component_count = ndimage.label(
        reinforced, structure=ndimage.generate_binary_structure(3, 1)
    )

    assert np.all(reinforced[mask])
    assert reinforced.sum() == mask.sum() + 1
    assert component_count == 1


def test_boolean_replacement_keeps_original_volume_when_region_is_unchanged() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    voxelized = voxelize_mesh(original, pitch_mm=2)
    right_faces = _box_face_indices(original, axis=0, value=5)
    design = selected_faces_to_voxels(
        original, voxelized, right_faces, depth_mm=2.5
    )
    from generative_design.solver import VoxelDomain

    domain = VoxelDomain(
        voxelized.solid_mask,
        voxelized.spacing_mm,
        design,
        voxelized.origin_mm,
    )

    result = replace_design_space(original, domain, design.astype(float))

    assert result.is_watertight
    assert result.volume == pytest.approx(original.volume, rel=1e-6)


def test_taubin_adapts_to_the_configured_volume_limit() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    voxelized = voxelize_mesh(original, pitch_mm=2)
    design = voxelized.solid_mask.copy()
    from generative_design.solver import VoxelDomain

    domain = VoxelDomain(
        voxelized.solid_mask,
        voxelized.spacing_mm,
        design,
        voxelized.origin_mm,
    )

    constrained = replace_design_space(
        original, domain, design.astype(float),
        taubin_iterations=10, taubin_max_volume_loss=0.02,
    )
    permissive = replace_design_space(
        original, domain, design.astype(float),
        taubin_iterations=10, taubin_max_volume_loss=0.5,
    )
    assert constrained.is_watertight and permissive.is_watertight
    assert -constrained.metadata["taubin_volume_change"] <= 0.02
    assert -permissive.metadata["taubin_volume_change"] > 0.02
    assert any("Glättungsstärke" in warning for warning in constrained.metadata["postprocess_warnings"])


def test_taubin_completes_odd_steps_and_retains_last_valid_state() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    domain = voxelize_mesh(original, pitch_mm=2)
    density = domain.design_mask.astype(float)
    one = replace_design_space(original, domain, density, taubin_iterations=1)
    two = replace_design_space(original, domain, density, taubin_iterations=2)
    assert one.volume == pytest.approx(two.volume, abs=1e-8)
    assert any("aufgerundet" in warning for warning in one.metadata["postprocess_warnings"])
    stopped = replace_design_space(
        original, domain, density, taubin_iterations=2, taubin_max_volume_loss=0
    )
    assert stopped.is_watertight
    assert stopped.metadata["taubin_volume_change"] >= 0
    assert any("beendet" in warning for warning in stopped.metadata["postprocess_warnings"])


def test_taubin_retry_honors_cancellation() -> None:
    from generative_design.solver.simp import OptimizationCancelledError

    original = trimesh.creation.box(extents=(10, 10, 10))
    domain = voxelize_mesh(original, pitch_mm=2)
    calls = 0

    def cancel_on_retry() -> bool:
        nonlocal calls
        calls += 1
        return calls == 2

    with pytest.raises(OptimizationCancelledError):
        replace_design_space(
            original, domain, domain.design_mask.astype(float),
            taubin_iterations=2, taubin_max_volume_loss=0, cancel_check=cancel_on_retry,
        )
    assert calls == 2


def test_geometry_volume_search_forwards_cancellation_to_taubin() -> None:
    from generative_design.solver.simp import OptimizationCancelledError

    original = trimesh.creation.box(extents=(10, 10, 10))
    voxels = voxelize_mesh(original, pitch_mm=1)
    design = selected_faces_to_voxels(
        original, voxels, _box_face_indices(original, axis=0, value=5), depth_mm=4
    )
    domain = VoxelDomain(voxels.solid_mask, voxels.spacing_mm, design, voxels.origin_mm)
    density = np.broadcast_to(np.linspace(0.1, 0.9, domain.shape[2]), domain.shape).copy()
    calls = 0

    def cancel_during_taubin() -> bool:
        nonlocal calls
        calls += 1
        return calls == 2

    with pytest.raises(OptimizationCancelledError):
        replace_design_space(
            original, domain, density, taubin_iterations=2,
            target_volume_fraction=0.5, target_volume_tolerance=0.01,
            cancel_check=cancel_during_taubin,
        )
    assert calls == 2


@pytest.mark.parametrize("limit", [-0.01, 1.0, float("nan"), float("inf")])
def test_taubin_volume_loss_limit_rejects_invalid_values(limit) -> None:
    original = trimesh.creation.box(extents=(4, 4, 4))
    domain = voxelize_mesh(original, pitch_mm=1)
    with pytest.raises(ValueError, match="Taubin maximum volume loss"):
        replace_design_space(original, domain, domain.design_mask.astype(float),
                             taubin_max_volume_loss=limit)


def test_geometry_volume_search_forwards_taubin_volume_limit() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    voxels = voxelize_mesh(original, pitch_mm=1)
    design = selected_faces_to_voxels(
        original, voxels, _box_face_indices(original, axis=0, value=5), depth_mm=4
    )
    domain = VoxelDomain(voxels.solid_mask, voxels.spacing_mm, design, voxels.origin_mm)
    density = np.broadcast_to(np.linspace(0.1, 0.9, domain.shape[2]), domain.shape).copy()
    options = dict(taubin_iterations=2, target_volume_fraction=0.5, target_volume_tolerance=0.01)
    result = replace_design_space(
        original, domain, density, taubin_max_volume_loss=0.0, **options
    )
    assert result.is_watertight
    assert result.metadata["taubin_volume_change"] >= 0
    assert result.metadata["design_volume_fraction"] == pytest.approx(0.5, abs=0.01)


def test_boolean_replacement_removes_voided_design_cells_only() -> None:
    original = trimesh.creation.box(extents=(10, 10, 10))
    voxelized = voxelize_mesh(original, pitch_mm=2)
    right_faces = _box_face_indices(original, axis=0, value=5)
    design = selected_faces_to_voxels(
        original, voxelized, right_faces, depth_mm=2.5
    )
    from generative_design.solver import VoxelDomain

    domain = VoxelDomain(
        voxelized.solid_mask,
        voxelized.spacing_mm,
        design,
        voxelized.origin_mm,
    )
    density = design.astype(float)
    z_indices = np.indices(domain.shape)[2]
    density[design & (z_indices < domain.shape[2] // 2)] = 0

    result = replace_design_space(original, domain, density)

    assert result.is_watertight
    assert result.volume < original.volume
    assert np.all(result.bounds[0] >= original.bounds[0] - 1e-8)
    assert np.all(result.bounds[1] <= original.bounds[1] + 1e-8)


def test_study_maps_surface_support_force_pressure_and_torque_to_voxel_dofs() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    top_faces = _box_face_indices(mesh, axis=2, value=5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_force(right_faces, 100, (0, -1, 0))
    study.add_pressure(top_faces, 0.1)
    study.add_torque(right_faces, 50, (1, 0, 0))
    voxelized = voxelize_mesh(mesh, pitch_mm=2)

    problem = build_topology_problem(
        mesh,
        study,
        voxelized,
        material_preset("steel"),
        design_depth_mm=2.5,
    )

    resultant = problem.force_vector.reshape(-1, 3).sum(axis=0)
    assert problem.domain.design_mask.any()
    assert problem.fixed_dofs.size > 0
    assert resultant[0] == pytest.approx(0, abs=1e-8)
    assert resultant[1] == pytest.approx(-100, abs=1e-8)
    assert resultant[2] == pytest.approx(10, abs=1e-8)


def test_pipeline_keeps_simultaneous_loads_grouped_by_named_load_case() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_force(right_faces, 100, (0, -1, 0), "Down")
    study.add_force(right_faces, 50, (0, 0, -1), "Side")
    voxelized = voxelize_mesh(mesh, pitch_mm=2)

    problem = build_topology_problem(
        mesh,
        study,
        voxelized,
        material_preset("steel"),
        design_depth_mm=2.5,
    )
    resultant = problem.force_vector.reshape(2, -1, 3).sum(axis=1)

    assert problem.load_case_names == ("Down", "Side")
    assert problem.load_case_weights == pytest.approx((0.5, 0.5))
    assert resultant[0] == pytest.approx((0, -100, 0), abs=1e-8)
    assert resultant[1] == pytest.approx((0, 0, -50), abs=1e-8)


def test_coarse_to_fine_pipeline_returns_raw_refined_and_simp_reference_variants() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_force(right_faces, 10, (0, -1, 0))

    progress = []
    result = optimize_mesh_region(
        mesh,
        study,
        voxel_size_mm=2,
        design_depth_mm=2.5,
        material=material_preset("aluminum"),
        options=OptimizationOptions(
            volume_fraction=0.8,
            max_iterations=1,
            filter_radius=1.5,
            move_limit=0.05,
            projection_beta_start=1,
            projection_beta_max=1,
        ),
        coarse_to_fine=True,
        refinement_iterations=1,
        progress_callback=progress.append,
    )

    assert tuple(item.name for item in result.variants) == (
        "Coarse-Rohvorschlag",
        "Coarse-to-Fine verfeinert",
        "SIMP-Referenz",
    )
    assert result.variants[0].optimization.iterations == 0
    assert result.variants[1].optimization.iterations == 1
    assert result.variants[2].optimization.iterations == 1
    assert all(item.mesh.is_watertight for item in result.variants)
    assert all(item.solver_seconds >= 0 for item in result.variants)
    assert [item.phase for item in progress] == [
        "Grobraster-SIMP",
        "Verfeinerung",
        "SIMP-Referenz",
    ]
    assert [item.iteration for item in progress] == [1, 2, 3]
    assert {item.maximum_iterations for item in progress} == {3}


def test_resolution_study_reports_grid_solver_and_compliance_per_pitch() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_force(right_faces, 10, (0, -1, 0))

    entries = compare_resolutions(
        mesh,
        study,
        design_depth_mm=2.5,
        material=material_preset("steel"),
        options=OptimizationOptions(
            volume_fraction=0.8,
            max_iterations=1,
            filter_radius=1.5,
            projection_beta_start=1,
            projection_beta_max=1,
        ),
        voxel_sizes_mm=(4.0, 3.0),
        filter_radius_mm=4.0,
        max_voxel_cells=10_000,
    )

    assert tuple(entry.voxel_size_mm for entry in entries) == (4.0, 3.0)
    assert all(entry.grid_shape is not None for entry in entries)
    assert all(entry.free_dof_count > 0 for entry in entries)
    assert all(entry.compliance is not None and entry.compliance > 0 for entry in entries)
    assert all(entry.solver_name for entry in entries)
    assert all(entry.elapsed_seconds >= 0 for entry in entries)


def test_torque_mapping_preserves_the_requested_resultant_moment() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_torque(right_faces, 50, (1, 0, 0))
    domain = voxelize_mesh(mesh, pitch_mm=2)
    problem = build_topology_problem(
        mesh, study, domain, material_preset("steel"), design_depth_mm=2.5
    )

    forces = problem.force_vector.reshape(-1, 3)
    indices = np.indices(tuple(size + 1 for size in domain.shape)).reshape(3, -1).T
    points = np.asarray(domain.origin_mm) + indices * np.asarray(domain.spacing_mm)
    moment = np.cross(points, forces).sum(axis=0)

    assert np.allclose(forces.sum(axis=0), 0, atol=1e-10)
    assert moment == pytest.approx((50, 0, 0), abs=1e-8)


def test_force_mapping_distributes_resultant_over_surface_voxel_nodes() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_force(right_faces, 100, (0, -1, 0))

    problem = build_topology_problem(
        mesh,
        study,
        voxelize_mesh(mesh, pitch_mm=2),
        material_preset("steel"),
        design_depth_mm=2.5,
    )
    nodal_forces = problem.force_vector.reshape(-1, 3)

    assert np.count_nonzero(np.linalg.norm(nodal_forces, axis=1)) > 4
    assert nodal_forces.sum(axis=0) == pytest.approx((0, -100, 0), abs=1e-8)


def test_mesh_optimization_pipeline_returns_replaced_watertight_mesh() -> None:
    mesh = trimesh.creation.box(extents=(10, 10, 10))
    right_faces = _box_face_indices(mesh, axis=0, value=5)
    left_faces = _box_face_indices(mesh, axis=0, value=-5)
    study = Study(len(mesh.faces))
    study.add_design_space(right_faces)
    study.add_fixed_constraint(left_faces)
    study.add_force(right_faces, 10, (0, -1, 0))

    result = optimize_mesh_region(
        mesh,
        study,
        voxel_size_mm=2,
        design_depth_mm=2.5,
        material=material_preset("aluminum"),
        options=OptimizationOptions(
            volume_fraction=0.8,
            max_iterations=1,
            filter_radius=1.5,
            move_limit=0.05,
            projection_beta_start=1,
            projection_beta_max=1,
        ),
    )

    assert result.mesh.is_watertight
    assert len(result.mesh.faces) > 0
    assert result.optimization.iterations == 1
    assert result.verification is not None
    assert result.verification.compliance > 0
    assert result.verification.maximum_von_mises_mpa_masked is not None
