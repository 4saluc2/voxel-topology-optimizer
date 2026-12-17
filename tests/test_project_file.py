import numpy as np
import trimesh

from generative_design.core.study import Study
from generative_design.io import ProjectVariant, load_project, save_project
from generative_design.solver.diagnostics import DensityDiagnostics
from generative_design.solver.simp import IterationProgress, OptimizationResult


def _result() -> OptimizationResult:
    density = np.full((2, 2, 2), 0.4)
    history = (
        IterationProgress(
            iteration=1,
            maximum_iterations=2,
            compliance=12.5,
            volume_fraction=0.4,
            maximum_displacement_mm=0.2,
            maximum_von_mises_mpa=3.0,
            maximum_design_change=0.1,
            projection_beta=1.0,
            linear_solver="AMG-PCG",
            linear_solver_iterations=7,
            density_snapshot=density.copy(),
            grid_spacing_mm=(1.0, 1.0, 1.0),
            grid_origin_mm=(0.0, 0.0, 0.0),
        ),
    )
    return OptimizationResult(
        density=density,
        displacement=np.zeros((3, 1)),
        compliance=12.5,
        volume_fraction=0.4,
        mass_kg=0.01,
        maximum_displacement_mm=0.2,
        maximum_von_mises_mpa=3.0,
        iterations=1,
        converged=False,
        history=history,
        case_displacements=np.zeros((3, 1)),
        load_case_compliances=(12.5,),
        solid_volume_mm3=8.0,
        solver_name="AMG-PCG",
        active_dof_count=6,
        free_dof_count=5,
        linear_solver_iterations=7,
        density_diagnostics=DensityDiagnostics(
            design_voxel_count=8,
            continuous_volume_fraction=0.4,
            threshold_volume_fraction=0.0,
            gray_voxel_count=8,
            gray_fraction=1.0,
            component_sizes_voxels=(),
            minimum_web_width_voxels=None,
        ),
        filtered_density=density.copy(),
        projection_beta=1.0,
        material_yield_strength_mpa=250.0,
        maximum_von_mises_mpa_masked=2.5,
        stress_excluded_element_count=2,
    )


def test_project_round_trip_keeps_model_study_settings_and_variants(tmp_path) -> None:
    mesh = trimesh.creation.box()
    study = Study(len(mesh.faces))
    study.add_design_space({0, 1})
    study.add_preserve({2})
    study.add_fixed_constraint({3})
    study.add_force({4}, 12.0, (0.0, -1.0, 0.0), "Lastfall A")
    variant = ProjectVariant(
        name="Variante 1",
        mesh=trimesh.creation.box(extents=(1.0, 2.0, 3.0)),
        result=_result(),
        solver_seconds=2.5,
        voxel_grid_shape=(2, 2, 2),
        voxel_size_mm=(1.0, 1.0, 1.0),
        verification=_result(),
    )
    variant.mesh.metadata.update({
        "design_volume_fraction": 0.352,
        "design_volume_target": 0.35,
        "design_volume_tolerance": 0.005,
        "design_volume_threshold": 0.47,
        "postprocess_stages": [{
            "stage": "Kontur", "openings": 2, "width_median_mm": 4.0,
            "width_p10_mm": 2.0, "volume_mm3": 3.0, "volume_basis": "Test",
        }],
        "postprocess_warnings": ["Beispielwarnung"],
        "reconstruction_mode": "2D-Konturextrusion",
        "taubin_volume_change": -0.01,
        "postprocess_section_axis": 1,
        "postprocess_section_layer": 2,
    })
    destination = tmp_path / "test.femproject"

    save_project(
        destination,
        mesh,
        "source.step",
        study,
        {5, 6},
        3.0,
        {
            "fields": {"voxel_size_mm": "1.25", "taubin_max_volume_loss_percent": "3.5"},
            "combos": {"material": "steel", "extrusion_constraint": 2},
            "coarse_to_fine": True,
        },
        [variant],
        selected_variant_index=0,
    )

    loaded = load_project(destination)

    assert np.array_equal(loaded.mesh.vertices, mesh.vertices)
    assert np.array_equal(loaded.mesh.faces, mesh.faces)
    assert loaded.source_path == "source.step"
    assert loaded.study.design_space_faces == frozenset({0, 1})
    assert loaded.study.preserve_faces == frozenset({2})
    assert loaded.study.conditions == study.conditions
    assert loaded.selected_faces == frozenset({5, 6})
    assert loaded.face_refinement_mm == 3.0
    assert loaded.settings["fields"]["voxel_size_mm"] == "1.25"
    assert loaded.settings["fields"]["taubin_max_volume_loss_percent"] == "3.5"
    assert loaded.selected_variant_index == 0
    assert len(loaded.variants) == 1
    saved_variant = loaded.variants[0]
    assert saved_variant.name == variant.name
    assert np.array_equal(saved_variant.mesh.vertices, variant.mesh.vertices)
    assert saved_variant.mesh.metadata["design_volume_fraction"] == 0.352
    assert saved_variant.mesh.metadata["postprocess_stages"][0]["openings"] == 2
    assert saved_variant.mesh.metadata["postprocess_warnings"] == ["Beispielwarnung"]
    assert saved_variant.result.compliance == variant.result.compliance
    assert saved_variant.result.history[0].density_snapshot is not None
    assert saved_variant.verification is not None
    assert saved_variant.verification.maximum_von_mises_mpa_masked == 2.5
