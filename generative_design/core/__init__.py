"""Core model and selection types."""

from generative_design.core.model import ModelDocument
from generative_design.core.mesh_refinement import MeshRefinementError, subdivide_mesh
from generative_design.core.selection import (
    connected_face_group,
    connected_smooth_face_group,
    point_in_polygon,
)
from generative_design.core.pipeline import (
    MeshOptimizationResult,
    ResolutionStudyEntry,
    build_topology_problem,
    compare_resolutions,
    optimize_mesh_region,
)
from generative_design.core.study import (
    FixedConstraint,
    ForceLoad,
    PressureLoad,
    RadialBearingLoad,
    SelectionMode,
    Study,
    TorqueLoad,
)
from generative_design.core.voxel_bridge import (
    MeshBridgeError,
    distances_to_selected_faces,
    replace_design_space,
    selected_faces_to_node_ids,
    selected_faces_to_voxels,
    threshold_design_space,
    voxel_field_to_mesh,
    voxel_mask_to_mesh,
    voxelize_mesh,
)

__all__ = [
    "FixedConstraint",
    "ForceLoad",
    "MeshBridgeError",
    "MeshRefinementError",
    "MeshOptimizationResult",
    "ResolutionStudyEntry",
    "ModelDocument",
    "connected_face_group",
    "connected_smooth_face_group",
    "point_in_polygon",
    "PressureLoad",
    "RadialBearingLoad",
    "SelectionMode",
    "Study",
    "TorqueLoad",
    "build_topology_problem",
    "compare_resolutions",
    "distances_to_selected_faces",
    "optimize_mesh_region",
    "replace_design_space",
    "selected_faces_to_node_ids",
    "selected_faces_to_voxels",
    "threshold_design_space",
    "voxel_field_to_mesh",
    "subdivide_mesh",
    "voxel_mask_to_mesh",
    "voxelize_mesh",
]
