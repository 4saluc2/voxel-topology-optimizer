"""Console example: fixed-end bracket with a downward tip force."""

from generative_design.core import FixedConstraint, ForceLoad, Study
import trimesh


def main() -> None:
    """Create and print a face-based cantilever study."""
    bracket = trimesh.creation.box(extents=(100.0, 20.0, 20.0))
    centers = bracket.triangles_center
    left_end = set(
        (centers[:, 0] <= bracket.bounds[0, 0] + 1e-8).nonzero()[0].tolist()
    )
    right_end = set(
        (centers[:, 0] >= bracket.bounds[1, 0] - 1e-8).nonzero()[0].tolist()
    )

    study = Study(len(bracket.faces))
    study.add_fixed_constraint(left_end)
    study.add_force(right_end, magnitude=100.0, direction=(0.0, -1.0, 0.0))

    support, load = study.conditions
    assert isinstance(support, FixedConstraint)
    assert isinstance(load, ForceLoad)
    print(f"Cantilever bracket mesh: {len(bracket.faces)} triangular faces")
    print(f"Fixed support: {len(support.faces)} faces at x={bracket.bounds[0, 0]:g} mm")
    print(
        f"Force: {load.magnitude:g} N in direction {load.direction} "
        f"on {len(load.faces)} faces at x={bracket.bounds[1, 0]:g} mm"
    )


if __name__ == "__main__":
    main()
