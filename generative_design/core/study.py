"""Validated study regions, constraints, and surface loads."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TypeAlias

import numpy as np

FaceIndices: TypeAlias = frozenset[int]
Vector3: TypeAlias = tuple[float, float, float]


class SelectionMode(str, Enum):
    """Purpose assigned to the faces selected in the 3D view."""

    DESIGN_SPACE = "design_space"
    PRESERVE = "preserve"
    FIXED = "fixed"
    FORCE = "force"
    RADIAL_FORCE = "radial_force"
    PRESSURE = "pressure"
    TORQUE = "torque"


def _face_indices(indices: set[int] | frozenset[int]) -> FaceIndices:
    faces = frozenset(indices)
    if not faces:
        raise ValueError("Select at least one face.")
    if any(not isinstance(index, int) or index < 0 for index in faces):
        raise ValueError("Face indices must be non-negative integers.")
    return faces


def _positive_value(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a finite value greater than zero.")
    return result


def _unit_vector(vector: Vector3, label: str) -> Vector3:
    values = tuple(float(component) for component in vector)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} must contain three finite components.")
    length = math.sqrt(sum(value * value for value in values))
    if length <= 1e-12:
        raise ValueError(f"{label} must not be the zero vector.")
    return tuple(value / length for value in values)


def _validated_load_case(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Load case name must not be empty.")
    return value.strip()


def _validated_faces(indices: set[int] | frozenset[int], face_count: int) -> FaceIndices:
    faces = _face_indices(indices)
    if any(index >= face_count for index in faces):
        raise IndexError("A face index is outside the loaded model.")
    return faces


@dataclass(frozen=True)
class FixedConstraint:
    """Zero-displacement support applied to selected surface faces."""

    faces: FaceIndices

    def __post_init__(self) -> None:
        object.__setattr__(self, "faces", _face_indices(self.faces))


@dataclass(frozen=True)
class ForceLoad:
    """Force resultant and normalized direction for selected surface faces."""

    faces: FaceIndices
    magnitude: float
    direction: Vector3
    load_case: str = "Lastfall 1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "faces", _face_indices(self.faces))
        object.__setattr__(self, "magnitude", _positive_value(self.magnitude, "Force"))
        object.__setattr__(self, "direction", _unit_vector(self.direction, "Force direction"))
        object.__setattr__(self, "load_case", _validated_load_case(self.load_case))


@dataclass(frozen=True)
class RadialBearingLoad:
    """Resultant force distributed radially over the loaded half of a bore."""

    faces: FaceIndices
    magnitude: float
    axis: Vector3
    direction: Vector3
    load_case: str = "Lastfall 1"

    def __post_init__(self) -> None:
        axis = _unit_vector(self.axis, "Bearing axis")
        direction = _unit_vector(self.direction, "Bearing force direction")
        if abs(sum(a * b for a, b in zip(axis, direction))) > 1e-6:
            raise ValueError("Radial bearing force direction must be perpendicular to its axis.")
        object.__setattr__(self, "faces", _face_indices(self.faces))
        object.__setattr__(self, "magnitude", _positive_value(self.magnitude, "Force"))
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "load_case", _validated_load_case(self.load_case))


@dataclass(frozen=True)
class PressureLoad:
    """Uniform positive pressure applied along selected faces' outward normals."""

    faces: FaceIndices
    magnitude: float
    load_case: str = "Lastfall 1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "faces", _face_indices(self.faces))
        object.__setattr__(
            self, "magnitude", _positive_value(self.magnitude, "Pressure")
        )
        object.__setattr__(self, "load_case", _validated_load_case(self.load_case))


@dataclass(frozen=True)
class TorqueLoad:
    """Torque resultant and normalized axis for selected surface faces."""

    faces: FaceIndices
    magnitude: float
    direction: Vector3
    load_case: str = "Lastfall 1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "faces", _face_indices(self.faces))
        object.__setattr__(self, "magnitude", _positive_value(self.magnitude, "Torque"))
        object.__setattr__(
            self, "direction", _unit_vector(self.direction, "Torque axis")
        )
        object.__setattr__(self, "load_case", _validated_load_case(self.load_case))


StudyCondition: TypeAlias = (
    FixedConstraint | ForceLoad | RadialBearingLoad | PressureLoad | TorqueLoad
)


class Study:
    """Face-based regions and conditions for one loaded triangle mesh."""

    def __init__(self, face_count: int) -> None:
        if face_count < 0:
            raise ValueError("Face count must not be negative.")
        self.face_count = face_count
        self._design_space: set[int] = set()
        self._preserve: set[int] = set()
        self._conditions: list[StudyCondition] = []

    @property
    def design_space_faces(self) -> FaceIndices:
        """Return the accumulated faces marked for replacement."""
        return frozenset(self._design_space)

    @property
    def preserve_faces(self) -> FaceIndices:
        """Return the accumulated faces marked to retain."""
        return frozenset(self._preserve)

    @property
    def conditions(self) -> tuple[StudyCondition, ...]:
        """Return a read-only ordered view of supports and applied loads."""
        return tuple(self._conditions)

    def add_design_space(self, faces: set[int] | frozenset[int]) -> None:
        """Add faces to the design space."""
        self._design_space.update(_validated_faces(faces, self.face_count))

    def add_preserve(self, faces: set[int] | frozenset[int]) -> None:
        """Add faces that must be retained."""
        self._preserve.update(_validated_faces(faces, self.face_count))

    def add_fixed_constraint(self, faces: set[int] | frozenset[int]) -> None:
        """Add a fixed support for the specified faces."""
        self._conditions.append(
            FixedConstraint(_validated_faces(faces, self.face_count))
        )

    def add_force(
        self,
        faces: set[int] | frozenset[int],
        magnitude: float,
        direction: Vector3,
        load_case: str = "Lastfall 1",
    ) -> None:
        """Add a resultant force in newtons and normalize its direction."""
        self._conditions.append(
            ForceLoad(
                _validated_faces(faces, self.face_count),
                magnitude,
                direction,
                load_case,
            )
        )

    def add_pressure(
        self,
        faces: set[int] | frozenset[int],
        magnitude: float,
        load_case: str = "Lastfall 1",
    ) -> None:
        """Add a positive pressure in MPa along the mesh's outward normals."""
        self._conditions.append(
            PressureLoad(
                _validated_faces(faces, self.face_count), magnitude, load_case
            )
        )

    def add_radial_bearing_load(
        self,
        faces: set[int] | frozenset[int],
        magnitude: float,
        axis: Vector3,
        direction: Vector3,
        load_case: str = "Lastfall 1",
    ) -> None:
        """Add a radial resultant distributed over the loaded half of a bore."""
        self._conditions.append(
            RadialBearingLoad(
                _validated_faces(faces, self.face_count),
                magnitude,
                axis,
                direction,
                load_case,
            )
        )

    def add_torque(
        self,
        faces: set[int] | frozenset[int],
        magnitude: float,
        direction: Vector3,
        load_case: str = "Lastfall 1",
    ) -> None:
        """Add a torque in N·mm about the normalized direction axis."""
        self._conditions.append(
            TorqueLoad(
                _validated_faces(faces, self.face_count),
                magnitude,
                direction,
                load_case,
            )
        )

    def remove_condition(self, index: int) -> StudyCondition:
        """Remove and return a condition by its displayed list index."""
        return self._conditions.pop(index)

    def replace_condition(
        self, index: int, condition: StudyCondition
    ) -> StudyCondition:
        """Replace one support or load while preserving the ordered condition list."""
        if not isinstance(
            condition,
            (
                FixedConstraint,
                ForceLoad,
                RadialBearingLoad,
                PressureLoad,
                TorqueLoad,
            ),
        ):
            raise TypeError("Unsupported study condition.")
        faces = _validated_faces(condition.faces, self.face_count)
        if isinstance(condition, FixedConstraint):
            replacement: StudyCondition = FixedConstraint(faces)
        elif isinstance(condition, ForceLoad):
            replacement = ForceLoad(
                faces,
                condition.magnitude,
                condition.direction,
                condition.load_case,
            )
        elif isinstance(condition, RadialBearingLoad):
            replacement = RadialBearingLoad(
                faces,
                condition.magnitude,
                condition.axis,
                condition.direction,
                condition.load_case,
            )
        elif isinstance(condition, PressureLoad):
            replacement = PressureLoad(faces, condition.magnitude, condition.load_case)
        else:
            replacement = TorqueLoad(
                faces,
                condition.magnitude,
                condition.direction,
                condition.load_case,
            )
        old_condition = self._conditions[index]
        self._conditions[index] = replacement
        return old_condition

    def remap_faces(self, source_faces: np.ndarray) -> Study:
        """Expand face roles and conditions using each new face's source index."""
        values = np.asarray(source_faces)
        if (
            values.ndim != 1
            or values.size == 0
            or not np.issubdtype(values.dtype, np.integer)
        ):
            raise ValueError("Face remapping must contain source indices.")
        mapping = values.astype(np.int64, copy=False)
        if np.any(mapping < 0) or np.any(mapping >= self.face_count):
            raise IndexError("Face remapping contains an index outside this study.")

        children: dict[int, set[int]] = {}
        for new_index, source_index in enumerate(mapping):
            children.setdefault(int(source_index), set()).add(new_index)

        def expand(faces: FaceIndices) -> set[int]:
            return {
                child
                for source_index in faces
                for child in children.get(source_index, ())
            }

        remapped = Study(len(mapping))
        if self._design_space:
            remapped.add_design_space(expand(self.design_space_faces))
        if self._preserve:
            remapped.add_preserve(expand(self.preserve_faces))
        for condition in self._conditions:
            faces = expand(condition.faces)
            if isinstance(condition, FixedConstraint):
                remapped.add_fixed_constraint(faces)
            elif isinstance(condition, ForceLoad):
                remapped.add_force(
                    faces,
                    condition.magnitude,
                    condition.direction,
                    condition.load_case,
                )
            elif isinstance(condition, RadialBearingLoad):
                remapped.add_radial_bearing_load(
                    faces,
                    condition.magnitude,
                    condition.axis,
                    condition.direction,
                    condition.load_case,
                )
            elif isinstance(condition, PressureLoad):
                remapped.add_pressure(
                    faces, condition.magnitude, condition.load_case
                )
            elif isinstance(condition, TorqueLoad):
                remapped.add_torque(
                    faces,
                    condition.magnitude,
                    condition.direction,
                    condition.load_case,
                )
        return remapped

    def face_role_codes(self, active_faces: set[int] | frozenset[int]) -> np.ndarray:
        """Return display codes for model, regions, supports, loads, and selection.

        If roles overlap, later entries in the order below determine the display
        color. The underlying regions and conditions remain independent.
        """
        codes = np.zeros(self.face_count, dtype=np.uint8)
        roles: list[tuple[int, set[int]]] = [
            (2, self._design_space),
            (3, self._preserve),
        ]
        condition_codes = {
            FixedConstraint: 4,
            ForceLoad: 5,
            PressureLoad: 6,
            TorqueLoad: 7,
            RadialBearingLoad: 8,
        }
        roles.extend(
            (condition_codes[type(condition)], set(condition.faces))
            for condition in self._conditions
        )
        roles.append((1, set(active_faces)))
        for code, faces in roles:
            if faces:
                codes[list(faces)] = code
        return codes
