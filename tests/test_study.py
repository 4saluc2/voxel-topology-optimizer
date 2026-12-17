"""Tests for face-based study data and condition validation."""

import pytest

from generative_design.core import (
    FixedConstraint,
    ForceLoad,
    PressureLoad,
    RadialBearingLoad,
    Study,
    TorqueLoad,
)


def test_study_adds_regions_and_normalizes_force_direction() -> None:
    study = Study(face_count=6)
    study.add_design_space({0, 1})
    study.add_preserve({2})
    study.add_force({3, 4}, 250, (0, -2, 0))

    assert study.design_space_faces == frozenset({0, 1})
    assert study.preserve_faces == frozenset({2})
    assert study.conditions == (ForceLoad(frozenset({3, 4}), 250, (0, -1, 0)),)


def test_all_load_types_and_fixed_support_are_stored_with_selected_faces() -> None:
    study = Study(face_count=8)
    study.add_fixed_constraint({0})
    study.add_force({1}, 10, (1, 0, 0))
    study.add_radial_bearing_load({2}, 30, (0, 0, 1), (1, 0, 0))
    study.add_pressure({3, 4}, 0.5)
    study.add_torque({5, 6}, 120, (0, 0, 2))

    assert isinstance(study.conditions[0], FixedConstraint)
    assert isinstance(study.conditions[1], ForceLoad)
    assert study.conditions[2] == RadialBearingLoad(
        frozenset({2}), 30, (0, 0, 1), (1, 0, 0)
    )
    assert isinstance(study.conditions[3], PressureLoad)
    assert study.conditions[4] == TorqueLoad(frozenset({5, 6}), 120, (0, 0, 1))


def test_loads_can_be_assigned_to_separate_cases() -> None:
    study = Study(face_count=4)
    study.add_force({0}, 10, (1, 0, 0), "Vertical")
    study.add_pressure({1}, 2, "Pressure")
    study.add_torque({2}, 5, (0, 0, 1), "Vertical")
    study.add_radial_bearing_load({3}, 20, (0, 0, 1), (1, 0, 0), "Bearing")

    assert [condition.load_case for condition in study.conditions] == [
        "Vertical",
        "Pressure",
        "Vertical",
        "Bearing",
    ]


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("add_fixed_constraint", ({1},)),
        ("add_force", ({1}, 1, (0, 1, 0))),
        ("add_pressure", ({1}, 1)),
        ("add_torque", ({1}, 1, (0, 0, 1))),
        ("add_radial_bearing_load", ({1}, 1, (0, 0, 1), (1, 0, 0))),
    ],
)
def test_study_rejects_face_indices_outside_model(method, args) -> None:
    study = Study(face_count=1)

    with pytest.raises(IndexError):
        getattr(study, method)(*args)


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("add_force", ({0}, 0, (1, 0, 0))),
        ("add_force", ({0}, 1, (0, 0, 0))),
        ("add_pressure", ({0}, -1)),
        ("add_torque", ({0}, 1, (float("nan"), 0, 1))),
        ("add_radial_bearing_load", ({0}, 1, (0, 0, 1), (0, 0, 1))),
    ],
)
def test_study_rejects_invalid_load_values(method, args) -> None:
    study = Study(face_count=1)

    with pytest.raises(ValueError):
        getattr(study, method)(*args)


def test_face_role_codes_show_saved_roles_and_current_selection() -> None:
    study = Study(face_count=5)
    study.add_design_space({0})
    study.add_preserve({1})
    study.add_fixed_constraint({2})
    study.add_force({3}, 10, (1, 0, 0))

    assert study.face_role_codes({4}).tolist() == [2, 3, 4, 5, 1]


def test_condition_can_be_removed_by_list_index() -> None:
    study = Study(face_count=2)
    study.add_fixed_constraint({0})
    study.add_force({1}, 10, (0, 1, 0))

    removed = study.remove_condition(0)

    assert isinstance(removed, FixedConstraint)
    assert isinstance(study.conditions[0], ForceLoad)


def test_condition_can_be_edited_without_changing_list_order() -> None:
    study = Study(face_count=3)
    study.add_fixed_constraint({0})
    study.add_force({1}, 10, (1, 0, 0))
    study.add_pressure({2}, 1)

    previous = study.replace_condition(1, ForceLoad(frozenset({0, 2}), 25, (0, 2, 0)))

    assert previous == ForceLoad(frozenset({1}), 10, (1, 0, 0))
    assert isinstance(study.conditions[0], FixedConstraint)
    assert study.conditions[1] == ForceLoad(frozenset({0, 2}), 25, (0, 1, 0))
    assert isinstance(study.conditions[2], PressureLoad)


def test_replacing_condition_rejects_faces_outside_model() -> None:
    study = Study(face_count=1)

    with pytest.raises(IndexError):
        study.replace_condition(0, FixedConstraint(frozenset({1})))
