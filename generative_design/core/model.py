"""In-memory model state used by the desktop application."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


class ModelDocument:
    """A loaded triangular surface mesh and its selected face indices."""

    def __init__(self) -> None:
        self._mesh: trimesh.Trimesh | None = None
        self._source_path: Path | None = None
        self._selected_faces: set[int] = set()

    @property
    def mesh(self) -> trimesh.Trimesh | None:
        """Return the currently loaded mesh, if any."""
        return self._mesh

    @property
    def source_path(self) -> Path | None:
        """Return the path from which the current mesh was loaded."""
        return self._source_path

    @property
    def selected_faces(self) -> frozenset[int]:
        """Return a read-only snapshot of selected triangle indices."""
        return frozenset(self._selected_faces)

    def set_mesh(self, mesh: trimesh.Trimesh, source_path: Path) -> None:
        """Replace the current model and clear selections from the old model."""
        if len(mesh.faces) == 0:
            raise ValueError("The loaded model has no faces.")
        self._mesh = mesh
        self._source_path = source_path
        self._selected_faces.clear()

    def toggle_face(self, face_index: int) -> None:
        """Toggle one triangle in the current model's selection."""
        if self._mesh is None:
            raise RuntimeError("Load a model before selecting faces.")
        if not 0 <= face_index < len(self._mesh.faces):
            raise IndexError(f"Face index {face_index} is outside the model.")
        if face_index in self._selected_faces:
            self._selected_faces.remove(face_index)
        else:
            self._selected_faces.add(face_index)

    def set_selected_faces(self, face_indices: set[int] | frozenset[int]) -> None:
        """Replace the current face selection after validating its indices."""
        if self._mesh is None:
            raise RuntimeError("Load a model before selecting faces.")
        if any(index < 0 or index >= len(self._mesh.faces) for index in face_indices):
            raise IndexError("A selected face index is outside the model.")
        self._selected_faces = set(face_indices)

    def clear_selection(self) -> None:
        """Clear the current face selection."""
        self._selected_faces.clear()

    def selection_mask(self) -> np.ndarray:
        """Return a boolean mask indexed by the mesh's triangle indices."""
        if self._mesh is None:
            return np.zeros(0, dtype=bool)
        mask = np.zeros(len(self._mesh.faces), dtype=bool)
        if self._selected_faces:
            mask[list(self._selected_faces)] = True
        return mask
