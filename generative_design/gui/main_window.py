"""Main window for loading and interactively selecting model faces."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtGui import QCloseEvent, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressDialog,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
import pyvista as pv
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker
import trimesh

from generative_design.core import (
    connected_face_group,
    connected_smooth_face_group,
    FixedConstraint,
    ForceLoad,
    MeshRefinementError,
    ModelDocument,
    PressureLoad,
    RadialBearingLoad,
    SelectionMode,
    Study,
    TorqueLoad,
    point_in_polygon,
    subdivide_mesh,
)
from generative_design.core.study import StudyCondition
from generative_design.core.selection import selected_bore_diameters
from generative_design.core.pipeline import (
    AUTO_COARSE_TO_FINE_MIN_VOXELS,
    MeshOptimizationResult,
    ResolutionStudyEntry,
)
from generative_design.io import (
    MeshExportError,
    ProjectVariant,
    export_mesh,
    load_project,
    load_mesh,
    load_study_assignment,
    mesh_geometry_hash,
    save_project,
    save_study_assignment,
)
from generative_design.io.mesh_loader import MeshLoadError
from generative_design.gui.optimization_worker import (
    ResolutionStudyWorker,
    StudyOptimizationWorker,
)
from generative_design.solver import (
    IterationProgress,
    Material,
    OptimizationOptions,
    OptimizationResult,
    generic_material,
    material_preset,
)
from generative_design.solver.resources import (
    estimate_grid_shape,
    estimate_solver_memory,
    maximum_safe_voxel_cells,
)


@dataclass(frozen=True)
class _OptimizationVariant:
    """One optimized mesh and its comparison metrics."""

    name: str
    mesh: trimesh.Trimesh
    result: OptimizationResult
    solver_seconds: float = 0.0
    voxel_grid_shape: tuple[int, int, int] = (0, 0, 0)
    voxel_size_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    verification: OptimizationResult | None = None


def _best_compliant_variant(variants, target: float, tolerance: float) -> int | None:
    """Choose the lowest compliance among the two volume-compliant final variants."""
    eligible = []
    for index, variant in enumerate(variants):
        result = variant.result
        volume = variant.mesh.metadata.get("design_volume_fraction", result.volume_fraction)
        if (
            np.isfinite(result.compliance)
            and np.isfinite(volume)
            and abs(volume - target) <= tolerance
            and abs(result.volume_fraction - target) <= tolerance
        ):
            eligible.append((result.compliance, index))
    return min(eligible)[1] if eligible else None


class _LassoOverlay(QWidget):
    """Draw the in-progress lasso over the model viewport."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._points: list[tuple[int, int]] = []
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        parent.installEventFilter(self)
        self.setGeometry(parent.rect())
        self.hide()

    def set_points(self, points: list[tuple[int, int]]) -> None:
        self._points = points
        self.setVisible(len(points) > 1)
        self.update()

    def paintEvent(self, _event) -> None:
        if len(self._points) < 2:
            return
        ratio = self.devicePixelRatioF()
        points = [
            (x / ratio, self.height() - y / ratio) for x, y in self._points
        ]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#ff8c32"), 2))
        for start, end in zip(points, points[1:]):
            painter.drawLine(*start, *end)
        if len(points) > 2:
            painter.drawLine(*points[-1], *points[0])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parentWidget().rect())
            self.raise_()
        return super().eventFilter(watched, event)


class _NoWheelComboBox(QComboBox):
    """Prevent accidental selection changes while scrolling the study panel."""

    def wheelEvent(self, event) -> None:
        event.ignore()


class MainWindow(QMainWindow):
    """Window containing the model viewer and face-selection controls."""

    _FEATURE_EDGE_ANGLE = 35.0

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Generative Design — M5")
        self.resize(1100, 760)
        self.document = ModelDocument()
        self.study = Study(0)
        self._surface: pv.PolyData | None = None
        self._model_actor = None
        self._preview_actor = None
        self._preview_label_actor = None
        self._feature_edges_actor = None
        self._force_vector_actors = []
        self._editing_condition_index: int | None = None
        self._selection_enabled = False
        self._mouse_press_position: tuple[int, int] | None = None
        self._suppress_shift_drag = False
        self._selection_pointer_active = False
        self._gesture_active = False
        self._gesture_points: list[tuple[int, int]] = []
        self._gesture_faces: set[int] = set()
        self._gesture_remove = False
        self._last_brush_position: tuple[int, int] | None = None
        self._worker: StudyOptimizationWorker | None = None
        self._resolution_worker: ResolutionStudyWorker | None = None
        self._progress_dialog: QProgressDialog | None = None
        self._progress_started_at: float | None = None
        self._open_action = None
        self._save_assignment_action = None
        self._open_project_action = None
        self._save_project_action = None
        self._variants: list[_OptimizationVariant] = []
        self._face_refinement_mm: float | None = None
        self._fields: dict[str, QLineEdit] = {}

        self.plotter = QtInteractor(self)
        self.plotter.installEventFilter(self)
        self._lasso_overlay = _LassoOverlay(self.plotter)
        self._lasso_overlay.raise_()
        self.plotter.set_background("#202830")
        self.plotter.add_axes()
        self.plotter.iren.interactor.GetInteractorStyle().SetEnabled(True)
        self._build_study_panel()

        central = QWidget(self)
        layout = QHBoxLayout(central)
        layout.addWidget(self.plotter, stretch=1)
        self.setCentralWidget(central)

        toolbar = QToolBar("Modell", self)
        toolbar.setMovable(False)
        self._open_action = toolbar.addAction("Modell öffnen…", self._open_model)
        toolbar.addAction("Zuordnung laden…", self._load_assignment)
        self._save_assignment_action = toolbar.addAction(
            "Zuordnung speichern…", self._save_assignment
        )
        self._save_assignment_action.setEnabled(False)
        self._open_project_action = toolbar.addAction(
            "Projekt öffnen…", self._open_project
        )
        self._save_project_action = toolbar.addAction(
            "Projekt speichern…", self._save_project
        )
        self._save_project_action.setEnabled(False)
        toolbar.addAction("Modell exportieren…", self._export_current_mesh)
        self.addToolBar(toolbar)
        self.addToolBarBreak()

        self.statusBar().showMessage(
            "STL, OBJ oder STEP öffnen. Linke Maustaste: drehen; Mausrad: zoomen."
        )

    def _build_study_panel(self) -> None:
        """Create the role selector, condition forms, and study condition list."""
        self._select_button = QPushButton("Flächen auswählen: Aus")
        self._select_button.setCheckable(True)
        self._select_button.setEnabled(False)
        self._select_button.toggled.connect(self._set_selection_enabled)

        self._interaction_mode = _NoWheelComboBox()
        self._interaction_mode.addItem("Einzelfläche", "face")
        self._interaction_mode.addItem("Flächengruppe", "group")
        self._interaction_mode.addItem("Lasso", "lasso")
        self._interaction_mode.addItem("Pinsel", "brush")
        self._interaction_mode.addItem("Lochflächen", "hole")

        self._max_face_edge_field = QLineEdit("5")
        self._max_face_edge_field.setObjectName("maximum_face_edge_mm")
        self._fields["maximum_face_edge_mm"] = self._max_face_edge_field
        self._refine_button = QPushButton("Unterteilen")
        self._refine_button.setEnabled(False)
        self._refine_button.clicked.connect(self._refine_faces)
        refinement_form = QFormLayout()
        refinement_form.addRow("Max. Kantenlänge (mm)", self._max_face_edge_field)
        refinement_box = QWidget(self)
        refinement_layout = QVBoxLayout(refinement_box)
        refinement_layout.setContentsMargins(0, 0, 0, 0)
        refinement_layout.addLayout(refinement_form)
        refinement_layout.addWidget(self._refine_button)
        refinement_help = QLabel(
            "Teilt nur längere Kanten; Flächenauswahl und Randbedingungen bleiben erhalten."
        )
        refinement_help.setWordWrap(True)
        refinement_layout.addWidget(refinement_help)

        self._clear_button = QPushButton("Auswahl löschen")
        self._clear_button.setEnabled(False)
        self._clear_button.clicked.connect(self._clear_selection)

        self._selection_label = QLabel("Aktuelle Auswahl: 0 Dreiecke")
        self._selection_label.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self._variant_selector = _NoWheelComboBox()
        self._variant_selector.addItem("Originalmodell", -1)
        self._variant_selector.currentIndexChanged.connect(self._variant_changed)
        self._compare_button = QPushButton("Varianten vergleichen…")
        self._compare_button.setEnabled(False)
        self._compare_button.clicked.connect(self._compare_variants)

        self._selection_mode = _NoWheelComboBox()
        self._selection_mode.addItem("Design Space", SelectionMode.DESIGN_SPACE)
        self._selection_mode.addItem("Preserve Geometry", SelectionMode.PRESERVE)
        self._selection_mode.addItem("Festlager", SelectionMode.FIXED)
        self._selection_mode.addItem("Kraft", SelectionMode.FORCE)
        self._selection_mode.addItem("Lagerlast (radial)", SelectionMode.RADIAL_FORCE)
        self._selection_mode.addItem("Druck", SelectionMode.PRESSURE)
        self._selection_mode.addItem("Drehmoment", SelectionMode.TORQUE)
        self._selection_mode.currentIndexChanged.connect(self._selection_mode_changed)

        self._condition_pages = QStackedWidget()
        self._mode_pages: dict[SelectionMode, int] = {}
        self._mode_pages[SelectionMode.DESIGN_SPACE] = self._add_info_page(
            "Ausgewählte Dreiecke werden als später ersetzbarer Design Space markiert."
        )
        self._mode_pages[SelectionMode.PRESERVE] = self._add_info_page(
            "Ausgewählte Dreiecke werden als zu erhaltende Geometrie markiert."
        )
        self._mode_pages[SelectionMode.FIXED] = self._add_info_page(
            "Alle Verschiebungen auf den ausgewählten Flächen werden festgehalten."
        )

        force_form = self._add_form_page()
        self._add_number_field(force_form, "Kraft (N)", "force_magnitude", "100")
        self._add_vector_fields(force_form, "force_direction", "Richtung (X, Y, Z)")
        self._mode_pages[SelectionMode.FORCE] = self._condition_pages.count() - 1

        pressure_form = self._add_form_page()
        self._add_number_field(
            pressure_form, "Druck (MPa)", "pressure_magnitude", "1"
        )
        self._mode_pages[SelectionMode.PRESSURE] = self._condition_pages.count() - 1

        torque_form = self._add_form_page()
        self._add_number_field(
            torque_form, "Drehmoment (N·mm)", "torque_magnitude", "1000"
        )
        self._add_vector_fields(torque_form, "torque_axis", "Achse (X, Y, Z)")
        self._mode_pages[SelectionMode.TORQUE] = self._condition_pages.count() - 1
        radial_form = self._add_form_page()
        self._add_number_field(
            radial_form, "Radialkraft (N)", "radial_force_magnitude", "100"
        )
        self._add_vector_fields(radial_form, "radial_axis", "Lochachse")
        self._add_vector_fields(
            radial_form, "radial_direction", "Resultierende Richtung"
        )
        self._set_vector_fields("radial_direction", (1.0, 0.0, 0.0))
        radial_help = QLabel(
            "Wähle die zylindrische Lochwand. Die Kraft wird radial auf der "
            "belasteten Lochhälfte verteilt."
        )
        radial_help.setWordWrap(True)
        radial_form.addRow(radial_help)
        self._mode_pages[SelectionMode.RADIAL_FORCE] = (
            self._condition_pages.count() - 1
        )
        self._load_case_selector = _NoWheelComboBox()
        self._load_case_selector.setEditable(True)
        self._load_case_selector.addItem("Lastfall 1")
        self._new_load_case_button = QPushButton("Neuer Lastfall")
        self._new_load_case_button.clicked.connect(self._add_load_case)
        load_case_row = QWidget(self)
        load_case_layout = QHBoxLayout(load_case_row)
        load_case_layout.setContentsMargins(0, 0, 0, 0)
        load_case_layout.addWidget(self._load_case_selector, stretch=1)
        load_case_layout.addWidget(self._new_load_case_button)

        self._apply_button = QPushButton("Auswahl übernehmen")
        self._apply_button.setEnabled(False)
        self._apply_button.clicked.connect(self._apply_selection)

        self._conditions_list = QListWidget()
        self._conditions_list.setMinimumHeight(120)
        self._conditions_list.currentRowChanged.connect(self._condition_row_changed)
        self._edit_condition_button = QPushButton("Bedingung bearbeiten")
        self._edit_condition_button.setEnabled(False)
        self._edit_condition_button.clicked.connect(self._edit_or_cancel_condition)
        self._remove_condition_button = QPushButton("Bedingung entfernen")
        self._remove_condition_button.setEnabled(False)
        self._remove_condition_button.clicked.connect(self._remove_condition)

        legend = QLabel(
            "Farben: grau Modell · blau Design Space · grün Erhalten · "
            "gelb Festlager · rot Kraft · orange radial · violett Druck · "
            "türkis Drehmoment · "
            "orange aktuelle Auswahl"
        )
        legend.setWordWrap(True)

        generation_form = QFormLayout()
        self._add_number_field(
            generation_form, "Voxelgröße (mm)", "voxel_size_mm", "2"
        )
        self._add_number_field(
            generation_form, "Filterradius (mm)", "filter_radius_mm", "4"
        )
        self._add_number_field(
            generation_form,
            "Max. Voxelzellen",
            "maximum_voxel_cells",
            "150000",
        )
        self._voxel_limit_preset = _NoWheelComboBox()
        self._voxel_limit_preset.addItem("Benutzerdefiniert", None)
        self._voxel_limit_preset.addItem("Schnell (50.000)", 50_000)
        self._voxel_limit_preset.addItem("Standard (150.000)", 150_000)
        self._voxel_limit_preset.addItem("Fein (500.000)", 500_000)
        self._voxel_limit_preset.setCurrentIndex(2)
        self._voxel_limit_preset.currentIndexChanged.connect(
            self._apply_voxel_limit_preset
        )
        self._fields["maximum_voxel_cells"].textEdited.connect(
            lambda _text: self._voxel_limit_preset.setCurrentIndex(0)
        )
        generation_form.addRow("Auflösungs-Preset", self._voxel_limit_preset)
        self._apply_voxel_limit_preset()
        self._voxel_grid_summary = QLabel("Gitter: noch kein Modell")
        self._voxel_grid_summary.setWordWrap(True)
        self._last_grid = None
        generation_form.addRow("Gitter / Limit", self._voxel_grid_summary)
        for key in ("voxel_size_mm", "maximum_voxel_cells"):
            self._fields[key].textChanged.connect(self._update_voxel_grid_summary)
        self._add_number_field(
            generation_form, "Designraum-Tiefe (mm)", "design_depth_mm", "4"
        )
        self._add_number_field(
            generation_form,
            "Ergebnisglättung (Voxel)",
            "smoothing_sigma_voxels",
            "0.8",
        )
        self._add_number_field(
            generation_form,
            "Mindestgröße Inseln (Voxel, Untergrenze)",
            "minimum_component_voxels",
            "1",
        )
        self._add_number_field(
            generation_form,
            "Mindestgröße Inseln (% Material)",
            "minimum_component_percent",
            "0.05",
        )
        self._add_number_field(
            generation_form,
            "Kleine Hohlräume füllen (Voxel)",
            "minimum_hole_voxels",
            "8",
        )
        self._add_number_field(
            generation_form,
            "Taubin-Glättung (Iterationen)",
            "taubin_iterations",
            "10",
        )
        self._add_number_field(
            generation_form,
            "Max. Taubin-Volumenverlust (%)",
            "taubin_max_volume_loss_percent",
            "2",
        )
        self._add_number_field(
            generation_form, "Volumenanteil (%)", "volume_percent", "35"
        )
        self._match_geometry_volume = QCheckBox("Geometrievolumen an Zielwert anpassen")
        self._match_geometry_volume.setChecked(True)
        self._match_geometry_volume.setToolTip(
            "Sucht einen Schwellwert für das tatsächliche Volumen im ausgeschnittenen "
            "Designraum. Erhaltene Geometrie bleibt außerhalb des Designraums unverändert. "
            "Bei unerreichbarem Ziel oder getrenntem Lastpfad wird ein Fehler angezeigt."
        )
        generation_form.addRow(self._match_geometry_volume)
        self._add_number_field(
            generation_form, "Volumentoleranz (Prozentpunkte)", "geometry_volume_tolerance", "0.5"
        )
        self._add_number_field(
            generation_form, "Max. Iterationen", "maximum_iterations", "80"
        )
        solver_settings = QSettings("GenerativeDesign", "VoxelOptimizer")
        direct_limit = str(
            solver_settings.value("solver/direct_dof_limit", 200_000)
        )
        self._add_number_field(
            generation_form,
            "Direktlöser bis DOFs",
            "direct_solver_dof_limit",
            direct_limit,
        )
        self._fields["direct_solver_dof_limit"].editingFinished.connect(
            self._save_direct_solver_limit
        )
        self._coarse_to_fine_checkbox = QCheckBox(
            "Coarse-to-Fine-Startwert und Referenz vergleichen"
        )
        self._coarse_to_fine_checkbox.stateChanged.connect(
            self._update_coarse_to_fine_controls
        )
        generation_form.addRow(self._coarse_to_fine_checkbox)
        self._extrusion_constraint = _NoWheelComboBox()
        self._extrusion_constraint.addItem("Frei 3D", None)
        self._extrusion_constraint.addItem("Extrusion entlang X", 0)
        self._extrusion_constraint.addItem("Extrusion entlang Y", 1)
        self._extrusion_constraint.addItem("Extrusion entlang Z", 2)
        generation_form.addRow("Fertigungs-Constraint", self._extrusion_constraint)
        self._extrusion_2d_checkbox = QCheckBox("2D-Ebenspannung (Näherung), falls geeignet")
        self._extrusion_2d_checkbox.setChecked(False)
        self._extrusion_2d_checkbox.setToolTip(
            "Für prismatische Extrusionen mit durchgehender Lagerung und gleichmäßig "
            "verteilten ebenen Lasten. Lager und Last werden bei geprüften "
            "Flächen über die Dicke projiziert. Sonst wird mit Angabe des "
            "Grundes 3D gerechnet. Ebenspannung ist eine Näherung für dünne Bauteile; "
            "2D und 3D-Voxelmodell können deutlich unterschiedliche Ergebnisse liefern."
        )
        generation_form.addRow(self._extrusion_2d_checkbox)
        self._add_number_field(
            generation_form, "Grobrasterfaktor (0–1)", "coarse_scale", "0.5"
        )
        self._add_number_field(
            generation_form,
            "SIMP-Verfeinerung (Iterationen)",
            "refinement_iterations",
            "15",
        )
        self._update_coarse_to_fine_controls()
        self._material_selector = _NoWheelComboBox()
        for label, key in (
            ("Generisch", "generic"),
            ("PLA (Näherungswert)", "pla"),
            ("PETG (Näherungswert)", "petg"),
            ("Aluminium (Näherungswert)", "aluminum"),
            ("Stahl (Näherungswert)", "steel"),
            ("Eigene Werte", "custom"),
        ):
            self._material_selector.addItem(label, key)
        self._material_selector.currentIndexChanged.connect(
            self._update_material_controls
        )
        generation_form.addRow("Materialmodell", self._material_selector)
        self._add_number_field(generation_form, "E-Modul (MPa)", "custom_young", "210000")
        self._add_number_field(generation_form, "Poissonzahl", "custom_poisson", "0.3")
        self._add_number_field(generation_form, "Dichte (kg/m³)", "custom_density", "7850")
        self._add_number_field(
            generation_form, "Streckgrenze (MPa)", "custom_yield", "250"
        )
        self._update_material_controls()
        generation_box = QWidget(self)
        generation_box.setLayout(generation_form)
        self._generate_button = QPushButton("Optimieren und Variante speichern")
        self._generate_button.setEnabled(False)
        self._generate_button.clicked.connect(self._start_optimization)
        self._resolution_button = QPushButton("Auflösung 2 / 1,5 / 1 mm vergleichen")
        self._resolution_button.setEnabled(False)
        self._resolution_button.clicked.connect(self._start_resolution_study)
        self._resolution_include_fine = QCheckBox("Auflösungsstudie um 0,75 mm ergänzen")
        self._resolution_include_fine.setToolTip(
            "Rechnet zusätzlich mit 0,75 mm. Bei nicht geeignetem 2D-Modell wird "
            "3D verwendet; das kann deutlich mehr Zeit und Speicher benötigen."
        )

        panel = QWidget(self)
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(QLabel("Flächenrolle"))
        panel_layout.addWidget(self._selection_mode)
        panel_layout.addWidget(self._condition_pages)
        panel_layout.addWidget(QLabel("Lastfall für die gewählten Lasten"))
        panel_layout.addWidget(load_case_row)
        panel_layout.addWidget(self._select_button)
        panel_layout.addWidget(QLabel("Auswahlwerkzeug"))
        panel_layout.addWidget(self._interaction_mode)
        panel_layout.addWidget(QLabel("Große Dreiecksflächen unterteilen"))
        panel_layout.addWidget(refinement_box)
        selection_help = QLabel(
            "Mit Shift auswählen: klicken oder ziehen, je nach Werkzeug. Ohne "
            "Shift bleibt die Kamera bedienbar. Shift verschiebt die Kamera nicht. "
            "Lasso wählt Flächenmittelpunkte im Umriss; Lochflächen per Klick auf "
            "eine sichtbare Innenwand."
        )
        selection_help.setWordWrap(True)
        panel_layout.addWidget(selection_help)
        panel_layout.addWidget(self._clear_button)
        panel_layout.addWidget(self._selection_label)
        panel_layout.addWidget(self._apply_button)
        panel_layout.addWidget(QLabel("Modell / Ergebnisvariante"))
        panel_layout.addWidget(self._variant_selector)
        panel_layout.addWidget(self._compare_button)
        panel_layout.addWidget(QLabel("Randbedingungen und Lasten"))
        panel_layout.addWidget(self._conditions_list)
        panel_layout.addWidget(self._edit_condition_button)
        panel_layout.addWidget(self._remove_condition_button)
        panel_layout.addWidget(
            QLabel("Kraftpfeile zeigen die Richtung; ihre Länge skaliert relativ zur größten Kraft.")
        )
        panel_layout.addWidget(legend)
        panel_layout.addWidget(QLabel("Voxeloptimierung"))
        panel_layout.addWidget(
            QLabel(
                "Die gewählten Design-Space-Flächen werden mit der angegebenen "
                "Tiefe ins Volumen fortgesetzt."
            )
        )
        panel_layout.addWidget(generation_box)
        voxel_limit_help = QLabel(
            "Höhere Zelllimits erhöhen Speicherbedarf und Rechenzeit. "
            "Glättung 0 deaktiviert die Nachbearbeitung; stärkere Glättung kann "
            "kleine Details entfernen."
        )
        voxel_limit_help.setWordWrap(True)
        panel_layout.addWidget(voxel_limit_help)
        panel_layout.addWidget(self._generate_button)
        panel_layout.addWidget(self._resolution_button)
        panel_layout.addWidget(self._resolution_include_fine)
        panel_layout.addStretch(1)

        self._set_setting_tooltips()
        self._selection_mode_changed()
        self._study_dock = QDockWidget("Studie einrichten", self)
        self._study_dock.setObjectName("studyDock")
        self._study_scroll_area = QScrollArea(self._study_dock)
        self._study_scroll_area.setWidgetResizable(True)
        self._study_scroll_area.setWidget(panel)
        self._study_dock.setWidget(self._study_scroll_area)
        self._study_dock.setMinimumWidth(300)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._study_dock)

    @staticmethod
    def _tip(description: str, *hints: str) -> str:
        """Format a tooltip as a description followed by short usage hints."""
        body = f"<b>{description}</b>"
        if hints:
            body += "<br>" + "<br>".join(f"• {hint}" for hint in hints)
        return f"<div style='max-width: 380px'>{body}</div>"

    def _set_setting_tooltips(self) -> None:
        tip = self._tip
        direction_hint = (
            "Nur das Verhältnis der drei Komponenten zählt: (0, -1, 0) und "
            "(0, -5, 0) sind gleich."
        )
        axis_hint = "Achse des Lochs, z. B. (0, 0, 1) für ein Loch in Z-Richtung."
        perpendicular_hint = (
            "Muss senkrecht zur Lochachse stehen, sonst wird die Last abgelehnt."
        )
        field_tooltips = {
            "maximum_face_edge_mm": tip(
                "Längere Dreieckskanten werden vor der Auswahl unterteilt.",
                "Richtwert: etwa 1× Voxelgröße, damit Lochwände und Lasteinleitung fein genug aufgelöst sind.",
                "Kleiner = genauere Flächenauswahl, aber deutlich mehr Dreiecke und langsamere Darstellung.",
                "Nur einmal pro Modell möglich; vor dem Zuweisen von Rollen ausführen.",
            ),
            "force_magnitude": tip(
                "Resultierende Kraft in Newton, verteilt auf die gewählten Flächen.",
                "Bei linearer FEM ändert eine größere Kraft vor allem Spannung und Verschiebung, kaum die Form.",
                "Mehrere Lasten im selben Lastfall wirken gleichzeitig.",
            ),
            "force_direction_x": tip("X-Anteil der Kraftrichtung.", direction_hint),
            "force_direction_y": tip("Y-Anteil der Kraftrichtung.", direction_hint),
            "force_direction_z": tip("Z-Anteil der Kraftrichtung.", direction_hint),
            "pressure_magnitude": tip(
                "Gleichmäßiger Druck in MPa (N/mm²) auf die gewählten Flächen.",
                "Kraft = Druck × Fläche; 1 MPa auf 100 mm² ergibt 100 N.",
                "Nur positive Werte; der Druck wirkt gegen die Fläche.",
            ),
            "torque_magnitude": tip(
                "Drehmoment in N·mm um die angegebene Achse.",
                "1 N·m = 1000 N·mm.",
                "Wähle Flächen rund um die Drehachse (z. B. einen Flansch), nicht eine einzelne Kante.",
            ),
            "torque_axis_x": tip("X-Anteil der Drehachse.", direction_hint),
            "torque_axis_y": tip("Y-Anteil der Drehachse.", direction_hint),
            "torque_axis_z": tip("Z-Anteil der Drehachse.", direction_hint),
            "radial_force_magnitude": tip(
                "Radialkraft in Newton auf die belastete Hälfte der Lochwand.",
                "Simuliert eine Schraube oder Welle im Loch, die in eine Richtung drückt.",
            ),
            "radial_axis_x": tip("X-Anteil der Lochachse.", axis_hint),
            "radial_axis_y": tip("Y-Anteil der Lochachse.", axis_hint),
            "radial_axis_z": tip("Z-Anteil der Lochachse.", axis_hint),
            "radial_direction_x": tip("X-Anteil der Kraftrichtung.", perpendicular_hint),
            "radial_direction_y": tip("Y-Anteil der Kraftrichtung.", perpendicular_hint),
            "radial_direction_z": tip("Z-Anteil der Kraftrichtung.", perpendicular_hint),
            "voxel_size_mm": tip(
                "Kantenlänge einer Rechenzelle in mm.",
                "Richtwert: mindestens 3–4 Voxel über die dünnste gewünschte Stegbreite.",
                "Kleiner = feinere, organischere Form, aber Rechenzeit und RAM wachsen etwa mit 1/Größe³.",
                "Größer = schneller, aber grobe Kanten; dünne Stege können verschwinden.",
            ),
            "filter_radius_mm": tip(
                "Glättungsradius des Dichtefilters; steuert die minimale Stegbreite.",
                "Muss mindestens eine Voxelgröße betragen; Richtwert: 2–3× Voxelgröße.",
                "Größer = dickere, glattere Stege, weniger Details und Löcher.",
                "Kleiner = feine Verästelungen, aber Schachbrett-Muster und Splitter möglich.",
            ),
            "maximum_voxel_cells": tip(
                "Obergrenze für die Anzahl der Rechenzellen.",
                "Richtwerte: 50.000 schnell, 150.000 Standard, 500.000 fein.",
                "Höher = mehr Detail, aber mehr RAM und Zeit; ein Speichercheck warnt vor dem Start.",
            ),
            "design_depth_mm": tip(
                "Wie tief der markierte Design Space ins Bauteil hinein fortgesetzt wird.",
                "Richtwert: mindestens 2 Voxel; bei Platten etwa die Plattendicke.",
                "Zu klein = nur eine dünne Haut als Design Space; zu groß = unnötig viele Zellen.",
            ),
            "smoothing_sigma_voxels": tip(
                "Glättung der extrahierten 2D-Kontur, in Voxeln; das Dichtefeld bleibt unverändert.",
                "Richtwert: 0,5–1,0; 0 = aus.",
                "Größer = glattere Kontur, aber dünne Stege und kleine Details können verändert werden.",
                "Beim 3D-Fallback wird keine Konturglättung angewandt.",
            ),
            "minimum_component_voxels": tip(
                "Absolute Untergrenze für die relative Mindestgröße, in Voxeln.",
                "Richtwert: 1; der größere Wert aus Untergrenze und Prozentangabe gilt.",
                "Inseln mit Anbindung an Lager oder Last bleiben erhalten.",
            ),
            "minimum_component_percent": tip(
                "Mindestgröße einer Insel relativ zu den Materialvoxeln im Designraum am jeweiligen Schwellwert.",
                "Startwert: 0,05 %; bei 10.000 Materialvoxeln entspricht das 5 Voxeln.",
                "Größer entfernt mehr Splitter, kann aber kleine Strukturen entfernen; 0 deaktiviert den relativen Anteil.",
            ),
            "minimum_hole_voxels": tip(
                "Geschlossene Hohlräume bis zu dieser Voxelzahl werden gefüllt.",
                "Richtwert: 5–30; 0 = nichts füllen.",
                "Größer = weniger Mikro-Löcher, aber auch gewollte kleine Aussparungen können verschwinden.",
            ),
            "geometry_volume_tolerance": tip(
                "Maximale absolute Abweichung vom Zielanteil des ausgeschnittenen Designraums.",
                "Richtwert: 0,5 Prozentpunkte; bei 35 % Ziel also 34,5–35,5 %.",
                "Kleiner = genauer, aber die Suche kann wegen Auflösung und Lastpfaden scheitern.",
            ),
            "taubin_iterations": tip(
                "Anzahl der Taubin-Teilschritte auf dem erzeugten Netz.",
                "Richtwert: 5–20; 0 = aus.",
                "Ein Schritt wird durch den Gegenschritt ausgeglichen; ungerade Zahlen werden auf ein vollständiges Paar aufgerundet.",
                "Mehr = glatter, aber Kanten und Stege können verändert werden.",
            ),
            "taubin_max_volume_loss_percent": tip(
                "Maximal erlaubter Volumenverlust des gesamten Netzes gegenüber vor Taubin.",
                "Standard 2 %; geprüft wird nach jedem vollständigen Schrittpaar. 0 erlaubt keinen Verlust.",
                "Bei Überschreitung wird die Glättung reduziert oder beendet; das Ergebnis kann weniger glatt sein.",
                "Unabhängig von der Volumentoleranz des Designraums.",
            ),
            "volume_percent": tip(
                "Zielanteil des Materials im Design Space in Prozent.",
                "Richtwert: 20–50 %.",
                "Kleiner = leichter, aber weniger steif; bei zu wenig Material kann die Verbindung zwischen Lager und Last abreißen.",
                "Größer = steifer und robuster, aber weniger Leichtbau.",
            ),
            "maximum_iterations": tip(
                "Maximale Anzahl der Optimierungsschritte.",
                "Richtwert: 80–150; der Lauf stoppt früher, wenn er konvergiert.",
                "Zu klein = unfertige, graue Struktur; mehr bringt nach der Konvergenz nichts.",
            ),
            "direct_solver_dof_limit": tip(
                "Bis zu dieser Zahl freier Freiheitsgrade wird der Direktlöser genutzt, darüber AMG-PCG.",
                "Standard: 200.000; der Wert wird in den Einstellungen gespeichert.",
                "Aus Plattenmessungen abgeleiteter Richtwert, keine universelle Grenze; Direktlöser brauchen mehr RAM.",
            ),
            "coarse_scale": tip(
                "Größe des Grobgitters relativ zum feinen Gitter (nur bei Coarse-to-Fine-Vergleich).",
                "Zwischen 0 und 1; Richtwert: 0,5.",
                "Kleiner = sehr schneller Vorlauf, aber ungenauerer Startwert; 1 = kein Vorteil.",
            ),
            "refinement_iterations": tip(
                "Iterationen auf dem feinen Gitter nach dem Grobstart (nur bei Coarse-to-Fine-Vergleich).",
                "Zwischen 1 und der maximalen Iterationszahl; Richtwert: 15–30.",
                "Mehr = genauer, aber langsamer.",
            ),
            "custom_young": tip(
                "Elastizitätsmodul in MPa.",
                "Stahl ≈ 210.000, Aluminium ≈ 70.000, PLA ≈ 3.500.",
                "Skaliert nur Verschiebung und Spannung, kaum die optimierte Form.",
            ),
            "custom_poisson": tip(
                "Querkontraktionszahl.",
                "Muss zwischen 0 und 0,5 liegen; Metalle ≈ 0,3, Kunststoffe 0,35–0,40.",
            ),
            "custom_density": tip(
                "Dichte in kg/m³.",
                "Stahl ≈ 7850, Aluminium ≈ 2700, PLA ≈ 1250; wird für die Masse benötigt.",
            ),
            "custom_yield": tip(
                "Streckgrenze in MPa.",
                "Sicherheitsfaktor = Streckgrenze / maximale von-Mises-Spannung; Richtwert ≥ 1,5–2.",
                "Bei 3D-gedruckten Teilen liegt der Wert meist deutlich unter dem Datenblatt.",
            ),
        }
        for key, field in self._fields.items():
            field.setToolTip(
                field_tooltips.get(key, tip("Einstellung für die Studie."))
            )

        self._interaction_mode.setToolTip(
            tip(
                "Auswahlwerkzeug für Dreiecksflächen.",
                "Mit gehaltener Shift-Taste klicken oder ziehen; ohne Shift bleibt die Kamera frei.",
                "Flächengruppe: eine zusammenhängende Fläche; Lochflächen: alle Flächen innerhalb eines Lochs.",
                "Pinsel: für große Flächen; Lasso: für unregelmäßige Bereiche.",
            )
        )
        self._selection_mode.setToolTip(
            tip(
                "Rolle der ausgewählten Flächen.",
                "Für eine Optimierung sind mindestens Design Space, ein Festlager und eine Last nötig.",
                "Preserve-Geometrie bleibt unverändert, z. B. Schraubenaugen und Anschlussflächen.",
            )
        )
        self._load_case_selector.setToolTip(
            tip(
                "Lastfall für die nächste Last.",
                "Lasten im gleichen Lastfall wirken gemeinsam; verschiedene Lastfälle werden getrennt berechnet und gewichtet.",
            )
        )
        self._variant_selector.setToolTip(
            tip(
                "Zeigt das Original oder eine berechnete Variante im Viewport.",
                "Flächenauswahl und Bedingungen lassen sich nur am Original ändern.",
            )
        )
        self._coarse_to_fine_checkbox.setToolTip(
            tip(
                "Vergleicht Grobraster-Start, Verfeinerung und Referenz als drei Varianten.",
                "Nützlich, um Zeitgewinn und Qualität zu prüfen; braucht entsprechend mehr Rechenzeit.",
                "Ab etwa 50.000 Zellen wird der Grobstart bei normalen Läufen ohnehin automatisch verwendet.",
            )
        )
        self._extrusion_constraint.setToolTip(
            tip(
                "Fertigungseinschränkung für die Dichteverteilung.",
                "Frei 3D: beliebige räumliche Formen.",
                "Extrusion: Querschnitt bleibt entlang der Achse gleich — sinnvoll für flache Platten und Fräs- oder Laserteile; wähle die Dickenrichtung.",
            )
        )
        self._material_selector.setToolTip(
            tip(
                "Material für FEM-Prüfung, Masse und Sicherheitsfaktor.",
                "Preset-Werte sind Näherungen; für Festigkeitsnachweise eigene Werte eintragen.",
                "Die Form hängt kaum vom E-Modul ab, die Spannungen aber schon.",
            )
        )
        self._generate_button.setToolTip(
            tip(
                "Startet die Optimierung auf dem Originalmodell.",
                "Ist gerade eine Variante sichtbar, wird automatisch zum Original gewechselt.",
                "Läuft im Hintergrund; über den Dialog lässt sich abbrechen.",
            )
        )
        self._resolution_button.setToolTip(
            tip(
                "Rechnet dieselbe Studie bei 2, 1,5 und 1 mm Voxelgröße.",
                "Zeigt, ob das Ergebnis von der Auflösung abhängt; braucht deutlich mehr Zeit und RAM.",
            )
        )

    def _add_info_page(self, text: str) -> int:
        page = QWidget(self._condition_pages)
        layout = QVBoxLayout(page)
        label = QLabel(text)
        label.setWordWrap(True)
        layout.addWidget(label)
        layout.addStretch(1)
        self._condition_pages.addWidget(page)
        return self._condition_pages.count() - 1

    def _add_form_page(self) -> QFormLayout:
        page = QWidget(self._condition_pages)
        form = QFormLayout(page)
        self._condition_pages.addWidget(page)
        return form

    def _add_number_field(
        self, form: QFormLayout, label: str, key: str, default: str
    ) -> None:
        field = QLineEdit(default)
        field.setObjectName(key)
        if not hasattr(self, "_fields"):
            self._fields: dict[str, QLineEdit] = {}
        self._fields[key] = field
        form.addRow(label, field)

    def _apply_voxel_limit_preset(self) -> None:
        """Set a preset limit capped by the current free-memory budget."""
        requested_limit = self._voxel_limit_preset.currentData()
        if requested_limit is None:
            return
        safe_limit = maximum_safe_voxel_cells()
        selected_limit = min(int(requested_limit), safe_limit)
        self._fields["maximum_voxel_cells"].setText(str(selected_limit))
        if selected_limit < int(requested_limit):
            self._voxel_limit_preset.setToolTip(
                self._tip(
                    f"Durch das RAM-Budget auf {selected_limit:,} Zellen begrenzt "
                    f"(gewählt: {int(requested_limit):,}).",
                    "Schließe andere Programme oder wähle eine gröbere Voxelgröße.",
                )
            )
            self._voxel_limit_preset.setCurrentIndex(0)
        else:
            self._voxel_limit_preset.setToolTip(
                self._tip(
                    "Voreinstellung für das Zellenlimit.",
                    "Schnell für Tests, Standard für normale Läufe, Fein für das Endergebnis.",
                    "Wird vor dem Start zusätzlich gegen den freien Arbeitsspeicher geprüft.",
                )
            )

    def _save_direct_solver_limit(self) -> None:
        try:
            limit = int(self._fields["direct_solver_dof_limit"].text())
        except ValueError:
            return
        if limit < 0:
            return
        QSettings("GenerativeDesign", "VoxelOptimizer").setValue(
            "solver/direct_dof_limit", limit
        )

    def _confirm_memory_preflight(
        self,
        mesh: trimesh.Trimesh,
        voxel_sizes_mm: tuple[float, ...],
        max_voxel_cells: int,
        direct_solver_dof_limit: int,
    ) -> bool:
        """Warn before starting a grid estimated to exceed the safe RAM budget."""
        warnings: list[str] = []
        for voxel_size_mm in voxel_sizes_mm:
            shape = estimate_grid_shape(mesh.extents, voxel_size_mm)
            # The active free-DOF count is unknown before voxelization; the full
            # bounding-grid count cannot rule out selection of the direct solver.
            solver = "direct" if direct_solver_dof_limit > 0 else "amg"
            estimate = estimate_solver_memory(
                shape,
                voxel_size_mm,
                solver=solver,
            )
            if estimate.voxel_count > max_voxel_cells or not estimate.exceeds_budget:
                continue
            warnings.append(
                f"{voxel_size_mm:g} mm: Gitter {shape[0]}×{shape[1]}×{shape[2]} "
                f"({estimate.voxel_count:,} Zellen), geschätzter Spitzenbedarf "
                f"({'Direktlöser, falls gewählt' if solver == 'direct' else 'AMG'}) "
                f"{estimate.estimated_peak_bytes / 1024**3:.1f} GiB; "
                f"Budget {estimate.budget_bytes / 1024**3:.1f} GiB. "
                f"Empfohlene Voxelgröße mindestens "
                f"{estimate.recommended_voxel_size_mm:.2g} mm."
            )
        if not warnings:
            return True
        message = (
            "Der geschätzte Speicherbedarf überschreitet 70 % des verfügbaren "
            "RAM-Budgets. Eine gröbere Voxelgröße wird empfohlen.\n\n"
            + "\n".join(warnings)
        )
        buttons = QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        return (
            QMessageBox.warning(
                self,
                "Hoher Speicherbedarf",
                message,
                buttons,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

    def _update_coarse_to_fine_controls(self, *_args) -> None:
        enabled = self._coarse_to_fine_checkbox.isChecked()
        self._fields["coarse_scale"].setEnabled(enabled)
        self._fields["refinement_iterations"].setEnabled(enabled)

    def _update_material_controls(self, *_args) -> None:
        keys = ("custom_young", "custom_poisson", "custom_density", "custom_yield")
        selected = self._material_selector.currentData()
        previous = getattr(self, "_previous_material_key", None)
        if not hasattr(self, "_custom_material_values") or previous == "custom":
            self._custom_material_values = {key: self._fields[key].text() for key in keys}
        custom = selected == "custom"
        if custom:
            values = self._custom_material_values
        else:
            material = generic_material() if selected == "generic" else material_preset(selected)
            values = dict(zip(keys, (
                f"{material.young_modulus_mpa:g}",
                f"{material.poisson_ratio:g}",
                f"{material.density_kg_m3:g}",
                "–" if material.yield_strength_mpa is None else f"{material.yield_strength_mpa:g}",
            )))
        for key in keys:
            self._fields[key].setText(values[key])
            self._fields[key].setEnabled(custom)
        self._previous_material_key = selected

    def _update_voxel_grid_summary(self, *_args) -> None:
        if not hasattr(self, "_voxel_grid_summary"):
            return
        mesh = self.document.mesh
        if mesh is None:
            self._voxel_grid_summary.setText("Gitter: noch kein Modell")
            return
        try:
            pitch = self._read_number("voxel_size_mm")
            limit = int(self._fields["maximum_voxel_cells"].text())
            if limit < 1:
                raise ValueError("Invalid voxel limit.")
            actual = self._last_grid
            if actual is not None and actual[:3] == (id(mesh), pitch, limit):
                shape, spacing = actual[3], actual[4]
                self._voxel_grid_summary.setText(
                    f"Tatsächlich: {'×'.join(map(str, shape))} = {math.prod(shape):,} Zellen; "
                    f"{spacing[0]:g} mm; Limit {limit:,}"
                )
            else:
                shape = estimate_grid_shape(mesh.extents, pitch)
                self._voxel_grid_summary.setText(
                    f"Vorab geschätzt: {'×'.join(map(str, shape))} = {math.prod(shape):,} Zellen; "
                    f"angefordert {pitch:g} mm; Limit {limit:,}"
                )
        except ValueError:
            self._voxel_grid_summary.setText("Gitter: gültige Voxelgröße und Zellenlimit eingeben")

    def _add_vector_fields(
        self, form: QFormLayout, prefix: str, label: str
    ) -> None:
        defaults = ("0", "-1", "0") if prefix == "force_direction" else ("0", "0", "1")
        row = QWidget(self._condition_pages)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        for axis, value in zip("xyz", defaults):
            field = QLineEdit(value)
            field.setMaximumWidth(58)
            field.setObjectName(f"{prefix}_{axis}")
            column = QVBoxLayout()
            axis_label = QLabel(axis.upper())
            axis_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            column.addWidget(axis_label)
            column.addWidget(field)
            row_layout.addLayout(column)
            if not hasattr(self, "_fields"):
                self._fields: dict[str, QLineEdit] = {}
            self._fields[f"{prefix}_{axis}"] = field
        form.addRow(label, row)

    def _open_model(self) -> None:
        """Prompt for a model and replace the currently displayed mesh."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "3D-Modell öffnen",
            "",
            "3D-Modelle (*.stl *.obj *.step *.stp);;Alle Dateien (*)",
        )
        if not filename:
            return

        try:
            mesh = load_mesh(filename)
            self._cancel_condition_edit(clear_selection=False)
            self._face_refinement_mm = None
            self._clear_variants()
            self.document.set_mesh(mesh, Path(filename))
            self.study = Study(len(mesh.faces))
        except (MeshLoadError, ValueError, OSError) as exc:
            QMessageBox.critical(self, "Modell konnte nicht geladen werden", str(exc))
            return

        self._display_mesh()
        default_voxel_size = max(float(np.max(mesh.extents)) / 18.0, 1e-3)
        self._fields["voxel_size_mm"].setText(f"{default_voxel_size:.6g}")
        self._fields["filter_radius_mm"].setText(f"{2 * default_voxel_size:.6g}")
        self._fields["design_depth_mm"].setText(f"{2 * default_voxel_size:.6g}")
        self._max_face_edge_field.setText(f"{default_voxel_size:.6g}")
        self._update_model_controls()
        self._refresh_conditions_list()
        self.statusBar().showMessage(f"Geladen: {Path(filename).name}")

    def _save_assignment(self) -> None:
        """Save the current face roles and conditions for this model."""
        mesh = self.document.mesh
        model_path = self.document.source_path
        if mesh is None or model_path is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Flächenzuordnung speichern",
            "",
            "FEM-Zuordnung (*.femstudy.json);;JSON-Dateien (*.json)",
        )
        if not filename:
            return
        destination = Path(filename)
        if not destination.name.lower().endswith((".femstudy.json", ".json")):
            destination = destination.with_name(destination.name + ".femstudy.json")
        try:
            save_study_assignment(
                destination,
                model_path,
                mesh,
                self.study,
                max_face_edge_mm=self._face_refinement_mm,
            )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Zuordnung konnte nicht gespeichert werden", str(exc))
            return
        self.statusBar().showMessage(f"Zuordnung gespeichert: {destination.name}")

    def _save_project(self) -> None:
        """Save the complete model, study, settings, and result variants."""
        mesh = self.document.mesh
        if mesh is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Gesamtes Projekt speichern",
            "",
            "Generative-Design-Projekt (*.femproject)",
        )
        if not filename:
            return
        destination = Path(filename)
        if destination.suffix.lower() != ".femproject":
            destination = destination.with_name(destination.name + ".femproject")
        selected_variant = self._variant_selector.currentData()
        variants = tuple(
            ProjectVariant(
                name=item.name,
                mesh=item.mesh,
                result=item.result,
                solver_seconds=item.solver_seconds,
                voxel_grid_shape=item.voxel_grid_shape,
                voxel_size_mm=item.voxel_size_mm,
                verification=item.verification,
            )
            for item in self._variants
        )
        try:
            save_project(
                destination,
                mesh,
                self.document.source_path,
                self.study,
                self.document.selected_faces,
                self._face_refinement_mm,
                self._project_settings(),
                variants,
                -1 if selected_variant is None else int(selected_variant),
            )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(
                self, "Projekt konnte nicht gespeichert werden", str(exc)
            )
            return
        self.statusBar().showMessage(f"Projekt gespeichert: {destination.name}")

    def _open_project(self) -> None:
        """Restore a complete, self-contained optimization project."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Gesamtes Projekt öffnen",
            "",
            "Generative-Design-Projekt (*.femproject);;Alle Dateien (*)",
        )
        if not filename:
            return
        try:
            project = load_project(filename)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Projekt konnte nicht geöffnet werden", str(exc))
            return

        model_path = Path(project.source_path) if project.source_path else Path(filename)
        self._cancel_condition_edit(clear_selection=False)
        self.document.set_mesh(project.mesh, model_path)
        if project.selected_faces:
            self.document.set_selected_faces(set(project.selected_faces))
        self.study = project.study
        self._face_refinement_mm = project.face_refinement_mm
        self._clear_variants()
        self._variants = [
            _OptimizationVariant(
                name=item.name,
                mesh=item.mesh,
                result=item.result,
                solver_seconds=item.solver_seconds,
                voxel_grid_shape=item.voxel_grid_shape,
                voxel_size_mm=item.voxel_size_mm,
                verification=item.verification,
            )
            for item in project.variants
        ]
        self._variant_selector.blockSignals(True)
        self._variant_selector.clear()
        self._variant_selector.addItem("Originalmodell", -1)
        for index, variant in enumerate(self._variants):
            self._variant_selector.addItem(variant.name, index)
        self._variant_selector.setCurrentIndex(project.selected_variant_index + 1)
        self._variant_selector.blockSignals(False)
        self._compare_button.setEnabled(bool(self._variants))
        self._apply_project_settings(project.settings)
        self._refresh_conditions_list()
        self._refresh_selection()
        self._update_model_controls()
        self._variant_changed()
        self.statusBar().showMessage(f"Projekt geladen: {Path(filename).name}")

    def _project_settings(self) -> dict[str, object]:
        selection_mode = self._selection_mode.currentData()
        fields = {key: field.text() for key, field in self._fields.items()}
        if self._material_selector.currentData() != "custom":
            fields.update(self._custom_material_values)
        return {
            "fields": fields,
            "combos": {
                "interaction_mode": self._interaction_mode.currentData(),
                "selection_mode": (
                    selection_mode.value if isinstance(selection_mode, SelectionMode)
                    else None
                ),
                "load_case": self._load_case_selector.currentText(),
                "voxel_limit_preset": self._voxel_limit_preset.currentData(),
                "extrusion_constraint": self._extrusion_constraint.currentData(),
                "material": self._material_selector.currentData(),
            },
            "coarse_to_fine": self._coarse_to_fine_checkbox.isChecked(),
            "extrusion_2d": self._extrusion_2d_checkbox.isChecked(),
            "match_geometry_volume": self._match_geometry_volume.isChecked(),
            "resolution_include_fine": self._resolution_include_fine.isChecked(),
        }

    def _apply_project_settings(self, settings: dict[str, object]) -> None:
        combos = settings.get("combos", {})
        if isinstance(combos, dict):
            combo_fields = {
                "interaction_mode": self._interaction_mode,
                "voxel_limit_preset": self._voxel_limit_preset,
                "extrusion_constraint": self._extrusion_constraint,
                "material": self._material_selector,
            }
            for key, combo in combo_fields.items():
                if key in combos:
                    index = combo.findData(combos[key])
                    if index >= 0:
                        combo.setCurrentIndex(index)
            saved_mode = combos.get("selection_mode")
            try:
                mode = SelectionMode(saved_mode)
            except (TypeError, ValueError):
                mode = None
            if mode is not None:
                index = self._selection_mode.findData(mode)
                if index >= 0:
                    self._selection_mode.setCurrentIndex(index)
            load_case = combos.get("load_case")
            if isinstance(load_case, str):
                self._load_case_selector.setCurrentText(load_case)

        coarse_to_fine = settings.get("coarse_to_fine")
        if isinstance(coarse_to_fine, bool):
            self._coarse_to_fine_checkbox.setChecked(coarse_to_fine)
        extrusion_2d = settings.get("extrusion_2d", False)
        if isinstance(extrusion_2d, bool):
            self._extrusion_2d_checkbox.setChecked(extrusion_2d)
        match_geometry_volume = settings.get("match_geometry_volume", False)
        if isinstance(match_geometry_volume, bool):
            self._match_geometry_volume.setChecked(match_geometry_volume)
        resolution_include_fine = settings.get("resolution_include_fine", False)
        if isinstance(resolution_include_fine, bool):
            self._resolution_include_fine.setChecked(resolution_include_fine)
        fields = settings.get("fields", {})
        if isinstance(fields, dict):
            if "geometry_volume_tolerance" not in fields:
                self._fields["geometry_volume_tolerance"].setText("0.5")
            if "minimum_component_percent" not in fields:
                self._fields["minimum_component_percent"].setText("0.05")
            if "taubin_max_volume_loss_percent" not in fields:
                self._fields["taubin_max_volume_loss_percent"].setText("2")
            for key, value in fields.items():
                if key in self._fields and isinstance(value, str):
                    self._fields[key].setText(value)
            material_keys = ("custom_young", "custom_poisson", "custom_density", "custom_yield")
            if all(key in self._fields for key in material_keys):
                self._custom_material_values = {
                    key: self._fields[key].text() for key in material_keys
                }
                self._previous_material_key = None
        if self._voxel_limit_preset is not None:
            preset = self._voxel_limit_preset.currentData()
            if preset is not None and self._fields["maximum_voxel_cells"].text() != str(preset):
                self._voxel_limit_preset.setCurrentIndex(0)
        self._update_coarse_to_fine_controls()
        self._update_material_controls()

    def _load_assignment(self) -> None:
        """Load a saved face assignment and its matching model."""
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Flächenzuordnung laden",
            "",
            "FEM-Zuordnung (*.femstudy.json *.json);;Alle Dateien (*)",
        )
        if not filename:
            return
        try:
            assignment = load_study_assignment(filename)
            mesh = load_mesh(assignment.model_path)
            if assignment.max_face_edge_mm is not None:
                mesh, _ = subdivide_mesh(mesh, assignment.max_face_edge_mm)
            if len(mesh.faces) != assignment.study.face_count:
                raise ValueError("Die Flächenanzahl des Modells stimmt nicht mit der Zuordnung überein.")
            if mesh_geometry_hash(mesh) != assignment.geometry_hash:
                raise ValueError(
                    "Die Modellgeometrie stimmt nicht mit der gespeicherten Zuordnung überein."
                )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Zuordnung konnte nicht geladen werden", str(exc))
            return

        self._clear_variants()
        self._cancel_condition_edit(clear_selection=False)
        self.document.set_mesh(mesh, assignment.model_path)
        self._face_refinement_mm = assignment.max_face_edge_mm
        self.study = assignment.study
        self._display_mesh()
        self._update_model_controls()
        default_voxel_size = max(float(np.max(mesh.extents)) / 18.0, 1e-3)
        self._fields["voxel_size_mm"].setText(f"{default_voxel_size:.6g}")
        self._fields["filter_radius_mm"].setText(f"{2 * default_voxel_size:.6g}")
        self._fields["design_depth_mm"].setText(f"{2 * default_voxel_size:.6g}")
        edge_limit = self._face_refinement_mm or default_voxel_size
        self._max_face_edge_field.setText(f"{edge_limit:.6g}")
        self._refresh_conditions_list()
        self.statusBar().showMessage(f"Zuordnung geladen: {Path(filename).name}")

    def _display_mesh(self) -> None:
        """Create a PyVista surface and reset the camera to frame the model."""
        mesh = self._current_mesh()
        if mesh is None:
            return

        if self._feature_edges_actor is not None:
            self.plotter.remove_actor(self._feature_edges_actor, render=False)
            self._feature_edges_actor = None
        self._remove_intermediate_preview()
        self._remove_force_vector_actors()
        if self._model_actor is not None:
            self.plotter.remove_actor(self._model_actor, render=False)
        faces = np.column_stack(
            (np.full(len(mesh.faces), 3, dtype=np.int64), mesh.faces)
        ).ravel()
        self._surface = pv.PolyData(mesh.vertices, faces)
        is_original = self._variant_selector.currentData() == -1
        roles = (
            self.study.face_role_codes(self.document.selected_faces)
            if is_original
            else np.zeros(len(mesh.faces), dtype=np.uint8)
        )
        self._surface.cell_data["role"] = roles
        self._model_actor = self.plotter.add_mesh(
            self._surface,
            scalars="role",
            preference="cell",
            cmap=[
                "#c5d2dc",
                "#ff8c32",
                "#4285f4",
                "#34a853",
                "#fbbc04",
                "#ea4335",
                "#a142f4",
                "#00a6a6",
                "#ff9800",
            ],
            clim=(0, 8),
            show_scalar_bar=False,
            smooth_shading=True,
            split_sharp_edges=True,
            feature_angle=self._FEATURE_EDGE_ANGLE,
            ambient=0.15,
            diffuse=0.8,
            specular=0.12,
            specular_power=24,
            render=False,
        )
        feature_edges = self._surface.extract_feature_edges(
            feature_angle=self._FEATURE_EDGE_ANGLE,
            boundary_edges=True,
            non_manifold_edges=True,
            feature_edges=True,
            manifold_edges=False,
        )
        if feature_edges.n_cells:
            self._feature_edges_actor = self.plotter.add_mesh(
                feature_edges,
                color="#18232b",
                line_width=1.5,
                lighting=False,
                pickable=False,
                name="model-feature-edges",
                render=False,
            )
        self._refresh_force_vectors()
        self.plotter.reset_camera()
        self.plotter.render()
        self._update_selection_label()

    def _current_mesh(self) -> trimesh.Trimesh | None:
        variant_index = self._variant_selector.currentData()
        if variant_index is not None and variant_index >= 0:
            if variant_index < len(self._variants):
                return self._variants[variant_index].mesh
            return None
        return self.document.mesh

    def _clear_variants(self) -> None:
        self._variants.clear()
        self._variant_selector.blockSignals(True)
        self._variant_selector.clear()
        self._variant_selector.addItem("Originalmodell", -1)
        self._variant_selector.blockSignals(False)
        self._compare_button.setEnabled(False)
        self._update_model_controls()

    def _variant_changed(self, *_args) -> None:
        is_original = self._variant_selector.currentData() == -1
        if not is_original and self._editing_condition_index is not None:
            self._cancel_condition_edit(clear_selection=True)
        if hasattr(self, "_select_button"):
            if not is_original and self._select_button.isChecked():
                self._select_button.setChecked(False)
            self._update_model_controls()
        self._display_mesh()

    def _update_model_controls(self) -> None:
        has_model = self.document.mesh is not None
        self._update_voxel_grid_summary()
        is_original = self._variant_selector.currentData() == -1
        self._select_button.setEnabled(has_model and is_original)
        self._clear_button.setEnabled(has_model and is_original)
        self._apply_button.setEnabled(has_model and is_original)
        self._generate_button.setEnabled(has_model)
        self._resolution_button.setEnabled(has_model and is_original)
        self._save_assignment_action.setEnabled(has_model)
        self._save_project_action.setEnabled(
            has_model
            and self._worker is None
            and self._resolution_worker is None
        )
        self._refine_button.setEnabled(
            has_model and is_original and self._face_refinement_mm is None
        )

    def _refine_faces(self) -> None:
        mesh = self.document.mesh
        source_path = self.document.source_path
        if mesh is None or source_path is None:
            return
        try:
            self._cancel_condition_edit(clear_selection=False)
            maximum_edge = self._read_number("maximum_face_edge_mm")
            refined_mesh, source_faces = subdivide_mesh(mesh, maximum_edge)
            remapped_study = self.study.remap_faces(source_faces)
            selected = self.document.selected_faces
            remapped_selection = {
                new_index
                for new_index, source_index in enumerate(source_faces)
                if int(source_index) in selected
            }
        except (ValueError, MeshRefinementError) as exc:
            QMessageBox.warning(self, "Unterteilung fehlgeschlagen", str(exc))
            return

        if len(refined_mesh.faces) == len(mesh.faces):
            QMessageBox.information(
                self,
                "Keine Unterteilung nötig",
                "Keine Dreieckskante ist länger als der eingestellte Grenzwert.",
            )
            return
        if self._variants:
            response = QMessageBox.question(
                self,
                "Varianten verwerfen?",
                "Vorhandene Ergebnisvarianten beziehen sich auf das bisherige Netz "
                "und werden beim Unterteilen entfernt. Fortfahren?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if response != QMessageBox.StandardButton.Yes:
                return

        self._clear_variants()
        self.document.set_mesh(refined_mesh, source_path)
        if remapped_selection:
            self.document.set_selected_faces(remapped_selection)
        self.study = remapped_study
        self._face_refinement_mm = maximum_edge
        self._display_mesh()
        self._refresh_conditions_list()
        self._update_model_controls()
        self.statusBar().showMessage(
            f"Netz unterteilt: {len(mesh.faces)} → {len(refined_mesh.faces)} "
            f"Dreiecke (max. Kantenlänge {maximum_edge:g} mm)."
        )

    def _export_current_mesh(self) -> None:
        mesh = self._current_mesh()
        if mesh is None:
            QMessageBox.warning(self, "Kein Modell", "Es ist kein Modell geladen.")
            return
        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Modell exportieren",
            "",
            "STL-Mesh (*.stl);;OBJ-Mesh (*.obj);;STEP (facettiert) (*.step);;STP (facettiert) (*.stp)",
        )
        if not filename:
            return
        destination = Path(filename)
        if not destination.suffix:
            extension = {
                "STL-Mesh (*.stl)": ".stl",
                "OBJ-Mesh (*.obj)": ".obj",
                "STEP (facettiert) (*.step)": ".step",
                "STP (facettiert) (*.stp)": ".stp",
            }.get(selected_filter, ".stl")
            destination = destination.with_suffix(extension)
        try:
            export_mesh(mesh, destination)
        except (MeshExportError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export fehlgeschlagen", str(exc))
            return
        self.statusBar().showMessage(f"Modell exportiert: {destination.name}")

    def _compare_variants(self) -> None:
        if not self._variants:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Optimierungsvarianten vergleichen")
        dialog.resize(1500, 760)
        layout = QVBoxLayout(dialog)
        final_variants = []
        for suffix in ("Coarse-to-Fine verfeinert", "SIMP-Referenz"):
            match = next(
                (variant for variant in reversed(self._variants) if variant.name.endswith(suffix)),
                None,
            )
            if match is not None:
                final_variants.append(match)
        comparison_plotter = None
        if len(final_variants) == 2:
            comparison_plotter = QtInteractor(dialog, shape=(1, 2))
            for column, variant in enumerate(final_variants):
                comparison_plotter.subplot(0, column)
                comparison_plotter.add_mesh(pv.wrap(variant.mesh), color="#9fb6cd")
                comparison_plotter.add_text(variant.name, font_size=10)
            comparison_plotter.link_views()
            comparison_plotter.setMinimumHeight(260)
            layout.addWidget(comparison_plotter)
        table = QTableWidget(len(self._variants), 26, dialog)
        table.setHorizontalHeaderLabels(
            (
                "Variante",
                "Gitter / Voxelgröße",
                "Optimierungs-Compliance",
                "Voxel-Verifikation*",
                "Compliance-Verhältnis",
                "Verifiziert: max. Verschiebung",
                "Verifiziert: Peak von Mises",
                "Verifiziert: maskiert",
                "Ausgeschlossene Elemente",
                "Sicherheitsfaktor",
                "Volumenanteil",
                "Volumen nach Schwellwert",
                "Designraum-Geometrie / Ziel",
                "Graustufen",
                "Komponenten: Anzahl / Voxel",
                "Stegbreite (Voxel)",
                "Max. Verschiebung (mm)",
                "Max. von Mises (MPa)",
                "Lastfälle",
                "Iterationen",
                "Beta",
                "Solver",
                "freie DOFs",
                "CG-Iterationen",
                "Solverzeit (s)",
                "Status",
            )
        )
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        for row, variant in enumerate(self._variants):
            result = variant.result
            diagnostics = result.density_diagnostics
            verification = variant.verification
            safety_factor = (
                verification.material_yield_strength_mpa
                / verification.maximum_von_mises_mpa_masked
                if verification is not None
                and verification.material_yield_strength_mpa is not None
                and verification.maximum_von_mises_mpa_masked is not None
                and verification.maximum_von_mises_mpa_masked > 0
                else None
            )
            values = (
                variant.name,
                (
                    f"{'×'.join(map(str, variant.voxel_grid_shape))} @ "
                    f"{'×'.join(f'{size:g}' for size in variant.voxel_size_mm)} mm"
                ),
                f"{result.compliance:.6g}",
                f"{verification.compliance:.6g}" if verification is not None else "–",
                (
                    f"{verification.compliance / result.compliance:.3g}"
                    if verification is not None and result.compliance > 0
                    else "–"
                ),
                (
                    f"{verification.maximum_displacement_mm:.6g}"
                    if verification is not None
                    else "–"
                ),
                (
                    f"{verification.maximum_von_mises_mpa:.6g}"
                    if verification is not None
                    else "–"
                ),
                (
                    f"{verification.maximum_von_mises_mpa_masked:.6g}"
                    if verification is not None
                    and verification.maximum_von_mises_mpa_masked is not None
                    else "–"
                ),
                (
                    f"{verification.stress_excluded_element_count:,}"
                    if verification is not None
                    else "–"
                ),
                f"{safety_factor:.3g}" if safety_factor is not None else "–",
                f"{result.volume_fraction:.2%}",
                (
                    f"{diagnostics.threshold_volume_fraction:.2%}"
                    if diagnostics is not None
                    else "–"
                ),
                (
                    f"{variant.mesh.metadata['design_volume_fraction']:.2%} / "
                    f"{variant.mesh.metadata['design_volume_target']:.2%}"
                    if "design_volume_fraction" in variant.mesh.metadata
                    and "design_volume_target" in variant.mesh.metadata
                    else "–"
                ),
                (
                    f"{diagnostics.gray_fraction:.2%}"
                    if diagnostics is not None
                    else "–"
                ),
                (
                    (
                        f"{len(diagnostics.component_sizes_voxels)}: "
                        + ", ".join(
                            str(size)
                            for size in diagnostics.component_sizes_voxels
                        )
                    )
                    if diagnostics is not None
                    else "–"
                ),
                (
                    f"{diagnostics.minimum_web_width_voxels:.2f}"
                    if diagnostics is not None
                    and diagnostics.minimum_web_width_voxels is not None
                    else "–"
                ),
                f"{result.maximum_displacement_mm:.6g}",
                f"{result.maximum_von_mises_mpa:.6g}",
                str(len(result.load_case_compliances)),
                str(result.iterations),
                f"{result.projection_beta:.3g}",
                result.solver_name or "–",
                f"{result.free_dof_count:,}",
                f"{result.linear_solver_iterations:,}",
                f"{variant.solver_seconds:.3f}",
                (
                    "Rohvorschlag (nur FEM)"
                    if result.iterations == 0
                    else "Konvergiert"
                    if result.converged
                    else "Iterationslimit"
                ),
            )
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(value))
        table.resizeColumnsToContents()
        layout.addWidget(table)
        layout.addWidget(
            QLabel(
                "* FEM auf einer erneut voxelisierten finalen Meshvariante nach "
                "Boolean- und Taubin-Glättung. Maskierte Spannungen schließen "
                "Elemente an Lager- und Lasteinleitungs-DOFs aus."
            )
        )
        postprocess_rows = [
            (variant, stage)
            for variant in self._variants
            for stage in variant.mesh.metadata.get("postprocess_stages", [])
        ]
        if postprocess_rows:
            layout.addWidget(QLabel(
                "Nachbearbeitung: Öffnungen und Breiten sind Schätzungen im "
                "angegebenen Voxel-Mittelschnitt; Volumenbasis siehe letzte Spalte."
            ))
            process_table = QTableWidget(len(postprocess_rows), 8, dialog)
            process_table.setHorizontalHeaderLabels((
                "Variante", "Schritt", "Schnitt Achse / Index", "Öffnungen",
                "Breite Median (mm)", "Breite P10 (mm)", "Volumen (mm³)", "Volumenbasis",
            ))
            process_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            for row, (variant, stage) in enumerate(postprocess_rows):
                metadata = variant.mesh.metadata
                values = (
                    variant.name, stage["stage"],
                    f"{'XYZ'[metadata['postprocess_section_axis']]} / "
                    f"{metadata['postprocess_section_layer']}",
                    str(stage["openings"]),
                    "–" if stage["width_median_mm"] is None else f"{stage['width_median_mm']:.3g}",
                    "–" if stage["width_p10_mm"] is None else f"{stage['width_p10_mm']:.3g}",
                    f"{stage['volume_mm3']:.6g}", stage["volume_basis"],
                )
                for column, value in enumerate(values):
                    process_table.setItem(row, column, QTableWidgetItem(value))
            process_table.resizeColumnsToContents()
            layout.addWidget(process_table)
        layout.addWidget(QLabel("Compliance-Verlauf je Optimierungsiteration"))
        history_rows = [
            (variant, progress)
            for variant in self._variants
            for progress in variant.result.history
        ]
        history_table = QTableWidget(len(history_rows), 9, dialog)
        history_table.setHorizontalHeaderLabels(
            (
                "Variante",
                "Phase",
                "Iteration",
                "Compliance (N·mm)",
                "Volumenanteil",
                "von Mises maskiert (MPa)",
                "Änderung",
                "Beta",
                "Solver / CG-Iterationen",
            )
        )
        for row, (variant, progress) in enumerate(history_rows):
            values = (
                variant.name,
                progress.phase or "SIMP",
                str(progress.iteration),
                f"{progress.compliance:.6g}",
                f"{progress.volume_fraction:.2%}",
                (
                    f"{progress.maximum_von_mises_mpa_masked:.6g}"
                    if progress.maximum_von_mises_mpa_masked is not None
                    else "–"
                ),
                f"{progress.maximum_design_change:.4g}",
                f"{progress.projection_beta:.3g}",
                f"{progress.linear_solver} / {progress.linear_solver_iterations}",
            )
            for column, value in enumerate(values):
                history_table.setItem(row, column, QTableWidgetItem(value))
        history_table.resizeColumnsToContents()
        layout.addWidget(history_table)
        close_button = QPushButton("Schließen", dialog)
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button)
        dialog.exec()
        if comparison_plotter is not None:
            comparison_plotter.close()

    def eventFilter(self, watched, event) -> bool:
        if watched is not self.plotter:
            return super().eventFilter(watched, event)

        event_type = event.type()
        if (
            event_type == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
        ):
            position = self._qt_to_display_position(event)
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if not self._selection_enabled:
                if shift:
                    self._suppress_shift_drag = True
                    return True
                return False
            if not shift:
                return False
            self._selection_pointer_active = True
            self._handle_left_button_press(position, shift)
            return True

        if event_type == QEvent.Type.MouseMove:
            if self._suppress_shift_drag:
                return True
            if self._selection_pointer_active:
                self._handle_mouse_move(self._qt_to_display_position(event))
                return True

        if (
            event_type == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
        ):
            if self._suppress_shift_drag:
                self._suppress_shift_drag = False
                return True
            if self._selection_pointer_active:
                self._handle_left_button_release(self._qt_to_display_position(event))
                self._selection_pointer_active = False
                return True

        return super().eventFilter(watched, event)

    def _qt_to_display_position(self, event) -> tuple[int, int]:
        ratio = self.plotter.devicePixelRatioF()
        point = event.position()
        return (
            round(point.x() * ratio),
            round((self.plotter.height() - point.y() - 1) * ratio),
        )

    def _handle_left_button_press(
        self, position: tuple[int, int], shift: bool
    ) -> None:
        """Start a click, lasso, or brush gesture."""
        self._mouse_press_position = position
        if not self._selection_enabled:
            return

        tool = self._interaction_mode.currentData()
        if tool == "brush":
            if not shift:
                return
        elif tool != "lasso":
            return
        self._gesture_active = True
        self._gesture_faces.clear()
        self._gesture_points = [position] if tool == "lasso" else []
        self._last_brush_position = position if tool == "brush" else None
        if tool == "lasso":
            self._lasso_overlay.set_points(self._gesture_points)
        else:
            self._brush_segment(position, position)

    def _handle_left_button_release(self, position: tuple[int, int]) -> None:
        """Finish a selection gesture or toggle the face under a click."""
        if (
            not self._selection_enabled
            or self._surface is None
            or self._model_actor is None
        ):
            self._gesture_active = False
            return

        if self._gesture_active:
            tool = self._interaction_mode.currentData()
            if tool == "brush":
                previous = self._last_brush_position or position
                self._brush_segment(previous, position)
                self._apply_gesture_faces()
            elif tool == "lasso":
                if self._gesture_points and position != self._gesture_points[-1]:
                    self._gesture_points.append(position)
                self._lasso_overlay.set_points([])
                if len(self._gesture_points) >= 3:
                    self._apply_lasso_selection(self._gesture_points)
            self._gesture_active = False
            self._gesture_points.clear()
            self._last_brush_position = None
            return

        if self._mouse_press_position is None or any(
            abs(end - start) > 3
            for start, end in zip(self._mouse_press_position, position)
        ):
            return
        face_index = self._pick_face(position)
        if face_index is None:
            return
        if self._interaction_mode.currentData() == "group":
            self._toggle_face_group(face_index)
        elif self._interaction_mode.currentData() == "hole":
            self._toggle_hole_faces(face_index)
        else:
            try:
                self.document.toggle_face(face_index)
            except (IndexError, RuntimeError) as exc:
                self.statusBar().showMessage(str(exc))
                return
            self._refresh_selection()

    def _handle_mouse_move(self, position: tuple[int, int]) -> None:
        """Collect pointer positions while a lasso or brush gesture is active."""
        if not self._gesture_active:
            return
        if self._interaction_mode.currentData() == "lasso":
            previous = self._gesture_points[-1]
            if max(abs(position[0] - previous[0]), abs(position[1] - previous[1])) >= 3:
                self._gesture_points.append(position)
                self._lasso_overlay.set_points(self._gesture_points)
        elif self._interaction_mode.currentData() == "brush":
            previous = self._last_brush_position or position
            self._brush_segment(previous, position)
            self._last_brush_position = position

    def _pick_face(self, position: tuple[int, int]) -> int | None:
        if self._model_actor is None:
            return None
        picker = vtkCellPicker()
        picker.Pick(position[0], position[1], 0, self.plotter.renderer)
        if picker.GetActor() != self._model_actor or picker.GetCellId() < 0:
            return None
        return int(picker.GetCellId())

    def _toggle_face_group(self, seed_face: int) -> None:
        mesh = self.document.mesh
        if mesh is None:
            return
        try:
            faces = connected_face_group(mesh, seed_face)
            selected = set(self.document.selected_faces)
            if seed_face in selected:
                selected.difference_update(faces)
            else:
                selected.update(faces)
            self.document.set_selected_faces(selected)
        except (IndexError, RuntimeError) as exc:
            self.statusBar().showMessage(str(exc))
            return
        self._refresh_selection()

    def _toggle_hole_faces(self, seed_face: int) -> None:
        mesh = self.document.mesh
        if mesh is None:
            return
        try:
            faces = connected_smooth_face_group(mesh, seed_face)
            selected = set(self.document.selected_faces)
            if seed_face in selected:
                selected.difference_update(faces)
            else:
                selected.update(faces)
            self.document.set_selected_faces(selected)
        except (IndexError, RuntimeError) as exc:
            self.statusBar().showMessage(str(exc))
            return
        self._refresh_selection()

    def _brush_segment(
        self, start: tuple[int, int], end: tuple[int, int]
    ) -> None:
        distance = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
        steps = max(1, distance // 4)
        for step in range(steps + 1):
            ratio = step / steps
            position = (
                round(start[0] + (end[0] - start[0]) * ratio),
                round(start[1] + (end[1] - start[1]) * ratio),
            )
            face_index = self._pick_face(position)
            if face_index is None or face_index in self._gesture_faces:
                continue
            if not self._gesture_faces:
                self._gesture_remove = face_index in self.document.selected_faces
            self._gesture_faces.add(face_index)

    def _apply_gesture_faces(self) -> None:
        if not self._gesture_faces:
            return
        selected = set(self.document.selected_faces)
        if self._gesture_remove:
            selected.difference_update(self._gesture_faces)
        else:
            selected.update(self._gesture_faces)
        self.document.set_selected_faces(selected)
        self._refresh_selection()

    def _apply_lasso_selection(self, points: list[tuple[int, int]]) -> None:
        if self._surface is None or self._model_actor is None:
            return
        polygon = np.asarray(points, dtype=float)
        selected_faces: set[int] = set()
        centers = self._surface.cell_centers().points
        renderer = self.plotter.renderer
        picker = vtkCellPicker()
        for face_index, center in enumerate(centers):
            renderer.SetWorldPoint(*center, 1.0)
            renderer.WorldToDisplay()
            display_x, display_y, _ = renderer.GetDisplayPoint()
            if not point_in_polygon((display_x, display_y), polygon):
                continue
            picker.Pick(display_x, display_y, 0, renderer)
            if (
                picker.GetActor() == self._model_actor
                and picker.GetCellId() == face_index
            ):
                selected_faces.add(face_index)

        if not selected_faces:
            return
        selected = set(self.document.selected_faces)
        if selected_faces & selected:
            selected.difference_update(selected_faces)
        else:
            selected.update(selected_faces)
        self.document.set_selected_faces(selected)
        self._refresh_selection()

    def _selection_mode_changed(self, *_args) -> None:
        try:
            mode = SelectionMode(self._selection_mode.currentData())
        except ValueError:
            return
        self._condition_pages.setCurrentIndex(self._mode_pages[mode])
        if hasattr(self, "_load_case_selector"):
            has_load_case = mode in (
                SelectionMode.FORCE,
                SelectionMode.RADIAL_FORCE,
                SelectionMode.PRESSURE,
                SelectionMode.TORQUE,
            )
            self._load_case_selector.setEnabled(has_load_case)
            self._new_load_case_button.setEnabled(has_load_case)

    def _apply_selection(self) -> None:
        """Commit the selected faces to the chosen region or condition."""
        faces = self.document.selected_faces
        if not faces:
            QMessageBox.warning(
                self, "Keine Flächen ausgewählt", "Wähle zuerst Flächen im 3D-Modell."
            )
            return

        try:
            mode = SelectionMode(self._selection_mode.currentData())
        except ValueError:
            QMessageBox.warning(
                self, "Ungültige Flächenrolle", "Bitte wähle eine Rolle."
            )
            return
        try:
            if self._editing_condition_index is not None:
                condition = self._condition_from_selection(mode, faces)
                self.study.replace_condition(self._editing_condition_index, condition)
                self._finish_condition_edit()
            elif mode is SelectionMode.DESIGN_SPACE:
                self.study.add_design_space(faces)
            elif mode is SelectionMode.PRESERVE:
                self.study.add_preserve(faces)
            elif mode is SelectionMode.FIXED:
                self.study.add_fixed_constraint(faces)
            elif mode is SelectionMode.FORCE:
                self.study.add_force(
                    faces,
                    self._read_number("force_magnitude"),
                    self._read_vector("force_direction"),
                    self._load_case_selector.currentText(),
                )
            elif mode is SelectionMode.RADIAL_FORCE:
                self.study.add_radial_bearing_load(
                    faces,
                    self._read_number("radial_force_magnitude"),
                    self._read_vector("radial_axis"),
                    self._read_vector("radial_direction"),
                    self._load_case_selector.currentText(),
                )
            elif mode is SelectionMode.PRESSURE:
                self.study.add_pressure(
                    faces,
                    self._read_number("pressure_magnitude"),
                    self._load_case_selector.currentText(),
                )
            elif mode is SelectionMode.TORQUE:
                self.study.add_torque(
                    faces,
                    self._read_number("torque_magnitude"),
                    self._read_vector("torque_axis"),
                    self._load_case_selector.currentText(),
                )
        except (ValueError, IndexError) as exc:
            QMessageBox.warning(self, "Ungültige Studiendaten", str(exc))
            return

        self.document.clear_selection()
        self._refresh_conditions_list()

    def _condition_from_selection(
        self, mode: SelectionMode, faces: frozenset[int]
    ) -> StudyCondition:
        if mode is SelectionMode.FIXED:
            return FixedConstraint(faces)
        if mode is SelectionMode.FORCE:
            return ForceLoad(
                faces,
                self._read_number("force_magnitude"),
                self._read_vector("force_direction"),
                self._load_case_selector.currentText(),
            )
        if mode is SelectionMode.RADIAL_FORCE:
            return RadialBearingLoad(
                faces,
                self._read_number("radial_force_magnitude"),
                self._read_vector("radial_axis"),
                self._read_vector("radial_direction"),
                self._load_case_selector.currentText(),
            )
        if mode is SelectionMode.PRESSURE:
            return PressureLoad(
                faces,
                self._read_number("pressure_magnitude"),
                self._load_case_selector.currentText(),
            )
        if mode is SelectionMode.TORQUE:
            return TorqueLoad(
                faces,
                self._read_number("torque_magnitude"),
                self._read_vector("torque_axis"),
                self._load_case_selector.currentText(),
            )
        raise ValueError("Eine Randbedingung muss Festlager oder Last sein.")

    def _read_number(self, key: str) -> float:
        try:
            value = float(self._fields[key].text().replace(",", "."))
        except ValueError as exc:
            raise ValueError(
                f"Bitte einen gültigen Zahlenwert für {key} eingeben."
            ) from exc
        if not np.isfinite(value):
            raise ValueError(f"Der Wert für {key} muss endlich sein.")
        return value

    def _read_material(self) -> Material:
        material_key = self._material_selector.currentData()
        if material_key == "custom":
            return Material(
                "Eigene Werte",
                self._read_number("custom_young"),
                self._read_number("custom_poisson"),
                self._read_number("custom_density"),
                self._read_number("custom_yield"),
            )
        if material_key == "generic":
            return generic_material()
        return material_preset(material_key)

    def _read_vector(self, prefix: str) -> tuple[float, float, float]:
        x, y, z = (
            self._read_number(f"{prefix}_{axis}") for axis in "xyz"
        )
        return x, y, z

    def _refresh_conditions_list(self) -> None:
        self._conditions_list.clear()
        for condition in self.study.conditions:
            count = len(condition.faces)
            case_prefix = (
                f"[{condition.load_case}] "
                if isinstance(
                    condition,
                    (ForceLoad, RadialBearingLoad, PressureLoad, TorqueLoad),
                )
                else ""
            )
            if isinstance(condition, FixedConstraint):
                summary = f"Festlager — {count} Flächen"
            elif isinstance(condition, ForceLoad):
                summary = (
                    f"{case_prefix}Kraft {condition.magnitude:g} N, "
                    f"Richtung {self._format_vector(condition.direction)} — {count} Flächen"
                )
            elif isinstance(condition, PressureLoad):
                summary = (
                    f"{case_prefix}Druck {condition.magnitude:g} MPa — {count} Flächen"
                )
            elif isinstance(condition, TorqueLoad):
                summary = (
                    f"{case_prefix}Drehmoment {condition.magnitude:g} N·mm, "
                    f"Achse {self._format_vector(condition.direction)} — {count} Flächen"
                )
            elif isinstance(condition, RadialBearingLoad):
                summary = (
                    f"{case_prefix}Lagerlast radial {condition.magnitude:g} N, "
                    f"Achse {self._format_vector(condition.axis)}, "
                    f"Richtung {self._format_vector(condition.direction)} — "
                    f"{count} Flächen"
                )
            else:
                continue
            self._conditions_list.addItem(summary)
        self._condition_row_changed(self._conditions_list.currentRow())
        self._refresh_load_cases()
        self._refresh_force_vectors()

    def _refresh_load_cases(self) -> None:
        current = self._load_case_selector.currentText().strip() or "Lastfall 1"
        names = ["Lastfall 1"]
        for condition in self.study.conditions:
            if isinstance(
                condition,
                (ForceLoad, RadialBearingLoad, PressureLoad, TorqueLoad),
            ):
                if condition.load_case not in names:
                    names.append(condition.load_case)
        if current not in names:
            names.append(current)
        self._load_case_selector.blockSignals(True)
        self._load_case_selector.clear()
        self._load_case_selector.addItems(names)
        self._load_case_selector.setCurrentText(current)
        self._load_case_selector.blockSignals(False)

    def _add_load_case(self) -> None:
        existing = {
            condition.load_case
            for condition in self.study.conditions
            if isinstance(
                condition,
                (ForceLoad, RadialBearingLoad, PressureLoad, TorqueLoad),
            )
        }
        index = 1
        while f"Lastfall {index}" in existing:
            index += 1
        name, accepted = QInputDialog.getText(
            self,
            "Lastfall hinzufügen",
            "Name des neuen Lastfalls:",
            text=f"Lastfall {index}",
        )
        if accepted and name.strip():
            self._load_case_selector.setEditText(name.strip())

    @staticmethod
    def _format_vector(vector: tuple[float, float, float]) -> str:
        return "(" + ", ".join(
            f"{axis}={value:.3g}" for axis, value in zip("XYZ", vector)
        ) + ")"

    def _condition_row_changed(self, row: int) -> None:
        editing = self._editing_condition_index is not None
        self._remove_condition_button.setEnabled(row >= 0 and not editing)
        self._edit_condition_button.setEnabled(editing or row >= 0)
        self._edit_condition_button.setText(
            "Bearbeitung abbrechen" if editing else "Bedingung bearbeiten"
        )

    def _edit_or_cancel_condition(self) -> None:
        if self._editing_condition_index is not None:
            self._cancel_condition_edit(clear_selection=True)
            return
        row = self._conditions_list.currentRow()
        if row < 0 or row >= len(self.study.conditions):
            return
        condition = self.study.conditions[row]
        if isinstance(condition, FixedConstraint):
            mode = SelectionMode.FIXED
        elif isinstance(condition, ForceLoad):
            mode = SelectionMode.FORCE
            self._fields["force_magnitude"].setText(f"{condition.magnitude:g}")
            self._set_vector_fields("force_direction", condition.direction)
        elif isinstance(condition, RadialBearingLoad):
            mode = SelectionMode.RADIAL_FORCE
            self._fields["radial_force_magnitude"].setText(
                f"{condition.magnitude:g}"
            )
            self._set_vector_fields("radial_axis", condition.axis)
            self._set_vector_fields("radial_direction", condition.direction)
        elif isinstance(condition, PressureLoad):
            mode = SelectionMode.PRESSURE
            self._fields["pressure_magnitude"].setText(f"{condition.magnitude:g}")
        elif isinstance(condition, TorqueLoad):
            mode = SelectionMode.TORQUE
            self._fields["torque_magnitude"].setText(f"{condition.magnitude:g}")
            self._set_vector_fields("torque_axis", condition.direction)
        else:
            return

        self._editing_condition_index = row
        self._selection_mode.setCurrentIndex(
            self._selection_mode.findData(mode)
        )
        if isinstance(
            condition, (ForceLoad, RadialBearingLoad, PressureLoad, TorqueLoad)
        ):
            self._load_case_selector.setCurrentText(condition.load_case)
        self._selection_mode.setEnabled(False)
        self._conditions_list.setEnabled(False)
        self._remove_condition_button.setEnabled(False)
        self._apply_button.setText("Bedingung aktualisieren")
        self._apply_button.setEnabled(True)
        self.document.set_selected_faces(set(condition.faces))
        self._condition_row_changed(row)
        self._refresh_selection()

    def _set_vector_fields(
        self, prefix: str, vector: tuple[float, float, float]
    ) -> None:
        for axis, value in zip("xyz", vector):
            self._fields[f"{prefix}_{axis}"].setText(f"{value:g}")

    def _finish_condition_edit(self) -> None:
        self._editing_condition_index = None
        self._selection_mode.setEnabled(True)
        self._conditions_list.setEnabled(True)
        self._apply_button.setText("Auswahl übernehmen")
        self._condition_row_changed(self._conditions_list.currentRow())

    def _cancel_condition_edit(self, *, clear_selection: bool) -> None:
        if self._editing_condition_index is None:
            return
        self._finish_condition_edit()
        if clear_selection:
            self.document.clear_selection()
            self._refresh_selection()

    def _remove_condition(self) -> None:
        row = self._conditions_list.currentRow()
        if row < 0:
            return
        self.study.remove_condition(row)
        self._refresh_conditions_list()
        self._refresh_selection()

    def _remove_force_vector_actors(self) -> None:
        for actor in self._force_vector_actors:
            self.plotter.remove_actor(actor, render=False)
        self._force_vector_actors.clear()

    def _refresh_force_vectors(self) -> None:
        self._remove_force_vector_actors()
        mesh = self.document.mesh
        if (
            mesh is None
            or self._variant_selector.currentData() != -1
            or not hasattr(self, "_conditions_list")
        ):
            return
        forces = [
            condition
            for condition in self.study.conditions
            if isinstance(condition, (ForceLoad, RadialBearingLoad))
        ]
        if not forces:
            return
        model_scale = float(np.linalg.norm(mesh.extents))
        if model_scale <= 0:
            return
        maximum_magnitude = max(force.magnitude for force in forces)
        for index, force in enumerate(forces):
            face_indices = np.asarray(sorted(force.faces), dtype=np.int64)
            centers = mesh.triangles_center[face_indices]
            areas = mesh.area_faces[face_indices]
            total_area = float(areas.sum())
            center = (
                np.average(centers, axis=0, weights=areas)
                if total_area > 0
                else centers.mean(axis=0)
            )
            face_normals = mesh.face_normals[face_indices]
            normal = (
                np.average(face_normals, axis=0, weights=areas)
                if total_area > 0
                else face_normals.mean(axis=0)
            )
            normal_length = float(np.linalg.norm(normal))
            direction = np.asarray(force.direction, dtype=np.float64)
            length = model_scale * 0.18 * np.sqrt(
                force.magnitude / maximum_magnitude
            )
            if normal_length > 1e-12:
                normal /= normal_length
                alignment = float(np.dot(direction, normal))
                offset = length if alignment < -0.1 else model_scale * 0.005
                center = center + normal * offset
            arrow = pv.Arrow(
                start=center,
                direction=direction,
                scale=length,
                tip_length=0.25,
                tip_radius=0.12,
                shaft_radius=0.035,
            )
            actor = self.plotter.add_mesh(
                arrow,
                color="#ff6d00",
                lighting=False,
                pickable=False,
                name=f"force-vector-{index}",
                render=False,
            )
            self._force_vector_actors.append(actor)

    def _warn_bore_resolution(self, mesh: trimesh.Trimesh, voxel_size: float) -> None:
        diameters = selected_bore_diameters(
            mesh, (condition.faces for condition in self.study.conditions)
        )
        underresolved = [
            diameter for diameter in diameters if diameter / voxel_size < 5.95
        ]
        if underresolved:
            smallest = min(underresolved)
            QMessageBox.warning(
                self,
                "Bohrungen grob aufgelöst",
                f"{len(underresolved)} ausgewählte Zuordnung(en) enthalten "
                f"Bohrungen mit weniger als etwa 6 Voxeln Durchmesser. "
                f"Kleinster erkannter Durchmesser: {smallest:.2f} mm, bei "
                f"{voxel_size:.3g} mm Voxelgröße etwa {smallest / voxel_size:.1f} "
                f"Voxel.\n\nFür mindestens 6 Voxel höchstens {smallest / 6:.3g} "
                "mm Voxelgröße verwenden. Die Erkennung erfasst nur eindeutig "
                "zylindrische ausgewählte Lochwände.",
            )

    def _start_optimization(self) -> None:
        """Validate generation settings and start the background pipeline."""
        if self._variant_selector.currentData() != -1:
            self._variant_selector.setCurrentIndex(0)
        mesh = self.document.mesh
        if (
            mesh is None
            or self._worker is not None
            or self._resolution_worker is not None
        ):
            return
        use_coarse_to_fine = self._coarse_to_fine_checkbox.isChecked()
        if not self.study.design_space_faces:
            QMessageBox.warning(
                self, "Kein Design Space", "Markiere zuerst Design-Space-Flächen."
            )
            return
        if not any(isinstance(item, FixedConstraint) for item in self.study.conditions):
            QMessageBox.warning(
                self, "Kein Festlager", "Füge mindestens ein Festlager hinzu."
            )
            return
        if not any(
            isinstance(
                item,
                (ForceLoad, RadialBearingLoad, PressureLoad, TorqueLoad),
            )
            for item in self.study.conditions
        ):
            QMessageBox.warning(
                self, "Keine Last", "Füge mindestens eine Kraft, einen Druck "
                "oder ein Drehmoment hinzu."
            )
            return

        try:
            voxel_size = self._read_number("voxel_size_mm")
            filter_radius_mm = self._read_number("filter_radius_mm")
            max_voxel_cells = int(self._fields["maximum_voxel_cells"].text())
            design_depth = self._read_number("design_depth_mm")
            smoothing_sigma = self._read_number("smoothing_sigma_voxels")
            minimum_component_voxels = int(
                self._fields["minimum_component_voxels"].text()
            )
            minimum_component_fraction = self._read_number("minimum_component_percent") / 100.0
            minimum_hole_voxels = int(
                self._fields["minimum_hole_voxels"].text()
            )
            taubin_iterations = int(self._fields["taubin_iterations"].text())
            taubin_max_volume_loss = self._read_number("taubin_max_volume_loss_percent") / 100.0
            volume_percent = self._read_number("volume_percent")
            geometry_volume_tolerance = (
                self._read_number("geometry_volume_tolerance") / 100.0
                if self._match_geometry_volume.isChecked() else 0.005
            )
            iterations = int(self._fields["maximum_iterations"].text())
            direct_solver_dof_limit = int(
                self._fields["direct_solver_dof_limit"].text()
            )
            coarse_scale = 0.5
            refinement_iterations = None
            if not 0 < volume_percent < 100:
                raise ValueError("Volumenanteil muss zwischen 0 und 100 liegen.")
            if not 0 < geometry_volume_tolerance < 1:
                raise ValueError("Volumentoleranz muss zwischen 0 und 100 Prozentpunkten liegen.")
            if max_voxel_cells < 1:
                raise ValueError("Max. Voxelzellen muss mindestens 1 sein.")
            if voxel_size <= 0:
                raise ValueError("Voxelgröße muss größer als null sein.")
            if filter_radius_mm < voxel_size:
                raise ValueError(
                    "Filterradius muss mindestens eine Voxelgröße betragen."
                )
            if smoothing_sigma < 0:
                raise ValueError("Ergebnisglättung darf nicht negativ sein.")
            if minimum_component_voxels < 1:
                raise ValueError("Mindestgröße der Inseln muss mindestens 1 sein.")
            if not 0 <= minimum_component_fraction <= 1:
                raise ValueError("Relative Inselgröße muss zwischen 0 und 100 % liegen.")
            if minimum_hole_voxels < 0 or taubin_iterations < 0:
                raise ValueError("Hohlraumgröße und Taubin-Iterationen dürfen nicht negativ sein.")
            if not 0 <= taubin_max_volume_loss < 1:
                raise ValueError("Taubin-Volumenverlust muss mindestens 0 und kleiner als 100 % sein.")
            if iterations < 1:
                raise ValueError("Maximale Iterationen muss mindestens 1 sein.")
            if direct_solver_dof_limit < 0:
                raise ValueError("Direktlöser-DOF-Grenze darf nicht negativ sein.")
            if use_coarse_to_fine:
                coarse_scale = self._read_number("coarse_scale")
                refinement_iterations = int(
                    self._fields["refinement_iterations"].text()
                )
                if not 0 < coarse_scale <= 1:
                    raise ValueError(
                        "Grobrasterfaktor muss größer 0 und höchstens 1 sein."
                    )
                if not 1 <= refinement_iterations <= iterations:
                    raise ValueError(
                        "Verfeinerungsiterationen müssen zwischen 1 und der "
                        "maximalen Iterationszahl liegen."
                    )
            options = OptimizationOptions(
                volume_fraction=volume_percent / 100.0,
                max_iterations=iterations,
                filter_radius=filter_radius_mm / voxel_size,
                move_limit=0.1,
                projection_beta_start=1.0,
                projection_beta_max=8.0,
                projection_beta_interval=10,
                intermediate_result_interval=10,
                extrusion_axis=self._extrusion_constraint.currentData(),
                extrusion_2d=self._extrusion_2d_checkbox.isChecked(),
                direct_solver_dof_limit=direct_solver_dof_limit,
            )
            material = self._read_material()
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Ungültige Einstellungen", str(exc))
            return

        self._warn_bore_resolution(mesh, voxel_size)
        if not self._confirm_memory_preflight(
            mesh,
            (voxel_size,),
            max_voxel_cells,
            direct_solver_dof_limit,
        ):
            return

        self._worker = StudyOptimizationWorker(
            mesh.copy(),
            copy.deepcopy(self.study),
            voxel_size,
            design_depth,
            material,
            options,
            max_voxel_cells=max_voxel_cells,
            smoothing_sigma_voxels=smoothing_sigma,
            coarse_to_fine=use_coarse_to_fine,
            coarse_scale=coarse_scale,
            refinement_iterations=refinement_iterations,
            minimum_component_voxels=minimum_component_voxels,
            minimum_component_fraction=minimum_component_fraction,
            minimum_hole_voxels=minimum_hole_voxels,
            taubin_iterations=taubin_iterations,
            taubin_max_volume_loss=taubin_max_volume_loss,
            match_geometry_volume=self._match_geometry_volume.isChecked(),
            geometry_volume_tolerance=geometry_volume_tolerance,
        )
        self._worker.progress.connect(self._update_progress)
        self._worker.preview_ready.connect(self._display_intermediate_mesh)
        self._worker.preview_failed.connect(self._intermediate_preview_failed)
        self._worker.result_ready.connect(self._optimization_succeeded)
        self._worker.failed.connect(self._optimization_failed)
        self._worker.cancelled.connect(self._optimization_cancelled)
        self._worker.finished.connect(self._optimization_worker_finished)

        auto_coarse_start = (
            not use_coarse_to_fine
            and math.prod(estimate_grid_shape(mesh.extents, voxel_size))
            >= AUTO_COARSE_TO_FINE_MIN_VOXELS
        )
        progress_iterations = iterations
        if use_coarse_to_fine:
            progress_iterations += (
                min(iterations, 30) + (refinement_iterations or iterations)
            )
        elif auto_coarse_start:
            progress_iterations += min(iterations, 30)
        self._progress_dialog = QProgressDialog(
            "Voxelisierung wird vorbereitet…",
            "Abbrechen",
            0,
            progress_iterations,
            self,
        )
        self._progress_dialog.setWindowTitle("Generative Design")
        self._progress_dialog.setMinimumDuration(0)
        self._progress_dialog.canceled.connect(self._worker.requestInterruption)
        self._study_dock.setEnabled(False)
        if self._open_action is not None:
            self._open_action.setEnabled(False)
        if self._open_project_action is not None:
            self._open_project_action.setEnabled(False)
        if self._save_project_action is not None:
            self._save_project_action.setEnabled(False)
        self._progress_dialog.show()
        self.statusBar().showMessage("Voxeloptimierung läuft…")
        self._progress_started_at = time.perf_counter()
        self._worker.start()

    def _start_resolution_study(self) -> None:
        mesh = self.document.mesh
        if (
            mesh is None
            or self._worker is not None
            or self._resolution_worker is not None
        ):
            return
        try:
            max_voxel_cells = int(self._fields["maximum_voxel_cells"].text())
            direct_solver_dof_limit = int(
                self._fields["direct_solver_dof_limit"].text()
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Ungültige Einstellungen", str(exc))
            return
        voxel_sizes = (2.0, 1.5, 1.0, 0.75) if self._resolution_include_fine.isChecked() else (2.0, 1.5, 1.0)
        if not self._confirm_memory_preflight(
            mesh,
            voxel_sizes,
            max_voxel_cells,
            direct_solver_dof_limit,
        ):
            return
        if not self.study.design_space_faces:
            QMessageBox.warning(
                self, "Kein Design Space", "Markiere zuerst Design-Space-Flächen."
            )
            return
        if not any(isinstance(item, FixedConstraint) for item in self.study.conditions):
            QMessageBox.warning(
                self, "Kein Festlager", "Füge mindestens ein Festlager hinzu."
            )
            return
        if not any(
            isinstance(
                item,
                (ForceLoad, RadialBearingLoad, PressureLoad, TorqueLoad),
            )
            for item in self.study.conditions
        ):
            QMessageBox.warning(self, "Keine Last", "Füge mindestens eine Last hinzu.")
            return

        try:
            voxel_size = self._read_number("voxel_size_mm")
            filter_radius_mm = self._read_number("filter_radius_mm")
            max_voxel_cells = int(self._fields["maximum_voxel_cells"].text())
            design_depth = self._read_number("design_depth_mm")
            volume_percent = self._read_number("volume_percent")
            iterations = int(self._fields["maximum_iterations"].text())
            direct_solver_dof_limit = int(
                self._fields["direct_solver_dof_limit"].text()
            )
            if not 0 < volume_percent < 100:
                raise ValueError("Volumenanteil muss zwischen 0 und 100 liegen.")
            if voxel_size <= 0 or filter_radius_mm < min(voxel_sizes):
                raise ValueError(
                    "Voxelgröße muss positiv und Filterradius mindestens so groß "
                    "wie die feinste Voxelgröße der Auflösungsstudie sein."
                )
            if max_voxel_cells < 1:
                raise ValueError("Max. Voxelzellen muss mindestens 1 sein.")
            if iterations < 1:
                raise ValueError("Maximale Iterationen muss mindestens 1 sein.")
            if direct_solver_dof_limit < 0:
                raise ValueError("Direktlöser-DOF-Grenze darf nicht negativ sein.")
            options = OptimizationOptions(
                volume_fraction=volume_percent / 100.0,
                max_iterations=iterations,
                filter_radius=filter_radius_mm / voxel_size,
                move_limit=0.1,
                projection_beta_start=1.0,
                projection_beta_max=8.0,
                projection_beta_interval=10,
                linear_solver="auto",
                linear_solver_warm_start=True,
                extrusion_axis=self._extrusion_constraint.currentData(),
                extrusion_2d=self._extrusion_2d_checkbox.isChecked(),
                direct_solver_dof_limit=direct_solver_dof_limit,
            )
            material = self._read_material()
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Ungültige Einstellungen", str(exc))
            return

        self._warn_bore_resolution(mesh, 2.0)
        self._resolution_worker = ResolutionStudyWorker(
            mesh.copy(),
            copy.deepcopy(self.study),
            design_depth,
            filter_radius_mm,
            material,
            options,
            max_voxel_cells,
            voxel_sizes,
        )
        self._resolution_worker.progress.connect(self._update_progress)
        self._resolution_worker.result_ready.connect(self._resolution_study_succeeded)
        self._resolution_worker.failed.connect(self._resolution_study_failed)
        self._resolution_worker.cancelled.connect(self._resolution_study_cancelled)
        self._resolution_worker.finished.connect(
            self._resolution_study_worker_finished
        )
        self._progress_dialog = QProgressDialog(
            "Auflösungsstudie wird vorbereitet…",
            "Abbrechen",
            0,
            len(voxel_sizes) * iterations,
            self,
        )
        self._progress_dialog.setWindowTitle("Auflösungsstudie")
        self._progress_dialog.setMinimumDuration(0)
        self._progress_dialog.canceled.connect(
            self._resolution_worker.requestInterruption
        )
        self._study_dock.setEnabled(False)
        if self._open_action is not None:
            self._open_action.setEnabled(False)
        if self._open_project_action is not None:
            self._open_project_action.setEnabled(False)
        if self._save_project_action is not None:
            self._save_project_action.setEnabled(False)
        self._progress_dialog.show()
        self.statusBar().showMessage("Auflösungsstudie läuft…")
        self._progress_started_at = time.perf_counter()
        self._resolution_worker.start()

    def _resolution_study_succeeded(
        self, entries: tuple[ResolutionStudyEntry, ...]
    ) -> None:
        self._close_progress_dialog()
        dialog = QDialog(self)
        dialog.setWindowTitle("Auflösungsstudie")
        dialog.resize(1100, 360)
        layout = QVBoxLayout(dialog)
        table = QTableWidget(len(entries), 11, dialog)
        table.setHorizontalHeaderLabels(
            (
                "Voxelgröße (mm)",
                "Gitter",
                "freie DOFs",
                "Solver",
                "CG-Iterationen",
                "Compliance (N·mm)",
                "Volumenanteil",
                "Dichte-IoU / Referenz (mm)",
                "SIMP-Iterationen",
                "Rechenzeit (s)",
                "Status / Fehler",
            )
        )
        for row, entry in enumerate(entries):
            values = (
                f"{entry.voxel_size_mm:g}",
                "×".join(map(str, entry.grid_shape))
                if entry.grid_shape is not None
                else "–",
                f"{entry.free_dof_count:,}" if entry.free_dof_count else "–",
                entry.solver_name or "–",
                f"{entry.linear_solver_iterations:,}",
                f"{entry.compliance:.6g}" if entry.compliance is not None else "–",
                f"{entry.volume_fraction:.2%}" if entry.volume_fraction is not None else "–",
                (
                    f"{entry.density_iou:.3f} / {entry.iou_reference_pitch_mm:g}"
                    if entry.density_iou is not None and entry.iou_reference_pitch_mm is not None
                    else "–"
                ),
                str(entry.optimization_iterations),
                f"{entry.elapsed_seconds:.3f}",
                (
                    entry.error
                    if entry.error is not None
                    else "Konvergiert"
                    if entry.converged
                    else "Iterationslimit"
                ),
            )
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(value))
        table.resizeColumnsToContents()
        layout.addWidget(table)
        layout.addWidget(QLabel(
            "IoU vergleicht Dichte-Designmasken ab 0,5 auf der feinsten erfolgreichen "
            "Auflösung, nicht die endgültige geglättete Geometrie."
        ))
        close_button = QPushButton("Schließen", dialog)
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button)
        dialog.exec()

    def _resolution_study_failed(self, message: str) -> None:
        self._close_progress_dialog()
        QMessageBox.critical(self, "Auflösungsstudie fehlgeschlagen", message)

    def _resolution_study_cancelled(self) -> None:
        self._close_progress_dialog()
        self.statusBar().showMessage("Auflösungsstudie abgebrochen.")

    def _resolution_study_worker_finished(self) -> None:
        self._close_progress_dialog()
        self._study_dock.setEnabled(True)
        if self._open_action is not None:
            self._open_action.setEnabled(True)
        if self._resolution_worker is not None:
            self._resolution_worker.deleteLater()
            self._resolution_worker = None
        if self._open_project_action is not None:
            self._open_project_action.setEnabled(True)
        self._update_model_controls()

    def _update_progress(self, progress: IterationProgress) -> None:
        if self._progress_dialog is None:
            return
        self._progress_dialog.setMaximum(progress.maximum_iterations)
        self._progress_dialog.setValue(progress.iteration)
        tolerance = (
            f" · CG tol {progress.linear_solver_tolerance:.0e}"
            if progress.linear_solver_tolerance is not None
            else ""
        )
        compliance_change = (
            f" · ΔC {progress.relative_compliance_change:.2%}"
            if progress.relative_compliance_change is not None
            else ""
        )
        eta = ""
        if self._progress_started_at is not None and progress.iteration > 1:
            elapsed = time.perf_counter() - self._progress_started_at
            remaining = int(
                elapsed
                / progress.iteration
                * max(0, progress.maximum_iterations - progress.iteration)
            )
            minutes, seconds = divmod(remaining, 60)
            eta = f" · Rest ca. {minutes}:{seconds:02d}"
        self._progress_dialog.setLabelText(
            f"{progress.phase + ' · ' if progress.phase else ''}"
            f"Iteration {progress.iteration}/{progress.maximum_iterations} · "
            f"Volumen {progress.volume_fraction:.1%} · "
            f"Compliance {progress.compliance:.4g} N·mm · "
            f"{progress.linear_solver or 'Solver'}{tolerance}"
            f"{compliance_change}{eta}"
        )

    def _display_intermediate_mesh(self, mesh: trimesh.Trimesh) -> None:
        faces = np.column_stack(
            (np.full(len(mesh.faces), 3, dtype=np.int64), mesh.faces)
        ).ravel()
        surface = pv.PolyData(mesh.vertices, faces)
        self._remove_intermediate_preview(render=False)
        self._preview_actor = self.plotter.add_mesh(
            surface,
            color="#4caf7d",
            opacity=0.7,
            show_edges=False,
            reset_camera=False,
            name="optimization_intermediate_preview",
        )
        phase = mesh.metadata.get("preview_phase", "SIMP")
        iteration = mesh.metadata.get("preview_iteration", "")
        self._preview_label_actor = self.plotter.add_text(
            f"Prozessansicht: {phase}, Iteration {iteration}",
            name="optimization_intermediate_label",
            font_size=10,
        )
        self.plotter.render()

    def _intermediate_preview_failed(self, message: str) -> None:
        self.statusBar().showMessage(
            f"Zwischenstand konnte nicht dargestellt werden: {message}", 10_000
        )

    def _remove_intermediate_preview(self, *, render: bool = False) -> None:
        if self._preview_actor is not None:
            self.plotter.remove_actor(self._preview_actor, render=render)
            self._preview_actor = None
        if self._preview_label_actor is not None:
            self.plotter.remove_actor(self._preview_label_actor, render=render)
            self._preview_label_actor = None

    def _optimization_succeeded(self, result: MeshOptimizationResult) -> None:
        self._last_grid = (
            id(self.document.mesh), self._read_number("voxel_size_mm"),
            int(self._fields["maximum_voxel_cells"].text()),
            result.voxel_domain.shape, result.voxel_domain.spacing_mm,
        )
        self._update_voxel_grid_summary()
        first_new_index = len(self._variants)
        if result.variants:
            for item in result.variants:
                variant = _OptimizationVariant(
                    name=f"Variante {len(self._variants) + 1}: {item.name}",
                    mesh=item.mesh,
                    result=item.optimization,
                    solver_seconds=item.solver_seconds,
                    voxel_grid_shape=result.voxel_domain.shape,
                    voxel_size_mm=result.voxel_domain.spacing_mm,
                    verification=item.verification,
                )
                self._variants.append(variant)
                self._variant_selector.addItem(
                    variant.name, len(self._variants) - 1
                )
            target = self._read_number("volume_percent") / 100.0
            tolerance = self._read_number("geometry_volume_tolerance") / 100.0
            final_indices = [
                index for index, item in enumerate(result.variants)
                if item.name in ("Coarse-to-Fine verfeinert", "SIMP-Referenz")
            ]
            final_variants = [result.variants[index] for index in final_indices]
            best_index = _best_compliant_variant(
                [self._variants[first_new_index + index] for index in final_indices],
                target, tolerance,
            )
            selected_variant_index = (
                first_new_index + final_indices[best_index] if best_index is not None else -1
            )
        else:
            variant = _OptimizationVariant(
                name=f"Variante {first_new_index + 1}",
                mesh=result.mesh,
                result=result.optimization,
                solver_seconds=result.solver_seconds,
                voxel_grid_shape=result.voxel_domain.shape,
                voxel_size_mm=result.voxel_domain.spacing_mm,
                verification=result.verification,
            )
            self._variants.append(variant)
            self._variant_selector.addItem(variant.name, first_new_index)
            selected_variant_index = first_new_index

        self._compare_button.setEnabled(True)
        self._variant_selector.setCurrentIndex(selected_variant_index + 1)
        self._display_mesh()
        self._close_progress_dialog()
        if result.warnings:
            QMessageBox.warning(self, "Hinweise zur Rekonstruktion", "\n".join(result.warnings))
        if selected_variant_index < 0:
            QMessageBox.warning(
                self, "Keine volumenverträgliche Variante",
                "Keine der beiden Varianten erfüllt die eingestellte Volumentoleranz. "
                "Die Ergebnisse sind gespeichert und können verglichen werden.",
            )
            return
        selected = self._variants[selected_variant_index]
        metrics = selected.result
        completion = "konvergiert" if metrics.converged else "Iterationslimit erreicht"
        diagnostics = metrics.density_diagnostics
        gray_summary = (
            f", Graustufen {diagnostics.gray_fraction:.1%}"
            if diagnostics is not None
            else ""
        )
        verification = selected.verification
        safety_factor = (
            verification.material_yield_strength_mpa
            / verification.maximum_von_mises_mpa_masked
            if verification is not None
            and verification.material_yield_strength_mpa is not None
            and verification.maximum_von_mises_mpa_masked is not None
            and verification.maximum_von_mises_mpa_masked > 0
            else None
        )
        safety_summary = (
            f", FEM-Sicherheitsfaktor {safety_factor:.2f}"
            if safety_factor is not None
            else ""
        )
        verification_summary = (
            f", Voxel-FEM {verification.compliance:.4g} N·mm"
            if verification is not None
            else ", keine Voxel-FEM-Verifikation"
        )
        geometry_fraction = selected.mesh.metadata.get("design_volume_fraction")
        geometry_threshold = selected.mesh.metadata.get("design_volume_threshold")
        geometry_summary = (
            f", Designraum-Geometrie {geometry_fraction:.2%}"
            f", Iso {geometry_threshold:.6g}"
            if isinstance(geometry_fraction, (int, float))
            and isinstance(geometry_threshold, (int, float))
            else ""
        )
        self.statusBar().showMessage(
            f"{self._variants[selected_variant_index].name} erstellt ({completion}): "
            f"{metrics.iterations} Iterationen, "
            f"Gitter {'×'.join(map(str, result.voxel_domain.shape))} @ "
            f"{result.voxel_domain.spacing_mm[0]:g} mm, "
            f"{metrics.free_dof_count:,} freie DOFs, {metrics.solver_name}, "
            f"{metrics.volume_fraction:.1%} Volumen, "
            f"{metrics.solid_volume_mm3:.4g} mm³ SIMP-Volumen{gray_summary}{geometry_summary}"
            f"{safety_summary}, "
            f"Optimierungs-Compliance {metrics.compliance:.4g} N·mm"
            f"{verification_summary}, "
            f"Solverzeit {result.solver_seconds:.2f} s"
        )
        if not result.variants and selected.mesh.metadata.get("postprocess_warnings"):
            QMessageBox.warning(
                self, "Nachbearbeitung",
                "\n".join(selected.mesh.metadata["postprocess_warnings"]),
            )
        if result.variants:
            lines = []
            for item in final_variants:
                fraction = item.mesh.metadata.get("design_volume_fraction")
                level = item.mesh.metadata.get("design_volume_threshold")
                geometry = (
                    f", Geometrie {fraction:.2%}, Iso {level:.6g}"
                    if isinstance(fraction, (int, float)) and isinstance(level, (int, float))
                    else ", Geometrievolumen nicht geprüft"
                )
                lines.append(
                    f"{item.name}: Compliance {item.optimization.compliance:.6g} N·mm, "
                    f"Dichtevolumen {item.optimization.volume_fraction:.2%}{geometry}, "
                    f"Zeit {item.solver_seconds:.2f} s"
                )
                if "taubin_volume_change" in item.mesh.metadata:
                    lines.append(
                        f"  {item.mesh.metadata['reconstruction_mode']}, "
                        f"Taubin-Volumenänderung {item.mesh.metadata['taubin_volume_change']:+.2%}"
                    )
                lines.extend(
                    f"  Warnung: {warning}"
                    for warning in item.mesh.metadata.get("postprocess_warnings", [])
                )
            QMessageBox.information(
                self, "Variantenvergleich", "\n".join(lines)
                + f"\n\nAusgewählt: {selected.name}\n"
                "Die räumliche Gegenüberstellung ist unter „Varianten vergleichen“ verfügbar.",
            )

    def _optimization_failed(self, message: str) -> None:
        self._close_progress_dialog()
        self.statusBar().showMessage(f"Optimierung fehlgeschlagen: {message}")
        QMessageBox.critical(self, "Optimierung fehlgeschlagen", message)

    def _optimization_cancelled(self) -> None:
        self._close_progress_dialog()
        self.statusBar().showMessage("Optimierung abgebrochen.")

    def _optimization_worker_finished(self) -> None:
        self._close_progress_dialog()
        self._study_dock.setEnabled(True)
        if self._open_action is not None:
            self._open_action.setEnabled(True)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._open_project_action is not None:
            self._open_project_action.setEnabled(True)
        self._update_model_controls()

    def _close_progress_dialog(self) -> None:
        if self._progress_dialog is not None:
            self._progress_dialog.close()
            self._progress_dialog = None
        self._remove_intermediate_preview(render=True)

    def _set_selection_enabled(self, enabled: bool) -> None:
        """Enable face selection without disabling camera controls."""
        self._selection_enabled = enabled
        self.plotter.iren.interactor.GetInteractorStyle().SetEnabled(True)
        if not enabled:
            self._gesture_active = False
            self._selection_pointer_active = False
            self._suppress_shift_drag = False
            self._lasso_overlay.set_points([])
        self._select_button.setText(
            "Flächen auswählen: Ein" if enabled else "Flächen auswählen: Aus"
        )
        self.statusBar().showMessage(
            "Kamera: ohne Shift drehen. Auswahl: Shift+Klick oder Shift+Ziehen "
            "(je nach Werkzeug). Shift verschiebt die Kamera nicht."
            if enabled
            else "Linke Maustaste: drehen; Mausrad: zoomen."
        )

    def _clear_selection(self) -> None:
        """Clear the selection and update the viewer."""
        self.document.clear_selection()
        self._refresh_selection()

    def _refresh_selection(self) -> None:
        """Update cell colors and the selected-face count."""
        if self._surface is None:
            return
        self._surface.cell_data["role"] = self.study.face_role_codes(
            self.document.selected_faces
        )
        self._surface.GetCellData().GetArray("role").Modified()
        self._surface.Modified()
        self.plotter.render()
        self._update_selection_label()

    def _update_selection_label(self) -> None:
        """Display the number of selected triangles."""
        self._selection_label.setText(
            f"Aktuelle Auswahl: {len(self.document.selected_faces)} Dreiecke"
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop an active solver thread before the window is destroyed."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.requestInterruption()
            self._worker.wait()
        if (
            self._resolution_worker is not None
            and self._resolution_worker.isRunning()
        ):
            self._resolution_worker.requestInterruption()
            self._resolution_worker.wait()
        super().closeEvent(event)


def run() -> int:
    """Start the Qt application."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()
