"""Create convergence plots and 3D preview images for experiment folders.

For ``results/<experiment>`` this writes

* ``convergence.png``  - compliance and relative change per iteration for every
  pitch; with ``--compare <other experiment>`` both experiments are overlaid,
* ``preview_<pitch>.png`` - the reconstructed ``model.stl`` seen along the
  extrusion plane (XZ), next to the compared experiment's geometry if given.

Example::

    python -m examples.make_result_plots 002_oszillationsfix_v1 --compare 001_baseline_vor_optimierer_aenderung
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyvista as pv  # noqa: E402

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def _read_history(path: Path) -> dict[str, list[float]]:
    columns: dict[str, list[float]] = {
        "iteration": [],
        "compliance": [],
        "relative_compliance_change": [],
        "beta": [],
    }
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            columns["iteration"].append(float(row["iteration"]))
            columns["compliance"].append(float(row["compliance"]))
            columns["beta"].append(float(row["beta"]))
            value = row["relative_compliance_change"]
            columns["relative_compliance_change"].append(
                float(value) if value else float("nan")
            )
    return columns


def _pitch_dirs(experiment: Path) -> list[Path]:
    return sorted(
        (path for path in experiment.glob("pitch_*mm") if path.is_dir()),
        key=lambda path: -float(path.name[6:-2]),
    )


def plot_convergence(experiment: Path, other: Path | None) -> None:
    pitches = _pitch_dirs(experiment)
    figure, axes = plt.subplots(
        2, len(pitches), figsize=(5.2 * len(pitches), 7), squeeze=False
    )
    for column, pitch_dir in enumerate(pitches):
        for label, root, style in (
            (other.name if other else None, other, "--"),
            (experiment.name, experiment, "-"),
        ):
            if root is None:
                continue
            history_path = root / pitch_dir.name / "history.csv"
            if not history_path.exists():
                continue
            history = _read_history(history_path)
            axes[0][column].plot(
                history["iteration"], history["compliance"], style, label=label
            )
            axes[1][column].semilogy(
                history["iteration"],
                history["relative_compliance_change"],
                style,
                label=label,
            )
        axes[0][column].set_title(pitch_dir.name.replace("pitch_", "Voxelgröße "))
        axes[0][column].set_yscale("log")
        axes[0][column].set_ylabel("Compliance [N·mm]")
        axes[1][column].set_ylabel("relative Compliance-Änderung")
        axes[1][column].set_xlabel("Iteration")
        axes[0][column].grid(alpha=0.3)
        axes[1][column].grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(experiment / "convergence.png", dpi=110)
    plt.close(figure)


def render_previews(experiment: Path, other: Path | None) -> None:
    for pitch_dir in _pitch_dirs(experiment):
        entries = []
        if other is not None and (other / pitch_dir.name / "model.stl").exists():
            entries.append((other.name, other / pitch_dir.name / "model.stl"))
        entries.append((experiment.name, pitch_dir / "model.stl"))
        plotter = pv.Plotter(
            shape=(len(entries), 1),
            off_screen=True,
            window_size=(1100, 360 * len(entries)),
        )
        for row, (title, stl) in enumerate(entries):
            plotter.subplot(row, 0)
            plotter.add_mesh(
                pv.read(stl),
                color="#9fb6cd",
                smooth_shading=True,
                split_sharp_edges=True,
            )
            plotter.add_text(f"{title} / {pitch_dir.name}", font_size=9)
            plotter.camera_position = "xz"
            plotter.camera.zoom(1.25)
        plotter.screenshot(experiment / f"preview_{pitch_dir.name[6:]}.png")
        plotter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--compare")
    args = parser.parse_args()
    experiment = RESULTS_ROOT / args.experiment
    other = RESULTS_ROOT / args.compare if args.compare else None
    plot_convergence(experiment, other)
    render_previews(experiment, other)


if __name__ == "__main__":
    main()
