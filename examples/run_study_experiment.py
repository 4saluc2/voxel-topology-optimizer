"""Run a saved study project and archive every artefact in a results folder.

Each run is written to ``results/<experiment>/<run>/`` and contains

* ``summary.json``   - metrics, settings and timings of the run,
* ``history.csv``    - per-iteration compliance, design change, beta, volume, time,
* ``model.stl``      - the reconstructed result geometry,
* ``project.femproject`` - the original model plus this run as a variant,
  openable in the GUI via "Projekt öffnen".

``results/INDEX.md`` is regenerated from all summaries. Example::

    python -m examples.run_study_experiment --project results/_inputs/extended_beam.femproject \
        --experiment 002_oscillation_fix --pitch 2 --pitch 1.5
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import generative_design  # Configure numerical threads before NumPy is imported.
import numpy as np
import psutil

from generative_design.core.pipeline import optimize_mesh_region
from generative_design.io import ProjectVariant, load_project, save_project
from generative_design.solver import (
    IterationProgress,
    Material,
    OptimizationOptions,
    generic_material,
    material_preset,
)

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def material_from_settings(settings: dict[str, Any]) -> Material:
    """Rebuild the GUI material selection stored in a project."""
    key = settings.get("combos", {}).get("material", "generic")
    fields = settings.get("fields", {})
    if key == "custom":
        return Material(
            "Eigene Werte",
            float(fields["custom_young"]),
            float(fields["custom_poisson"]),
            float(fields["custom_density"]),
            float(fields["custom_yield"]),
        )
    return generic_material() if key == "generic" else material_preset(key)


def options_from_settings(
    settings: dict[str, Any], voxel_size_mm: float, max_iterations: int | None
) -> OptimizationOptions:
    """Mirror the option construction of the GUI for a given voxel size."""
    fields = settings["fields"]
    return OptimizationOptions(
        volume_fraction=float(fields["volume_percent"]) / 100.0,
        max_iterations=max_iterations or int(fields["maximum_iterations"]),
        filter_radius=float(fields["filter_radius_mm"]) / voxel_size_mm,
        move_limit=0.1,
        projection_beta_start=1.0,
        projection_beta_max=8.0,
        projection_beta_interval=10,
        extrusion_axis=settings["combos"].get("extrusion_constraint"),
        extrusion_2d=settings.get("extrusion_2d", False),
        direct_solver_dof_limit=int(fields["direct_solver_dof_limit"]),
    )


def run_one(
    project_path: Path,
    experiment_dir: Path,
    pitch: float,
    max_iterations: int | None,
    overrides: dict[str, Any],
    note: str,
) -> dict[str, Any]:
    """Run one voxel size and write all artefacts; return the summary."""
    project = load_project(project_path)
    settings = project.settings
    fields = settings["fields"]
    options = replace(
        options_from_settings(settings, pitch, max_iterations), **overrides
    )
    material = material_from_settings(settings)

    run_dir = experiment_dir / f"pitch_{pitch:g}mm"
    run_dir.mkdir(parents=True, exist_ok=False)

    log: list[dict[str, Any]] = []
    last = [time.perf_counter()]
    history_path = run_dir / "history.csv"
    history_fields = [
        "iteration", "seconds", "compliance", "relative_compliance_change",
        "maximum_design_change", "beta", "volume_fraction", "linear_solver",
        "cg_iterations",
    ]
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=history_fields).writeheader()

    def on_progress(progress: IterationProgress) -> None:
        now = time.perf_counter()
        row = {
                "iteration": progress.iteration,
                "seconds": now - last[0],
                "compliance": progress.compliance,
                "relative_compliance_change": progress.relative_compliance_change,
                "maximum_design_change": progress.maximum_design_change,
                "beta": progress.projection_beta,
                "volume_fraction": progress.volume_fraction,
                "linear_solver": progress.linear_solver,
                "cg_iterations": progress.linear_solver_iterations,
        }
        log.append(row)
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=history_fields).writerow(row)
        last[0] = now

    started = time.perf_counter()
    last[0] = started
    process = psutil.Process()
    peak_rss = [process.memory_info().rss]
    stop_sampling = threading.Event()

    def sample_memory() -> None:
        while not stop_sampling.wait(0.1):
            peak_rss[0] = max(peak_rss[0], process.memory_info().rss)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    try:
        result = optimize_mesh_region(
            project.mesh,
            project.study,
            pitch,
            float(fields["design_depth_mm"]),
            material,
            options,
            progress_callback=on_progress,
            max_voxel_cells=int(fields["maximum_voxel_cells"]),
            smoothing_sigma_voxels=float(fields["smoothing_sigma_voxels"]),
            coarse_to_fine_start=False,
            minimum_component_voxels=int(fields["minimum_component_voxels"]),
            minimum_hole_voxels=int(fields["minimum_hole_voxels"]),
            taubin_iterations=int(fields["taubin_iterations"]),
        )
        peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
    finally:
        stop_sampling.set()
        sampler.join()
    elapsed = time.perf_counter() - started

    optimization = result.optimization
    design = result.voxel_domain.design_mask
    projected = optimization.density[design]
    history_rows = log
    final_beta = options.projection_beta_max
    at_final_beta = [r for r in log if r["beta"] >= final_beta]
    best_final = (
        min(at_final_beta, key=lambda r: r["compliance"]) if at_final_beta else None
    )
    tail = log[-20:]
    tail_compliance = [r["compliance"] for r in tail]
    tail_changes = [
        r["relative_compliance_change"]
        for r in tail
        if r["relative_compliance_change"] is not None
    ]
    verification = result.verification
    summary: dict[str, Any] = {
        "note": note,
        "pitch_mm": pitch,
        "effective_spacing_mm": list(result.voxel_domain.spacing_mm),
        "grid": list(result.voxel_domain.shape),
        "design_cells": int(np.count_nonzero(design)),
        "free_dofs": optimization.free_dof_count,
        "solver": optimization.solver_name,
        "iterations": optimization.iterations,
        "max_iterations": options.max_iterations,
        "converged": optimization.converged,
        "total_seconds": elapsed,
        "sampled_peak_rss_bytes": peak_rss[0],
        "optimizer_seconds_per_iteration": float(np.mean([r["seconds"] for r in log])),
        "pipeline_solver_seconds": result.solver_seconds,
        "compliance_final": optimization.compliance,
        "compliance_best_at_final_beta": (
            None if best_final is None else best_final["compliance"]
        ),
        "best_iteration_at_final_beta": (
            None if best_final is None else best_final["iteration"]
        ),
        "tail20_compliance_spread_percent": (
            100.0 * (max(tail_compliance) - min(tail_compliance)) / min(tail_compliance)
        ),
        "tail20_max_relative_change_percent": (
            100.0 * max(tail_changes) if tail_changes else None
        ),
        "volume_fraction": optimization.volume_fraction,
        "gray_fraction_projected_0.1_0.9": float(
            np.mean((projected > 0.1) & (projected < 0.9))
        ),
        "gray_fraction_filtered_diagnostic": (
            optimization.density_diagnostics.gray_fraction
            if optimization.density_diagnostics
            else None
        ),
        "threshold_volume_fraction": (
            optimization.density_diagnostics.threshold_volume_fraction
            if optimization.density_diagnostics
            else None
        ),
        "component_sizes_voxels": (
            list(optimization.density_diagnostics.component_sizes_voxels[:6])
            if optimization.density_diagnostics
            else None
        ),
        "verification_compliance": (
            None if verification is None else verification.compliance
        ),
        "verification_max_von_mises_masked_mpa": (
            None if verification is None else verification.maximum_von_mises_mpa_masked
        ),
        "mesh_faces": len(result.mesh.faces),
        "mesh_watertight": bool(result.mesh.is_watertight),
        "options": asdict(options),
        "machine": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    result.mesh.export(run_dir / "model.stl")
    save_project(
        run_dir / "project.femproject",
        project.mesh,
        project.source_path,
        project.study,
        project.selected_faces,
        project.face_refinement_mm,
        {
            **settings,
            "fields": {
                **fields,
                "voxel_size_mm": f"{pitch:g}",
                "filter_radius_mm": f"{options.filter_radius * pitch:.12g}",
                "volume_percent": f"{options.volume_fraction * 100:.12g}",
                "maximum_iterations": str(options.max_iterations),
                "direct_solver_dof_limit": str(options.direct_solver_dof_limit),
            },
            "combos": {**settings["combos"], "extrusion_constraint": options.extrusion_axis},
            "coarse_to_fine": False,
            "extrusion_2d": options.extrusion_2d,
            "experiment_optimization_options": asdict(options),
        },
        [
            ProjectVariant(
                name=f"{experiment_dir.name} / {pitch:g} mm",
                mesh=result.mesh,
                result=optimization,
                solver_seconds=result.solver_seconds,
                voxel_grid_shape=result.voxel_domain.shape,
                voxel_size_mm=result.voxel_domain.spacing_mm,
                verification=result.verification,
            )
        ],
        selected_variant_index=0,
    )
    return summary


def rebuild_index() -> None:
    """Regenerate ``results/INDEX.md`` from every ``summary.json``."""
    rows = []
    for summary_path in sorted(RESULTS_ROOT.glob("*/pitch_*/summary.json")):
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        best = data.get("compliance_best_at_final_beta")
        rows.append(
            "| {exp} | {run} | {its}/{max} | {conv} | {final:.4g} | {best} | "
            "{spread:.2f} % | {sec:.0f} s | {gray:.0%} |".format(
                exp=summary_path.parent.parent.name,
                run=summary_path.parent.name,
                its=data["iterations"],
                max=data["max_iterations"],
                conv="ja" if data["converged"] else "nein",
                final=data["compliance_final"],
                best="–" if best is None else f"{best:.4g}",
                spread=data["tail20_compliance_spread_percent"],
                sec=data["total_seconds"],
                gray=data["gray_fraction_projected_0.1_0.9"],
            )
        )
    header = (
        "# Ergebnisübersicht\n\n"
        "Automatisch erzeugt von `examples/run_study_experiment.py`. Jede Zeile\n"
        "verweist auf einen Ordner `<Experiment>/<Lauf>/` mit `summary.json`,\n"
        "`history.csv`, `model.stl` und `project.femproject`. Die Spalte\n"
        "„konvergiert“ gibt den beim jeweiligen Lauf gespeicherten Status wieder;\n"
        "ältere Läufe können trotz noch veränderlicher Dichte aufgrund eines\n"
        "Compliance-Plateaus als konvergiert markiert sein. Siehe 002 und 008.\n\n"
        "| Experiment | Lauf | Iterationen | konvergiert | Compliance (Ende) | "
        "beste Iterate bei β_max | Schwankung letzte 20 It. | Zeit | Graustufen (proj.) |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULTS_ROOT / "INDEX.md").write_text(
        header + "\n".join(rows) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--experiment")
    parser.add_argument("--pitch", type=float, action="append")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override an OptimizationOptions field (numeric values).",
    )
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()
    if args.rebuild_index:
        rebuild_index()
        return
    if not (args.project and args.experiment and args.pitch):
        parser.error("--project, --experiment and --pitch are required")
    overrides: dict[str, Any] = {}
    for item in args.option:
        name, value = item.split("=", 1)
        overrides[name] = float(value) if "." in value or "e" in value else int(value)
    experiment_dir = RESULTS_ROOT / args.experiment
    for pitch in args.pitch:
        summary = run_one(
            args.project, experiment_dir, pitch, args.iterations, overrides, args.note
        )
        print(
            f"{args.experiment} {pitch:g} mm: {summary['iterations']} it, "
            f"converged={summary['converged']}, C={summary['compliance_final']:.5g}, "
            f"{summary['total_seconds']:.1f} s"
        )
        rebuild_index()


if __name__ == "__main__":
    main()
