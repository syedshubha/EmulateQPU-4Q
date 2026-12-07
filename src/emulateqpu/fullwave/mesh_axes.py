"""Diagnose edge, bulk and local volume sensitivity of the refined legacy meshes."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from ..io import atomic_json, file_hash, read_json
from .design import AXIS_MESHES, ISLAND_BOX_MESHES, LEGACY_DESIGN_SCHEMA, prepare_design
from .mesh_study import (_case_binding, _file, _interval, _local_frequency_changes,
                         _native_run, _run_bound_case, _study)

PLAN_FILE = "mesh-axes.json"
PLAN_SCHEMA = "emulateqpu.fullwave.mesh-axes-plan.v1"
REPORT_SCHEMA = "emulateqpu.fullwave.mesh-axes-report.v1"
MEDIUM, FINE = "ladder-refined-medium", "ladder-refined-fine"
BULK, EDGE = AXIS_MESHES
BOX, BOX_FINE = ISLAND_BOX_MESHES
DIAGNOSTIC_CASES = {"axes": tuple(AXIS_MESHES), "island_box": tuple(ISLAND_BOX_MESHES)}


def _reference(source):
    study, study_sha = _study(source)
    design = read_json(source / MEDIUM / "design.json") if study.get("ladder") == "refined" else {}
    if (design.get("schema") != LEGACY_DESIGN_SCHEMA or study["electrostatic_order"] != 2
            or study["posthoc_setup"]):
        raise ValueError("The axis diagnostic needs the preregistered refined legacy P2 study")
    return study, study_sha, design


def _bindings(root, study, diagnostic):
    references = [row for row in study["levels"] if row["level"] in (MEDIUM, FINE)]
    levels = []
    for name in DIAGNOSTIC_CASES[diagnostic]:
        design_sha, _, row = _case_binding(root / name, name, 2, study.get("full_assembly", False))
        if (design_sha != study["design_sha256"]
                or any(row["config_sha256"] != ref["config_sha256"] for ref in references)):
            raise ValueError("Axis cases must use the reference geometry and electrostatic configuration")
        levels.append(row)
    if len({row["mesh_sha256"] for row in references + levels}) != 4:
        raise ValueError("An axis diagnostic requires four distinct input meshes")
    return levels


def prepare_axes(reference, output, *, island_box=False):
    source, root = Path(reference).resolve(), Path(output).resolve()
    study, study_sha, _ = _reference(source)
    root.mkdir(parents=True, exist_ok=False)
    diagnostic = "island_box" if island_box else "axes"
    for name in DIAGNOSTIC_CASES[diagnostic]:
        prepare_design(root / name, refinement=name, legacy=True,
                       electrostatic_full_assembly=study.get("full_assembly", False))
    plan = {"schema": PLAN_SCHEMA, "reference_study": str(source), "reference_study_sha256": study_sha,
            "design_sha256": study["design_sha256"], "levels": _bindings(root, study, diagnostic)}
    if island_box:
        plan["diagnostic"] = diagnostic
    atomic_json(root / PLAN_FILE, plan)
    return plan


def _axes(root):
    path = _file(root / PLAN_FILE)
    plan = read_json(path)
    source = Path(plan["reference_study"])
    study, study_sha, design = _reference(source)
    if (plan["schema"] != PLAN_SCHEMA or plan["reference_study_sha256"] != study_sha
            or plan["design_sha256"] != study["design_sha256"]
            or plan["levels"] != _bindings(root, study, plan.get("diagnostic", "axes"))):
        raise ValueError("Axis or reference inputs changed since registration")
    return plan, file_hash(path), source, study, design


def run_axis(root, level, *, executable, mpi_ranks=1, launcher=None, build_manifest=None,
             memory_mb=8192, wall_time_s=600):
    root = Path(root).resolve()
    plan, plan_sha, *_ = _axes(root)
    binding = next((row for row in plan["levels"] if row["level"] == level), None)
    if binding is None:
        raise ValueError(f"Unknown axis case {level!r}")
    return _run_bound_case(root / level, binding, plan_sha, verify_inputs=lambda: _axes(root)[1],
                           qualification_inputs=True, executable=executable, mpi_ranks=mpi_ranks,
                           launcher=launcher, build_manifest=build_manifest, memory_mb=memory_mb,
                           wall_time_s=wall_time_s)


def analyze_axes(root, output):
    root, output = Path(root).resolve(), Path(output)
    plan, plan_sha, source, study, design = _axes(root)
    runs, matrices = {}, {}
    reference_levels = [row for row in study["levels"] if row["level"] in (MEDIUM, FINE)]
    for parent, binding_sha, bindings in ((source, plan["reference_study_sha256"], reference_levels),
                                          (root, plan_sha, plan["levels"])):
        for row in bindings:
            name = row["level"]
            try:
                native, measured = _native_run(parent / name, row, binding_sha, design, False)
            except (OSError, ValueError, TypeError, KeyError) as error:
                native, measured = {"status": "INVALID", "reason": str(error)}, None
            runs[name] = {**row, **native}
            if measured is not None and native["source_pinned_and_bound"]:
                matrices[name] = measured
    same_solver = len({json.dumps(row["run_identity"], sort_keys=True)
                       for row in runs.values() if row["level"] in matrices}) == 1
    island_box = plan.get("diagnostic") == "island_box"
    comparisons = {}
    if same_solver:
        pairs = {
            "bulk_at_medium_edge": (MEDIUM, BULK), "edge_at_medium_bulk": (MEDIUM, EDGE),
            "edge_at_fine_bulk": (BULK, FINE), "bulk_at_fine_edge": (EDGE, FINE),
            "joint_refinement": (MEDIUM, FINE),
        }
        if island_box:
            pairs = {"medium_to_island_box": (MEDIUM, BOX), "island_box_refinement": (BOX, BOX_FINE),
                     "uniform_refinement": (MEDIUM, FINE), "local_vs_uniform_fine": (BOX_FINE, FINE)}
        for name, (start, end) in pairs.items():
            if start in matrices and end in matrices:
                a, b = matrices[start], matrices[end]
                comparisons[name] = {"start": start, "end": end, **_interval(a, b, design["mode_order"]),
                                     "fixed_EJ_local_f01": _local_frequency_changes(a[1], b[1], design)}
    complete = len(matrices) == 4 and same_solver
    status = "COMPLETE" if complete else "INCOMPLETE"
    report = {"schema": REPORT_SCHEMA, "status": status, "plan_sha256": plan_sha,
              "reference_study_sha256": plan["reference_study_sha256"], "design_sha256": plan["design_sha256"],
              "electrostatic_mesh_qualified": False, "runs": runs, "comparisons": comparisons}
    if island_box:
        report["diagnostic"] = "island_box"
    elif complete:
        medium, bulk, edge, fine = (matrices[name] for name in (MEDIUM, BULK, EDGE, FINE))
        delta = [f - b - e + m for m, b, e, f in zip(medium, bulk, edge, fine, strict=True)]
        report["interaction_relative_frobenius"] = {
            name: float(np.linalg.norm(change) / np.linalg.norm(matrix))
            for name, change, matrix in zip(("terminal_C", "differential_EC"), delta, fine, strict=True)}
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "mesh-axes-report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("reference", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--island-box", action="store_true", help="Refine the volume around the islands at fixed edge and bulk targets")
    run = commands.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("level", choices=(*AXIS_MESHES, *ISLAND_BOX_MESHES))
    run.add_argument("--executable", required=True)
    run.add_argument("--mpi-ranks", type=int, default=1)
    run.add_argument("--launcher", choices=("mpirun", "mpiexec", "srun"))
    run.add_argument("--build-manifest", type=Path)
    run.add_argument("--memory-mb", type=int, default=8192)
    run.add_argument("--wall-time-s", type=int, default=600)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("root", type=Path)
    analyze.add_argument("output", type=Path)
    args = vars(parser.parse_args(argv))
    action = {"prepare": prepare_axes, "run": run_axis, "analyze": analyze_axes}[args.pop("command")]
    try:
        result = action(**args)
    except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("status", "COMPLETE") == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
