"""Diagnose edge, bulk and local volume sensitivity of the refined legacy meshes."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from .._engine.model import build_model, static_zz_MHz
from ..chain import linear_chain_cell
from ..io import atomic_json, file_hash, read_json
from .design import (AXIS_MESHES, EDGE_FINE_BULK_MESH, ISLAND_BOX_MESHES,
                     ISLAND_BOX_ULTRAFINE_MESH, LEGACY_DESIGN_SCHEMA, prepare_design)
from .mesh_study import (_case_binding, _file, _interval, _local_frequency_changes,
                         _native_run, _run_bound_case, _study)

PLAN_FILE = "mesh-axes.json"
PLAN_SCHEMA = "emulateqpu.fullwave.mesh-axes-plan.v1"
REPORT_SCHEMA = "emulateqpu.fullwave.mesh-axes-report.v1"
EXTENSION_FILE = "mesh-axis-extension.json"
EXTENSION_SCHEMA = "emulateqpu.fullwave.mesh-axis-extension.v1"
MEDIUM, FINE = "ladder-refined-medium", "ladder-refined-fine"
BULK, EDGE = AXIS_MESHES
BOX, BOX_FINE = ISLAND_BOX_MESHES
DIAGNOSTIC_CASES = {"axes": tuple(AXIS_MESHES), "island_box": tuple(ISLAND_BOX_MESHES)}
EXTRAPOLATION_LEVELS = {"axes": (BULK, FINE, EDGE_FINE_BULK_MESH),
                        "island_box": (BOX, BOX_FINE, ISLAND_BOX_ULTRAFINE_MESH)}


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


def _extension_bindings(root, axis_plan, study):
    diagnostic = axis_plan.get("diagnostic", "axes")
    first, second, finest = EXTRAPOLATION_LEVELS[diagnostic]
    inputs = {row["level"]: row for row in study["levels"] + axis_plan["levels"]}
    design_sha, _, row = _case_binding(root / finest, finest, 2, study.get("full_assembly", False))
    bindings = [inputs[first], inputs[second], row]
    if (design_sha != study["design_sha256"]
            or len({value["config_sha256"] for value in bindings}) != 1
            or len({value["mesh_sha256"] for value in bindings}) != 3):
        raise ValueError("An extrapolation requires three distinct meshes with the same design and solver configuration")
    return bindings


def extend_axes(reference, output):
    """Register a third level without changing the original axis cases or receipts."""
    axis_root, root = Path(reference).resolve(), Path(output).resolve()
    axis_plan, axis_sha, _, study, _ = _axes(axis_root)
    diagnostic = axis_plan.get("diagnostic", "axes")
    level = EXTRAPOLATION_LEVELS[diagnostic][-1]
    root.mkdir(parents=True, exist_ok=True)
    for name in (PLAN_FILE, EXTENSION_FILE):
        if (root / name).exists():
            raise FileExistsError(root / name)
    if not (root / level).exists():
        prepare_design(root / level, refinement=level, legacy=True,
                       electrostatic_full_assembly=study.get("full_assembly", False))
    plan = {"schema": EXTENSION_SCHEMA, "axis_study": str(axis_root), "axis_study_sha256": axis_sha,
            "reference_study_sha256": axis_plan["reference_study_sha256"],
            "diagnostic": diagnostic, "design_sha256": study["design_sha256"],
            "levels": _extension_bindings(root, axis_plan, study)}
    atomic_json(root / EXTENSION_FILE, plan)
    return plan


def _extension(root):
    path = _file(root / EXTENSION_FILE)
    plan = read_json(path)
    axis_root = Path(plan["axis_study"])
    axis_plan, axis_sha, source, study, design = _axes(axis_root)
    if (plan["schema"] != EXTENSION_SCHEMA or plan["axis_study_sha256"] != axis_sha
            or plan["reference_study_sha256"] != axis_plan["reference_study_sha256"]
            or plan["diagnostic"] != axis_plan.get("diagnostic", "axes")
            or plan["design_sha256"] != study["design_sha256"]
            or plan["levels"] != _extension_bindings(root, axis_plan, study)):
        raise ValueError("Extension or reference inputs changed since registration")
    return plan, file_hash(path), axis_root, source, design


def run_axis(root, level, *, executable, mpi_ranks=1, launcher=None, build_manifest=None,
             memory_mb=8192, wall_time_s=600):
    root = Path(root).resolve()
    extension = (root / EXTENSION_FILE).exists()
    load_plan = _extension if extension else _axes
    plan, plan_sha, *_ = load_plan(root)
    bindings = plan["levels"][-1:] if extension else plan["levels"]
    binding = next((row for row in bindings if row["level"] == level), None)
    if binding is None:
        raise ValueError(f"Unknown axis case {level!r}")
    return _run_bound_case(root / level, binding, plan_sha, verify_inputs=lambda: load_plan(root)[1],
                           qualification_inputs=True, executable=executable, mpi_ranks=mpi_ranks,
                           launcher=launcher, build_manifest=build_manifest, memory_mb=memory_mb,
                           wall_time_s=wall_time_s)


def _read_runs(groups, design):
    runs, matrices = {}, {}
    for parent, binding_sha, bindings in groups:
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
    return runs, matrices, same_solver


def _comparisons(pairs, matrices, design):
    comparisons = {}
    for name, (start, end) in pairs.items():
        if start in matrices and end in matrices:
            a, b = matrices[start], matrices[end]
            comparisons[name] = {"start": start, "end": end, **_interval(a, b, design["mode_order"]),
                                 "fixed_EJ_local_f01": _local_frequency_changes(a[1], b[1], design)}
    return comparisons


def _power_law_fit(steps, samples):
    """Fit f(h) = f(0) + A h**p with a positive p and unequal size ratios."""
    coarse, medium, fine = samples
    first_change, last_change = medium - coarse, fine - medium
    result = {"samples": list(samples), "order": None, "limit": None, "fine_to_limit": None,
              "fine_to_limit_relative": None}
    if first_change == last_change == 0:
        return {**result, "status": "UNCHANGED", "limit": fine, "fine_to_limit": 0.0,
                "fine_to_limit_relative": 0.0 if fine else None}
    if not ((first_change > 0 and last_change > 0) or (first_change < 0 and last_change < 0)):
        return {**result, "status": "NONMONOTONIC"}

    a, b = (math.log(left / right) for left, right in zip(steps, steps[1:]))
    observed = math.log(abs(first_change)) - math.log(abs(last_change))
    minimum = math.log(a / b)
    if observed <= minimum:
        return {**result, "status": "NO_POSITIVE_ORDER"}

    def log_ratio(order):
        if order == 0:
            return minimum
        return order * a + math.log(-math.expm1(-order * a)) - math.log(-math.expm1(-order * b))

    upper = (observed - min(0, minimum) + 1) / a
    order = brentq(lambda p: log_ratio(p) - observed, 0, upper)
    if order <= 0:
        return {**result, "status": "NO_POSITIVE_ORDER"}
    shift = last_change * math.exp(-order * b) / -math.expm1(-order * b)
    return {**result, "status": "FIT", "order": order, "limit": fine + shift,
            "fine_to_limit": shift, "fine_to_limit_relative": shift / abs(fine) if fine else None}


@threadpool_limits.wrap(limits=1)
def _idle_models(energies, design):
    modes = design["mode_order"]
    cell = linear_chain_cell(len(modes[::2]))
    cell.update(EJ_idle_GHz=[row["EJ_GHz"] for row in design["junctions"]],
                idle_flux_Phi0=[row["bias_Phi0"] for row in design["junctions"]])
    return [build_model({**cell, "EC_matrix_GHz": ec.tolist()}, dims=(3,) * len(modes)) for ec in energies]


def extrapolate_axis(diagnostic, runs, matrices, design):
    """Estimate per-observable limits along the registered axis using its three solutions."""
    levels = EXTRAPOLATION_LEVELS[diagnostic]
    settings = [runs[level]["mesh_settings"] for level in levels]
    if diagnostic == "island_box":
        axis = "island_box_target_mm"
        targets = [row["island_box"]["target_mm"] for row in settings]
    else:
        axis = "conductor_edge_mm"
        targets = [row[axis] for row in settings]
    if not targets[0] > targets[1] > targets[2] > 0:
        raise ValueError("Extrapolation requires three decreasing positive size targets")
    energies = [matrices[level][1] for level in levels]
    models = _idle_models(energies, design)
    frequencies = [model.analysis["local_f01_GHz"] for model in models]
    zz = [static_zz_MHz(model) for model in models]
    modes = design["mode_order"]
    qubits = modes[::2]
    adjacent_pairs = [f"{a}-{b}" for a, b in zip(qubits, qubits[1:])]
    model = models[0]
    return {"axis": axis, "levels": list(levels), "targets_mm": targets,
            "fixed_EJ_local_f01_GHz": {
                mode: _power_law_fit(targets, [row[i] for row in frequencies]) for i, mode in enumerate(modes)},
            "differential_EC_diagonal_MHz": {
                mode: _power_law_fit(targets, [float(ec[i, i] * 1000) for ec in energies])
                for i, mode in enumerate(modes)},
            "differential_EC_nearest_neighbors_MHz": [
                {"modes": [a, b], **_power_law_fit(targets, [float(ec[i, i + 1] * 1000) for ec in energies])}
                for i, (a, b) in enumerate(zip(modes, modes[1:]))],
            "fixed_idle_static_ZZ_MHz": {
                pair: _power_law_fit(targets, [row[pair] for row in zz]) for pair in adjacent_pairs},
            "static_ZZ_model": {"local_levels_per_mode": list(model.basis.dims),
                                "tensor_dimension": int(model.basis.dimension), "charge_cutoff": model.cell["ncut"],
                                "minimum_dressed_bare_overlap": [
                                    min(row.analysis["dressed_bare_overlap"].values()) for row in models]}}


def _analyze_extension(root):
    plan, plan_sha, axis_root, source, design = _extension(root)
    diagnostic = plan["diagnostic"]
    first, second, third = plan["levels"]
    second_parent, second_hash = (axis_root, plan["axis_study_sha256"]) if diagnostic == "island_box" else (
        source, plan["reference_study_sha256"])
    runs, matrices, same_solver = _read_runs(((axis_root, plan["axis_study_sha256"], [first]),
                                             (second_parent, second_hash, [second]), (root, plan_sha, [third])), design)
    levels = EXTRAPOLATION_LEVELS[diagnostic]
    coarse, medium, fine = levels
    pairs = {"coarse_to_medium": (coarse, medium), "medium_to_fine": (medium, fine)}
    report = {"schema": REPORT_SCHEMA, "status": "INCOMPLETE", "plan_sha256": plan_sha,
              "axis_study_sha256": plan["axis_study_sha256"], "diagnostic": diagnostic,
              "reference_study_sha256": plan["reference_study_sha256"], "design_sha256": plan["design_sha256"],
              "electrostatic_mesh_qualified": False, "runs": runs,
              "comparisons": _comparisons(pairs, matrices, design) if same_solver else {}}
    if len(matrices) == 3:
        counts = [runs[level]["solved_tetrahedra"] for level in levels]
        if not same_solver:
            report["status"] = "INCONSISTENT_EXECUTION"
        elif not counts[0] < counts[1] < counts[2]:
            report["status"] = "NONMONOTONIC_MESH_SIZE"
        else:
            report["status"] = "COMPLETE"
            report["extrapolation"] = extrapolate_axis(diagnostic, runs, matrices, design)
    return report


def _analyze_original(root):
    plan, plan_sha, source, study, design = _axes(root)
    reference_levels = [row for row in study["levels"] if row["level"] in (MEDIUM, FINE)]
    runs, matrices, same_solver = _read_runs(((source, plan["reference_study_sha256"], reference_levels),
                                             (root, plan_sha, plan["levels"])), design)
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
        comparisons = _comparisons(pairs, matrices, design)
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
    return report


def analyze_axes(root, output):
    root, output = Path(root).resolve(), Path(output)
    report = _analyze_extension(root) if (root / EXTENSION_FILE).exists() else _analyze_original(root)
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
    extend = commands.add_parser("extend", help="Add one finer mesh to a registered axis study")
    extend.add_argument("reference", type=Path, help="Directory containing the original mesh-axes.json")
    extend.add_argument("output", type=Path)
    run = commands.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("level", choices=(*AXIS_MESHES, *ISLAND_BOX_MESHES, EDGE_FINE_BULK_MESH, ISLAND_BOX_ULTRAFINE_MESH))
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
    action = {"prepare": prepare_axes, "extend": extend_axes,
              "run": run_axis, "analyze": analyze_axes}[args.pop("command")]
    try:
        result = action(**args)
    except (ImportError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("status", "COMPLETE") == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
