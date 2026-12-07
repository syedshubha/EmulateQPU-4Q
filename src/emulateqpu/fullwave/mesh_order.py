"""Compare P2 and P3 electrostatics on the same registered mesh."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .._engine.model import static_zz_MHz
from ..io import atomic_json, digest, file_hash, read_json
from .mesh_axes import _extension, _idle_models
from .mesh_study import _file, _interval, _local_frequency_changes, _native_run, _run_bound_case
from .reduction import _case

PLAN_FILE = "mesh-order.json"
PLAN_SCHEMA = "emulateqpu.fullwave.mesh-order-plan.v1"
REPORT_SCHEMA = "emulateqpu.fullwave.mesh-order-report.v1"
CONFIG_FILE = "electrostatic.json"
MANIFEST_FILE = "field-inputs.json"


def _reference(extension):
    plan, plan_sha, _, _, design = _extension(extension)
    binding = plan["levels"][-1]
    case = extension / binding["level"]
    config = read_json(case / CONFIG_FILE)
    if config["Solver"]["Order"] != 2 or config["Solver"].get("PartialAssemblyOrder") != 3:
        raise ValueError("The order diagnostic needs the registered P2 case with PartialAssemblyOrder=3")
    config["Solver"]["Order"] = 3
    return case, binding, plan_sha, design, config


def _p3_binding(root, reference, binding, config):
    case = root / binding["level"]
    if case.is_symlink():
        raise ValueError(f"Unsafe P3 case {case}")
    _, manifest, _ = _case(case, binding["level"])
    expected = read_json(reference / MANIFEST_FILE)
    expected["files_sha256"][CONFIG_FILE] = file_hash(case / CONFIG_FILE)
    if manifest != expected or read_json(case / CONFIG_FILE) != config:
        raise ValueError("P3 inputs must match the P2 case with only Solver.Order changed")
    return {**binding, "config_sha256": expected["files_sha256"][CONFIG_FILE],
            "field_inputs_sha256": file_hash(_file(case / MANIFEST_FILE))}


def prepare_order(extension, output):
    extension, root = Path(extension).resolve(), Path(output).resolve()
    reference, binding, source_sha, _, config = _reference(extension)
    root.mkdir(parents=True, exist_ok=False)
    case = root / binding["level"]
    case.mkdir()
    manifest = read_json(reference / MANIFEST_FILE)
    for name in manifest["files_sha256"]:
        if name != CONFIG_FILE:
            shutil.copyfile(reference / name, case / name)
    atomic_json(case / CONFIG_FILE, config)
    manifest["files_sha256"][CONFIG_FILE] = file_hash(case / CONFIG_FILE)
    atomic_json(case / MANIFEST_FILE, manifest)
    plan = {"schema": PLAN_SCHEMA, "source_extension": str(extension), "source_extension_sha256": source_sha,
            "P2": binding, "P3": _p3_binding(root, reference, binding, config)}
    atomic_json(root / PLAN_FILE, plan)
    return plan


def _order_study(root):
    path = _file(root / PLAN_FILE)
    plan = read_json(path)
    reference, binding, source_sha, design, config = _reference(Path(plan["source_extension"]))
    if (plan["schema"] != PLAN_SCHEMA or source_sha != plan["source_extension_sha256"]
            or binding != plan["P2"] or _p3_binding(root, reference, binding, config) != plan["P3"]):
        raise ValueError("The mesh order inputs changed since registration")
    return plan, file_hash(path), reference, design


def run_order(root, *, executable, mpi_ranks=1, launcher=None, build_manifest=None, memory_mb=8192, wall_time_s=600):
    root = Path(root).resolve()
    plan, plan_sha, _, _ = _order_study(root)
    binding = plan["P3"]
    result = _run_bound_case(root / binding["level"], binding, plan_sha, verify_inputs=lambda: _order_study(root)[1],
                             qualification_inputs=False, executable=executable, mpi_ranks=mpi_ranks,
                             launcher=launcher, build_manifest=build_manifest, memory_mb=memory_mb,
                             wall_time_s=wall_time_s, diagnostic=True, require_pinned_source=True)
    if result.get("resource_stop"):
        return {**result, "status": "INCOMPLETE"}
    return result


def _comparison(p2, p3, design):
    modes = design["mode_order"]
    data = modes[::2]
    models = _idle_models([p2[1], p3[1]], design)
    zz2, zz3 = map(static_zz_MHz, models)
    neighbors = (f"{first}-{second}" for first, second in zip(data, data[1:]))
    return {**_interval(p2, p3, modes), "fixed_EJ_local_f01": _local_frequency_changes(p2[1], p3[1], design),
            "differential_EC_diagonal_delta_MHz": {
                mode: float((p3[1][i, i] - p2[1][i, i]) * 1000) for i, mode in enumerate(modes)},
            "fixed_idle_static_ZZ_MHz": {key: {"P2": zz2[key], "P3": zz3[key],
                                               "delta_kHz": (zz3[key] - zz2[key]) * 1000} for key in neighbors},
            "static_ZZ_model": {"local_levels_per_mode": list(models[0].basis.dims),
                                "charge_cutoff": models[0].cell["ncut"],
                                "minimum_dressed_bare_overlap": {
                                    order: min(model.analysis["dressed_bare_overlap"].values())
                                    for order, model in zip(("P2", "P3"), models, strict=True)}}}


def analyze_order(root, output):
    root, destination = Path(root).resolve(), Path(output).resolve()
    plan, plan_sha, reference, design = _order_study(root)
    orders = {"P2": (reference, plan["source_extension_sha256"]),
              "P3": (root / plan["P3"]["level"], plan_sha)}
    runs, matrices = {}, {}
    for order, (case, study_sha) in orders.items():
        try:
            progress, measured = _native_run(case, plan[order], study_sha, design, diagnostic_unbound=False,
                                             accept_pinned_diagnostic=(order == "P3"))
        except (OSError, KeyError, TypeError, ValueError) as error:
            progress, measured = {"status": "INVALID", "reason": str(error)}, None
        runs[order] = {**plan[order], **progress}
        if measured is not None and progress["source_pinned_and_bound"]:
            matrices[order] = measured
    report = {"schema": REPORT_SCHEMA, "status": "INCOMPLETE", "plan_sha256": plan_sha,
              "source_extension_sha256": plan["source_extension_sha256"], "design_sha256": digest(design),
              "solver_orders": {"P2": 2, "P3": 3}, "partial_assembly_order": 3,
              "electrostatic_mesh_qualified": False, "runs": runs}
    if len(matrices) == 2:
        p2, p3 = runs["P2"], runs["P3"]
        if p2["run_identity"] != p3["run_identity"]:
            report.update(status="INCONSISTENT_EXECUTION", reason="P2 and P3 solver builds or rank/thread settings differ")
        elif p2["native_mesh_preprocessing"] != p3["native_mesh_preprocessing"]:
            report.update(status="INCONSISTENT_MESH", reason="P2 and P3 mesh preprocessing differs")
        else:
            report.update(status="COMPLETE", comparison=_comparison(matrices["P2"], matrices["P3"], design))
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination / "mesh-order-report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("extension", type=Path)
    prepare.add_argument("output", type=Path)
    run = commands.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("--executable", required=True)
    run.add_argument("--mpi-ranks", type=int, default=1)
    run.add_argument("--launcher", choices=("mpirun", "mpiexec", "srun"))
    run.add_argument("--build-manifest", type=Path, required=True)
    run.add_argument("--memory-mb", type=int, default=8192)
    run.add_argument("--wall-time-s", type=int, default=600)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("root", type=Path)
    analyze.add_argument("output", type=Path)
    args = vars(parser.parse_args(argv))
    action = {"prepare": prepare_order, "run": run_order, "analyze": analyze_order}[args.pop("command")]
    try:
        result = action(**args)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("status", "COMPLETE") == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
