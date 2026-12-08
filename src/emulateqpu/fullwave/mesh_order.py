"""Compare electrostatic element orders on the same registered mesh."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .._engine.model import static_zz_MHz
from ..io import atomic_json, digest, file_hash, read_json
from .mesh_axes import _extension, _idle_models, _power_law_fit
from .mesh_study import _file, _interval, _local_frequency_changes, _native_run, _run_bound_case
from .reduction import _case

PLAN_FILE = "mesh-order.json"
PLAN_SCHEMA = "emulateqpu.fullwave.mesh-order-plan.v1"
REPORT_SCHEMA = "emulateqpu.fullwave.mesh-order-report.v1"
CONFIG_FILE = "electrostatic.json"
MANIFEST_FILE = "field-inputs.json"
P_FIT_RESOLUTION_MHZ = 1e-6


def _reference(extension, order, capacitance_only):
    if type(order) is not int or order not in (3, 4):
        raise ValueError("The target element order must be 3 or 4")
    if type(capacitance_only) is not bool or (capacitance_only and order != 4):
        raise ValueError("The capacitance-only option is available for P4")
    plan, plan_sha, _, _, design = _extension(extension)
    binding = plan["levels"][-1]
    case = extension / binding["level"]
    config = read_json(case / CONFIG_FILE)
    if config["Solver"]["Order"] != 2 or config["Solver"].get("PartialAssemblyOrder") != 3:
        raise ValueError("The order diagnostic needs the registered P2 case with PartialAssemblyOrder=3")
    config["Solver"]["Order"] = order
    if capacitance_only:
        # With adaptation disabled, the estimator runs after each potential solve
        # and does not enter the terminal capacitance. Its zero guess meets this tolerance.
        config["Solver"]["Linear"]["EstimatorTol"] = 2.0
    return case, binding, plan_sha, design, config


def _target_binding(root, reference, binding, config):
    case = root / binding["level"]
    if case.is_symlink():
        raise ValueError(f"Unsafe order-study case {case}")
    _, manifest, _ = _case(case, binding["level"])
    expected = read_json(reference / MANIFEST_FILE)
    expected["files_sha256"][CONFIG_FILE] = file_hash(case / CONFIG_FILE)
    if manifest != expected or read_json(case / CONFIG_FILE) != config:
        raise ValueError("Higher-order inputs must match the registered solver changes on the P2 mesh")
    return {**binding, "config_sha256": expected["files_sha256"][CONFIG_FILE],
            "field_inputs_sha256": file_hash(_file(case / MANIFEST_FILE))}


def prepare_order(extension, output, *, order=3, capacitance_only=False):
    extension, root = Path(extension).resolve(), Path(output).resolve()
    reference, binding, source_sha, _, config = _reference(extension, order, capacitance_only)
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
            "P2": binding, f"P{order}": _target_binding(root, reference, binding, config)}
    if order != 3:
        plan["target_order"] = order
    if capacitance_only:
        plan["capacitance_only"] = True
    atomic_json(root / PLAN_FILE, plan)
    return plan


def _order_study(root):
    path = _file(root / PLAN_FILE)
    plan = read_json(path)
    order = plan.get("target_order", 3)
    reference, binding, source_sha, design, config = _reference(
        Path(plan["source_extension"]), order, plan.get("capacitance_only", False))
    if (plan["schema"] != PLAN_SCHEMA or source_sha != plan["source_extension_sha256"]
            or binding != plan["P2"] or _target_binding(root, reference, binding, config) != plan[f"P{order}"]):
        raise ValueError("The mesh order inputs changed since registration")
    return plan, file_hash(path), reference, design


def run_order(root, *, executable, mpi_ranks=1, launcher=None, build_manifest=None, memory_mb=8192, wall_time_s=600):
    root = Path(root).resolve()
    plan, plan_sha, _, _ = _order_study(root)
    binding = plan[f"P{plan.get('target_order', 3)}"]
    result = _run_bound_case(root / binding["level"], binding, plan_sha, verify_inputs=lambda: _order_study(root)[1],
                             qualification_inputs=False, executable=executable, mpi_ranks=mpi_ranks,
                             launcher=launcher, build_manifest=build_manifest, memory_mb=memory_mb,
                             wall_time_s=wall_time_s, diagnostic=True, require_pinned_source=True)
    if result.get("resource_stop"):
        return {**result, "status": "INCOMPLETE"}
    return result


def _comparison(first, second, design, *, labels=("P2", "P3")):
    modes = design["mode_order"]
    data = modes[::2]
    models = _idle_models([first[1], second[1]], design)
    zz_first, zz_second = map(static_zz_MHz, models)
    neighbors = (f"{a}-{b}" for a, b in zip(data, data[1:]))
    return {**_interval(first, second, modes),
            "fixed_EJ_local_f01": _local_frequency_changes(first[1], second[1], design),
            "differential_EC_diagonal_delta_MHz": {
                mode: float((second[1][i, i] - first[1][i, i]) * 1000) for i, mode in enumerate(modes)},
            "fixed_idle_static_ZZ_MHz": {key: {labels[0]: zz_first[key], labels[1]: zz_second[key],
                                               "delta_kHz": (zz_second[key] - zz_first[key]) * 1000}
                                        for key in neighbors},
            "static_ZZ_model": {"local_levels_per_mode": list(models[0].basis.dims),
                                "charge_cutoff": models[0].cell["ncut"],
                                "minimum_dressed_bare_overlap": {
                                    order: min(model.analysis["dressed_bare_overlap"].values())
                                    for order, model in zip(labels, models, strict=True)}}}


def _fit_in_order(samples):
    first = samples[1] - samples[0]
    last = samples[2] - samples[1]
    fit = {"samples_MHz": list(samples), "increments_MHz": [first, last], "geometric": None, "algebraic": None}
    if min(abs(first), abs(last)) <= P_FIT_RESOLUTION_MHZ:
        return {**fit, "status": "UNRESOLVED"}
    if first * last < 0:
        return {**fit, "status": "NONMONOTONIC"}
    ratio = last / first
    if abs(first - last) <= 2 * P_FIT_RESOLUTION_MHZ:
        return {**fit, "status": "UNRESOLVED_CONTRACTION", "ratio": ratio}
    if ratio >= 1:
        return {**fit, "status": "NONCONTRACTING", "ratio": ratio}
    correction = last * ratio / (1 - ratio)
    algebraic = _power_law_fit((1 / 2, 1 / 3, 1 / 4), samples)
    return {**fit, "status": "FIT", "ratio": ratio,
            "geometric": {"limit_MHz": samples[-1] + correction, "P4_to_limit_MHz": correction},
            "algebraic": {"status": algebraic["status"], "exponent": algebraic["order"],
                          "limit_MHz": algebraic["limit"], "P4_to_limit_MHz": algebraic["fine_to_limit"]}}


def _order_fits(matrices, comparisons, design):
    earlier, later = (comparisons[name] for name in ("P2_to_P3", "P3_to_P4"))
    first_frequencies, final_frequencies = (row["fixed_EJ_local_f01"] for row in (earlier, later))
    energies = [matrices[order][1] for order in ("P2", "P3", "P4")]
    modes = design["mode_order"]
    return {"resolution_MHz": P_FIT_RESOLUTION_MHZ,
            "fixed_EJ_local_f01_MHz": {
                mode: _fit_in_order([1000 * first_frequencies[mode]["coarse_GHz"],
                                     1000 * first_frequencies[mode]["fine_GHz"],
                                     1000 * final_frequencies[mode]["fine_GHz"]]) for mode in modes},
            "differential_EC_diagonal_MHz": {
                mode: _fit_in_order([float(ec[i, i] * 1000) for ec in energies]) for i, mode in enumerate(modes)},
            "differential_EC_nearest_neighbors_MHz": {
                f"{a}-{b}": _fit_in_order([float(ec[i, i + 1] * 1000) for ec in energies])
                for i, (a, b) in enumerate(zip(modes, modes[1:]))},
            "fixed_idle_static_ZZ_MHz": {
                pair: _fit_in_order([row["P2"], row["P3"], later["fixed_idle_static_ZZ_MHz"][pair]["P4"]])
                for pair, row in earlier["fixed_idle_static_ZZ_MHz"].items()}}


def _capacitance_energy_check(first, second):
    difference = first - second
    return float(np.linalg.eigvalsh((difference + difference.T) / 2).min() * 1e15)


def order_diagnostics(matrices, design):
    intervals = {"P2_to_P3": ("P2", "P3"), "P3_to_P4": ("P3", "P4")}
    comparisons = {name: _comparison(matrices[start], matrices[end], design, labels=(start, end))
                   for name, (start, end) in intervals.items()}
    energy_check = {name: _capacitance_energy_check(matrices[start][0], matrices[end][0])
                    for name, (start, end) in intervals.items()}
    return {"comparisons": comparisons, "minimum_C_coarse_minus_fine_eigenvalue_fF": energy_check,
            "fixed_mesh_extrapolation": _order_fits(matrices, comparisons, design)}


def analyze_order(root, output, *, p3=None):
    root, destination = Path(root).resolve(), Path(output).resolve()
    plan, plan_sha, reference, design = _order_study(root)
    target = plan.get("target_order", 3)
    target_label = f"P{target}"
    orders = {"P2": (reference, plan["source_extension_sha256"], plan["P2"])}
    if target == 4:
        if p3 is None:
            raise ValueError("P4 analysis requires the registered P3 study via --p3")
        p3_root = Path(p3).resolve()
        p3_plan, p3_sha, _, _ = _order_study(p3_root)
        if (p3_plan.get("target_order", 3) != 3 or p3_plan["P2"] != plan["P2"]
                or p3_plan["source_extension_sha256"] != plan["source_extension_sha256"]):
            raise ValueError("The P3 study must use the same registered P2 reference")
        orders["P3"] = (p3_root / p3_plan["P3"]["level"], p3_sha, p3_plan["P3"])
    orders[target_label] = (root / plan[target_label]["level"], plan_sha, plan[target_label])
    runs, matrices = {}, {}
    for order, (case, study_sha, binding) in orders.items():
        try:
            progress, measured = _native_run(case, binding, study_sha, design, diagnostic_unbound=False,
                                             accept_pinned_diagnostic=(order != "P2"))
        except (OSError, KeyError, TypeError, ValueError) as error:
            progress, measured = {"status": "INVALID", "reason": str(error)}, None
        runs[order] = {**binding, **progress}
        if measured is not None and progress["source_pinned_and_bound"]:
            matrices[order] = measured
    report = {"schema": REPORT_SCHEMA, "status": "INCOMPLETE", "plan_sha256": plan_sha,
              "source_extension_sha256": plan["source_extension_sha256"], "design_sha256": digest(design),
              "solver_orders": {order: int(order[1:]) for order in orders}, "partial_assembly_order": 3,
              "electrostatic_mesh_qualified": False, "runs": runs}
    if target == 4:
        report.update(p3_plan_sha256=p3_sha, capacitance_only=plan.get("capacitance_only", False))
    if len(matrices) == len(orders):
        p2 = runs["P2"]
        identities = [{key: value for key, value in run["run_identity"].items()
                       if target == 3 or key != "mpi_ranks"} for run in runs.values()]
        if any(identity != identities[0] for identity in identities[1:]):
            report.update(status="INCONSISTENT_EXECUTION", reason="Solver builds or required parallel settings differ")
        elif any(run["native_mesh_preprocessing"] != p2["native_mesh_preprocessing"] for run in runs.values()):
            report.update(status="INCONSISTENT_MESH", reason="Mesh preprocessing differs across orders")
        elif target == 4:
            report.update(status="COMPLETE", **order_diagnostics(matrices, design))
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
    prepare.add_argument("--order", type=int, choices=(3, 4), default=3)
    prepare.add_argument("--capacitance-only", action="store_true", help="Skip the P4 flux-error projection with adaptation disabled")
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
    analyze.add_argument("--p3", type=Path, help="Registered P3 study for a P4 comparison")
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
