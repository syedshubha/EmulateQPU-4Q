"""Recalculate the mesh differences from the saved terminal-C tables."""
import math
from pathlib import Path

import numpy as np

from emulateqpu.fullwave.design import four_qubit_design
from emulateqpu.fullwave.mesh_axes import BOX, BOX_FINE, BULK, EDGE, FINE, MEDIUM, extrapolate_axis
from emulateqpu.fullwave.mesh_order import _comparison as compare_orders, order_diagnostics
from emulateqpu.fullwave.mesh_study import _interval, _local_frequency_changes, _matrices
from emulateqpu.io import digest, file_hash, read_json

HISTORICAL_AXIS_TABLES = {
    MEDIUM: "refined-p2", FINE: "refined-p2", BULK: "refined-axes", EDGE: "refined-axes",
    BOX: "refined-island-box", BOX_FINE: "refined-island-box",
}
STATIC_ZZ_FIT_FIELDS = ("/order", "/limit", "/fine_to_limit", "/fine_to_limit_relative",
                       "/ratio", "/exponent", "/limit_MHz", "/P4_to_limit_MHz")


def replay_refined(root, design):
    saved = read_json(root / "mesh-report.json")
    if digest(design) != saved["design_sha256"]:
        raise ValueError("The current chip design differs from the refined study")

    matrices = {}
    for run in saved["levels"]:
        level = run["level"]
        table = root / f"{level}-terminal-C.csv"
        if file_hash(table) != run["raw_sha256"]["terminal-C.csv"]:
            raise ValueError(f"Saved capacitance SHA-256 mismatch for {table.name}")
        matrices[level], _ = _matrices(table, design)
        capacitance, charging_energy = matrices[level]
        np.testing.assert_allclose(capacitance, run["terminal_C_F"], rtol=1e-10, atol=1e-24)
        np.testing.assert_allclose(charging_energy, run["differential_EC_GHz"], rtol=1e-10, atol=1e-12)

    for recorded in saved["intervals"]:
        coarse, fine = recorded["coarse"], recorded["fine"]
        interval = _interval(matrices[coarse], matrices[fine], design["mode_order"])
        assert_interval(interval, recorded, f"refined P2 {coarse} to {fine}")
        assert_frequencies(matrices[coarse][1], matrices[fine][1], recorded, design)


def assert_frequencies(start, end, recorded, design):
    for mode, shifts in _local_frequency_changes(start, end, design).items():
        for key, value in shifts.items():
            if not math.isclose(value, recorded["fixed_EJ_local_f01"][mode][key], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"Isolated frequency shift changed for {mode}")


def replay_diagnostic(root, design, folder, filename):
    saved = read_json(root / folder / filename)
    if digest(design) != saved["design_sha256"]:
        raise ValueError("The current chip design differs from the axis diagnostic")
    matrices = {}
    for name, run in saved["runs"].items():
        if run["status"] != "COMPLETE":
            continue
        table_folder = HISTORICAL_AXIS_TABLES.get(name, folder)
        table = root / table_folder / f"{name}-terminal-C.csv"
        if file_hash(table) != run["raw_sha256"]["terminal-C.csv"]:
            raise ValueError(f"Saved capacitance SHA-256 mismatch for {table.name}")
        matrices[name], _ = _matrices(table, design)
    for name, comparison in saved["comparisons"].items():
        start, end = matrices[comparison["start"]], matrices[comparison["end"]]
        assert_interval(_interval(start, end, design["mode_order"]), comparison, f"refined P2 {name}")
        assert_frequencies(start[1], end[1], comparison, design)
    if "interaction_relative_frobenius" in saved:
        for i, key in enumerate(("terminal_C", "differential_EC")):
            interaction = matrices[FINE][i] + matrices[MEDIUM][i] - matrices[BULK][i] - matrices[EDGE][i]
            relative = np.linalg.norm(interaction) / np.linalg.norm(matrices[FINE][i])
            if not math.isclose(relative, saved["interaction_relative_frobenius"][key], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Refined mesh axis interaction changed for {key}")
            print(f"refined P2 axis interaction  {key}={relative:.2%}")
    if "extrapolation" in saved:
        extrapolated = extrapolate_axis(saved["diagnostic"], saved["runs"], matrices, design)
        assert_extrapolation(extrapolated, saved["extrapolation"], filename)
        print(f"refined P2 three-level extrapolation  {filename}")


def assert_extrapolation(actual, recorded, location):
    if isinstance(recorded, dict) and isinstance(actual, dict) and actual.keys() == recorded.keys():
        for key, value in recorded.items():
            assert_extrapolation(actual[key], value, f"{location}/{key}")
    elif isinstance(recorded, list) and isinstance(actual, list) and len(actual) == len(recorded):
        for index, (value, expected) in enumerate(zip(actual, recorded, strict=True)):
            assert_extrapolation(value, expected, f"{location}/{index}")
    elif type(recorded) is float and type(actual) is float:
        rel_tol, abs_tol = 1e-8, 1e-10
        if "/fixed_idle_static_ZZ_MHz/" in location and (location.endswith(STATIC_ZZ_FIT_FIELDS)
                                                       or "/increments_MHz/" in location):
            # Fitting differences of ZZ values amplifies eigensolver roundoff.
            rel_tol, abs_tol = 1e-6, 1e-9
        if "/fixed_idle_static_ZZ_MHz/" in location and location.endswith("/delta_kHz"):
            abs_tol = 1e-6  # Difference of two dressed-energy calculations, scaled to kHz.
        if not math.isclose(actual, recorded, rel_tol=rel_tol, abs_tol=abs_tol):
            raise ValueError(f"Mesh extrapolation changed for {location}: {actual} vs {recorded}")
    elif actual != recorded:
        raise ValueError(f"Mesh extrapolation changed for {location}: {actual} vs {recorded}")


def assert_interval(interval, recorded, label):
    if (interval["passed"] != recorded["passed"] or
            any(not math.isclose(value, recorded["metrics"][key], rel_tol=1e-10, abs_tol=1e-12)
                for key, value in interval["metrics"].items())):
        raise ValueError(f"Mesh differences changed for {label}")
    metrics = ", ".join(f"{key}={value:.2%}" for key, value in interval["metrics"].items())
    print(f"{label}  {metrics}")


def replay_orders(root, design, filename):
    saved = read_json(root / "refined-order" / filename)
    if digest(design) != saved["design_sha256"]:
        raise ValueError("The current chip design differs from the order diagnostic")
    runs = saved["runs"]
    if len({run["mesh_sha256"] for run in runs.values()}) != 1:
        raise ValueError("The order diagnostic changed meshes")
    matrices = {}
    for order, run in runs.items():
        if run["status"] != "COMPLETE":
            continue
        folder = "refined-extrapolation" if order == "P2" else "refined-order"
        suffix = "-P4" if order == "P4" else ""
        table = root / folder / f"{run['level']}{suffix}-terminal-C.csv"
        if order == "P2":
            matched = root / "refined-order" / f"{run['level']}-P2-terminal-C.csv"
            if matched.is_file():
                table = matched
        if file_hash(table) != run["raw_sha256"]["terminal-C.csv"]:
            raise ValueError(f"Saved capacitance SHA-256 mismatch for {table}")
        matrices[order], _ = _matrices(table, design)
    if saved["status"] == "COMPLETE":
        if "P4" in runs:
            diagnostics = order_diagnostics(matrices, design)
            for key, value in diagnostics.items():
                assert_extrapolation(value, saved[key], f"{filename}/{key}")
            print(f"P2, P3 and P4 {filename}  verified fixed-mesh comparisons and fits")
        else:
            comparison = compare_orders(matrices["P2"], matrices["P3"], design)
            assert_interval(comparison, saved["comparison"], f"P2 to P3 {filename}")
            assert_extrapolation(comparison, saved["comparison"], filename)
    else:
        print(f"P2 to P3 {filename}  {saved['status']}")


def main():
    root = Path(__file__).resolve().parent
    saved = read_json(root / "results.json")
    design, _ = four_qubit_design(legacy=True)
    if digest(design) != saved["design_sha256"]:
        raise ValueError("The current chip design differs from the saved mesh study")

    for name, campaign in saved["campaigns"].items():
        matrices = {}
        for level, run in campaign["runs"].items():
            if run["status"] == "COMPLETE":
                table = root / run["capacitance_file"]
                if file_hash(table) != run["capacitance_sha256"]:
                    raise ValueError(f"Saved capacitance SHA-256 mismatch for {table.name}")
                matrices[level], _ = _matrices(table, design)

        for recorded in campaign["intervals"]:
            coarse, fine = recorded["from"], recorded["to"]
            interval = _interval(matrices[coarse], matrices[fine], design["mode_order"])
            assert_interval(interval, recorded, f"{name} {coarse} to {fine}")

    replay_refined(root / "refined-p2", design)
    replay_diagnostic(root, design, "refined-axes", "axis-evidence.json")
    replay_diagnostic(root, design, "refined-island-box", "mesh-evidence.json")
    replay_diagnostic(root, design, "refined-extrapolation", "island-box-evidence.json")
    replay_diagnostic(root, design, "refined-extrapolation", "edge-evidence.json")
    replay_orders(root, design, "island-box-evidence.json")
    replay_orders(root, design, "edge-evidence.json")
    replay_orders(root, design, "island-box-p4-evidence.json")


if __name__ == "__main__":
    main()
