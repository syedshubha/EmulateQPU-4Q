"""Recalculate the mesh differences from the saved terminal-C tables."""
import math
from pathlib import Path

import numpy as np

from emulateqpu.fullwave.design import four_qubit_design
from emulateqpu.fullwave.mesh_study import _interval, _local_frequency_changes, _matrices
from emulateqpu.io import digest, file_hash, read_json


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
        frequencies = _local_frequency_changes(matrices[coarse][1], matrices[fine][1], design)
        for mode, shifts in frequencies.items():
            for key, value in shifts.items():
                if not math.isclose(value, recorded["fixed_EJ_local_f01"][mode][key], rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"Isolated frequency shift changed for {mode} {coarse} to {fine}")


def assert_interval(interval, recorded, label):
    if (interval["passed"] != recorded["passed"] or
            any(not math.isclose(value, recorded["metrics"][key], rel_tol=1e-10, abs_tol=1e-12)
                for key, value in interval["metrics"].items())):
        raise ValueError(f"Mesh differences changed for {label}")
    metrics = ", ".join(f"{key}={value:.2%}" for key, value in interval["metrics"].items())
    print(f"{label}  {metrics}")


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


if __name__ == "__main__":
    main()
