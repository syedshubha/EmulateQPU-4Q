"""Replay quiet-CZ static ZZ using P2 or P3 capacitance tables on the two refined meshes."""

import argparse
from math import cos, nextafter, pi, prod
from pathlib import Path
import json

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from threadpoolctl import threadpool_limits

from emulateqpu._engine.model import _local, build_model, squid_EJ_GHz
from emulateqpu.fullwave.design import four_qubit_design
from emulateqpu.fullwave.mesh_study import _matrices
from emulateqpu.gate_demo import low_zz_demo_request
from emulateqpu.gates import demo_calibrations
from emulateqpu.io import digest, file_hash, read_json


ROOT = Path(__file__).resolve().parent
ORDER_TABLES = {2: ROOT / "refined-extrapolation", 3: ROOT / "refined-order"}
MESHES = {
    "island_box_42_um": ("island-box-evidence.json", "ladder-island-box-ultrafine"),
    "edge_3_8_um": ("edge-evidence.json", "ladder-axis-edge-fine-bulk"),
}
SPECTATORS = ("00", "01", "10", "11")
PAIR_BITS = ("00", "01", "10", "11")
BASIS_FIT = (6, 9)
BASIS_CHECKS = ((5, 8), BASIS_FIT, (6, 10))
NATIVE_ZERO_CHECKS = (*BASIS_CHECKS, (7, 11))

TRIANGLE_LINKS = ((0, 1), (1, 2), (0, 2))


def idle_zz(cell, phi, basis=BASIS_FIT, *, spectators=SPECTATORS):
    levels, cap = basis
    ej, bias = list(cell["EJ_idle_GHz"]), list(cell["idle_flux_Phi0"])
    ej[1] = squid_EJ_GHz(ej[1] / cos(pi * bias[1]), phi)
    bias[1] = float(phi)
    labels = [pair + spectator for spectator in spectators for pair in PAIR_BITS]
    model = build_model({**cell, "EJ_idle_GHz": ej, "idle_flux_Phi0": bias},
                        (levels,) * 7, cap, encoding_method="davidson", encoding_labels=labels)
    energy = model.encoded_energies.reshape(-1, 4)
    zz = (energy[:, 3] - energy[:, 2] - energy[:, 1] + energy[:, 0]) * 1e6
    overlaps = model.analysis["dressed_bare_overlap"]
    return {"c01_bias_Phi0": phi, "c01_local_f01_GHz": model.analysis["local_f01_GHz"][1],
            "q0q1_ZZ_kHz": dict(zip(spectators, zz.tolist(), strict=True)),
            "minimum_bare_overlap": {spectator: min(overlaps[pair + spectator] for pair in PAIR_BITS)
                                     for spectator in spectators},
            "encoding_residual_GHz": model.analysis["encoding_residual_GHz"],
            "dimension": model.basis.dimension}


def checked_zz(cell, phi):
    """Each reported root must track an eigenstate with majority bare weight."""
    observation = idle_zz(cell, phi, spectators=("00",))
    if observation["minimum_bare_overlap"]["00"] <= .5:
        raise ValueError(f"Ambiguous computational assignment at c01 bias {phi}")
    return observation["q0q1_ZZ_kHz"]["00"]


def basis_checks(cell, phi, bases=BASIS_CHECKS):
    return {f"levels_{levels}_cap_{cap}": idle_zz(cell, phi, (levels, cap))
            for levels, cap in bases}


def native_zeros(cell):
    grid = np.linspace(0., .449, 46).tolist()
    values = [checked_zz(cell, phi) for phi in grid]
    brackets = [(a, b) for a, b, za, zb in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True)
                if za * zb < 0]
    return [brentq(lambda phi: checked_zz(cell, phi), a, b, xtol=2e-11) for a, b in brackets]


def fit_local_transition(ec_GHz, frequency_GHz, ncut):
    ej = brentq(lambda value: _local(ec_GHz, value, 2, ncut)[0][1] - frequency_GHz, 1., 100.)
    energies = _local(ec_GHz, ej, 3, ncut)[0]
    return {"EC_MHz": ec_GHz * 1e3, "EJ_GHz": ej, "f01_GHz": float(energies[1]),
            "anharmonicity_MHz": float(1e3 * (energies[2] - 2 * energies[1]))}


def retarget(cell, targets):
    fits = [fit_local_transition(ec, f01, cell["ncut"])
            for ec, f01 in zip(np.diag(cell["EC_matrix_GHz"]), targets, strict=True)]
    return {**cell, "EJ_idle_GHz": [fit["EJ_GHz"] for fit in fits]}


def best_compatible_park(cell, positive_excursion):
    # The pulse validator requires the total delivered flux to stay below 0.47 Phi0.
    upper = nextafter(.47, 0.) - positive_excursion
    grid = np.linspace(0., upper, 17).tolist()
    values = [checked_zz(cell, phi) for phi in grid]
    i = min(range(len(values)), key=lambda index: abs(values[index]))
    fit = minimize_scalar(lambda phi: abs(checked_zz(cell, phi)),
                          bounds=(grid[max(0, i - 1)], grid[min(i + 1, len(grid) - 1)]),
                          method="bounded", options={"xatol": 1e-7})
    if not fit.success:
        raise RuntimeError("Could not minimize ZZ on the positive-pulse-compatible bias range")
    # Keep the grid point when the improvement is below the energy subtraction's numerical precision.
    best = fit.x if fit.fun < abs(values[i]) - 1e-6 else grid[i]
    return best, [{"c01_bias_Phi0": phi, "q0q1_ZZ_kHz": zz} for phi, zz in zip(grid, values, strict=True)]


def mesh_input(design, filename, level, order=2):
    tables = ORDER_TABLES[order]
    report = read_json(tables / filename)
    record = report["runs"][level if order == 2 else "P3"]
    if order == 3:
        reference = read_json(ORDER_TABLES[2] / filename)["runs"][level]
        if (report["status"] != "COMPLETE" or report["solver_orders"]["P3"] != 3
                or record["level"] != level or not record["source_pinned_and_bound"]
                or record["mesh_sha256"] != reference["mesh_sha256"]):
            raise ValueError(f"P3 needs a completed fixed-mesh comparison for {level}")
    path = tables / f"{level}-terminal-C.csv"
    table_hash = file_hash(path)
    if (report["design_sha256"] != digest(design) or record["status"] != "COMPLETE"
            or record["raw_sha256"]["terminal-C.csv"] != table_hash):
        raise ValueError(f"The native mesh evidence does not match {path.name}")
    return _matrices(path, design)[0][1], table_hash, record["mesh_sha256"]


def triangle_terms(matrix):
    terms = [float(1e3 * matrix[i, j]) for i, j in TRIANGLE_LINKS]
    return {"charging_terms_MHz": terms, "product_MHz3": prod(terms)}


def replace_direct_term(cell, direct_GHz):
    matrix = np.array(cell["EC_matrix_GHz"], dtype=float)
    matrix[0, 2] = matrix[2, 0] = direct_GHz
    return {**cell, "EC_matrix_GHz": matrix.tolist()}


@threadpool_limits.wrap(limits=1)
def reproduce_triangle_controls(order):
    design, _ = four_qubit_design(legacy=True)
    fixture = low_zz_demo_request()["device"]["cell"]
    fixture_matrix = np.array(fixture["EC_matrix_GHz"])
    fixture_direct = fixture_matrix[0, 2]
    park = fixture["idle_flux_Phi0"][1]
    targets = fixture["provenance"]["bare_f01_targets_GHz"]
    calibration = demo_calibrations(low_zz_cz=True, excitation_cap=8)["gates"][0]
    excursion = calibration["schedule"]["flux"][0]["amplitude_Phi0"]
    orientation = np.ones(len(fixture_matrix))
    orientation[2] = -1.
    ground = ("00",)
    verified_basis = (6, 10)
    result = {
        "schema": "emulateqpu.mesh_quiet_zz_triangle_controls.v1",
        "design_sha256": digest(design),
        "electrostatic_order": order,
        "triangle_links": ["q0-c01", "c01-q1", "q0-q1"],
        "fit_spectator_state": ground[0],
        "scan_basis_local_levels_and_cap": BASIS_FIT,
        "verification_basis_local_levels_and_cap": verified_basis,
        "published_park_Phi0": park,
        "pulse_excursion_Phi0": excursion,
        "quiet_local_f01_targets_GHz": targets,
        "assumed_fixture_triangle": triangle_terms(fixture_matrix),
        "meshes": {},
    }
    for name, (filename, level) in MESHES.items():
        matrix, table_hash, mesh_hash = mesh_input(design, filename, level, order)
        matched = retarget({**fixture, "EC_matrix_GHz": matrix.tolist()}, targets)
        # Local parity on q1 flips every incident charging term, including those outside the triangle.
        reoriented = orientation[:, None] * matrix * orientation[None, :]
        flipped = replace_direct_term(matched, -matrix[0, 2])
        best_park, scan = best_compatible_park(flipped, excursion)

        def signed_zz_cost(strength):
            return -checked_zz(replace_direct_term(matched, strength), park)

        fit = minimize_scalar(signed_zz_cost, bounds=(0., fixture_direct), method="bounded",
                              options={"xatol": 1e-11})
        if not fit.success:
            raise RuntimeError(f"Could not fit the direct charging term for {name}")
        # Choose the largest signed ZZ within the search, including both endpoints.
        tuned_direct = min((0., fixture_direct, fit.x), key=signed_zz_cost)
        published_cases = {
            "extracted": matched,
            "q1_reoriented": {**matched, "EC_matrix_GHz": reoriented.tolist()},
            "direct_sign_flipped": flipped,
            "fixture_direct_term": replace_direct_term(matched, fixture_direct),
            "fitted_direct_term": replace_direct_term(matched, tuned_direct),
        }
        result["meshes"][name] = {
            "mesh_sha256": mesh_hash,
            "terminal_C_sha256": table_hash,
            "fitted_direct_term_MHz": float(1e3 * tuned_direct),
            "published_park_cases": {
                label: {**triangle_terms(np.asarray(cell["EC_matrix_GHz"])),
                        "observation": idle_zz(cell, park, verified_basis,
                                               spectators=SPECTATORS if label == "fitted_direct_term" else ground)}
                for label, cell in published_cases.items()
            },
            "direct_sign_flipped_compatible_bias_scan": scan,
            "direct_sign_flipped_best_compatible_park": idle_zz(flipped, best_park, verified_basis, spectators=ground),
        }
    return result


@threadpool_limits.wrap(limits=1)
def reproduce(order=2):
    design, _ = four_qubit_design(legacy=True)
    fixture = low_zz_demo_request()["device"]["cell"]
    calibration = demo_calibrations(low_zz_cz=True, excitation_cap=8)["gates"][0]
    excursion = calibration["schedule"]["flux"][0]["amplitude_Phi0"]
    targets = fixture["provenance"]["bare_f01_targets_GHz"]
    result = {"schema": "emulateqpu.mesh_quiet_zz.v1", "design_sha256": digest(design),
              "pulse_excursion_Phi0": excursion, "quiet_local_f01_targets_GHz": targets,
              "assumed_fixture_direct_q0q1_EC_MHz": fixture["EC_matrix_GHz"][0][2] * 1e3,
              "assumed_fixture_published_park": basis_checks(fixture, fixture["idle_flux_Phi0"][1]),
              "meshes": {}, "q1_fixed_frequency_refit": {}}
    native_cells = {}
    q1_ec = {}
    for name, (report, level) in MESHES.items():
        ec, table_hash, mesh_hash = mesh_input(design, report, level, order)
        q1_ec[name] = float(ec[2, 2] * 1e3)
        # Preserve the signed extracted charging matrix, including all off-diagonal terms.
        transferred = {**fixture, "EC_matrix_GHz": ec.tolist()}
        native = {**transferred, "EJ_idle_GHz": [row["EJ_GHz"] for row in design["junctions"]],
                  "idle_flux_Phi0": [row["bias_Phi0"] for row in design["junctions"]]}
        matched = retarget(transferred, targets)
        compatible_park, compatible_scan = best_compatible_park(matched, excursion)
        zeros = native_zeros(native)
        native_cells[name] = (native, zeros)
        result["meshes"][name] = {
            "mesh_sha256": mesh_hash, "terminal_C_sha256": table_hash,
            "direct_q0q1_EC_MHz": float(ec[0, 2] * 1e3),
            "native_design_park": basis_checks(native, native["idle_flux_Phi0"][1]),
            "native_q0q1_zeros": [basis_checks(native, phi, NATIVE_ZERO_CHECKS) for phi in zeros],
            "fixed_fixture_EJ_at_published_park": basis_checks(transferred, fixture["idle_flux_Phi0"][1]),
            "frequency_matched_EJ_at_published_park_GHz": matched["EJ_idle_GHz"],
            "frequency_matched_at_published_park": basis_checks(matched, fixture["idle_flux_Phi0"][1]),
            "frequency_matched_compatible_bias_scan": compatible_scan,
            "frequency_matched_best_compatible_park": basis_checks(matched, compatible_park),
        }
    for name, (native, _) in native_cells.items():
        other = next(key for key in native_cells if key != name)
        result["meshes"][name]["native_ZZ_with_other_mesh_biases"] = {
            "bias_mesh": other, "observations": [idle_zz(native, phi, (6, 10)) for phi in native_cells[other][1]]}

    # Keep the same P2 frequency target and h-fit reference when evaluating P3.
    box, edge = (read_json(ORDER_TABLES[2] / MESHES[name][0])["extrapolation"] for name in MESHES)
    box_q1, edge_q1 = (item["differential_EC_diagonal_MHz"]["q1"] for item in (box, edge))
    target_label = "native_box_f01"
    if order == 2:
        q1_ec = {"island_box_42_um": box_q1["samples"][-1], "edge_3_8_um": edge_q1["samples"][-1],
                 "conditional_island_box_limit": box_q1["limit"]}
    else:
        q1_ec["conditional_P2_island_box_h_fit_limit"] = box_q1["limit"]
        result["electrostatic_order"] = order
        target_label = "native_P2_box_f01"
    for name, frequency in ((target_label, box["fixed_EJ_local_f01_GHz"]["q1"]["samples"][-1]),
                            ("quiet_fixture_f01", targets[2])):
        result["q1_fixed_frequency_refit"][name] = {
            label: fit_local_transition(ec / 1e3, frequency, fixture["ncut"]) for label, ec in q1_ec.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, choices=(2, 3), default=2,
                        help="electrostatic element order of the source tables (default: 2)")
    parser.add_argument("--triangle-controls", action="store_true",
                        help="replay the static orientation and direct charging-term controls")
    args = parser.parse_args()
    replay = reproduce_triangle_controls if args.triangle_controls else reproduce
    print(json.dumps(replay(args.order), indent=2, allow_nan=False))
