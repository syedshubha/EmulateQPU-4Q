"""Extract mounted XY-to-junction RF voltage transfer from pinned Palace data."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from shutil import copyfile

import numpy as np

from ..io import atomic_json, digest, file_hash, read_json
from .design import ASSEMBLY_DESIGN_SCHEMA, DATA_QUBITS
from .reduction import STAGE_TABLES, _case, _column, _field_provenance, _palace_for_stage, _stage_output, _table

STAGE = "driven-xy"
TABLES = STAGE_TABLES[STAGE]
DRIVE_TRANSFER_SCHEMA = "emulateqpu.fullwave.drive-transfer.v1"
DRIVE_COMPARISON_SCHEMA = "emulateqpu.fullwave.drive-transfer-comparison.v1"
MESH_RELATIVE_TOLERANCE = .05
MESH_ABSOLUTE_TOLERANCE = 1e-5


def _frequencies(values):
    if (not isinstance(values, (tuple, list)) or not values
            or any(type(v) not in (float, int) or not np.isfinite(v) or v <= 0 for v in values)
            or any(a >= b for a, b in zip(values, values[1:]))):
        raise ValueError("Provide distinct ascending positive drive frequencies in GHz")
    return [float(v) for v in values]


def _xy_ports(design):
    ports = [row for row in design["ports"] if row.get("kind") == "drive" and row.get("active") is True]
    if [row["label"] for row in ports] != [f"drive_{mode}" for mode in DATA_QUBITS]:
        raise ValueError("Mounted drive transfer requires one active XY carrier port per data qubit")
    return ports


def _drive_setup(original, design, frequencies):
    config = deepcopy(original)
    excitations = {port["port"] for port in _xy_ports(design)}
    if config["Problem"]["Type"] != "Driven":
        raise ValueError("Drive transfer needs frozen mounted driven inputs")
    config["Problem"]["Output"] = f"{STAGE}-output"
    config["Solver"]["Driven"] = {"Samples": [{"Type": "Point", "Freq": frequencies}]}
    lumped = config["Boundaries"]["LumpedPort"]
    expected = [row["port"] for row in (*design["ports"], *design["junctions"])]
    if [row["Index"] for row in lumped] != expected:
        raise ValueError("Drive template lumped ports differ from the frozen design")
    for row in lumped:
        for name in ("Excitation", "ExcitationAmplitude", "ExcitationPhase"):
            row.pop(name, None)
        if row["Index"] in excitations:
            row["Excitation"] = row["Index"]
    return config


def _verify_drive_configuration(case, design, manifest):
    specification = manifest["drive_transfer"]
    if not isinstance(specification, dict) or set(specification) != {"source_manifest_digest", "frequencies_GHz"}:
        raise ValueError("Missing frozen mounted drive setup")
    frozen = deepcopy(manifest)
    del frozen["drive_transfer"]
    del frozen["files_sha256"][f"{STAGE}.json"]
    if frozen["expected_outputs"].pop(STAGE, None) != list(TABLES) or specification["source_manifest_digest"] != digest(frozen):
        raise ValueError("Mounted drive manifest differs from its frozen source inputs")
    expected = _drive_setup(read_json(case / "driven-train.json"), design, _frequencies(specification["frequencies_GHz"]))
    if read_json(case / f"{STAGE}.json") != expected:
        raise ValueError("Mounted drive setup differs from the frozen port and frequency choices")


def prepare_drive_case(source_case, output, frequencies_GHz):
    """Add an XY-only point sweep while preserving the mounted mesh and loads."""
    source_case = Path(source_case)
    revision = read_json(source_case / "field-inputs.json")["refinement"]
    source_case, manifest, design = _case(source_case, revision)
    if design["schema"] != ASSEMBLY_DESIGN_SCHEMA or "drive_transfer" in manifest:
        raise ValueError("Prepare drive transfer from a base mounted assembly case")
    frequencies = _frequencies(frequencies_GHz)
    config = _drive_setup(read_json(source_case / "driven-train.json"), design, frequencies)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in manifest["files_sha256"]:
        copyfile(source_case / name, output / name)
    record = deepcopy(manifest)
    record["drive_transfer"] = {"source_manifest_digest": digest(manifest), "frequencies_GHz": frequencies}
    atomic_json(output / f"{STAGE}.json", config)
    record["files_sha256"][f"{STAGE}.json"] = file_hash(output / f"{STAGE}.json")
    record["expected_outputs"][STAGE] = list(TABLES)
    atomic_json(output / "field-inputs.json", record)
    _case(output, revision)
    return record


def _voltage_matrix(directory, frequencies, sources, junctions):
    table = _table(directory / "port-V.csv")
    actual = _column(table, "f (GHz)")
    if (actual.shape != np.shape(frequencies) or np.any(np.diff(actual) <= 0)
            or not np.allclose(actual, frequencies, rtol=5e-9, atol=1e-10)):
        raise ValueError("Native voltage frequencies differ from the frozen point sweep")
    incident_columns = [f"V_inc[{j}][{j}] (V)" for j in sources]
    if {col for col in table if "V_inc" in col} != set(incident_columns):
        raise ValueError("Native incident voltage inventory differs from the frozen XY excitations")
    incident = np.stack([_column(table, col) for col in incident_columns], axis=1)
    if np.any(incident <= 0):
        raise ValueError("Native incident voltages must have a positive real peak amplitude")
    junction = np.stack([np.stack([
        _column(table, f"Re{{V[{k}][{j}]}} (V)") + 1j*_column(table, f"Im{{V[{k}][{j}]}} (V)")
        for j in sources
    ], axis=1) for k in junctions], axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        transfer = junction / incident[:, None, :]
    if not np.isfinite(transfer).all():
        raise ValueError("Nonfinite normalized junction voltage")
    return transfer, incident


def _relative_matrix(transfer, design):
    receivers = [next(i for i, branch in enumerate(design["junctions"]) if branch["mode"] == q)
                 for q in DATA_QUBITS]
    voltage = transfer[:, receivers, :]
    self_voltage = np.diagonal(voltage, axis1=1, axis2=2)
    valid = np.broadcast_to((self_voltage != 0.)[:, :, None], voltage.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        relative = np.divide(voltage, self_voltage[:, :, None], out=np.zeros_like(voltage), where=valid)
    if not np.isfinite(relative).all():
        raise ValueError("Nonfinite relative junction voltage; victim self-drive is too small to resolve")
    return relative, valid


def _nullable(values, valid):
    return np.where(valid, values.astype(object), None).tolist()


def _complex_record(values, valid=None):
    if valid is None:
        valid = np.ones(values.shape, dtype=bool)
    magnitude = np.abs(values)
    positive = valid & (magnitude > 0.)
    db = 20*np.log10(magnitude, where=positive, out=np.zeros(magnitude.shape))
    return {"real": _nullable(values.real, valid), "imag": _nullable(values.imag, valid),
            "magnitude_dB": _nullable(db, positive)}


def _read_verified_case(path):
    path = Path(path)
    revision = read_json(path / "field-inputs.json")["refinement"]
    case, manifest, design = _case(path, revision)
    if "drive_transfer" not in manifest:
        raise ValueError("Expected a prepared mounted drive case")
    directory = _stage_output(case, manifest, STAGE)
    sources = _xy_ports(design)
    junctions = design["junctions"]
    frequencies = manifest["drive_transfer"]["frequencies_GHz"]
    slurm = case / f"{STAGE}-slurm"
    receipt = slurm / "execution.json" if slurm.exists() else directory / "fullwave-execution.json"
    if receipt.is_symlink():
        raise ValueError("Mounted drive receipt must be a regular file")
    receipt_sha = file_hash(receipt)
    recorded = read_json(receipt)
    hashes = manifest["files_sha256"]
    if slurm.exists():
        recorded_files = {row["path"]: row["sha256"] for row in recorded["files"]}
        palace_release = _palace_for_stage(STAGE, slurm_plan=read_json(slurm / "plan.json"))
    else:
        execution = directory / "execution.json"
        native_plan = read_json(execution).get("plan", {})
        if (native_plan.get("config_sha256") != hashes[f"{STAGE}.json"]
                or recorded["execution_sha256"] != file_hash(execution)):
            raise ValueError("Native drive run plan differs from its frozen configuration")
        recorded_files = recorded["field_sha256"]
        palace_release = _palace_for_stage(STAGE, local_plan=native_plan)
    files = _field_provenance(directory, TABLES, solved_mesh=False, synthetic=False, palace_release=palace_release)
    transfer, incident = _voltage_matrix(directory, frequencies, [row["port"] for row in sources],
                                         [row["port"] for row in junctions])
    if any(file_hash(directory / name) != sha for name, sha in files.items()):
        raise ValueError("Native port voltage data changed during reduction")
    if any(recorded_files.get(name) != sha for name, sha in files.items()) or file_hash(receipt) != receipt_sha:
        raise ValueError("Mounted drive data differ from their captured launch receipt")
    provenance = {"field_inputs_sha256": file_hash(case / "field-inputs.json"),
                  "mesh_sha256": hashes["mesh.msh"],
                  "config_sha256": hashes[f"{STAGE}.json"],
                  "palace_release": palace_release[0], "palace_source_commit": palace_release[1],
                  "receipt_sha256": receipt_sha, "native_output_sha256": files,
                  "solved_tetrahedra": read_json(directory / "palace.json")["Problem"]["MeshElements"]}
    relative, valid = _relative_matrix(transfer, design)
    report = {"schema": DRIVE_TRANSFER_SCHEMA, "design_sha256": digest(design), "design_id": design["design_id"],
              "readout_topology": design["readout_topology"], "mesh_refinement": revision,
              "frequencies_GHz": frequencies, "xy_ports": sources,
              "junction_branches": [{key: row[key] for key in ("label", "port", "mode", "direction")} for row in junctions],
              "data_receiver_order": list(DATA_QUBITS), "incident_peak_voltage_V": incident.tolist(),
              "junction_voltage_per_incident_xy_voltage": _complex_record(transfer),
              "victim_relative_to_own_xy_line": _complex_record(relative, valid),
              "provenance": provenance, "physical_device_calibrated": False}
    return report, transfer, relative, valid


def _save(output, filename, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / filename, report)
    return report


def reduce_drive_case(case, output):
    """Reduce a receipt-bound drive solve to complex junction transfer."""
    report, _, _, _ = _read_verified_case(case)
    return _save(output, "drive-transfer.json", report)


def _compare(coarse, fine, valid):
    delta = np.abs(fine - coarse)
    limit = MESH_ABSOLUTE_TOLERANCE + MESH_RELATIVE_TOLERANCE*np.maximum(np.abs(coarse), np.abs(fine))
    if not np.isfinite(delta).all() or not np.isfinite(limit).all():
        raise ValueError("Nonfinite mounted drive mesh-agreement arithmetic")
    passed = valid & (delta <= limit)
    return {"passed": bool(passed.all()), "entry_passed": passed.tolist(), "entry_valid": valid.tolist(),
            "absolute_complex_delta": _nullable(delta, valid), "allowed_absolute_delta": _nullable(limit, valid)}


def compare_drive_cases(coarse, fine, output):
    """Compare like-for-like complex drives on two verified mounted meshes."""
    a, coarse_tx, coarse_relative, coarse_valid = _read_verified_case(coarse)
    b, fine_tx, fine_relative, fine_valid = _read_verified_case(fine)
    a_prov, b_prov = a["provenance"], b["provenance"]
    if a_prov["palace_source_commit"] != b_prov["palace_source_commit"]:
        raise ValueError("Drive comparison requires the same Palace release on both meshes")
    if (a["design_sha256"] != b["design_sha256"] or a_prov["config_sha256"] != b_prov["config_sha256"]
            or a["mesh_refinement"] != "coarse" or b["mesh_refinement"] != "fine"
            or a_prov["mesh_sha256"] == b_prov["mesh_sha256"]
            or a_prov["solved_tetrahedra"] >= b_prov["solved_tetrahedra"]):
        raise ValueError("Drive comparison requires distinct ascending meshes of the same mounted design and drive sweep")
    absolute = _compare(coarse_tx, fine_tx, np.ones(fine_tx.shape, dtype=bool))
    relative = _compare(coarse_relative, fine_relative, coarse_valid & fine_valid)
    passed = absolute["passed"] and relative["passed"]
    report = {"schema": DRIVE_COMPARISON_SCHEMA, "status": "MESH_AGREEMENT" if passed else "MESH_DISAGREEMENT",
              "passed": passed, "junction_transfer_mesh_agreement": absolute, "victim_relative_mesh_agreement": relative,
              "relative_tolerance": MESH_RELATIVE_TOLERANCE, "absolute_tolerance": MESH_ABSOLUTE_TOLERANCE,
              "coarse": a, "fine": b}
    return _save(output, "drive-transfer-comparison.json", report)


def bind_drive_transfer(cell, report, *, modal_projection, phasor_sign, projection_reference):
    """Bind a reduced Palace report using supplied branch-to-charge-mode voltage weights.

    amplitude_uV then denotes the incident peak voltage at the report's port reference
    plane. Weights include branch orientation and charge-mode normalization. A positive
    phasor sign means the supplied report uses Re[V exp(+i omega t)].
    """
    from .._engine.model import validate_cell

    import re

    cell = validate_cell(cell)
    if report.get('schema') != DRIVE_TRANSFER_SCHEMA:
        raise ValueError('Expected a reduced Palace drive-transfer report')
    design = cell.get('provenance', {}).get('design_sha256')
    if not design or design != report.get('design_sha256'):
        raise ValueError('Drive report and circuit must have the same design_sha256')
    provenance = report.get('provenance', {})
    for sha in [*(provenance.get(k) for k in ('field_inputs_sha256', 'mesh_sha256', 'config_sha256', 'receipt_sha256')),
                provenance.get('native_output_sha256', {}).get('port-V.csv')]:
        if not isinstance(sha, str) or re.fullmatch('[0-9a-f]{64}', sha) is None:
            raise ValueError('Drive report needs the mesh, configuration, receipt and voltage-table provenance hashes')
    if type(phasor_sign) is not int or phasor_sign not in (-1, 1):
        raise ValueError('Provide the report phasor_sign as +1 or -1')
    if not isinstance(projection_reference, str) or not projection_reference.strip():
        raise ValueError('Supply the modal projection reference')
    grid = _frequencies(report['frequencies_GHz'])
    sources = [row['label'] for row in report['xy_ports']]
    branches = [row['label'] for row in report['junction_branches']]
    modes = cell['mode_labels']
    if (not sources or not branches or len(set(sources)) != len(sources) or len(set(branches)) != len(branches)
            or not isinstance(modal_projection, dict) or set(modal_projection) != set(modes)):
        raise ValueError('Expected unique source and branch labels and explicit projection for every mode')
    projection = np.zeros((len(modes), len(branches)))
    for k, mode in enumerate(modes):
        weights = modal_projection[mode]
        if not isinstance(weights, dict) or set(weights)-set(branches):
            raise ValueError('Modal projection must name branches from the supplied report')
        for label, weight in weights.items():
            if type(weight) not in (float, int) or not np.isfinite(weight):
                raise ValueError('Modal projection needs finite real voltage weights')
            projection[k, branches.index(label)] = weight
    values = report['junction_voltage_per_incident_xy_voltage']
    parts = [np.asarray(values[part], dtype=float) for part in ('real', 'imag')]
    shape = len(grid), len(branches), len(sources)
    if any(x.shape != shape or not np.isfinite(x).all() for x in parts):
        raise ValueError('Invalid absolute junction transfer tensor')
    transfer = projection @ (parts[0] + phasor_sign*1j*parts[1])
    for j, line in enumerate(sources):
        cell.setdefault('drive_lines', {})[line] = dict(frequencies_GHz=grid, real=transfer[:, :, j].real.tolist(),
                                                      imag=transfer[:, :, j].imag.tolist())
    cell['provenance']['microwave_transfer'] = dict(report_sha256=digest(report), phasor_sign=phasor_sign,
        modal_projection=deepcopy(modal_projection), projection_reference=projection_reference,
        input_voltage='incident peak microvolts at the Palace source port')
    return validate_cell(cell)
