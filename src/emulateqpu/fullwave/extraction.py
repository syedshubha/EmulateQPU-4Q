"""Build a runnable chain request from hash-verified reduction outputs."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares, linear_sum_assignment

from .._engine.model import build_model, validate_cell
from ..contracts import example_request, validate_request
from ..io import atomic_json, file_hash, read_json
from .flux_transfer import FLUX_TRANSFER_SCHEMA
from .mesh_study import REPORT_SCHEMA
from .response import load_model

_FIT_MAX_RESIDUAL_GHZ = 1e-6


def _transitions_and_weights(model):
    even = np.flatnonzero(model.basis.parity == 0)
    odd = np.flatnonzero(model.basis.parity == 1)
    vacuum = eigh(model.H[even, :][:, even].toarray(), eigvals_only=True, subset_by_index=(0, 0))[0]
    energies, vectors = eigh(model.H[odd, :][:, odd].toarray())
    local_indices = model.basis.lookup(model.basis.strides)
    weights = abs(vectors[np.searchsorted(odd, local_indices)])**2
    modes, states = linear_sum_assignment(weights, maximize=True)
    return energies[states]-vacuum, weights[modes, states]


def _retarget(cell, targets):
    labels = cell["mode_labels"]
    if not isinstance(targets, dict) or set(targets) != set(labels):
        raise ValueError("Frequency targets must name every data and coupler mode")
    target = np.asarray([targets[name] for name in labels], float)
    if not np.isfinite(target).all() or np.any(target <= 0):
        raise ValueError("Frequency targets must be positive and finite in GHz")
    dims = [3]*len(labels)
    zero = "0"*cell["mode_roles"].count("data")

    def evaluate(ej):
        fitted = {**cell, "EJ_idle_GHz": np.exp(ej).tolist()}
        circuit = build_model(fitted, dims, cap=2, encoding_labels=[zero], encoding_kind="bare")
        return _transitions_and_weights(circuit)

    original = np.log(cell["EJ_idle_GHz"])
    before, _ = evaluate(original)
    fit = least_squares(lambda ej: evaluate(ej)[0]-target, original, bounds=(np.log(1e-4), np.log(500.)),
                        max_nfev=160, ftol=1e-11, xtol=1e-11, gtol=1e-11)
    after, weights = evaluate(fit.x)
    if not fit.success or np.max(np.abs(after-target)) > _FIT_MAX_RESIDUAL_GHZ or min(weights) < .5:
        raise ValueError(f"Junction fit residual {np.max(np.abs(after-target)):.6g} GHz and minimum "
                         f"mode weight {min(weights):.3g}; targets require a distinct local assignment")
    cell["EJ_idle_GHz"] = np.exp(fit.x).tolist()
    cell["provenance"]["junction_refit"] = {
        "scope": "Dressed ground to single-excitation transitions at idle, three levels per mode, cap two",
        "target_GHz": dict(zip(labels, target.tolist(), strict=True)),
        "before_GHz": dict(zip(labels, before.tolist(), strict=True)),
        "after_GHz": dict(zip(labels, after.tolist(), strict=True)),
        "local_assignment_weights": dict(zip(labels, weights.tolist(), strict=True)),
        "original_EJ_idle_GHz": np.exp(original).tolist(),
    }


def _flux_lines(path, cell, model, responses):
    flux = read_json(path)
    couplers = [q for q, role in zip(cell["mode_labels"], cell["mode_roles"], strict=True) if role == "coupler"]
    names = flux["line_order"]
    values = np.asarray(flux["applied_flux_per_current_Phi0_per_mA"], float)
    if (flux.get("schema") != FLUX_TRANSFER_SCHEMA or flux.get("passed") is not True
            or flux.get("design_sha256") != model["design_sha256"]
            or flux.get("loop_order") != couplers or len(names) != len(set(names))
            or values.shape != (len(couplers), len(names)) or not np.isfinite(values).all()):
        raise ValueError("A passing static flux-transfer report for the same design is required")
    if responses is not None and (not isinstance(responses, dict) or set(responses) != set(names)):
        raise ValueError("Current-line responses must name every extracted line")
    recipes = {}
    for line, transfers in zip(names, values.T.tolist(), strict=True):
        recipe = {"tau_ns": 0., "settling_time_constants": 5., "rise_fraction": .2}
        if responses is not None:
            supplied = responses[line]
            if not isinstance(supplied, dict) or set(supplied) != set(recipe):
                raise ValueError("Provide tau_ns, settling_time_constants and rise_fraction for each current line")
            recipe.update(supplied)
        recipes[line] = {**recipe, "transfer_Phi0_per_mA": dict(zip(couplers, transfers, strict=True))}
    cell["flux_lines"] = recipes
    cell["provenance"]["physical_current_response"] = "supplied first-order line model" if responses is not None else "instantaneous static transfer"


def _readout_instrument(model, junction_indices, mapping, amplitude):
    links = model.get("readout_channels", [])
    qubits = [row["qubit"] for row in links]
    if not links or not isinstance(mapping, dict) or set(mapping) != set(qubits):
        raise ValueError("Provide one field-identified readout pole ID per readout qubit")
    indices = model["mode_ids"]
    assignments = list(mapping.values())
    if (any(type(index) is not int or index not in indices for index in assignments)
            or len(set(assignments)) != len(assignments) or set(assignments) & set(junction_indices.values())):
        raise ValueError("Readout poles must be distinct extracted eigenmodes outside the junction mode assignments")
    ports = [p["label"] for p in model["ports"]]
    kerr = np.asarray(model["kerr_GHz"])
    kappa = np.asarray(model["kappa_signed_GHz"])
    grid = np.asarray(model["frequency_grid_GHz"])
    scatter = np.asarray(model["scattering_real"]) + 1j*np.asarray(model["scattering_imag"])
    tones = [model["f01_GHz"][indices.index(mapping[q])] for q in qubits]
    if any(not grid[0] <= frequency <= grid[-1] for frequency in tones):
        raise ValueError("Every EPR readout transition must fall in the solved scattering band")
    inputs = [ports.index(row["input_port"]) for row in links]
    channels = []
    for ch, link in enumerate(links):
        q = link["qubit"]
        pole = indices.index(mapping[q])
        output = ports.index(link["output_port"])
        signed_sqrt_kappa = np.sign(kappa[pole])*np.sqrt(2*np.pi*abs(kappa[pole]))
        total = float(2*np.pi*abs(kappa[pole]).sum())
        if total <= 0 or signed_sqrt_kappa[inputs[ch]] == 0 or signed_sqrt_kappa[output] == 0:
            raise ValueError(f"Readout pole {mapping[q]} has no loading or no coupling to its stated path")
        incoming = []
        for source, frequency in zip(inputs, tones, strict=True):
            transfer = scatter[:, output, source]
            baseline = complex(np.interp(frequency, grid, transfer.real), np.interp(frequency, grid, transfer.imag))
            incoming.append({"frequency_GHz": frequency, "input_port_coupling": float(signed_sqrt_kappa[source]),
                             "linear_output_scattering": [baseline.real, baseline.imag]})
        # EPR f01 already includes the vacuum shift. A qubit at level j adds j*K_{qr}.
        shifts = {data: [float(kerr[pole, indices.index(junction_indices[data])]*level*1000.) for level in range(3)]
                  for data in qubits}
        channels.append({
            "name": "r_"+q, "reads": q, "readout_frequency_GHz": tones[ch], "drive_frequency_GHz": tones[ch],
            "level_shifts_MHz": shifts, "drive_amplitude_sqrt_photons_per_ns": amplitude,
            "field_pole": {"mode_id": mapping[q], "external_kappa_per_ns": total,
                           "output_port_coupling": float(signed_sqrt_kappa[output]),
                           "incident_tones": incoming},
        })
    return {"model": "dispersive_qnd_heterodyne", "outcome": "unconditional", "channels": channels}


def _persistent_program(schedule, instrument, levels, reference, *, coherent_qubits=None):
    channels = instrument["channels"]
    qubits = [channel["reads"] for channel in channels]
    if coherent_qubits is None:
        if not isinstance(levels, dict) or not levels or set(levels)-set(qubits):
            raise ValueError("Persistent readout levels must map selected readout qubits to Fock basis sizes")
        names = levels
    else:
        if (not isinstance(coherent_qubits, list) or not coherent_qubits
                or any(not isinstance(qubit, str) or qubit not in qubits for qubit in coherent_qubits)
                or len(set(coherent_qubits)) != len(coherent_qubits)):
            raise ValueError("Coherent readout needs a list of distinct field-identified readout qubits")
        names = coherent_qubits
    selected = [i for i, qubit in enumerate(qubits) if qubit in names]
    poles = []
    drives = []
    for i in selected:
        channel = channels[i]
        pole = channel["field_pole"]
        tones = pole["incident_tones"]
        reference_coupling = abs(tones[i]["input_port_coupling"])
        row = {"name": channel["name"], "frequency_GHz": channel["readout_frequency_GHz"],
               "energy_decay_per_ns": pole["external_kappa_per_ns"], "input_decay_per_ns": reference_coupling**2,
               "dispersive_shifts_MHz": channel["level_shifts_MHz"]}
        if coherent_qubits is None:
            row["levels"] = levels[qubits[i]]
        poles.append(row)
        for j in selected:
            tone = tones[j]
            gain = tone["input_port_coupling"]/reference_coupling
            if gain:
                amplitude = channels[j]["drive_amplitude_sqrt_photons_per_ns"]
                drives.append({"resonator": channel["name"], "frequency_GHz": tone["frequency_GHz"],
                               "amplitude_sqrt_photons_per_ns": abs(gain)*amplitude,
                               "phase_rad": float(np.pi if gain < 0 else 0.)})
    memory = {"poles": poles, "reference": reference}
    if coherent_qubits is not None:
        memory["representation"] = "coherent_dressed"
    return {"readout_memory": memory,
            "operations": [{"op": "evolve", "schedule": schedule},
                           {"op": "measure", "key": "readout", "qubits": [qubits[i] for i in selected],
                            "instrument": {"model": "persistent_dispersive", "drives": drives}}]}


def from_extraction(artifact, *, mesh_report=None, flux_transfer=None, line_responses=None, targets=None,
                    readout_modes=None, readout_amplitude=.001, schedule=None, radiative_trajectories=None,
                    persistent_readout_levels=None, coherent_readout_qubits=None, allow_synthetic=False):
    """Bind the reduced modes, static lines and optional QND readout to a normal request."""
    artifact = Path(artifact)
    model = load_model(artifact)
    report = read_json(artifact / "qualification.json")
    cell = read_json(artifact / "electrostatic-cell.json")
    if model["design_sha256"] != cell["provenance"]["design_sha256"]:
        raise ValueError("Electrostatic cell is detached from the model geometry")
    if model["synthetic"] is not report["synthetic"] or model["synthetic"] is not cell["provenance"]["synthetic"]:
        raise ValueError("Inconsistent synthetic status across extraction artifact members")
    if model["synthetic"] and not allow_synthetic:
        raise ValueError("Synthetic extraction requires explicit opt-in")
    if mesh_report is not None:
        mesh = read_json(mesh_report)
        if (mesh.get("schema") != REPORT_SCHEMA or mesh.get("electrostatic_mesh_qualified") is not True
                or mesh.get("design_sha256") != model["design_sha256"]
                or not any(level.get("raw_sha256", {}).get("terminal-C.csv") == report["electrostatic_sha256"]["terminal-C.csv"]
                           for level in mesh["levels"])):
            raise ValueError("Electrostatic mesh report must qualify the exact design and terminal table")
    if line_responses is not None and flux_transfer is None:
        raise ValueError("Line responses require an extracted flux-transfer matrix")
    # Direct SQUID excursions remain supported as ideal model controls.
    cell["lines"] = {q: {"tau_ns": 0., "gain": 1., "settling_time_constants": 5., "rise_fraction": .2}
                     for q in cell["lines"]}
    if flux_transfer is not None:
        _flux_lines(flux_transfer, cell, model, line_responses)
    junction_indices = {row["junction"]: row["mode_id"] for row in report["junction_mode_assignments"]}
    if set(junction_indices) != set(cell["mode_labels"]) or len(set(junction_indices.values())) != len(junction_indices):
        raise ValueError("Expected a unique EPR pole assignment for each junction mode")
    if targets is None:
        targets = {name: model["f01_GHz"][model["mode_ids"].index(index)] for name, index in junction_indices.items()}
    _retarget(cell, targets)
    cell = validate_cell(cell)
    identities = {name: file_hash(artifact / name) for name in ("artifact.json", "electrostatic-cell.json", "model.json")}
    for name, path in (("mesh-report.json", mesh_report), ("flux-transfer.json", flux_transfer)):
        if path is not None:
            identities[name] = file_hash(path)
    request = example_request("four-qubit")
    request["name"] = cell["name"]
    labels = cell["mode_labels"]
    qubits = [q for q, role in zip(labels, cell["mode_roles"], strict=True) if role == "data"]
    topology = [[left, right] for left, right in zip(labels[:-1], labels[1:], strict=True)]
    request["device"].update(cell=cell, topology=topology, geometry={"design_sha256": model["design_sha256"]},
                             extraction_identity={"files_sha256": identities, "synthetic": model["synthetic"],
                                                  "electrostatic_mesh_qualified": mesh_report is not None},
                             parameter_origin="assumed" if model["synthetic"] else "extracted")
    zero = "0"*len(qubits)
    request["model"].update(dimensions=[3]*len(labels), encoding={"kind": "dressed", "labels": [zero, "1"+zero[1:]]})
    request["initial"]["labels"] = [zero]
    request["schedule"] = deepcopy(schedule) if schedule is not None else {"duration_ns": 0., "flux": [], "drives": []}
    request["purpose"] = "Field-derived finite circuit with a simulated idle junction refit"
    if radiative_trajectories is not None:
        rates = 2*np.pi*np.sum(np.abs(model["kappa_signed_GHz"]), axis=1)
        modes = {}
        for q in qubits:
            rate = rates[model["mode_ids"].index(junction_indices[q])]
            if rate > 0:
                modes[q] = {"T1_ns": float(1/rate)}
        if not modes:
            raise ValueError("No positive data-mode port loading in the EPR artifact")
        request["noise"] = {"model": "local_markov_trajectories", "trajectories": radiative_trajectories, "modes": modes}
        request["purpose"] += "; local T1 approximation from extracted radiative port losses"
    if persistent_readout_levels is not None and coherent_readout_qubits is not None:
        raise ValueError("Choose Fock levels or coherent readout qubits for an extracted program")
    persistent = persistent_readout_levels is not None or coherent_readout_qubits is not None
    if persistent and readout_modes is None:
        raise ValueError("Persistent readout requires field-identified readout modes")
    if readout_modes is not None:
        instrument = _readout_instrument(model, junction_indices, readout_modes, readout_amplitude)
        if not persistent:
            request["measurement"] = {"qubits": [channel["reads"] for channel in instrument["channels"]],
                                      "instrument": instrument}
        else:
            reference = {"scope": "Field-derived pole model at the solved bias", "design_sha256": model["design_sha256"],
                         "model_sha256": identities["model.json"], "synthetic": model["synthetic"],
                         "epr_mode_ids": readout_modes}
            request["program"] = _persistent_program(request.pop("schedule"), instrument, persistent_readout_levels,
                                                     reference, coherent_qubits=coherent_readout_qubits)
            request["measurement"] = None
    else:
        request["measurement"] = {"qubits": qubits, "instrument": {"model": "ideal_projective"}}
    return validate_request(request)


def write_experiment(artifact, output, **kwargs):
    request = from_extraction(artifact, **kwargs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "experiment.json", request)
    return {"status": "COMPLETE", "experiment": str(output / "experiment.json"),
            "extraction_identity": request["device"]["extraction_identity"]}
