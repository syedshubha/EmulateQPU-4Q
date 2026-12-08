"""Offline import of measured IBM qubit properties into an explicit circuit."""
from __future__ import annotations

from copy import deepcopy
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ._engine.model import _real
from .contracts import validate_request
from .io import digest


def _qubit_properties(snapshot, index):
    rows = snapshot.get('qubits')
    if isinstance(rows, dict):
        # Compact archive format. Field suffixes are the units.
        values = rows.get(str(index))
        if not isinstance(values, dict):
            raise ValueError(f'Snapshot has no properties for qubit {index}')
        return {key: _real(values[key], key) for key in
                ('t1_s', 't2_s', 'frequency_hz', 'readout_error') if values.get(key) is not None}
    if not isinstance(rows, list) or index >= len(rows) or not isinstance(rows[index], list):
        raise ValueError(f'Expected BackendProperties.qubits entries for qubit {index}')
    units = {'T1': ('t1_s', {'s': 1., 'ms': .001, 'us': 1e-6, 'ns': 1e-9}),
             'T2': ('t2_s', {'s': 1., 'ms': .001, 'us': 1e-6, 'ns': 1e-9}),
             'frequency': ('frequency_hz', {'Hz': 1., 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}),
             'readout_error': ('readout_error', {'': 1.})}
    parsed = {}
    for row in rows[index]:
        if not isinstance(row, dict):
            raise ValueError('Malformed BackendProperties entry')
        if row.get('name') not in units:
            continue
        target, scales = units[row['name']]
        unit = row.get('unit', '')
        if not isinstance(unit, str):
            raise ValueError(f'Invalid property unit on qubit {index}')
        unit = unit.replace('µ', 'u').replace('μ', 'u')
        if unit not in scales or target in parsed:
            raise ValueError(f'Invalid unit or duplicate property for {row["name"]} on qubit {index}')
        parsed[target] = _real(row.get('value'), target)*scales[unit]
    return parsed


def _ecr_properties(snapshot, mapping):
    """Read reported gate properties only for mapped, directed ECR edges."""
    labels = {index: label for label, index in mapping.items()}
    edges = {}
    gates = snapshot.get('gates', [])
    # Compact qubit snapshots may store gate data separately.
    if not isinstance(gates, list):
        return []
    for gate in gates:
        if not isinstance(gate, dict) or gate.get('gate') != 'ecr':
            continue
        operands = gate.get('qubits')
        if not isinstance(operands, list) or len(operands) != 2 or any(type(q) is not int for q in operands):
            raise ValueError('Expected two physical qubit indices for an ECR gate')
        if any(q not in labels for q in operands):
            continue
        edge = tuple(operands)
        if edge in edges or operands[0] == operands[1]:
            raise ValueError('Duplicate or invalid directed ECR gate in backend snapshot')
        row = {'qubits': [labels[q] for q in operands], 'physical_qubits': list(operands)}
        edges[edge] = row
        scales = {'s': 1e9, 'ms': 1e6, 'us': 1e3, 'ns': 1.}
        parameters = gate.get('parameters', [])
        if not isinstance(parameters, list) or any(not isinstance(param, dict) for param in parameters):
            raise ValueError('Expected a list of named ECR gate properties')
        for param in parameters:
            name = param.get('name')
            if name not in ('gate_length', 'gate_error'):
                continue
            key = 'duration_ns' if name == 'gate_length' else 'reported_gate_error'
            unit = param.get('unit', '')
            if not isinstance(unit, str) or key in row:
                raise ValueError('Invalid unit or duplicate ECR gate property')
            unit = unit.replace('µ', 'u').replace('μ', 'u')
            if name == 'gate_length' and unit in scales:
                row[key] = _real(_real(param.get('value'), 'ECR gate length', 0.) * scales[unit], key, 0.)
            elif name == 'gate_error' and not unit:
                row[key] = _real(param.get('value'), 'ECR gate error', 0., 1.)
            else:
                raise ValueError(f'Unexpected {name} unit on directed ECR gate')
    return [edges[key] for key in sorted(edges)]


def _fit_retained_frequencies(request, targets):
    from ._engine.model import build_model
    from ._resources import WallTimeLimitError
    from .planner import plan_request

    cell, spec = request['device']['cell'], request['model']
    data = [q for q, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data']
    qubits = [q for q in data if q in targets]
    zero = '0'*len(data)
    columns = [zero, *(zero[:i]+'1'+zero[i+1:] for i, q in enumerate(data) if q in targets)]
    probe = deepcopy(request)
    for key in ('program', 'shots', 'drift'):
        probe.pop(key, None)
    probe.update(schedule={'duration_ns': 0.}, measurement=None, metrics=None, noise=None, calibration=None)
    probe['solver']['samples'] = 2
    probe['model']['encoding'] = {'kind': 'dressed', 'labels': columns}
    probe['initial']['labels'] = [zero]
    planned = plan_request(probe)
    deadline = monotonic()+request['resources']['wall_time_s']
    cap = spec['excitation_cap']
    exempt = tuple(spec.get('cap_exempt', []))
    calls = 0

    def evaluate(trial, _selected):
        nonlocal calls
        if monotonic() >= deadline:
            raise WallTimeLimitError('Wall budget reached while fitting retained backend frequencies')
        method = 'prefer_davidson' if planned['dimension'] > 128 else 'auto'
        model = build_model(trial, spec['dimensions'], cap, cap_exempt=exempt, encoding_labels=columns,
                            encoding_method=method)
        energies = model.encoded_energies
        weights = abs(model.encoding[model.comp_rows, np.arange(len(columns))])**2
        if weights[0] <= .5:
            raise ValueError('The ground-state assignment has insufficient overlap with the circuit vacuum')
        calls += 1
        if monotonic() >= deadline:
            raise WallTimeLimitError('Wall budget reached while fitting retained backend frequencies')
        return energies[1:] - energies[0], weights[1:]

    from .fullwave.extraction import _fit_junctions

    with threadpool_limits(limits=request['resources']['numerical_threads']):
        _fit_junctions(cell, targets, evaluate, 'Dressed idle ground to mapped data transitions in the declared retained basis')
    report = cell['provenance']['junction_refit']
    report.update(dimensions=list(spec['dimensions']), excitation_cap=cap, cap_exempt=list(exempt),
                  dimension=planned['dimension'], model_evaluations=calls,
                  residual_GHz={q: report['after_GHz'][q]-targets[q] for q in qubits})


def import_backend_calibration(template, snapshot, mapping):
    """Apply measured T1/T2 and fit supplied f01 with other junctions held fixed.

    mapping maps emulator data labels to integer backend qubit indices. Mean
    assignment errors are preserved as metadata for comparisons. The imported
    circuit retains its explicit coupling matrix, drive lines and readout model.
    """
    from ._engine.noise import DRESSED_NOISE_MODEL

    request = validate_request(template)
    if request['engine'] != 'chain' or not isinstance(snapshot, dict):
        raise ValueError('Provide a chain template and offline backend snapshot')
    cell = request['device']['cell']
    data = {q for q, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data'}
    if (not isinstance(mapping, dict) or not mapping or set(mapping)-data
            or any(type(i) is not int or i < 0 for i in mapping.values())
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError('Map each selected data label to a distinct nonnegative physical qubit index')
    measured, targets = {}, {}
    bath = deepcopy(request.get('noise') or {'model': DRESSED_NOISE_MODEL, 'modes': {}})
    for q, index in mapping.items():
        values = measured[q] = _qubit_properties(snapshot, index)
        if not values or all(k == 'readout_error' for k in values):
            raise ValueError(f'Qubit {index} has no applicable T1, T2 or frequency')
        if 'readout_error' in values:
            _real(values['readout_error'], 'readout error', 0., 1.)
        if 'frequency_hz' in values:
            targets[q] = values['frequency_hz']*1e-9
        for src, dst in (('t1_s', 'T1_ns'), ('t2_s', 'T2_ns')):
            if src in values:
                bath.setdefault('modes', {}).setdefault(q, {})[dst] = values[src]*1e9
    if targets:
        cell.setdefault('provenance', {})
        _fit_retained_frequencies(request, targets)
        request['calibration'] = None
    metadata = {
        'snapshot_sha256': digest(snapshot), 'backend_name': snapshot.get('backend_name', snapshot.get('backend')),
        'captured_at': snapshot.get('captured_at_utc'),
        'last_update': snapshot.get('last_update_date', snapshot.get('properties_last_update')),
        'mapping': dict(mapping), 'measured': measured,
    }
    ecr_gates = _ecr_properties(snapshot, mapping)
    request['backend_calibration'] = {**metadata, 'ecr_gates': ecr_gates} if ecr_gates else metadata
    if targets:
        cell['provenance']['backend_calibration'] = metadata
    if bath.get('modes') or bath.get('flux_noise_Phi0_sqrt_ns'):
        request['noise'] = bath
    request['purpose'] = 'Circuit parameterized by mapped offline backend properties'
    return validate_request(request)
