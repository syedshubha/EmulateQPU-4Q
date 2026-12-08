"""Lower a circuit with device-bound pulse calibrations into a chain experiment."""
from __future__ import annotations

from copy import deepcopy
from importlib.resources import files
import json
import math

import numpy as np

from .contracts import bind_calibration, calibration_binding, validate_request
from ._engine.model import _real, digest
from ._engine.program import MAX_PROGRAM_OPERATIONS, measurement_interval_ns

GATE_LIBRARY_SCHEMA = 'emulateqpu.gate-library.v1'
PRIMITIVES = {'x': 1, 'sx': 1, 'cz': 2, 'rz': 1}


def demo_calibrations(*, low_zz_cz=False, excitation_cap=None):
    filename = 'gate_demo_calibrations.json'
    if low_zz_cz:
        if excitation_cap not in (None, 6, 8) or (
            excitation_cap is not None and type(excitation_cap) is not int
        ):
            raise ValueError('Quiet CZ libraries support an excitation cap of 6 or 8')
        filename = 'low_zz_cz_cap8_calibration.json' if excitation_cap == 8 else 'low_zz_cz_calibration.json'
    elif excitation_cap is not None:
        raise ValueError('A calibration excitation cap requires --low-zz-cz')
    return json.loads(files('emulateqpu').joinpath('examples', filename).read_text(encoding='utf-8'))


def calibrated_pulse_digest(row):
    return digest({'schedule': row['schedule'], 'output_phases_rad': row['output_phases_rad']})


def gate_target(labels, gate, qubits, angle=None):
    """Ideal primitive in the explicit dressed computational column ordering."""
    bits = np.array([list(map(int, state)) for state in labels])
    q = qubits[0]
    if gate == 'cz':
        return np.diag((-1.) ** (bits[:, q] * bits[:, qubits[1]])).astype(complex)
    if gate == 'rz':
        return np.diag(np.exp(1j * float(angle) * (bits[:, q] - .5)))
    theta = {'sx': math.pi / 2, 'x': math.pi}[gate]
    U = np.eye(len(labels), dtype=complex) * math.cos(theta / 2)
    positions = {state: i for i, state in enumerate(labels)}
    for column, state in enumerate(labels):
        flipped = state[:q] + ('1' if state[q] == '0' else '0') + state[q + 1:]
        U[positions[flipped], column] = -1j * math.sin(theta / 2)
    return U


def _calibrations(template, library):
    if not isinstance(library, dict) or library.get('schema') != GATE_LIBRARY_SCHEMA:
        raise ValueError('Expected a gate calibration library')
    if library.get('binding_sha256') != calibration_binding(template):
        raise ValueError('Gate library does not match the experiment device and basis')
    cell = template['device']['cell']
    labels = [q for q, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data']
    if library.get('data_labels') != labels:
        raise ValueError('Gate library data labels differ from the experiment data labels')
    frequencies = library.get('idle_frequencies_GHz')
    if not isinstance(frequencies, list) or len(frequencies) != len(labels):
        raise ValueError('Gate library requires one idle reference frequency per data mode')
    frequencies = np.array([_real(x, 'idle reference frequency', 0., 20.) for x in frequencies])
    rows = library.get('gates')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Gate library requires calibrated gate entries')
    entries = {}
    for row in rows:
        if not isinstance(row, dict) or row.get('gate') not in ('x', 'sx', 'cz'):
            raise ValueError('Gate library entries must use x, sx, or cz')
        gate, qubits = row['gate'], row.get('qubits')
        if (not isinstance(qubits, list) or len(qubits) != PRIMITIVES[gate]
                or any(q not in labels for q in qubits) or len(set(qubits)) != len(qubits)):
            raise ValueError('Gate library entry has invalid qubits')
        key = (gate, tuple(sorted(labels.index(q) for q in qubits)))
        if key in entries:
            raise ValueError('Duplicate gate calibration: ' + str(key))
        phases = row.get('output_phases_rad')
        if not isinstance(phases, list) or len(phases) != len(labels):
            raise ValueError('Calibrated gates require one output phase per data mode')
        if not isinstance(row.get('schedule'), dict) or not isinstance(row.get('metrics'), dict):
            raise ValueError('Calibrated gates require a schedule and achieved metrics')
        if row.get('pulse_sha256') != calibrated_pulse_digest(row):
            raise ValueError('Gate calibration waveform or output frame changed: ' + gate)
        entries[key] = (row, np.array([_real(p, 'gate output phase') for p in phases]))
    return labels, frequencies, entries


def _virtual(sequence, qubits, angles):
    return [{'gate': name, 'qubits': qubits, **({'angle_rad': angle} if name == 'rz' else {})}
            for name, angle in zip(sequence, angles)]


def _decompose(gate, qubits, angle=None):
    """Chronological decompositions into calibrated drives, CZ and frame updates."""
    p = math.pi
    if gate in PRIMITIVES:
        return _virtual([gate], qubits, [angle])
    if gate in ('z', 's', 'sdg', 't', 'tdg'):
        return _virtual(['rz'], qubits, [{'z': p, 's': p/2, 'sdg': -p/2, 't': p/4, 'tdg': -p/4}[gate]])
    if gate == 'h':
        return _virtual(['rz', 'sx', 'rz'], qubits, [p/2, None, p/2])
    if gate in ('sxdg', 'y'):
        a, b = (p, 'sx') if gate == 'sxdg' else (p/2, 'x')
        return _virtual(['rz', b, 'rz'], qubits, [-a, None, a])
    if gate == 'rx':
        return _decompose('h', qubits) + _virtual(['rz'], qubits, [angle]) + _decompose('h', qubits)
    if gate == 'ry':
        return _virtual(['sx', 'rz'], qubits, [None, angle]) + _decompose('sxdg', qubits)
    if gate == 'cx':
        return _decompose('h', qubits[1:]) + _virtual(['cz'], qubits, [None]) + _decompose('h', qubits[1:])
    if gate == 'id':
        return []
    raise ValueError('Unsupported logical gate: ' + str(gate))


LOGICAL_ARITY = {**PRIMITIVES, **dict.fromkeys(('id', 'h', 'y', 'z', 's', 'sdg', 't', 'tdg', 'sxdg', 'rx', 'ry'), 1), 'cx': 2}


def gate_program_context(template):
    # These physical initial conditions belong to the whole compiled program.
    return {k: deepcopy(v) for k, v in template.get('program', {}).items()
            if k in ('readout_memory', 'flux_line_state', 'feedback_latency_ns')}


def compile_gates(template, library, instructions, *, initial_bits=None, default_measurement_basis='dressed_computational'):
    """Compile named gate instructions to a standard chain program and unitary target.

    Calibrations contain laboratory-time-zero schedules and their measured output
    frames. This compiler keeps the circuit's frame in software, shifts each
    carrier for its absolute start time, and records the resulting terminal frame.
    """
    request = validate_request(template)
    if request['engine'] != 'chain':
        raise ValueError('Gate compilation requires a chain template')
    labels, frequencies, entries = _calibrations(request, library)
    encoding = request['model']['encoding']
    computational = encoding['labels']
    if encoding['kind'] != 'dressed' or len(computational) != 2**len(labels):
        raise ValueError('Gate compilation requires the complete dressed computational encoding')
    if not isinstance(instructions, list) or len(instructions) > MAX_PROGRAM_OPERATIONS:
        raise ValueError(f'A logical circuit must have at most {MAX_PROGRAM_OPERATIONS} instructions')
    U = np.eye(len(computational), dtype=complex)
    ops, measurement, used = [], [], {}
    measured_keys = set()

    default_instrument = {'model': 'ideal_projective', 'basis': default_measurement_basis}

    def append_measurement(qubits, destinations, instrument, duration=None):
        base = 'bits:' + ','.join(destinations)
        key = base
        index = 1
        while key in measured_keys:
            index += 1
            key = f'{base}#{index}'
        op = {'op': 'measure', 'key': key, 'qubits': list(qubits), 'instrument': deepcopy(instrument)}
        if duration is not None:
            op['duration_ns'] = duration
        interval = measurement_interval_ns(op)
        ops.append(op)
        measured_keys.add(key)
        return interval

    def emit_measurement():
        if measurement:
            qs, destinations = zip(*measurement)
            append_measurement(qs, destinations, default_instrument)
            measurement.clear()

    clock = 0.
    frame = np.zeros(len(labels))
    for row in instructions:
        if not isinstance(row, dict) or not isinstance(row.get('gate'), str):
            raise ValueError('Each instruction requires a named gate')
        gate = row['gate']
        allowed = {'gate', 'qubits'}
        if gate == 'measure':
            allowed.update(('destination', 'instrument', 'duration_ns'))
        elif gate in ('rz', 'rx', 'ry'):
            allowed.add('angle_rad')
        elif gate == 'delay':
            allowed.add('duration_ns')
        if set(row) - allowed:
            raise ValueError('Unexpected fields on ' + gate)
        qubits = row.get('qubits', [])
        if not isinstance(qubits, list) or any(q not in labels for q in qubits) or len(set(qubits)) != len(qubits):
            raise ValueError('Instruction requires distinct data labels: ' + gate)
        if gate not in ('measure', 'barrier'):
            emit_measurement()
        if gate == 'barrier':
            continue
        if gate == 'measure':
            destination = row.get('destination')
            if (len(qubits) != 1 or not isinstance(destination, str) or not destination or ',' in destination):
                raise ValueError('Measurement requires one qubit and one classical destination')
            if 'instrument' in row or 'duration_ns' in row:
                emit_measurement()
                instrument = row.get('instrument', default_instrument)
                if not isinstance(instrument, dict):
                    raise ValueError('Measurement instrument must be an object')
                interval = append_measurement(qubits, [destination], instrument, row.get('duration_ns'))
                clock += interval
                frame -= 2*math.pi*interval*frequencies
                continue
            if any(q == qubits[0] or b == destination for q, b in measurement):
                emit_measurement()
            measurement.append((qubits[0], destination))
            continue
        if gate == 'delay':
            duration = _real(row.get('duration_ns'), 'delay duration', 0., 100000.)
            if duration:
                ops.append({'op': 'wait', 'duration_ns': duration})
                clock += duration
                frame -= 2 * math.pi * duration * frequencies
            continue
        if gate not in LOGICAL_ARITY or len(qubits) != LOGICAL_ARITY[gate]:
            raise ValueError('Unsupported logical gate or arity: ' + gate)
        angle = _real(row.get('angle_rad'), 'rotation angle') if gate in ('rz', 'rx', 'ry') else None
        for primitive in _decompose(gate, qubits, angle):
            name = primitive['gate']
            indices = tuple(labels.index(q) for q in primitive['qubits'])
            U = gate_target(computational, name, indices, primitive.get('angle_rad')) @ U
            if name == 'rz':
                frame[indices[0]] -= primitive['angle_rad']
                continue
            key = (name, tuple(sorted(indices)))
            if key not in entries:
                raise ValueError('No calibration for ' + name + ' ' + ', '.join(primitive['qubits']))
            calibration, phases = entries[key]
            schedule = deepcopy(calibration['schedule'])
            for drive in schedule.get('drives', []):
                mode = drive.get('mode')
                reference_mode = drive.get('phase_reference', mode)
                if reference_mode in labels:
                    reference = frame[labels.index(reference_mode)]
                elif mode is None and len(indices) == 1:
                    reference = frame[indices[0]]
                elif mode is None:
                    raise ValueError('A line-driven multi-qubit calibration requires an explicit phase reference')
                else:
                    reference = 0.
                phase = drive.get('phase_rad', 0.) - 2 * math.pi * drive['frequency_GHz'] * clock - reference
                drive['phase_rad'] = math.remainder(phase, 2 * math.pi)
            ops.append({'op': 'evolve', 'schedule': schedule})
            clock += schedule['duration_ns']
            frame += phases
            used[name + ' ' + ','.join(calibration['qubits'])] = calibration['metrics']
    for q, phase in zip(labels, frame):
        angle = math.remainder(-phase, 2 * math.pi)
        if abs(angle) > 1e-13:
            ops.append({'op': 'virtual_z', 'qubit': q, 'angle_rad': angle})
    emit_measurement()
    if not ops:
        ops.append({'op': 'wait', 'duration_ns': 0.})
    if len(ops) > MAX_PROGRAM_OPERATIONS:
        raise ValueError(f'Lowered program exceeds {MAX_PROGRAM_OPERATIONS} operations')
    request.pop('schedule', None)
    request['measurement'] = None
    request['calibration'] = None
    request['program'] = {**gate_program_context(request), 'operations': ops}
    request['metrics'] = None
    request['purpose'] = 'Compiled coherent gates with bound constituent pulse calibrations'
    if initial_bits is None and not measured_keys and 'shots' not in request:
        request['initial']['labels'] = list(computational)
        request['metrics'] = {'target_unitary': {'real': U.real.tolist(), 'imag': U.imag.tolist()},
                              'output_phases_rad': [0.] * len(labels)}
    else:
        request['initial']['labels'] = ['0' * len(labels) if initial_bits is None else initial_bits]
    if used:
        request = bind_calibration(request, source='Gate library sha256:' + digest(library),
                                   achieved_metrics={'constituent_gates': used})
    return validate_request(request)
