"""Numerically fit and characterize pulses for the assumed four-qubit demo."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import root_scalar
from scipy.special import erf

from .contracts import calibration_binding
from .gate_demo import gate_demo_request
from .gates import GATE_LIBRARY_SCHEMA, calibrated_pulse_digest, gate_target
from ._engine.evolve import propagate_states
from ._engine.metrics import conditional_phases, gate_metrics
from ._engine.model import build_model


def _block(model, schedule, indices, solver):
    encoding = model.encoding if indices is None else model.encoding[:, indices]
    result = propagate_states(model, schedule, encoding, **solver)
    return encoding.conj().T @ result['final']


def _microwave(model, gate, qubit, idle, solver):
    q = int(qubit[1])
    level1 = 1 << (3 - q)
    charge = abs(model.encoding[:, 0].conj() @ (model.charge_ops[2 * q] @ model.encoding[:, level1]))
    duration, theta = (24., math.pi) if gate == 'x' else (20., math.pi / 2.)
    sigma = duration / 5.
    edge = math.exp(-.5 * (duration / (2 * sigma))**2)
    area = (sigma * math.sqrt(2 * math.pi) * erf(duration / (math.sqrt(8) * sigma)) - duration * edge) / (1 - edge)
    alpha_GHz = model.analysis['local_anharmonicity_MHz'][2 * q] / 1000.
    drive = {
        'mode': qubit, 'duration_ns': duration, 'amplitude_GHz': float(theta / (2 * math.pi * charge * area)),
        'frequency_GHz': float(idle[q] - .002 if gate == 'x' else idle[q]), 'phase_rad': 0.,
        'envelope': 'drag', 'sigma_ns': sigma, 'drag_coefficient_ns': -1. / (2 * math.pi * alpha_GHz),
    }
    schedule = {'duration_ns': duration, 'drives': [drive]}
    if gate == 'sx':
        probe = _block(model, schedule, [0, level1], solver)
        drive['phase_rad'] = float(-np.angle(probe[0, 1] / (-1j * probe[0, 0])))
    M = _block(model, schedule, None, solver)
    beta = (math.pi - 2 * math.pi * duration * idle) % (2 * math.pi) - math.pi
    if gate == 'x':
        beta[q] = np.angle(M[level1, 0] / M[0, level1])
    else:
        beta[q] = np.angle(M[level1, level1] / M[0, 0])
    return schedule, M, beta


def _cz(model, labels, qubits, solver):
    q, p = [int(name[1]) for name in qubits]
    coupler = f'c{q}{p}'
    initial_amplitude = [.162, .1685, .1735][q]
    indices = [i for i, label in enumerate(labels) if all(label[k] == '0' for k in range(4) if k not in (q, p))]
    schedule = {'duration_ns': 80., 'flux': [{'coupler': coupler, 'amplitude_Phi0': initial_amplitude}]}

    def error(amplitude):
        schedule['flux'][0]['amplitude_Phi0'] = float(amplitude)
        M = _block(model, schedule, indices, solver)
        return conditional_phases(M, 0, 1)['']['error_from_pi_rad']

    fit = root_scalar(error, x0=initial_amplitude, x1=initial_amplitude + .001,
                      method='secant', xtol=2e-6, maxiter=7)
    if not fit.converged or abs(fit.root - initial_amplitude) > .02:
        raise RuntimeError('CZ fit did not converge near the expected conditional-phase crossing')
    schedule['flux'][0]['amplitude_Phi0'] = float(fit.root)
    return schedule, _block(model, schedule, None, solver), None


def calibrate_demo_gate(gate, qubits):
    """Return a single-entry gate library after a fresh full-input fit and check."""
    request = gate_demo_request()
    cell, spec = request['device']['cell'], request['model']
    data = [label for label, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data']
    if gate in ('x', 'sx'):
        if len(qubits) != 1 or qubits[0] not in data:
            raise ValueError('Microwave demo calibration requires a single data label')
    elif gate == 'cz':
        qubits = sorted(qubits)
        if qubits not in [data[i:i + 2] for i in range(len(data) - 1)]:
            raise ValueError('CZ demo calibration requires an adjacent data pair')
    else:
        raise ValueError('Demo calibration supports x, sx, and cz')
    labels = spec['encoding']['labels']
    model = build_model(cell, spec['dimensions'], encoding_labels=labels)
    idle = np.asarray([model.encoded_energies[1 << (3 - k)] - model.encoded_energies[0] for k in range(4)])
    positions = [data.index(q) for q in qubits]
    solver = {key: request['solver'][key] for key in ('rtol', 'atol')}
    schedule, M, beta = (_cz(model, labels, qubits, solver) if gate == 'cz'
                         else _microwave(model, gate, qubits[0], idle, solver))
    results = gate_metrics(M, gate_target(labels, gate, positions), beta)
    metrics = {name: results[name] for name in ('average_gate_fidelity_unconditional', 'mean_leakage', 'worst_input_leakage')}
    metrics['input_columns'] = len(labels)
    if gate == 'cz':
        metrics['conditional_phases'] = conditional_phases(M, *positions)
    row = {'gate': gate, 'qubits': qubits, 'schedule': schedule, 'metrics': metrics,
           'output_phases_rad': results['output_phases_rad']}
    row['pulse_sha256'] = calibrated_pulse_digest(row)
    return {
        'schema': GATE_LIBRARY_SCHEMA, 'binding_sha256': calibration_binding(request), 'data_labels': data,
        'idle_frequencies_GHz': idle.tolist(), 'source': 'Fresh coherent finite-model gate fit and 16-input characterization',
        'gates': [row],
    }
