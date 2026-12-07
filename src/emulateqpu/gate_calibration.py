"""Fit or recharacterize coherent gates on a declared retained circuit."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from scipy.optimize import minimize_scalar, root_scalar
from scipy.special import erf
from threadpoolctl import threadpool_limits

from .contracts import calibration_binding, example_request, validate_request
from .gate_demo import gate_demo_request, low_zz_cz_request
from .gates import GATE_LIBRARY_SCHEMA, calibrated_pulse_digest, demo_calibrations, gate_target
from ._engine.evolve import VOLTAGE_TO_GHZ_PER_UV, propagate_states, validate_schedule_v2
from ._engine.metrics import conditional_phases, gate_metrics, single_index
from ._engine.model import _real, build_model, validate_cell


def gate_template_from_cell(cell, *, dimensions=None, excitation_cap=None):
    """Create an all-input dressed calibration template from an explicit circuit cell."""
    checked = validate_cell(cell)
    names = checked['mode_labels']
    request = example_request()
    edges = [[first, second] for i, first in enumerate(names) for j, second in enumerate(names[i+1:], i+1)
             if checked['EC_matrix_GHz'][i][j]]
    origin = checked['parameter_origin']
    if origin == 'extracted_full_cell':
        origin = 'extracted'
    elif origin not in ('calibrated', 'supplied_fit'):
        origin = 'assumed' if origin == 'assumed_circuit' else 'supplied_fit'
    request.update(name=checked.get('name', 'cell-gate-template'), schedule={'duration_ns': 0.},
                   measurement=None, purpose='Coherent gate calibration on an explicit circuit cell')
    request['device'].update(cell=deepcopy(cell), topology=edges, parameter_origin=origin)
    request['model'].update(dimensions=[3]*len(names) if dimensions is None else list(dimensions),
                            excitation_cap=excitation_cap)
    return _complete_gate_template(request)


def gate_template_from_request(request, *, excitation_cap=None):
    """Preserve a chain request's cell and extraction provenance for all-input calibration."""
    request = validate_request(request)
    if request['engine'] != 'chain':
        raise ValueError('A gate template needs a chain experiment')
    if excitation_cap is not None:
        request['model']['excitation_cap'] = excitation_cap
    return _complete_gate_template(request)


def _complete_gate_template(request):
    nd = request['device']['cell']['mode_roles'].count('data')
    if 2**nd > request['resources'].get('max_columns', 100000):
        raise ValueError('Complete dressed encoding exceeds the calibration template input-column budget')
    cap = request['model']['excitation_cap']
    if cap is not None and cap < nd:
        raise ValueError(f'Excitation cap {cap} excludes dressed inputs for {nd} data modes. Set --excitation-cap to at least {nd}')
    labels = [f'{index:0{nd}b}' for index in range(2**nd)]
    request['model']['encoding'] = {'kind': 'dressed', 'labels': labels}
    request['initial'] = {'kind': 'encoding', 'labels': labels}
    request.pop('program', None)
    request.update(schedule={'duration_ns': 0.}, measurement=None, metrics=None, calibration=None,
                   purpose='All-input coherent gate template for the declared circuit')
    return validate_request(request)


def _block(model, encoding, schedule, solver, indices=None):
    inputs = encoding if indices is None else encoding[:, indices]
    result = propagate_states(model, schedule, inputs, **solver)
    outputs = encoding if indices is None else encoding[:, indices]
    return outputs.conj().T @ result['final']


def _microwave_control(model, qubit, line):
    if line is None:
        mode = model.cell['mode_labels'].index(qubit)
        return {'mode': qubit}, 'amplitude_GHz', [(1., model.charge_ops[mode])], .5
    columns = model.cell.get('drive_lines', {})
    if line not in columns:
        raise ValueError('Drive line must have a signed voltage transfer in the target cell')
    weights = np.asarray(columns[line])*VOLTAGE_TO_GHZ_PER_UV
    operators = [(weight, model.charge_ops[mode]) for mode, weight in enumerate(weights) if weight]
    if not operators:
        raise ValueError('Drive line has zero voltage coupling to the target cell')
    return {'line': line, 'phase_reference': qubit}, 'amplitude_uV', operators, min(1e6, .5/max(abs(weights)))


def _microwave(model, encoding, gate, qubit, q, idle, solver, *, duration, amplitude, drive_line):
    level1 = single_index(len(idle), q)
    target, amplitude_key, operators, limit = _microwave_control(model, qubit, drive_line)
    dipole = sum(scale*np.vdot(encoding[:, 0], op @ encoding[:, level1]) for scale, op in operators)
    if abs(dipole) < 1e-12:
        raise ValueError('Selected microwave control has no resolved target transition matrix element')
    duration = _real(duration, 'microwave duration', .01, 20000.) if duration is not None else (24. if gate == 'x' else 20.)
    theta = math.pi if gate == 'x' else math.pi/2.
    sigma = duration / 5.
    edge = math.exp(-.5 * (duration / (2 * sigma))**2)
    area = (sigma * math.sqrt(2 * math.pi) * erf(duration / (math.sqrt(8) * sigma)) - duration * edge) / (1 - edge)
    seed = float(theta / (2 * math.pi * abs(dipole) * area))
    if amplitude is not None:
        seed = _real(amplitude, 'microwave amplitude seed', 0., limit)
    if not 0. < seed <= limit:
        raise ValueError('Microwave rotation exceeds the control range at this duration')
    mode = model.data_modes[q]
    alpha_GHz = model.analysis['local_anharmonicity_MHz'][mode] / 1000.
    drive = {
        **target, 'duration_ns': duration, amplitude_key: seed, 'frequency_GHz': float(idle[q]),
        'phase_rad': 0., 'envelope': 'gaussian', 'sigma_ns': sigma,
    }
    if abs(alpha_GHz) >= 1./(2.*math.pi*100.):
        drive.update(envelope='drag', drag_coefficient_ns=-1. / (2 * math.pi * alpha_GHz))
    schedule = {'duration_ns': duration, 'drives': [drive]}
    probe_indices = [0, level1]

    def rotation_error(value):
        drive[amplitude_key] = float(value)
        trial = _block(model, encoding, schedule, solver, probe_indices)
        return float(-abs(trial[1, 0])**2 if gate == 'x' else
                     (abs(trial[1, 0])**2 - abs(trial[0, 0])**2)**2 + (1.-np.linalg.norm(trial[:, 0])**2)**2)

    search = minimize_scalar(rotation_error, bounds=(.75*seed, min(1.25*seed, limit)), method='bounded',
                             options={'xatol': max(seed*1e-5, 1e-9), 'maxiter': 28})
    if not search.success:
        raise ValueError('Microwave amplitude optimization did not converge')
    drive[amplitude_key] = float(search.x)
    phase = math.remainder(-float(np.angle(dipole)), 2.*math.pi)
    drive['phase_rad'] = phase
    if gate == 'sx':
        probe = _block(model, encoding, schedule, solver, probe_indices)
        if abs(probe[0, 0]*probe[0, 1]) < 1e-12:
            raise ValueError('Selected control did not generate a usable SX superposition')
        drive['phase_rad'] = math.remainder(phase-float(np.angle(probe[0, 1] / (-1j*probe[0, 0]))), 2.*math.pi)
    matrix = _block(model, encoding, schedule, solver)
    beta = (math.pi - 2 * math.pi * duration * idle) % (2 * math.pi) - math.pi
    if gate == 'x':
        beta[q] = np.angle(matrix[level1, 0] * matrix[0, level1].conj())
    else:
        beta[q] = np.angle(matrix[level1, level1] * matrix[0, 0].conj())
    return schedule, matrix, beta


def _cz_control(model, qubits, topology, flux_line, coupler):
    if flux_line is not None:
        line = model.cell.get('flux_lines', {}).get(flux_line)
        if line is None or not any(line['transfer_Phi0_per_mA'].values()):
            raise ValueError('CZ flux line must have a nonzero physical current transfer in the target cell')
        return {'line': flux_line}, 'amplitude_mA'
    names = [model.cell['mode_labels'][index] for index in model.coupler_modes]
    if coupler is None:
        edges = {frozenset(edge) for edge in topology}
        matched = [name for name in names if all(frozenset((name, q)) in edges for q in qubits)]
        if len(matched) != 1:
            raise ValueError('Choose a declared CZ control with --coupler or --flux-line')
        coupler = matched[0]
    if coupler not in names:
        raise ValueError('CZ coupler must name a SQUID coupler in the target cell')
    return {'coupler': coupler}, 'amplitude_Phi0'


def _cz(model, encoding, qubits, positions, topology, solver, *, duration, amplitude, flux_line, coupler, fit_duration):
    control, amplitude_key = _cz_control(model, qubits, topology, flux_line, coupler)
    if amplitude is None:
        raise ValueError('CZ refit needs an amplitude seed in mA or Phi0 for the selected control')
    duration = _real(duration if duration is not None else 80., 'CZ duration', .01, 20000.)
    amplitude = _real(amplitude, 'CZ amplitude seed')
    if not amplitude:
        raise ValueError('CZ amplitude seed must be nonzero')
    a, b = positions
    ia, ib = (single_index(len(model.data_modes), p) for p in (a, b))
    indices = sorted([0, ia, ib, ia + ib])
    pulse = {**control, amplitude_key: amplitude}
    schedule = {'duration_ns': duration, 'flux': [pulse]}
    field, key, seed = (schedule, 'duration_ns', duration) if fit_duration else (pulse, amplitude_key, amplitude)

    def phase_error(value):
        field[key] = float(value)
        matrix = _block(model, encoding, schedule, solver, indices)
        return conditional_phases(matrix, 0, 1)['']['error_from_pi_rad']

    if abs(phase_error(seed)) > 1e-5:
        try:
            fit = root_scalar(phase_error, x0=seed, x1=seed*1.01, method='secant', xtol=abs(seed)*1e-6, maxiter=16)
        except (RuntimeError, ValueError) as error:
            raise ValueError('CZ could not reach a valid conditional-phase crossing from the declared seed') from error
        if not fit.converged or abs(phase_error(fit.root)) > 1e-4:
            raise ValueError('CZ conditional-phase fit did not converge at the declared control')
    return schedule, _block(model, encoding, schedule, solver), None


def calibrate_gate(gate, qubits, *, template=None, refit=False, duration=None, amplitude=None, drive_line=None,
                   flux_line=None, coupler=None, fit_duration=False):
    """Return a bound one-gate library with a freshly propagated full dressed process."""
    request = validate_request(gate_demo_request() if template is None else template)
    if request['engine'] != 'chain':
        raise ValueError('Gate calibration requires a chain experiment template')
    cell, spec = request['device']['cell'], request['model']
    data = [label for label, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data']
    if (gate not in ('x', 'sx', 'cz') or len(qubits) != (2 if gate == 'cz' else 1)
            or len(set(qubits)) != len(qubits) or any(label not in data for label in qubits)):
        raise ValueError('Select valid distinct data labels for an X, SX or CZ gate')
    if gate == 'cz':
        if drive_line is not None or (flux_line is not None and coupler is not None):
            raise ValueError('CZ requires one flux control')
        qubits = sorted(qubits, key=data.index)
    elif flux_line is not None or coupler is not None or fit_duration:
        raise ValueError('Microwave calibration uses an optional voltage drive line and a fixed duration')

    labels = sorted(spec['encoding']['labels'])
    if spec['encoding']['kind'] != 'dressed' or len(labels) != 2**len(data):
        raise ValueError('Gate calibration requires the complete dressed encoding in the target template')
    positions = [data.index(q) for q in qubits]
    solver = {key: request['solver'][key] for key in ('rtol', 'atol')}
    binding = calibration_binding(request)
    cap = spec['excitation_cap']
    quiet_demo = cap in (6, 8) and binding == calibration_binding(low_zz_cz_request(excitation_cap=cap))
    bundle = demo_calibrations(low_zz_cz=quiet_demo, excitation_cap=cap if quiet_demo else None)
    same_binding = binding == bundle['binding_sha256']
    matching = next((row for row in bundle['gates'] if row['gate'] == gate and row['qubits'] == qubits), None)
    customized = any(value is not None for value in (duration, amplitude, drive_line, flux_line, coupler)) or fit_duration
    replay = same_binding and not (refit or customized)
    if replay and matching is None:
        raise ValueError('No bundled calibration for this gate; supply its control to fit a new pulse')
    if not replay and same_binding and gate == 'cz' and matching is not None and flux_line is None and coupler is None:
        seed = matching['schedule']
        if duration is None:
            duration = seed['duration_ns']
        if amplitude is None:
            amplitude = seed['flux'][0]['amplitude_Phi0']

    from .planner import plan_request
    probe = deepcopy(request)
    probe.pop('program', None)
    probe.update(schedule={'duration_ns': 0.}, measurement=None, metrics=None, calibration=None, noise=None)
    probe['initial']['labels'] = labels
    plan_request(probe)
    with threadpool_limits(limits=request['resources']['numerical_threads']):
        model = build_model(cell, spec['dimensions'], spec['excitation_cap'], cap_exempt=tuple(spec.get('cap_exempt', [])),
                            encoding_labels=spec['encoding']['labels'])
        order = [spec['encoding']['labels'].index(label) for label in labels]
        encoding = model.encoding[:, order]
        energies = model.encoded_energies[order]
        idle = np.asarray([energies[single_index(len(data), k)] - energies[0] for k in range(len(data))])
        if replay:
            schedule = deepcopy(matching['schedule'])
            validate_schedule_v2(model, schedule)
            matrix = _block(model, encoding, schedule, solver)
            beta = matching['output_phases_rad']
            source = 'Bundled pulse and frame reproduced by fresh coherent full-input propagation'
        elif gate == 'cz':
            schedule, matrix, beta = _cz(model, encoding, qubits, positions, request['device']['topology'], solver,
                                         duration=duration, amplitude=amplitude, flux_line=flux_line,
                                         coupler=coupler, fit_duration=fit_duration)
            source = 'Fresh coherent conditional-phase fit and full-input characterization'
        else:
            schedule, matrix, beta = _microwave(model, encoding, gate, qubits[0], positions[0], idle, solver,
                                                duration=duration, amplitude=amplitude, drive_line=drive_line)
            source = 'Fresh coherent microwave-amplitude fit and full-input characterization'

    results = gate_metrics(matrix, gate_target(labels, gate, positions), beta)
    metrics = {name: results[name] for name in ('average_gate_fidelity_unconditional', 'mean_leakage', 'worst_input_leakage')}
    metrics['input_columns'] = len(labels)
    if gate == 'cz':
        metrics['conditional_phases'] = conditional_phases(matrix, *positions)
    row = {'gate': gate, 'qubits': list(qubits), 'schedule': schedule, 'metrics': metrics,
           'output_phases_rad': results['output_phases_rad']}
    row['pulse_sha256'] = calibrated_pulse_digest(row)
    return {
        'schema': GATE_LIBRARY_SCHEMA, 'binding_sha256': binding, 'data_labels': data,
        'idle_frequencies_GHz': idle.tolist(), 'source': source,
        'gates': [row],
    }


def calibrate_demo_gate(gate, qubits):
    """Reproduce and independently recharacterize a bundled gate."""
    return calibrate_gate(gate, qubits)
