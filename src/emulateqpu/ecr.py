"""Echoed cross-resonance calibration on a fixed-frequency transmon pair."""
from __future__ import annotations

from importlib.resources import files
import json
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ._engine.evolve import propagate_states
from ._engine.metrics import gate_metrics, single_index
from ._engine.model import _real, build_model
from ._resources import WallTimeLimitError
from .contracts import calibration_binding, validate_request
from .gate_calibration import _layer_phases, gate_template_from_cell
from .gates import GATE_LIBRARY_SCHEMA, calibrated_pulse_digest, gate_target
from .planner import plan_request


def ecr_template(*, levels=4):
    """Assumed two-transmon reference with a direct capacitive exchange path."""
    if type(levels) is not int or levels < 3:
        raise ValueError('The ECR reference needs three or more levels per transmon')
    cell = {'schema': 'emulateqpu.chain.cell.v1', 'name': 'fixed_frequency_ecr_pair',
            'mode_labels': ['q0', 'q1'], 'mode_roles': ['data', 'data'],
            'EC_matrix_GHz': [[.25, .001], [.001, .25]], 'EJ_idle_GHz': [14.55, 13.75],
            'idle_flux_Phi0': [0., 0.], 'lines': {}, 'ncut': 24, 'parameter_origin': 'assumed_circuit',
            'provenance': {'intended_mode_edges': [['q0', 'q1']], 'geometry_extracted': False},
            'assumptions': {'physical_validation': False, 'control': 'Local charge drives',
                            'topology': 'Two fixed-frequency transmons with capacitive coupling'}}
    request = gate_template_from_cell(cell, dimensions=[levels, levels])
    request['solver']['samples'] = 2
    request['resources']['wall_time_s'] = 300
    return request


def ecr_calibrations():
    """Load the laboratory-frame calibration bound to the four-level reference."""
    return json.loads(files('emulateqpu').joinpath('examples/fixed_frequency_ecr.json').read_text(encoding='utf-8'))


def _pulse_seed(model, control, target, lobe_area, echo_area):
    """Conditional dressed dipoles set the initial rotation and cancellation tone."""
    c, t = single_index(2, control), single_index(2, target)
    E = model.encoded_energies
    dc, dt = [(model.encoding.conj().T @ model.charge_ops[i] @ model.encoding).real
              for i in (control, target)]
    target_dipole = dt[0, t]+dt[c, 3]
    echo_dipole = dc[0, c]+dc[t, 3]
    if min(abs(target_dipole), abs(echo_dipole)) < 1e-10:
        raise ValueError('Unresolved transition on the declared ECR pair')
    cancellation = -(dc[0, t]+dc[c, 3])/target_dipole
    contrast = dc[0, t]-dc[c, 3] + cancellation*(dt[0, t]-dt[c, 3])
    if abs(contrast) < 1e-10:
        raise ValueError('The fixed-frequency pair has no resolved conditional drive contrast')
    return {'cr_GHz': 1./(4*contrast*lobe_area), 'echo_GHz': 1./(echo_dipole*echo_area),
            'cancellation': cancellation, 'target_GHz': (E[t]-E[0]+E[3]-E[c])/2,
            'control_GHz': (E[c]-E[0]+E[3]-E[t])/2}


def _segments(qubits, seed, parameters, lobe_ns, echo_ns, lobe_ramp, echo_ramp):
    cr_scale, echo_scale, phase, cancellation_shift, second_phase = parameters
    control, target = qubits
    segments = []
    for sign in (1, 0, -1):
        if sign:
            amplitude = sign*seed['cr_GHz']*cr_scale
            tone = {'envelope': 'flattop', 'duration_ns': lobe_ns, 'ramp_ns': lobe_ramp,
                    'frequency_GHz': float(seed['target_GHz']),
                    'phase_rad': float(phase+(second_phase if sign == -1 else 0.)),
                    'phase_reference': target}
            pulses = [{**tone, 'mode': control, 'amplitude_GHz': float(amplitude)},
                      {**tone, 'mode': target, 'amplitude_GHz': float(amplitude*(seed['cancellation']+cancellation_shift))}]
            segments.append({'duration_ns': lobe_ns, 'drives': pulses})
        else:
            tone = {'mode': control, 'phase_reference': control, 'envelope': 'flattop', 'duration_ns': echo_ns,
                    'ramp_ns': echo_ramp, 'frequency_GHz': float(seed['control_GHz']),
                    'amplitude_GHz': float(seed['echo_GHz']*echo_scale), 'phase_rad': 0.}
            segments.append({'duration_ns': echo_ns, 'drives': [tone]})
    return segments


def calibrate_ecr(template, qubits, *, lobe_ns=80., echo_ns=40., max_evaluations=180):
    """Fit two signed CR lobes, target cancellation tones and a physical control X.

    Uses full retained states and four labelled dressed inputs. The proposal
    optimizer uses one rotating frame per segment. The output calibration comes
    from a fresh full-carrier solve of the emitted schedule on the same basis.
    """
    request = validate_request(template)
    if request['engine'] != 'chain':
        raise ValueError('ECR calibration requires a fixed-frequency pair template')
    cell, spec = request['device']['cell'], request['model']
    data = cell['mode_labels']
    if (cell['mode_roles'] != ['data', 'data'] or not isinstance(qubits, (list, tuple)) or len(qubits) != 2
            or set(qubits) != set(data) or not cell['EC_matrix_GHz'][0][1]):
        raise ValueError('ECR calibration requires two ordered, directly coupled fixed-frequency transmons')
    labels = ['00', '01', '10', '11']
    if spec['encoding']['kind'] != 'dressed' or sorted(spec['encoding']['labels']) != labels:
        raise ValueError('ECR calibration requires the complete two-qubit dressed encoding')
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError('ECR calibration needs a positive integer evaluation budget')
    lobe_ns = _real(lobe_ns, 'ECR lobe duration', .1, 20000.)
    echo_ns = _real(echo_ns, 'ECR echo duration', .1, 20000.)
    # Fix dimensionless envelope ratios when varying the requested durations.
    lobe_ramp, echo_ramp = (15./80.)*lobe_ns, .3*echo_ns
    if 2*lobe_ns+echo_ns > 20000. or max(lobe_ramp, echo_ramp) > 1000.:
        raise ValueError('ECR sequence exceeds the supported schedule duration or ramp')
    for field in ('program', 'shots', 'drift'):
        request.pop(field, None)
    request.update(calibration=None, noise=None, measurement=None, metrics=None, schedule={'duration_ns': 0.})
    request['initial']['labels'] = labels
    plan_request(request)
    positions = tuple(data.index(q) for q in qubits)
    bits = np.array([[bit == '1' for bit in label] for label in labels])
    ideal = gate_target(labels, 'ecr', positions)
    deadline = monotonic()+request['resources']['wall_time_s']

    def check_time():
        if monotonic() >= deadline:
            raise WallTimeLimitError('Wall budget reached during ECR calibration')

    with threadpool_limits(limits=request['resources']['numerical_threads']):
        model = build_model(cell, spec['dimensions'], spec['excitation_cap'], cap_exempt=spec.get('cap_exempt', ()),
                            encoding_labels=labels)
        seed = _pulse_seed(model, *positions, lobe_ns-lobe_ramp, echo_ns-echo_ramp)
        if max(1.3*abs(seed['cr_GHz'])*max(1., abs(seed['cancellation'])+.12), 1.2*abs(seed['echo_GHz'])) > .5:
            raise ValueError('Requested ECR durations exceed the charge-drive amplitude range')
        initial = np.array([1., 1., 0., 0., 0.])
        initial_segments = _segments(qubits, seed, initial, lobe_ns, echo_ns, lobe_ramp, echo_ramp)
        # Each acquisition uses a different single-carrier rotating frame.
        # Both the dressed rotating workspace and the lab replay must fit.
        for segment in (initial_segments[0], initial_segments[1]):
            plan_request({**request, 'schedule': {**segment, 'frame': 'rotating_wave'}})
        best = {}
        nfev = 0

        class BudgetReached(Exception):
            pass

        def objective(x):
            nonlocal nfev
            if nfev >= max_evaluations:
                raise BudgetReached
            nfev += 1
            columns = model.encoding
            clock = 0.
            for segment in _segments(qubits, seed, x, lobe_ns, echo_ns, lobe_ramp, echo_ramp):
                check_time()
                result = propagate_states(model, {**segment, 'frame': 'rotating_wave'}, columns,
                                          carrier_time_offset_ns=clock, rtol=1e-8, atol=1e-10)
                columns = result['final']
                clock += segment['duration_ns']
            matrix = model.encoding.conj().T@columns
            frame = _layer_phases(matrix, ideal, bits)
            fidelity = gate_metrics(matrix, ideal, frame)['average_gate_fidelity_unconditional']
            if not best or fidelity > best['fidelity']:
                best.update(parameters=x.copy(), fidelity=fidelity)
            return 1.-fidelity

        try:
            fit = minimize(objective, initial, method='L-BFGS-B',
                           bounds=[(.7, 1.3), (.8, 1.2), (-1., 1.), (-.12, .12), (-1., 1.)],
                           options={'eps': 1e-5, 'ftol': 1e-11, 'maxfun': max_evaluations})
            converged = bool(fit.success)
        except BudgetReached:
            converged = False
        clock, drives = 0., []
        for segment in _segments(qubits, seed, best['parameters'], lobe_ns, echo_ns, lobe_ramp, echo_ramp):
            drives.extend({**pulse, 'start_ns': clock} for pulse in segment['drives'])
            clock += segment['duration_ns']
        schedule = {'duration_ns': clock, 'drives': drives}
        plan_request({**request, 'schedule': schedule})
        check_time()
        result = propagate_states(model, schedule, model.encoding, rtol=min(1e-10, request['solver']['rtol']),
                                  atol=min(1e-12, request['solver']['atol']))
        check_time()
    if result['norm_error'] > 1e-7:
        raise ValueError('Full-carrier ECR propagation exceeds the process Gram tolerance')
    matrix = model.encoding.conj().T@result['final']
    phases = _layer_phases(matrix, ideal, bits)
    metrics = gate_metrics(matrix, ideal, phases)
    metrics.update(input_columns=4, encoding_labels=labels, process_gram_error=result['norm_error'],
                   dressed_process_lab_frame={'real': matrix.real.tolist(), 'imag': matrix.imag.tolist()},
                   rotating_wave_fidelity=best['fidelity'], optimizer_converged=converged,
                   rotating_wave_evaluations=nfev, dimensions=list(spec['dimensions']))
    row = {'gate': 'ecr', 'qubits': list(qubits), 'schedule': schedule,
           'output_phases_rad': metrics.pop('output_phases_rad'), 'metrics': metrics}
    backend = request.get('backend_calibration', {})
    native = next((edge for edge in backend.get('ecr_gates', []) if edge['qubits'] == list(qubits)), None)
    if native is not None:
        row['backend_reference'] = {**native, 'backend_name': backend['backend_name'],
                                    'snapshot_sha256': backend['snapshot_sha256']}
    row['pulse_sha256'] = calibrated_pulse_digest(row)
    return {'schema': GATE_LIBRARY_SCHEMA, 'binding_sha256': calibration_binding(request), 'data_labels': list(data),
            'idle_frequencies_GHz': [float(model.encoded_energies[k]-model.encoded_energies[0]) for k in (2, 1)],
            'source': 'Dressed-pair CR and control-echo amplitude/phase fit with full-carrier replay',
            'gates': [row]}
