"""Read and compare the final local states of two saved calibration results."""
from __future__ import annotations

import math
from pathlib import Path

from ._engine.model import _real
from ._engine.program import measurement_interval_ns
from .io import digest, file_hash, inspect_result, read_json
from .tenants import validate_registers


def _load(path):
    root = Path(path)
    if (root/'run.json').is_file():
        from .execution import collect_run
        collected = collect_run(root, write=False)
        if not collected['complete'] or len(collected['tasks']) != 1:
            raise ValueError('Select one completed task result directory from this study')
        row = collected['tasks'][0]
        root = root/'tasks'/row['id']/row['successful_attempt']/'output'
    elif root.is_file():
        if root.name != 'result.json':
            raise ValueError('Expected a result directory or result.json')
        root = root.parent
    result = inspect_result(root)
    if result.get('complete') is not True or result.get('status') != 'PASS':
        raise ValueError('Tenant comparison requires two complete passing results')
    if not {'request.json', 'model.json', 'model.npz'} <= set(result.get('payload_sha256', {})):
        raise ValueError('Missing verified chain request or model export')
    request = read_json(root/'request.json')
    if digest(request) != result.get('request_sha256') or request.get('engine') != 'chain':
        raise ValueError('Saved chain request identity mismatch')
    model = read_json(root/'model.json')
    if (model.get('identity') != result.get('model_identity') or
            model.get('payload_sha256') != result['payload_sha256']['model.npz']):
        raise ValueError('Saved model identity mismatch')
    program = request.get('program', {})
    registers = program.get('tenant_registers')
    if not registers:
        raise ValueError('Missing saved program tenant registers')
    validate_registers(program, request['device']['cell'])
    states = result.get('summary', {}).get('tenant_states')
    if not isinstance(states, dict) or set(states) != set(registers):
        raise ValueError('Missing or inconsistent final tenant state summaries')
    for name, reg in registers.items():
        state = states[name]
        if (state.get('basis') != 'local transmon levels in the laboratory frame' or
                set(state.get('qubits', {})) != set(reg['qubits'])):
            raise ValueError('Tenant state summary has an incompatible basis or qubit assignment')
    shots = request.get('shots')
    if shots is not None:
        sample = result.get('sampling', {})
        if (sample.get('shots') != shots or sample.get('seed') != request.get('seed', 0)
                or len(sample.get('records', [])) != shots):
            raise ValueError('Saved shot count, records or sampling seed disagree with the request')
    elif 'sampling' in result:
        raise ValueError('Saved exact request has incompatible sampling metadata')
    duration = _real(result.get('duration_ns'), 'result duration', 0.)
    if not math.isclose(duration, _real(result.get('scheduled_duration_ns'), 'scheduled duration', 0.),
                        abs_tol=1e-9, rel_tol=0.):
        raise ValueError('Completed result has an inconsistent schedule duration')
    return request, result, file_hash(root/'result.json')


def _clock(program):
    """Compare stage clocks and readout conditions independently of drive amplitudes."""
    settings, durations = [], []
    for op in program['operations']:
        name = op['op']
        signature = {k: op[k] for k in ('condition',) if k in op}
        if name in ('evolve', 'wait'):
            schedule = op['schedule'] if name == 'evolve' else op
            signature.update(op='evolution', frame=schedule.get('frame', 'lab'))
            duration = schedule['duration_ns']
        elif name == 'measure':
            duration = measurement_interval_ns(op)
            signature.update(op=name, key=op['key'], qubits=op['qubits'], instrument=op.get('instrument', {}),
                             frame=(op.get('concurrent') or {}).get('frame', 'lab'))
        else:
            duration = 0.
            signature['op'] = name
            if name == 'reset':
                signature.update({k: v for k, v in op.items() if k != 'max_output_bytes'})
        settings.append(signature)
        durations.append(_real(duration, 'stage duration', 0.))
    return settings, durations


def _drift(request, result):
    spec = request.get('drift')
    if spec is None:
        return []
    if spec['scope'] == 'shot':
        rows = result.get('sampling', {}).get('drift', [])
        if len(rows) != request.get('shots'):
            raise ValueError('Missing realized shot drift')
    else:
        if 'drift' not in result:
            raise ValueError('Missing realized job drift')
        rows = [result['drift']]
    # A concrete-request hash includes the pulse amplitudes being compared.
    # The coordinates, physical displacements and realized Hamiltonian identify
    # the common drift history needed for a state comparison.
    keys = ('model', 'scope', 'seed', 'index', 'time_s', 'offsets')
    if spec['scope'] == 'shot':
        keys += ('model_sha256',)
    return [{k: row[k] for k in keys} for row in rows]


def _observables(values, reference):
    # Numerical propagation allows a trace error of 1e-7.
    tol = 1e-6
    p0, p1, leak = (_real(values.get(k), k, -tol, 1.+tol) for k in ('p0', 'p1', 'leakage_probability'))
    z = complex(_real(values.get('rho10_real'), 'rho10.real'), _real(values.get('rho10_imag'), 'rho10.imag'))
    if abs(p0+p1+leak-1.) > tol or abs(z)**2 > p0*p1+tol:
        raise ValueError('Inconsistent populations or coherence in saved tenant state')
    phase = math.atan2(z.imag, z.real) if abs(z) > 1e-12 else None
    fidelity = None
    if reference is not None:
        theta, phi = reference['theta_rad'], reference['phase_rad']
        a, b = math.cos(theta/2), math.sin(theta/2)
        fidelity = a*a*p0+b*b*p1+2*a*b*(z.real*math.cos(phi)+z.imag*math.sin(phi))
        reported = _real(values.get('fidelity_to_reference'), 'fidelity to declared reference', -tol, 1.+tol)
        if abs(fidelity-reported) > tol:
            raise ValueError('Saved fidelity is inconsistent with the declared lab-frame reference')
    return leak, phase, fidelity


def compare_tenant_results(baseline, comparison):
    """Return comparison minus baseline from two verified, already completed runs."""
    a, x, x_hash = _load(baseline)
    b, y, y_hash = _load(comparison)
    for key in ('device', 'model', 'initial', 'noise', 'drift', 'solver', 'shots'):
        if a.get(key) != b.get(key):
            raise ValueError('Incompatible '+key+' for tenant state comparison')
    seed = a.get('seed', 0)
    if seed != b.get('seed', 0):
        raise ValueError('Incompatible request seeds')
    for key in ('model_identity', 'backend', 'source_identity'):
        if x.get(key) != y.get(key):
            raise ValueError('Incompatible saved '+key)
    duration = x['duration_ns']
    if not math.isclose(duration, y['duration_ns'], abs_tol=1e-9, rel_tol=0.):
        raise ValueError('Final acquisition clocks differ')
    pa, pb = a['program'], b['program']
    if pa['tenant_registers'] != pb['tenant_registers']:
        raise ValueError('Tenant ownership, readout keys or declared references differ')
    for key in ('readout_memory', 'flux_line_state', 'feedback_latency_ns', 'compress_tol', 'prune_probability'):
        if pa.get(key) != pb.get(key):
            raise ValueError('Incompatible program '+key)
    sa, ta = _clock(pa)
    sb, tb = _clock(pb)
    if sa != sb or not all(math.isclose(l, r, abs_tol=1e-9, rel_tol=0.) for l, r in zip(ta, tb)):
        raise ValueError('Stage clocks, simulation frames, conditions or readout settings differ')
    if _drift(a, x) != _drift(b, y):
        raise ValueError('Realized drift histories differ')
    changes = {}
    for name, reg in pa['tenant_registers'].items():
        qubits = changes[name] = {}
        for q in reg['qubits']:
            ref = reg.get('reference_states', {}).get(q)
            lx, px, fx = _observables(x['summary']['tenant_states'][name]['qubits'][q], ref)
            ly, py, fy = _observables(y['summary']['tenant_states'][name]['qubits'][q], ref)
            qubits[q] = {'leakage_change': ly-lx,
                         'coherence_phase_change_rad': math.remainder(py-px, 2*math.pi)
                         if px is not None and py is not None else None,
                         'fidelity_to_reference_change': fy-fx if fx is not None else None}
    return {'schema': 'emulateqpu.tenant_comparison.v1', 'difference': 'comparison minus baseline',
            'basis': 'local transmon levels in the laboratory frame', 'seed': seed, 'shots': a.get('shots'),
            'duration_ns': duration, 'tenants': changes,
            'baseline': {'result_sha256': x_hash, 'request_sha256': x['request_sha256']},
            'comparison': {'result_sha256': y_hash, 'request_sha256': y['request_sha256']}}
