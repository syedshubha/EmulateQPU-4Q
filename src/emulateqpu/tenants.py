"""Schedule disjoint calibrated circuits on one laboratory clock."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from copy import deepcopy
import math
import re

from .contracts import validate_request
from .gates import compile_gates, gate_program_context
from ._engine.program import measurement_interval_ns
from .tenant_observables import validate_references


def _owners(registers, cell):
    data = {q for q, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data'}
    owners = {}
    if not isinstance(registers, dict) or not registers:
        raise ValueError('Declare at least one tenant')
    for name, spec in registers.items():
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
            raise ValueError('Tenant names must be identifiers')
        qs = spec.get('qubits') if isinstance(spec, dict) else None
        if not isinstance(qs, list) or not qs or any(not isinstance(q, str) or q not in data for q in qs):
            raise ValueError('Each tenant needs a nonempty list of device data labels')
        for q in qs:
            if q in owners:
                raise ValueError(f'Duplicate ownership of {q}')
            owners[q] = name
    return owners


def validate_registers(program, cell):
    registers = program['tenant_registers']
    owners = _owners(registers, cell)
    for name, spec in registers.items():
        validate_references(spec)
        if set(spec)-{'qubits', 'keys', 'reference_states'} or 'keys' not in spec or not isinstance(spec['keys'], list):
            raise ValueError('Tenant registers declare qubits and local measurement keys')
        keys = spec['keys']
        if any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError('Tenant measurement keys must be unique strings')
    expected = {name + '/' + key: name for name, spec in registers.items() for key in spec['keys']}
    for op in program['operations']:
        if op['op'] == 'measure':
            tenant = expected.pop(op['key'], None)
            if tenant is None or any(owners.get(q) != tenant for q in op['qubits']):
                raise ValueError('Measurement is outside its tenant register')
    if expected:
        raise ValueError('Tenant register contains unknown measurement keys')


def _overlap(pulse, kind, stage_start, stage_end, lo, hi):
    offset = pulse.get('start_ns', 0.)
    start = stage_start + offset
    shifted = dict(pulse, start_ns=start-lo)
    if kind == 'flux' and pulse.get('shape') == 'sampled':
        # The line continues to settle after the final command sample.
        end = stage_end
    else:
        duration = pulse.get('duration_ns', stage_end-start)
        shifted['duration_ns'] = duration
        end = start + duration
        if kind == 'flux':
            # Include the analytical response up to the original stage boundary.
            end = stage_end
    return shifted if start < hi and end > lo else None


def _clock_boundary(value):
    # Unify equivalent decimal boundaries such as .2 + .4 and .6, within
    # floating-point summation error. Preserve genuinely short intervals.
    rounded = round(value, 12)
    return rounded if abs(value-rounded) <= 4*math.ulp(value) else value


def _merged_controls(stages, lo, hi):
    """Move calibrated commands to an interval on the absolute clock."""
    merged = {'duration_ns': hi-lo, 'drives': [], 'flux': []}
    frame_modes = set()
    for start, end, schedule in stages:
        if start != lo or end != hi:
            merged['pulse_window'] = True
        if schedule.get('flux') and end < hi:
            # Legacy lines stop their response at their local stage boundary.
            # One concurrent schedule cannot enforce that internal boundary.
            raise ValueError('A timed acquisition cannot span the end of a peer flux gate')
        for kind in ('drives', 'flux'):
            for pulse in schedule.get(kind, []):
                shifted = _overlap(pulse, kind, start, end, lo, hi)
                if shifted is not None:
                    merged[kind].append(shifted)
                    frame_modes.add(schedule.get('frame', 'lab'))
                    if schedule.get('cache_propagator'):
                        merged['cache_propagator'] = True
    if len(frame_modes) > 1:
        raise ValueError('Simultaneous microwave schedules must use the same simulation frame')
    if 'rotating_wave' in frame_modes:
        merged['frame'] = 'rotating_wave'
    return merged


def compile_tenants(template, library, tenants, *, initial_bits=None):
    """Compile named {qubits, instructions} tenants. Each local circuit starts at zero.

    Measurements resolve local levels of the owned qubits and occur on the tenant's
    own timeline. Pulse shapes and absolute carrier phase survive a measurement
    or gate boundary in another tenant. Keys are namespaced in the joint program.
    """
    cell = template['device']['cell']
    owners = _owners(tenants, cell)
    data = [q for q, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data']
    initial_bits = '0'*len(data) if initial_bits is None else initial_bits
    controls, acquisitions = [], []
    events = defaultdict(list)
    terminal_frames, durations, registers = [], {}, {}
    for name, spec in sorted(tenants.items()):
        if set(spec)-{'qubits', 'instructions', 'reference_states'} or not isinstance(spec.get('instructions'), list):
            raise ValueError('Each tenant declares qubits and a gate instruction list')
        validate_references(spec)
        for instruction in spec['instructions']:
            if not isinstance(instruction, dict) or not isinstance(instruction.get('qubits', []), list):
                raise ValueError('Invalid tenant instruction')
            if any(owners.get(q) != name for q in instruction.get('qubits', [])):
                raise ValueError('Instruction accesses a qubit outside its tenant')
        circuit = compile_gates(template, library, spec['instructions'], initial_bits=initial_bits,
                                default_measurement_basis='local_levels')
        clock = 0.
        register = registers[name] = {'qubits': list(spec['qubits']), 'keys': []}
        if 'reference_states' in spec:
            register['reference_states'] = deepcopy(spec['reference_states'])
        for op in circuit['program']['operations']:
            if op['op'] == 'measure':
                key = op['key']
                register['keys'].append(key)
                named = {**op, 'key': name + '/' + key}
                instrument = named['instrument']
                if (len(tenants) > 1 and instrument.get('model', 'ideal_projective') == 'ideal_projective'
                        and instrument.get('basis') == 'dressed_computational'):
                    raise ValueError('Multi-tenant projective readout requires local level projectors')
                duration = measurement_interval_ns(named)
                start = _clock_boundary(clock)
                clock += duration
                if duration:
                    acquisitions.append((start, _clock_boundary(clock), named))
                else:
                    events[start].append(named)
            elif op['op'] == 'virtual_z':
                if owners.get(op['qubit']) == name:
                    terminal_frames.append(op)
            elif op['op'] == 'wait':
                clock += op['duration_ns']
            else:
                schedule = op['schedule']
                end = clock + schedule['duration_ns']
                if end > clock:
                    controls.append((_clock_boundary(clock), _clock_boundary(end), schedule))
                clock = end
        durations[name] = clock
    acquisitions.sort(key=lambda item: item[0])
    instant_times = sorted(events)
    windows = {}
    last_end = 0.
    for start, end, op in acquisitions:
        if start < last_end:
            raise ValueError('Overlapping timed measurement instruments require a joint acquisition')
        following = bisect_right(instant_times, start)
        if following < len(instant_times) and instant_times[following] < end:
            raise ValueError('A peer measurement falls inside a timed acquisition')
        windows[start] = (end, op)
        last_end = end

    controls.sort(key=lambda item: item[0])
    times = sorted({0., *instant_times, *(_clock_boundary(t) for t in durations.values()),
                    *(t for start, end, _ in controls + acquisitions for t in (start, end))})
    operations, active = [], []
    cursor = i = 0
    while i < len(times):
        lo = times[i]
        operations.extend(events[lo])
        if i+1 == len(times):
            break
        window = windows.get(lo)
        hi = window[0] if window else times[i+1]
        active = [stage for stage in active if stage[1] > lo]
        while cursor < len(controls) and controls[cursor][0] < hi:
            active.append(controls[cursor])
            cursor += 1
        merged = _merged_controls(active, lo, hi) if active else None
        if window:
            measure = window[1]
            if merged:
                measure['concurrent'] = merged
            operations.append(measure)
        elif merged:
            operations.append({'op': 'evolve', 'schedule': merged})
        else:
            remaining = hi-lo
            while remaining > 0:
                span = min(100000., remaining)
                operations.append({'op': 'wait', 'duration_ns': span})
                remaining -= span
        i = bisect_right(times, hi)-1
    operations.extend(terminal_frames)
    for q, freq in zip(data, library['idle_frequencies_GHz']):
        owner = owners.get(q)
        if owner is not None and durations[owner] < times[-1]:
            angle = math.remainder(2*math.pi*freq*(times[-1]-durations[owner]), 2*math.pi)
            operations.append({'op': 'virtual_z', 'qubit': q, 'angle_rad': angle})
    request = deepcopy(template)
    request.pop('schedule', None)
    request.update(program={**gate_program_context(template), 'operations': operations or [{'op': 'wait', 'duration_ns': 0.}],
                            'tenant_registers': registers},
                   measurement=None, metrics=None, calibration=None,
                   purpose='Concurrent execution of independently compiled gate circuits')
    request['initial'] = {'kind': 'encoding', 'labels': [initial_bits]}
    # A joint run inherits no measured simultaneous-gate fidelity.
    return validate_request(request)


def tenant_measurements(registers, records, *, iq=None, probabilities=None):
    """Marginalize joint histories; sampled records and IQ retain shot ordering."""
    results = {}
    for name, spec in registers.items():
        local = [{k: row[name+'/'+k] for k in spec['keys'] if name+'/'+k in row} for row in records]
        if probabilities is None:
            counts = {key: {} for key in spec['keys']}
            for row in local:
                for key, label in row.items():
                    counts[key][label] = counts[key].get(label, 0) + 1
            results[name] = {'records': local, 'counts': counts,
                             'iq': [{k: row[name+'/'+k] for k in spec['keys'] if name+'/'+k in row}
                                    for row in iq] if iq is not None else []}
        else:
            masses = defaultdict(float)
            for record, weight in zip(local, probabilities, strict=True):
                masses[tuple(record.items())] += weight
            results[name] = {'records': [dict(row) for row in masses], 'probabilities': list(masses.values())}
    return results
