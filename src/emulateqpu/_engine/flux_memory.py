"""Serializable pole state for additive, causal flux-line responses."""

from __future__ import annotations

from .model import _real, digest


def normalize_poles(line):
    if 'poles' not in line:
        return {}
    poles = line['poles']
    if not isinstance(poles, list) or not 1 <= len(poles) <= 16:
        raise ValueError('Specify 1..16 flux response poles')
    result = []
    for pole in poles:
        if not isinstance(pole, dict) or set(pole) != {'tau_ns', 'weight'}:
            raise ValueError('Each flux pole needs tau_ns and weight')
        result.append({'tau_ns': _real(pole['tau_ns'], 'pole tau', .001, 1e12),
                       'weight': _real(pole['weight'], 'pole weight')})
    if abs(sum(pole['weight'] for pole in result)-1.) > 1e-10:
        raise ValueError('Flux pole weights must sum to one at DC')
    return {'poles': result}


def inventory(cell):
    slots = {}
    for kind, name_key in (('lines', 'coupler'), ('flux_lines', 'line')):
        for name, line in sorted(cell.get(kind, {}).items()):
            targets = {name: 1.} if kind == 'lines' else line['transfer_Phi0_per_mA']
            for mode, gain in sorted(targets.items()):
                if gain:
                    for k, pole in enumerate(line.get('poles', ())):
                        slots[(name_key, name, mode, k)] = pole['tau_ns']
    return slots


def make_state(cell, values):
    binding = {key: cell.get(key, {}) for key in ('lines', 'flux_lines', 'mode_labels')}
    binding['design_sha256'] = cell.get('provenance', {}).get('design_sha256')
    return dict(response_sha256=digest(binding), values_Phi0=list(values))


def state_values(cell, slots, state):
    if state is None:
        return [0.]*len(slots)
    if (not slots or not isinstance(state, dict) or set(state) != {'response_sha256', 'values_Phi0'}
            or state['response_sha256'] != make_state(cell, ())['response_sha256']
            or not isinstance(state['values_Phi0'], list) or len(state['values_Phi0']) != len(slots)):
        raise ValueError('Flux line state must match the declared pole inventory and line response')
    return [_real(value, 'initial flux pole state') for value in state['values_Phi0']]


def advance_lines(model, branches, select, duration):
    """Resolve branch-dependent controls and propagate their classical line states."""
    from .evolve import final_flux_line_state, validate_schedule_v2

    schedules = {}
    for branch in branches:
        raw = select(branch)
        schedule = dict(raw) if raw is not None else {'duration_ns': duration}
        if branch.flux_line_state is not None:
            if 'flux_line_state' in schedule:
                raise ValueError('Supply initial flux_line_state once at the program boundary')
            if any(branch.flux_line_state['values_Phi0']) or schedule.get('pulse_window'):
                schedule['flux_line_state'] = branch.flux_line_state
        schedule = validate_schedule_v2(model, schedule)
        branch.flux_line_state = final_flux_line_state(model, schedule)
        schedules[tuple(sorted(branch.record.items()))] = schedule
    return lambda branch: schedules[tuple(sorted(branch.record.items()))]
