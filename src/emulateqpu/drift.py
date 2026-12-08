"""Seeded, band-limited 1/f parameter drift for chain requests."""
from __future__ import annotations

from copy import deepcopy
from math import cos, pi

import numpy as np
from scipy.optimize import brentq

from ._engine.model import _local, _real
from .io import digest


def _measurements(request):
    if request.get('measurement') is not None:
        yield request['measurement']
    for op in request.get('program', {}).get('operations', []):
        if op['op'] == 'measure':
            yield op


def _schedules(request):
    if 'schedule' in request:
        yield request['schedule']
    for op in request.get('program', {}).get('operations', []):
        schedule = op.get('schedule', op.get('concurrent'))
        if schedule is not None:
            yield schedule
    if (request.get('measurement') or {}).get('concurrent') is not None:
        yield request['measurement']['concurrent']


def _sources(request):
    cell = request['device']['cell']
    data = {q for q, role in zip(cell['mode_labels'], cell['mode_roles']) if role == 'data'}
    couplers = set(cell['mode_labels']) - data
    drive = set(cell['mode_labels']) | set(cell.get('drive_lines', {}))
    poles = {p['name'] for p in request.get('program', {}).get('readout_memory', {}).get('poles', [])}
    for op in _measurements(request):
        inst = op.get('instrument', {})
        if inst.get('model') == 'dispersive_qnd_heterodyne':
            if 'channels' in inst:
                poles.update(ch.get('name', 'r_'+ch['reads']) for ch in inst['channels'])
            else:
                poles.update('r_'+q for q in op['qubits'])
    defects = {f'{q}:{i}' for q, params in (request.get('noise') or {}).get('modes', {}).items()
               for i in range(len(params.get('two_level_defects', [])))}
    return {'qubit_frequency_GHz': data, 'coupler_flux_Phi0': couplers,
            'drive_gain_fraction': drive, 'drive_phase_rad': drive, 'readout_phase_rad': poles,
            'defect_frequency_GHz': defects}


def validate_drift(request):
    spec = request['drift']
    if not isinstance(spec, dict) or set(spec) - {
        'model', 'scope', 'seed', 'start_index', 'interval_s', 'frequency_band_Hz', 'tones', 'rms'
    }:
        raise ValueError('Unknown drift specification')
    if spec.get('model') != 'band_limited_1_over_f' or spec.get('scope') not in ('job', 'shot'):
        raise ValueError('Drift requires band_limited_1_over_f and job or shot scope')
    if spec['scope'] == 'shot' and 'shots' not in request:
        raise ValueError('Shot-scope drift requires a finite shots count')
    for k, default in [('seed', request.get('seed', 0)), ('start_index', 0)]:
        if type(spec.get(k, default)) is not int or not 0 <= spec.get(k, default) < 2**32:
            raise ValueError(f'Drift {k} must be a nonnegative 32-bit integer')
    tones = spec.get('tones', 64)
    if type(tones) is not int or not 4 <= tones <= 4096:
        raise ValueError('Drift tones must be an integer from 4 to 4096')
    dt = _real(spec.get('interval_s'), 'drift sampling interval', 1e-15)
    band = spec.get('frequency_band_Hz')
    if not isinstance(band, list) or len(band) != 2:
        raise ValueError('Drift frequency_band_Hz requires low and high cutoffs')
    low, high = (_real(f, 'drift cutoff', 1e-15) for f in band)
    if not low < high or high*dt > .5:
        raise ValueError('Drift needs increasing cutoffs at or below the sample Nyquist frequency')
    params = spec.get('rms')
    available = _sources(request)
    if not isinstance(params, dict) or not params or set(params) - set(available):
        raise ValueError('Unknown or missing drift RMS parameters')
    for kind, amplitudes in params.items():
        if not isinstance(amplitudes, dict) or not amplitudes or set(amplitudes) - available[kind]:
            raise ValueError(f'Drift {kind} must name a declared physical source')
        for value in amplitudes.values():
            _real(value, kind+' RMS', 0.)


def _perturb_cell(cell, offsets):
    for label, change in offsets.get('qubit_frequency_GHz', {}).items():
        if change == 0.:
            continue
        i = cell['mode_labels'].index(label)
        ec, ej = cell['EC_matrix_GHz'][i][i], cell['EJ_idle_GHz'][i]

        def gap(value):
            return _local(ec, value, 2, cell['ncut'])[0][1]

        target = gap(ej) + change
        try:
            cell['EJ_idle_GHz'][i] = brentq(lambda value: gap(value)-target, 1e-9, 500.)
        except ValueError as exc:
            raise ValueError(f'Drifted {label} 0-1 frequency exceeds the supported transmon range') from exc
    for label, shift in offsets.get('coupler_flux_Phi0', {}).items():
        i = cell['mode_labels'].index(label)
        old = cell['idle_flux_Phi0'][i]
        new = old + shift
        if abs(new) >= .45:
            raise ValueError('Drifted idle flux must satisfy |Phi/Phi0| < .45')
        # Hold EJmax at its physical value as the SQUID operating point wanders.
        cell['EJ_idle_GHz'][i] *= cos(pi*new)/cos(pi*old)
        cell['idle_flux_Phi0'][i] = new


def _perturb_controls(request, offsets):
    for schedule in _schedules(request):
        for pulse in schedule.get('drives', []):
            source = pulse.get('line', pulse.get('mode'))
            amplitude = 'amplitude_uV' if 'line' in pulse else 'amplitude_GHz'
            if source in offsets.get('drive_gain_fraction', {}):
                pulse[amplitude] *= 1. + offsets['drive_gain_fraction'][source]
            if source in offsets.get('drive_phase_rad', {}):
                pulse['phase_rad'] = pulse.get('phase_rad', 0.) + offsets['drive_phase_rad'][source]
    phases = offsets.get('readout_phase_rad', {})
    if not phases:
        return
    from ._engine.measurement import _cnum, qnd_defaults
    for op in _measurements(request):
        inst = op.get('instrument', {})
        if inst.get('model') == 'dispersive_qnd_heterodyne':
            if 'channels' not in inst:
                inst['channels'] = qnd_defaults(op['qubits'])['channels']
            for channel in inst['channels']:
                source = channel.get('name', 'r_'+channel['reads'])
                if source in phases:
                    amplitude = _cnum(channel.get('drive_amplitude_sqrt_photons_per_ns', .01), 'readout amplitude', .2)
                    tone = amplitude * np.exp(1j*phases[source])
                    channel['drive_amplitude_sqrt_photons_per_ns'] = [float(tone.real), float(tone.imag)]
        if inst.get('model') == 'persistent_dispersive':
            for tone in inst.get('drives', []):
                source = tone['resonator']
                if source in phases:
                    tone['phase_rad'] = tone.get('phase_rad', 0.) + phases[source]


def realize_drift(request, *, index=0):
    """Return a concrete request and its physical offsets at one acquisition index.

    Time advances by interval_s per index, beginning at start_index. A source
    has a fixed pair of Gaussian quadratures per log-frequency bin. Equal bin
    variances give equal power per octave and the declared ensemble RMS. The
    same seed regenerates the whole process at arbitrary indices.
    """
    if type(index) is not int or not 0 <= index < 2**32:
        raise ValueError('Drift index must be a nonnegative 32-bit integer')
    from .contracts import calibration_binding, validate_request
    nominal = validate_request(request)
    realized = deepcopy(nominal)
    spec = realized.pop('drift')
    sample = spec.get('start_index', 0) + index
    time_s = sample * spec['interval_s']
    seed = spec.get('seed', request.get('seed', 0))
    count = spec.get('tones', 64)
    low, high = np.log(spec['frequency_band_Hz'])
    frequencies = np.exp(low + (np.arange(count)+.5)*(high-low)/count)
    phase = (2.*pi) * ((frequencies*spec['interval_s']*sample) % 1.)
    sine, cosine = np.sin(phase), np.cos(phase)
    offsets = {}
    for kind, sources in spec['rms'].items():
        offsets[kind] = {}
        for name, rms in sources.items():
            channel_seed = int(digest([seed, kind, name])[:32], 16)
            rng = np.random.Generator(np.random.PCG64(channel_seed))
            a, b = rng.standard_normal((2, count))
            offsets[kind][name] = float(rms*(a @ cosine + b @ sine)/np.sqrt(count))
    _perturb_cell(realized['device']['cell'], offsets)
    _perturb_controls(realized, offsets)
    for label, params in (realized.get('noise') or {}).get('modes', {}).items():
        for i, defect in enumerate(params.get('two_level_defects', [])):
            defect['frequency_GHz'] += offsets.get('defect_frequency_GHz', {}).get(f'{label}:{i}', 0.)
    calibration = nominal.get('calibration')
    if calibration is not None:
        waveform = realized.get('schedule', realized.get('program'))
        if calibration['binding_sha256'] != calibration_binding(realized) or calibration['schedule_sha256'] != digest(waveform):
            realized['calibration'] = None
    realized = validate_request(realized)
    metadata = {'model': spec['model'], 'scope': spec['scope'], 'index': sample,
                'time_s': time_s, 'seed': seed, 'offsets': offsets, 'realized_request_sha256': digest(realized)}
    if calibration is not None:
        metadata['nominal_calibration'] = deepcopy(calibration)
    return realized, metadata
