"""Pulse library and propagation of arbitrary state vectors (0.1.0.dev4).

This module propagates arbitrary retained-basis inputs with schedule v2.

- schedule v2 (`emulateqpu.chain.schedule.v2`):
  - several flux pulses per coupler; the line model is linear, so the delivered flux is
    idle + the sum of each pulse's line response. Shapes:
    - `raised_cosine`: the existing command and line response (propagate.delivered_flux);
    - `sampled`: piecewise-linear command samples through the selected line response, solved
      analytically per segment and pole.
  - microwave envelopes: square, cosine, flattop (as before), plus gaussian, drag and sampled.
- propagate_states(model, schedule, V): evolves any D x r block of state vectors.

Drive convention, unchanged for the old envelopes:
  coefficient(t) = a [I(t) cos(2 pi f (t + t0) + phi) + Q(t) sin(2 pi f (t + t0) + phi)],
which multiplies the mode's charge operator n. Here t0 = carrier_time_offset_ns, the absolute program clock at
the segment start; with t0 = 0 the result is identical to propagate.py. In the RWA picture this is
H_rf = (a n01 / 2) [I X + Q Y] at phi = 0. So Q is the in-frame Y quadrature.

DRAG: I is the lifted Gaussian, and Q = drag_coefficient_ns * dI/dt. The first-order transmon value is about
-1/(2 pi alpha_GHz); it is a user input and is never chosen automatically.

The default lab-frame solver removes a scalar Rayleigh energy from each column
and restores its phase. The optional single-carrier rotating-wave solver retains
co-rotating transitions in the exact idle eigensystem. Both return laboratory
states in the retained product basis. Physical lines use the declared transfer
at the carrier and analytic one- or multi-pole flux responses.
"""
from __future__ import annotations

from copy import deepcopy
import logging
import time

import numpy as np
from scipy.constants import elementary_charge, h
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix

from ..line_response import drive_coefficients
from .model import _real, digest
from .propagate import delivered_flux, _real_spmm, _eye

SCHEDULE_SCHEMA = 'emulateqpu.chain.schedule.v2'
ENVELOPES = ('square', 'cosine', 'flattop', 'gaussian', 'drag', 'sampled')
FLUX_SHAPES = ('raised_cosine', 'sampled')
MAX_SAMPLES = 20000
CARRIER_STEPS_PER_CYCLE = 16
MIN_IDLE_EDGE_NS = 5.
LOW_ENERGY_IDLE_RANK = 128  # per parity block
IDLE_KRYLOV_RANKS = (24, 48, 96, 128, 192)
IDLE_KRYLOV_TAIL_BUDGET_FACTOR = 4096.
MAX_IDLE_KRYLOV_SEGMENTS = 32
VOLTAGE_TO_GHZ_PER_UV = 2 * elementary_charge / h * 1e-15
LOGGER = logging.getLogger(__name__)


def _samples(x, name, lo=-1., hi=1.):
    a = np.asarray(x, float)
    if a.ndim != 1 or not 2 <= len(a) <= MAX_SAMPLES or not np.isfinite(a).all() or np.any(a < lo) or np.any(a > hi):
        raise ValueError(name+f' must be 2..{MAX_SAMPLES} finite samples in [{lo}, {hi}]')
    return a.tolist()


def validate_schedule_v2(model, schedule):
    if not isinstance(schedule, dict): raise ValueError('Schedule object required')
    s = deepcopy(schedule)
    allowed = {'schema', 'duration_ns', 'flux', 'drives', 'output_phases_rad', 'target', 'purpose', 'pulse_window'}
    allowed.update(('frame', 'cache_propagator', 'flux_line_state'))
    if set(s)-allowed: raise ValueError('Unknown schedule fields: '+str(sorted(set(s)-allowed)))
    s['schema'] = SCHEDULE_SCHEMA
    labels = model.cell['mode_labels']
    limit = 20000. if s.get('flux') or s.get('drives') else 100000.
    s['duration_ns'] = _real(s['duration_ns'], 'duration', 0., limit)
    T = s['duration_ns']
    windowed = s.get('pulse_window', False)
    if type(windowed) is not bool:
        raise ValueError('pulse_window must be boolean')
    earliest = -20000. if windowed else 0.
    flux = s.setdefault('flux', [])
    if not isinstance(flux, list) or len(flux) > 64: raise ValueError('flux must be a list of at most 64 coupler pulses')
    for f in flux:
        if not isinstance(f, dict): raise ValueError('Invalid flux pulse')
        f.setdefault('shape', 'raised_cosine')
        if f['shape'] not in FLUX_SHAPES: raise ValueError('Flux shape must be raised_cosine or sampled')
        physical = 'line' in f
        target, unit = ('line', 'mA') if physical else ('coupler', 'Phi0')
        amplitude, values = f'amplitude_{unit}', f'samples_{unit}'
        keys = {target, 'shape', 'start_ns'} | ({amplitude, 'duration_ns'} if f['shape'] == 'raised_cosine' else {'dt_ns', values})
        if set(f)-keys: raise ValueError('Unknown flux-pulse fields: '+str(sorted(set(f)-keys)))
        if physical:
            lines = model.cell.get('flux_lines', {})
            if f.get('line') not in lines: raise ValueError('Flux pulse needs a bound physical current line')
            line = lines[f['line']]
            limit = 100.
        else:
            if f.get('coupler') not in labels or labels.index(f['coupler']) not in model.coupler_modes:
                raise ValueError('Flux pulse needs a coupler label')
            line = model.cell['lines'][f['coupler']]
            limit = .47
        f['start_ns'] = _real(f.get('start_ns', 0.), 'flux start', earliest, T)
        if f['shape'] == 'raised_cosine':
            f[amplitude] = _real(f[amplitude], 'flux command amplitude', -limit, limit)
            f['duration_ns'] = _real(f.get('duration_ns', T-f['start_ns']), 'flux duration', .01, 20000.)
            if f['duration_ns'] <= line['tau_ns']*line['settling_time_constants']: raise ValueError('Flux pulse shorter than its settling time')
            window = f['duration_ns']
        else:
            f['dt_ns'] = _real(f['dt_ns'], 'flux sample spacing', .01, 100.)
            f[values] = _samples(f[values], 'flux command samples', -limit, limit)
            if abs(f[values][0]) > 1e-12 or abs(f[values][-1]) > 1e-12:
                raise ValueError('Sampled flux commands must start and end at zero excursion')
            window = (len(f[values])-1)*f['dt_ns']+line['tau_ns']*line['settling_time_constants']
        if not windowed and f['start_ns']+window > T+1e-9: raise ValueError('Flux pulse with its settling time must fit inside the schedule')
    if flux or 'flux_line_state' in s:
        prep = _prepare_flux(model, s)
        grid = _flux_validation_grid(s, prep)
        for i in {row[0] for row in prep}:
            phi = _delivered_array(model, prep, i, grid)
            if np.max(np.abs(phi)) >= .47:
                raise ValueError('Delivered flux leaves |Phi/Phi0| < .47 on '+labels[i])
    drives = s.setdefault('drives', [])
    if not isinstance(drives, list) or len(drives) > 256: raise ValueError('At most 256 microwave pulses')
    for d in drives:
        if not isinstance(d, dict): raise ValueError('Invalid microwave pulse')
        d.setdefault('envelope', 'cosine')
        if d['envelope'] not in ENVELOPES: raise ValueError('Envelope must be one of '+', '.join(ENVELOPES))
        extra = {'flattop': {'ramp_ns'}, 'gaussian': {'sigma_ns'}, 'drag': {'sigma_ns', 'drag_coefficient_ns'},
                 'sampled': {'samples_I', 'samples_Q'}}.get(d['envelope'], set())
        physical = 'line' in d
        target, amplitude = ('line', 'amplitude_uV') if physical else ('mode', 'amplitude_GHz')
        keys = {target, amplitude, 'start_ns', 'duration_ns', 'frequency_GHz', 'phase_rad', 'envelope'} | extra
        if physical: keys.add('phase_reference')
        if set(d)-keys: raise ValueError('Unknown microwave fields: '+str(sorted(set(d)-keys)))
        if physical:
            lines = model.cell.get('drive_lines', {})
            if d['line'] not in lines: raise ValueError('Drive needs a bound physical voltage line')
            reference = d.get('phase_reference')
            if reference is not None and (reference not in labels or labels.index(reference) not in model.data_modes):
                raise ValueError('Drive phase reference must name a data mode')
        elif d.get('mode') not in labels:
            raise ValueError('Drive mode must be a mode label')
        d['start_ns'] = _real(d.get('start_ns', 0.), 'drive start', earliest, T)
        d['duration_ns'] = _real(d.get('duration_ns', T-d['start_ns']), 'drive duration', .01, 20000.)
        if not windowed and d['start_ns']+d['duration_ns'] > T+1e-9: raise ValueError('Microwave exceeds schedule')
        d['frequency_GHz'] = _real(d['frequency_GHz'], 'carrier', 0., 20.)
        limit = .5
        if physical:
            max_coefficient = max(abs(drive_coefficients(model.cell, d['line'], d['frequency_GHz'])))
            limit = min(1e6, .5 / (VOLTAGE_TO_GHZ_PER_UV * max_coefficient)) if max_coefficient else 1e6
        d[amplitude] = _real(d[amplitude], 'drive amplitude', -limit, limit)
        d['phase_rad'] = _real(d.get('phase_rad', 0.), 'carrier phase')
        if d['envelope'] == 'flattop':
            d['ramp_ns'] = _real(d.get('ramp_ns', 20.), 'ramp', .01, 1000.)
            if 2*d['ramp_ns'] > d['duration_ns']: raise ValueError('Flat-top ramps exceed pulse duration')
        if d['envelope'] in ('gaussian', 'drag'):
            d['sigma_ns'] = _real(d.get('sigma_ns', d['duration_ns']/4), 'gaussian sigma', .01, 10000.)
        if d['envelope'] == 'drag':
            d['drag_coefficient_ns'] = _real(d['drag_coefficient_ns'], 'DRAG coefficient', -100., 100.)
        if d['envelope'] == 'sampled':
            d['samples_I'] = _samples(d['samples_I'], 'I samples')
            d['samples_Q'] = _samples(d.get('samples_Q', [0.]*len(d['samples_I'])), 'Q samples')
            if len(d['samples_Q']) != len(d['samples_I']): raise ValueError('I and Q need the same number of samples')
    frame = s.get('frame', 'lab')
    if frame not in ('lab', 'rotating_wave'):
        raise ValueError('Microwave frame must be lab or rotating_wave')
    if type(s.get('cache_propagator', False)) is not bool:
        raise ValueError('cache_propagator must be boolean')
    if frame == 'rotating_wave':
        frequencies = {d['frequency_GHz'] for d in drives}
        if flux or s.get('flux_line_state') or len(frequencies) != 1 or 0. in frequencies:
            raise ValueError('Rotating-wave propagation requires one positive carrier and static flux')
    elif s.get('cache_propagator'):
        raise ValueError('Spectral propagator caching requires the rotating_wave frame')
    nd = len(model.data_modes)
    phases = s.setdefault('output_phases_rad', [0.]*nd)
    if not isinstance(phases, list) or len(phases) != nd: raise ValueError('One output phase per data qubit')
    s['output_phases_rad'] = [_real(p, 'output phase') for p in phases]
    return s


def _ramp_response(initial, source, slope, h, tau):
    """Causal low-pass response to a linear command, stable for long poles."""
    if not tau:
        return source+slope*h
    x = np.asarray(h)/tau
    rising = -np.expm1(-x)
    ramp = np.where(x < 1e-3, x*(.5+x*(-1/6+x*(1/24-x/120))), 1.-rising/np.where(x, x, 1.))
    return initial*np.exp(-x) + source*rising + slope*h*ramp


def _line_nodes(u, dt, tau, gain):
    """Exact first-order line state at each piecewise-linear command node."""
    u = np.asarray(u, float); x = np.zeros(len(u))
    decay = np.exp(-dt/tau) if tau else 0.
    source = _ramp_response(0., 1., 0., dt, tau)
    ramp = _ramp_response(0., 0., 1./dt, dt, tau)
    for k in range(len(u)-1):
        x[k+1] = decay*x[k]+gain*(source*u[k]+ramp*(u[k+1]-u[k]))
    return x


def _sampled_eval(u, x, dt, tau, gain, t):
    """Vectorized filtered piecewise-linear samples and the subsequent free decay."""
    u = np.asarray(u, float); t = np.atleast_1d(np.asarray(t, float)); n = len(u)-1
    out = np.zeros_like(t)
    inside = (t > 0) & (t < n*dt)
    if inside.any():
        k = np.minimum((t[inside]//dt).astype(int), n-1)
        out[inside] = _ramp_response(x[k], gain*u[k], gain*(u[k+1]-u[k])/dt, t[inside]-k*dt, tau)
    after = t >= n*dt
    if after.any(): out[after] = 0. if tau == 0 else x[-1]*np.exp(-(t[after]-n*dt)/tau)
    return out


def _prepare_flux(model, s):
    """Convert each physical current to signed flux commands in every coupled mode."""
    labels = model.cell['mode_labels']; prep = []
    from .flux_memory import inventory, state_values
    slots = inventory(model.cell)
    positions = {key: j for j, key in enumerate(slots)}
    initial = state_values(model.cell, slots, s.get('flux_line_state'))
    for slot, (key, tau) in enumerate(slots.items()):
        if initial[slot]:
            prep.append((labels.index(key[2]), {'shape': 'decay', 'start_ns': 0., 'value_Phi0': initial[slot]},
                         {'tau_ns': tau, 'pole_slot': slot}, None))
    for f in s['flux']:
        if 'line' in f:
            line = model.cell['flux_lines'][f['line']]
            targets = line['transfer_Phi0_per_mA']
            line = {**line, 'gain': 1.}
        else:
            line = model.cell['lines'][f['coupler']]
            targets = {f['coupler']: 1.}
        for coupler, scale in targets.items():
            if scale == 0:
                continue
            pulse = f
            if 'line' in f:
                pulse = dict(f)
                if f['shape'] == 'sampled':
                    pulse['samples_Phi0'] = [scale*v for v in f['samples_mA']]
                else:
                    pulse['amplitude_Phi0'] = scale*f['amplitude_mA']
            recipes = [line]
            if 'poles' in line:
                source = 'line' if 'line' in f else 'coupler'
                recipes = [{**line, 'tau_ns': pole['tau_ns'], 'gain': line['gain']*pole['weight'],
                            'pole_slot': positions[(source, f[source], coupler, k)],
                            'command_tail_ns': line['tau_ns']*line['settling_time_constants']}
                           for k, pole in enumerate(line['poles'])]
            mode = labels.index(coupler)
            for recipe in recipes:
                nodes = (_line_nodes(pulse['samples_Phi0'], pulse['dt_ns'], recipe['tau_ns'], recipe['gain'])
                         if pulse['shape'] == 'sampled' else None)
                prep.append((mode, pulse, recipe, nodes))
                if pulse['start_ns'] < 0. and 'pole_slot' in recipe and 'flux_line_state' in s:
                    # A windowed command already contributed its first part to
                    # the incoming state. Subtract that homogeneous solution.
                    past = _scalar_flux_response(pulse, recipe, nodes)(0.)
                    prep.append((mode, {'shape': 'decay', 'value_Phi0': -past, 'start_ns': 0.}, recipe, None))
    return prep


def final_flux_line_state(model, schedule):
    from .flux_memory import inventory, make_state
    slots = inventory(model.cell)
    if not slots:
        return None
    values = [0.]*len(slots)
    for _, pulse, line, nodes in _prepare_flux(model, schedule):
        if 'pole_slot' in line:
            values[line['pole_slot']] += _scalar_flux_response(pulse, line, nodes)(schedule['duration_ns'])
    return make_state(model.cell, values)


def _flux_validation_grid(schedule, prep):
    duration = schedule['duration_ns']
    segments = [np.linspace(0., duration, 20001), integration_boundaries(schedule)]
    for _, pulse, line, _ in prep:
        start = pulse['start_ns']
        if pulse['shape'] == 'decay':
            end = 0.
        elif pulse['shape'] == 'sampled':
            end = (len(pulse['samples_Phi0'])-1)*pulse['dt_ns']
            segments.append(start+pulse['dt_ns']*np.arange(0, len(pulse['samples_Phi0'])-.5, .25))
        else:
            end = pulse['duration_ns']
            segments.append(start+np.linspace(0., end, 257))
        if line['tau_ns']:
            segments.append(start+end+line['tau_ns']*np.linspace(0., 10., 81))
    grid = np.unique(np.concatenate(segments))
    return grid[(grid >= 0.) & (grid <= duration)]

def _delivered_array(model, prep, i, t):
    t = np.atleast_1d(np.asarray(t, float)); phi = np.full_like(t, model.cell['idle_flux_Phi0'][i])
    for j, f, line, nodes in prep:
        if j != i: continue
        u = t-f['start_ns']; on = u >= 0
        if not on.any(): continue
        if f['shape'] == 'decay':
            phi[on] += f['value_Phi0']*np.exp(-u[on]/line['tau_ns'])
        elif nodes is None:
            phi[on] += delivered_flux(u[on], f['amplitude_Phi0'], f['duration_ns'], idle=0., tau_ns=line['tau_ns'], gain=line['gain'],
                                      settling=line['settling_time_constants'], rise_fraction=line['rise_fraction'],
                                      command_tail_ns=line.get('command_tail_ns'))
        else:
            phi[on] += _sampled_eval(f['samples_Phi0'], nodes, f['dt_ns'], line['tau_ns'], line['gain'], u[on])
    return phi


def envelope_IQ(d, t):
    """(I, Q) of one validated microwave pulse at local schedule time t."""
    u = t-d['start_ns']; T = d['duration_ns']
    if u < 0 or u > T: return 0., 0.
    e = d['envelope']
    if e == 'square': return 1., 0.
    if e == 'cosine': return float(np.sin(np.pi*u/T)**2), 0.
    if e == 'flattop':
        r = d['ramp_ns']
        if u < r: return float(np.sin(.5*np.pi*u/r)**2), 0.
        if u > T-r: return float(np.sin(.5*np.pi*(T-u)/r)**2), 0.
        return 1., 0.
    if e in ('gaussian', 'drag'):
        c = T/2; sg = d['sigma_ns']; e0 = np.exp(-c*c/(2*sg*sg)); g = np.exp(-(u-c)**2/(2*sg*sg))
        I = (g-e0)/(1-e0)
        if e == 'gaussian': return float(I), 0.
        return float(I), float(d['drag_coefficient_ns']*(-(u-c)/(sg*sg))*g/(1-e0))
    n = len(d['samples_I'])-1; x = u/T*n; k = min(int(x), n-1); w = x-k
    return (float((1-w)*d['samples_I'][k]+w*d['samples_I'][k+1]), float((1-w)*d['samples_Q'][k]+w*d['samples_Q'][k+1]))


def controls_at_time_v2(model, s, t, t0=0., prep=None):
    prep = _prepare_flux(model, s) if prep is None else prep
    phi = {i: float(_delivered_array(model, prep, i, t)[0]) for i in model.coupler_modes}
    return phi, _microwave_at_time(model, s, t, t0)


def _microwave_at_time(model, s, t, t0):
    labels = model.cell['mode_labels']; mw = {}
    for d in s['drives']:
        I, Q = envelope_IQ(d, t)
        if not (I or Q):
            continue
        arg = 2*np.pi*d['frequency_GHz']*(t+t0)+d['phase_rad']
        envelope = I*np.cos(arg)+Q*np.sin(arg)
        if 'line' in d:
            voltage = d['amplitude_uV']*VOLTAGE_TO_GHZ_PER_UV*(I-1j*Q)*np.exp(1j*arg)
            for i, coefficient in enumerate(drive_coefficients(model.cell, d['line'], d['frequency_GHz'])):
                if coefficient:
                    mw[i] = mw.get(i, 0.)+float((coefficient*voltage).real)
        else:
            i = labels.index(d['mode'])
            mw[i] = mw.get(i, 0.)+d['amplitude_GHz']*envelope
    return mw


def _compile_microwaves(model, drives):
    """Combine each physical line's mode couplings before repeated sparse actions."""
    operators = {}
    pulses = []
    labels = model.cell['mode_labels']
    for drive in drives:
        if 'line' in drive:
            line = drive['line']
            frequency = drive['frequency_GHz']
            transfer = drive_coefficients(model.cell, line, frequency)
            amplitude = drive['amplitude_uV']*VOLTAGE_TO_GHZ_PER_UV
            for part, factors in enumerate((transfer.real, transfer.imag)):
                if not amplitude or not np.any(factors):
                    continue
                key = (line, frequency, part) if isinstance(model.cell['drive_lines'][line], dict) else line
                if key not in operators:
                    operators[key] = sum((factor*model.charge_ops[i] for i, factor in enumerate(factors) if factor),
                                         start=csr_matrix(model.H.shape)).tocsr()
                phased = {**drive, 'phase_rad': drive['phase_rad']+np.pi/2} if part else drive
                pulses.append((key, phased, amplitude, 2*np.pi*frequency))
            continue
        else:
            key = labels.index(drive['mode'])
            operators[key] = model.charge_ops[key]
            amplitude = drive['amplitude_GHz']
        if amplitude != 0. and operators[key].nnz:
            pulses.append((key, drive, amplitude, 2*np.pi*drive['frequency_GHz']))
    return tuple(pulses), operators


def _microwave_coefficients(pulses, t, t0):
    from math import cos, sin

    weights = {}
    for key, d, amplitude, carrier in pulses:
        in_phase, quadrature = envelope_IQ(d, t)
        if in_phase or quadrature:
            phase = carrier*(t+t0)+d['phase_rad']
            weights[key] = weights.get(key, 0.)+amplitude*(in_phase*cos(phase)+quadrature*sin(phase))
    return weights


def _sampled_knot_indices(*channels):
    """Indices where at least one uniformly sampled channel changes slope."""
    differences = np.diff(np.asarray(channels, dtype=float), axis=1)
    return 1 + np.flatnonzero(np.any(differences[:, 1:] != differences[:, :-1], axis=0))


def integration_boundaries(schedule):
    """Return pulse edges and the corners of sampled controls in schedule time.

    These declared boundaries are used by the integrator and its work estimate.
    The integrator also restarts at the resolved first-order line edges.
    A step crossing several corners could miss the entire nonzero part of
    a narrow waveform. Flat padding and equal adjacent slopes need no restart.
    """
    duration = float(schedule['duration_ns'])
    boundaries = [[0., duration]]
    for drive in schedule.get('drives', []):
        start = float(drive.get('start_ns', 0.))
        length = float(drive.get('duration_ns', duration-start))
        end = start+length
        boundaries.append([start, end])
        if drive.get('envelope') == 'flattop':
            ramp = float(drive.get('ramp_ns', 20.))
            boundaries.append([start+ramp, end-ramp])
        if drive.get('envelope') == 'sampled':
            in_phase = drive['samples_I']
            channels = (in_phase, drive['samples_Q']) if 'samples_Q' in drive else (in_phase,)
            knots = _sampled_knot_indices(*channels)
            boundaries.append(start+length*(knots/(len(in_phase)-1)))
    for pulse in schedule.get('flux', []):
        start = float(pulse.get('start_ns', 0.))
        boundaries.append([start])
        if pulse.get('shape') != 'sampled':
            boundaries.append([start+float(pulse.get('duration_ns', duration-start))])
        else:
            values = pulse['samples_mA'] if 'line' in pulse else pulse['samples_Phi0']
            spacing = float(pulse['dt_ns'])
            knots = _sampled_knot_indices(values)
            boundaries.append(start+spacing*np.r_[knots, len(values)-1])
    edges = np.concatenate(boundaries)
    return np.unique(edges[(edges >= 0.) & (edges <= duration)])


def _scalar_flux_response(pulse, line, nodes):
    """Compile an exact first-order response for evaluation at scalar solver times."""
    from math import cos, exp, expm1, pi, sin

    start = pulse['start_ns']
    tau = line['tau_ns']
    if pulse['shape'] == 'decay':
        return lambda t: pulse['value_Phi0']*exp(-t/tau)
    gain = line['gain']
    if nodes is not None:
        values = pulse['samples_Phi0']
        dt = pulse['dt_ns']
        count = len(values)-1
        ends = count*dt
        slopes = np.diff(values)*(gain/dt)
        sources = gain*np.asarray(values[:-1])

        def sampled(t):
            t -= start
            if t <= 0.:
                return 0.
            if t >= ends:
                return nodes[-1]*exp(-(t-ends)/tau) if tau else 0.
            k = min(int(t/dt), count-1)
            h = t-k*dt
            if not tau:
                return sources[k]+slopes[k]*h
            ratio = h/tau
            rising = -expm1(-ratio)
            ramp = (ratio*(.5+ratio*(-1/6+ratio*(1/24-ratio/120))) if ratio < 1e-3 else
                    1.-rising/ratio)
            return nodes[k]*exp(-ratio)+sources[k]*rising+slopes[k]*h*ramp

        return sampled

    amplitude = pulse['amplitude_Phi0']
    duration = pulse['duration_ns']-line.get('command_tail_ns', tau*line['settling_time_constants'])
    rise = duration*line['rise_fraction']
    fall = duration-rise
    frequency = pi/rise
    if not tau:
        def undistorted(t):
            t -= start
            if t <= 0. or t >= duration:
                return 0.
            if t < rise:
                return .5*gain*amplitude*(1.-cos(frequency*t))
            if t > fall:
                return .5*gain*amplitude*(1.+cos(frequency*(t-fall)))
            return gain*amplitude

        return undistorted

    a = frequency*tau
    half = .5*gain*amplitude
    harmonic = half/(1.+a*a)

    def edge(t, initial, coefficient):
        decay = exp(-t/tau)
        return initial*decay-half*expm1(-t/tau)+coefficient*(cos(frequency*t)+a*sin(frequency*t)-decay)

    at_rise = edge(rise, 0., -harmonic)
    at_fall = at_rise*exp(-(fall-rise)/tau)-2.*half*expm1(-(fall-rise)/tau)
    at_end = edge(rise, at_fall, harmonic)

    def filtered(t):
        t -= start
        if t <= 0.:
            return 0.
        if t < rise:
            return edge(t, 0., -harmonic)
        if t < fall:
            return at_rise*exp(-(t-rise)/tau)-2.*half*expm1(-(t-rise)/tau)
        if t < duration:
            return edge(t-fall, at_fall, harmonic)
        return at_end*exp(-(t-duration)/tau)

    return filtered


def _compiled_flux(model, entries):
    """Group scalar responses by affected coupler, with idle flux as a baseline."""
    by_mode = {}
    for mode, pulse, line, nodes in entries:
        by_mode.setdefault(mode, []).append(_scalar_flux_response(pulse, line, nodes))
    idle = model.cell['idle_flux_Phi0']
    return {mode: (idle[mode], tuple(group)) for mode, group in by_mode.items()}


def _flux_line_edges(prepared):
    edges = []
    for _, pulse, line, nodes in prepared:
        if nodes is None and pulse['shape'] != 'decay':
            command = pulse['duration_ns']-line.get('command_tail_ns', line['tau_ns']*line['settling_time_constants'])
            rise = command*line['rise_fraction']
            start = pulse['start_ns']
            edges.extend((start+rise, start+command-rise, start+command))
    return edges


def _idle_spectral_blocks(model):
    """Share the exact idle parity eigensystems across program stages."""
    from scipy.linalg import eigh

    blocks = getattr(model, '_idle_spectral_blocks', None)
    if blocks is None:
        blocks = []
        for parity in (0, 1):
            rows = np.flatnonzero(model.basis.parity == parity)
            if rows.size:
                energies, vectors = eigh(model.H[rows][:, rows].toarray(), driver='evd')
                blocks.append((rows, energies, vectors))
        model._idle_spectral_blocks = blocks
    return blocks


def _idle_states(model, V, times, states):
    """Exact retained-space idle evolution on arbitrary columns."""
    blocks = _idle_spectral_blocks(model)
    states[0] = V
    for rows, energies, vectors in blocks:
        local = V[rows]
        if not np.any(local):
            states[1:, rows] = 0.
            continue
        weights = _real_spmm(vectors.T, local)
        for i, t in enumerate(times[1:], start=1):
            states[i, rows] = _real_spmm(vectors, np.exp(-2j*np.pi*t*energies)[:, None]*weights)


def _low_energy_blocks(model):
    """Cache a sparse Rayleigh-Ritz basis for each parity of the idle Hamiltonian."""
    from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigsh

    blocks = getattr(model, '_low_energy_idle_blocks', None)
    if blocks is not None:
        return blocks
    blocks = []
    for parity in (0, 1):
        rows = np.flatnonzero(model.basis.parity == parity)
        rank = min(LOW_ENERGY_IDLE_RANK, len(rows)-2)
        if rank < 1:
            continue
        block = model.H[rows][:, rows]
        seed = np.random.default_rng(parity).standard_normal(len(rows))
        try:
            energies, vectors = eigsh(block, k=rank, which='SA', tol=2e-15, v0=seed)
        except ArpackNoConvergence as error:
            energies, vectors = error.eigenvalues, error.eigenvectors
        except ArpackError:
            continue
        if len(energies):
            residuals = np.linalg.norm(block@vectors-vectors*energies, axis=0)
            blocks.append((rows, energies, vectors, residuals))
    model._low_energy_idle_blocks = blocks
    return blocks


def _krylov_projection(H, basis, initial, durations, budget_rate):
    """Find the longest proposed duration that fits the full-space error budget."""
    from scipy.linalg import eigh
    from scipy.linalg.blas import zgemm, zgemv

    reduced = zgemm(1., basis, H@basis, trans_a=2)
    energies, rotation = eigh((reduced+reduced.conj().T)*.5)
    modes = zgemm(1., basis, rotation)
    coefficients = zgemv(1., modes, initial, trans=2)
    residual = np.empty_like(modes, order='F')
    for i, energy in enumerate(energies):
        vector = modes[:, i]
        residual[:, i] = H@vector-vector*energy
    gram = zgemm(1., residual, residual, trans_a=2)
    weights = gram*coefficients.conj()[:, None]*coefficients[None, :]
    differences = energies[:, None]-energies[None, :]
    defect_amplitude = abs(coefficients)@np.sqrt(np.maximum(0., gram.diagonal().real))
    roundoff = 32*np.finfo(float).eps*(len(initial)+len(energies))*defect_amplitude**2
    initial_error = np.linalg.norm(initial-modes@coefficients)
    for step, duration in enumerate(durations):
        # The exact mean squared defect yields a uniform Duhamel bound
        # over this segment after Cauchy-Schwarz integration.
        delta = duration*differences
        kernel = np.exp(1j*np.pi*delta)*np.sinc(delta)
        mean_square = max(0., (weights*kernel).sum().real+roundoff)
        error = initial_error+2*np.pi*duration*np.sqrt(mean_square)
        if error <= budget_rate*duration:
            return step, (modes, energies, coefficients)
    return None


def _krylov_idle_segment(H, initial, durations, budget_rate):
    """Build a Krylov space, shrinking the segment only if its largest rank fails."""
    from scipy.linalg.blas import zgemv

    amplitude = np.linalg.norm(initial)
    rank = min(len(initial), IDLE_KRYLOV_RANKS[-1])
    checkpoints = {*IDLE_KRYLOV_RANKS, rank}
    basis = np.empty((len(initial), rank), complex, order='F')
    basis[:, 0] = initial/amplitude
    for size in range(1, rank+1):
        subset = basis[:, :size]
        if size == rank:
            return _krylov_projection(H, subset, initial, durations, budget_rate)
        if size in checkpoints:
            action = _krylov_projection(H, subset, initial, durations[:1], budget_rate)
            if action is not None:
                return action
        direction = H@basis[:, size-1]
        scale = np.linalg.norm(direction)
        for _ in range(2):
            weights = zgemv(1., subset, direction, trans=2)
            direction = zgemv(-1., subset, weights, beta=1., y=direction, overwrite_y=1)
        remainder = np.linalg.norm(direction)
        if remainder <= 4*np.finfo(float).eps*scale:
            return _krylov_projection(H, subset, initial, durations, budget_rate)
        basis[:, size] = direction/remainder


def _krylov_idle_tail(H, initial, times, budget, states, rows):
    """Write a small residual's samples, sharing its budget across unitary restarts."""
    if np.linalg.norm(initial) <= budget:
        return 0
    grid = np.linspace(0., times[-1], MAX_IDLE_KRYLOV_SEGMENTS+1)
    budget_rate = budget/times[-1]
    offset = 0
    width = MAX_IDLE_KRYLOV_SEGMENTS
    next_sample = 1
    for count in range(1, MAX_IDLE_KRYLOV_SEGMENTS+1):
        widths = [min(width, MAX_IDLE_KRYLOV_SEGMENTS-offset)]
        while widths[-1] > 1:
            widths.append(widths[-1]//2)
        start = grid[offset]
        durations = [grid[offset+w]-start for w in widths]
        result = _krylov_idle_segment(H, initial, durations, budget_rate)
        if result is None:
            return None
        step, (modes, energies, coefficients) = result
        width = widths[step]
        offset += width
        end = grid[offset]
        stop_sample = np.searchsorted(times, end, side='right')
        for i in range(next_sample, stop_sample):
            states[i, rows] = modes@(np.exp(-2j*np.pi*(times[i]-start)*energies)*coefficients)
        if offset == MAX_IDLE_KRYLOV_SEGMENTS:
            return count
        initial = modes@(np.exp(-2j*np.pi*durations[step]*energies)*coefficients)
        next_sample = stop_sample


def _refine_idle_dressed_modes(model, dressed, initial, duration, budget):
    """Improve occupied dressed eigenpairs when their defects consume the idle budget."""
    from .model import _davidson_state

    modes, energies, residuals = dressed
    contributions = 2*np.pi*duration*residuals[:, None]*abs(modes.conj().T@initial)
    limited = contributions.sum(axis=0) > .5*budget
    if not np.any(limited):
        return dressed
    refine = np.flatnonzero(np.any(contributions[:, limited] > .5*budget[limited]/len(energies), axis=1))
    cache = getattr(model, '_idle_refined_dressed_modes', None)
    if cache is None:
        cache = model._idle_refined_dressed_modes = {}
    diagonal = model.H.diagonal()
    modes, energies, residuals = modes.copy(), energies.copy(), residuals.copy()
    for index in refine:
        if index not in cache:
            try:
                energy, vector, _ = _davidson_state(model.H, diagonal, int(model.comp_rows[index]),
                                                    tol=5e-15, max_iter=64)
            except (RuntimeError, np.linalg.LinAlgError):
                cache[index] = None
                continue
            residual = np.linalg.norm(model.H@vector-energy*vector)
            match = abs(modes[:, index].conj()@vector) > 1.-1e-8
            cache[index] = (energy, vector, residual) if residual < residuals[index] and match else None
        candidate = cache[index]
        if candidate is not None:
            energies[index], modes[:, index], residuals[index] = candidate
    return modes, energies, residuals


def _propagate_low_energy_columns(model, V, times, states, pending, budget, dressed):
    """Propagate only columns that pass a finite-time full-space error bound."""
    tail = V[:, pending].copy()
    error = np.zeros(len(pending))
    if dressed is not None:
        # Preserve the high-energy dressed labels even when a perturbation
        # lies in the separate low-energy sector. Bound both expansions.
        modes, energies, dressed_residuals = dressed
        dressed_weights = modes.conj().T@tail
        tail -= modes@dressed_weights
        error += dressed_residuals@abs(dressed_weights)
    pieces = []
    for rows, low_energies, vectors, residuals in _low_energy_blocks(model):
        weights = _real_spmm(vectors.T, tail[rows])
        tail[rows] -= _real_spmm(vectors, weights)
        error += residuals@abs(weights)
        pieces.append((rows, low_energies, vectors, weights))
    # The full evolution is unitary. Split the error budget between the
    # spectral defects and the unrepresented initial state.
    remainder_budget = budget[pending]-2*np.pi*times[-1]*error
    tail_norm = np.linalg.norm(tail, axis=0)
    within = tail_norm <= remainder_budget
    can_correct = (~within) & (remainder_budget > 0.) & (tail_norm <= IDLE_KRYLOV_TAIL_BUDGET_FACTOR*remainder_budget)
    corrections = np.zeros(len(pending), int)
    if np.any(can_correct):
        operators = []
        for parity in (0, 1):
            rows = np.flatnonzero(model.basis.parity == parity)
            if len(rows):
                operators.append((rows, model.H[rows][:, rows]))
        for k in np.flatnonzero(can_correct):
            column = states[:, :, pending[k]]
            segments = 0
            for rows, block in operators:
                local = tail[rows, k]
                allowance = remainder_budget[k]*(np.linalg.norm(local)/tail_norm[k])
                count = _krylov_idle_tail(block, local, times, allowance, column, rows)
                if count is None:
                    column[1:] = 0.
                    break
                segments = max(segments, count)
            else:
                corrections[k] = segments
    within |= corrections > 0
    selected = pending[within]
    if len(selected):
        for time_index, time_ns in enumerate(times[1:], start=1):
            target = states[time_index]
            if dressed is not None:
                target[:, selected] += modes@(np.exp(-2j*np.pi*time_ns*energies)[:, None]*dressed_weights[:, within])
            for rows, low_energies, vectors, weights in pieces:
                phase = np.exp(-2j*np.pi*time_ns*low_energies)[:, None]
                target[np.ix_(rows, selected)] += _real_spmm(vectors, phase*weights[:, within])
    return pending[~within], int(corrections.max())


def _sparse_idle_states(model, V, times, states, rtol, atol):
    """Use the actual H for large-basis idle action and certify any shortcut."""
    from scipy.sparse.linalg import expm_multiply

    H = model.H
    states[0] = V
    budget = rtol*np.linalg.norm(V, axis=0)+np.sqrt(V.shape[0])*atol
    pending = np.flatnonzero(np.any(V != 0., axis=0))
    phase_scale = -2j*np.pi
    dressed = None
    if len(pending) and model.analysis.get('encoding_kind', 'dressed') == 'dressed':
        modes = model.encoding
        energies = model.encoded_energies
        weights = modes.conj().T@V[:, pending]
        off_span = np.linalg.norm(V[:, pending]-modes@weights, axis=0)
        residual = np.linalg.norm(H@modes-modes*energies, axis=0)
        dressed = modes, energies, residual
        # By Duhamel's formula the state error is bounded by the initial
        # off-span norm plus the duration times the reconstructed residual.
        error = off_span+2*np.pi*times[-1]*(residual@abs(weights))
        within = error <= budget[pending]
        certified = pending[within]
        if len(certified):
            weights = weights[:, within]
            for i, t in enumerate(times[1:], start=1):
                states[i][:, certified] = modes@(np.exp(phase_scale*t*energies)[:, None]*weights)
            pending = pending[~within]
    if len(pending):
        initial = V[:, pending]
        action = H@initial
        rayleigh_energies = np.sum((initial.conj()*action).real, axis=0)/np.sum(abs(initial)**2, axis=0)
        residual = 2*np.pi*times[-1]*np.linalg.norm(action-initial*rayleigh_energies, axis=0)
        within = residual <= budget[pending]
        certified = pending[within]
        if len(certified):
            for i, t in enumerate(times[1:], start=1):
                states[i][:, certified] = initial[:, within]*np.exp(phase_scale*t*rayleigh_energies[within])
            pending = pending[~within]
    if not len(pending):
        return 'residual-certified sparse spectral idle evolution'
    left, right = H.nonzero()
    if not np.any(left != right):
        for i, t in enumerate(times[1:], start=1):
            states[i][:, pending] = np.exp(phase_scale*t*H.diagonal())[:, None]*V[:, pending]
        return 'sparse diagonal idle evolution'
    if times[-1] >= MIN_IDLE_EDGE_NS or hasattr(model, '_low_energy_idle_blocks'):
        if dressed is not None:
            dressed = _refine_idle_dressed_modes(model, dressed, V[:, pending], times[-1], budget[pending])
        pending, segments = _propagate_low_energy_columns(model, V, times, states, pending, budget, dressed)
        if segments > 1:
            LOGGER.info('Idle Krylov correction used up to %d segments per parity', segments)
        if not len(pending) and segments:
            return 'residual-certified low-energy spectral idle with Krylov corrections'
        if not len(pending):
            return 'residual-certified low-energy spectral idle evolution'
    log_fallback = LOGGER.warning if times[-1] >= MIN_IDLE_EDGE_NS else LOGGER.debug
    log_fallback('Idle fallback to scipy.sparse.linalg.expm_multiply for %d of %d columns '
                 '(%d states, %.6g ns, rtol=%.3g, atol=%.3g)',
                 len(pending), V.shape[1], H.shape[0], times[-1], rtol, atol)
    for parity in (0, 1):
        rows = np.flatnonzero(model.basis.parity == parity)
        columns = pending[np.any(V[rows][:, pending] != 0., axis=0)]
        if not len(columns):
            continue
        generator = phase_scale*H[rows][:, rows].tocsr()
        trace = generator.diagonal().sum()
        value = V[np.ix_(rows, columns)]
        if len(times) == 2:
            states[1][np.ix_(rows, columns)] = expm_multiply(times[-1]*generator, value, traceA=times[-1]*trace)
            continue
        spacing = np.diff(times)
        if not np.allclose(spacing, spacing[0], rtol=1e-12, atol=1e-12):
            for i, time_ns in enumerate(times[1:], start=1):
                states[i][np.ix_(rows, columns)] = expm_multiply(time_ns*generator, value, traceA=time_ns*trace)
            continue
        # Limit the transient output array instead of duplicating all samples.
        for first in range(0, len(times)-1, 8):
            end = min(first+8, len(times)-1)
            output = expm_multiply(generator, value, start=0., stop=times[end]-times[first],
                                   num=end-first+1, traceA=trace)
            states[np.ix_(np.arange(first+1, end+1), rows, columns)] = output[1:]
            value = output[-1]
    return 'parity-block sparse exponential idle evolution'


def propagate_states(model, schedule, V, *, rtol=1e-10, atol=1e-12, samples=2, keep_states=False,
                     carrier_time_offset_ns=0., bath=None, rng=None, trajectory_columns=None):
    """Evolve the columns of V (D x r, retained product basis) through a v2 schedule.

    Returns final (D x r), times, per-sample norms, and evidence. Flux-only schedules conserve the local-index parity
    exactly, so each column's even and odd parts are integrated as separate blocks (inherited algorithm). Any
    microwave breaks parity, which selects full-space DOP853 with a carrier-resolving maximum step. Both paths
    restart at pulse edges and sampled-control knots. With an explicit bath, each contiguous block of
    trajectory_columns is a joint trajectory of labelled inputs. Bath jumps use the supplied RNG.
    """
    from math import cos, pi

    from .model import DENSE_ENCODING_LIMIT

    s = validate_schedule_v2(model, schedule)
    V = np.ascontiguousarray(np.asarray(V, complex))
    if V.ndim != 2 or V.shape[0] != model.basis.dimension: raise ValueError('V must be D x r in the retained basis')
    T = s['duration_ns']; r = V.shape[1]; t0 = _real(carrier_time_offset_ns, 'carrier offset', 0., 1e9)
    started = time.perf_counter()
    if T == 0 or r == 0:
        return dict(final=V.copy(), times_ns=np.array([0., T]), nfev=0, elapsed_s=0., engine='no evolution', schedule=s,
                    schedule_sha256=digest(s), norm_error=0., rtol=rtol, atol=atol)
    times = np.linspace(0, T, max(2, samples))
    prepared_flux = _prepare_flux(model, s)
    flux = _compiled_flux(model, prepared_flux)
    flux_couplers = sorted(flux)
    C = {i: model.cos_ops[i]-model.local[i][2][0, 0]*_eye(model) for i in flux_couplers}
    EJ = model.EJ; EJmax = {i: model.EJmax(i) for i in flux_couplers}
    pulses, microwave_operators = _compile_microwaves(model, s['drives'])

    idle_flux = {i: model.cell['idle_flux_Phi0'][i] for i, _ in bath.flux_losses} if bath is not None else {}

    def active_controls(t, microwave_pulses=pulses):
        phi = {}
        shifts = {}
        for i, (idle, group) in flux.items():
            value = idle+sum(response(t) for response in group)
            if not -.47 < value < .47:
                raise ValueError('Delivered flux leaves |Phi/Phi0| < .47 on '+model.cell['mode_labels'][i])
            phi[i] = value
            shifts[i] = EJmax[i]*cos(pi*value)-EJ[i]
        return {**idle_flux, **phi} if idle_flux else phi, shifts, _microwave_coefficients(microwave_pulses, t, t0)

    def rayleigh(Hb, X):
        nrm = np.sum(np.abs(X)**2, axis=0)
        num = np.real(np.sum(X.conj()*_real_spmm(Hb, X), axis=0))
        return np.where(nrm > 0, num/np.where(nrm > 0, nrm, 1.), 0.)

    edges = np.union1d(integration_boundaries(s), _flux_line_edges(prepared_flux))
    edges = edges[(edges >= 0.) & (edges <= T)]
    Y = np.zeros((len(times), *V.shape), complex)
    nfev = 0
    exact_idle_segments = 0
    carrier = max((d['frequency_GHz'] for d in s['drives']), default=0.)
    max_step = min(T, 1/(CARRIER_STEPS_PER_CYCLE*carrier)) if carrier > 0 else T
    if s.get('frame') == 'rotating_wave':
        if bath is not None:
            raise ValueError('Rotating-wave propagation requires a closed circuit')
        from .rotating import propagate_rotating
        Y, nfev, cache_hits = propagate_rotating(model, s, V, times, t0, pulses, microwave_operators, rtol, atol)
        engine = 'single-carrier dressed excitation-number rotating-wave approximation'
    elif bath is not None:
        from .noise import evolve_idle_trajectories, evolve_trajectories

        columns = r if trajectory_columns is None else trajectory_columns
        if type(columns) is not int or columns < 1 or r % columns or rng is None:
            raise ValueError('Quantum trajectories need a supplied RNG and complete labelled input blocks')
        if not flux and not s['drives']:
            norm_err, jumps, active, engine = evolve_idle_trajectories(
                bath, V, Y, times, model.H, model.basis.parity, idle_flux, columns=columns, rng=rng, rtol=rtol, atol=atol)
        else:
            nfev, norm_err, jumps, active = evolve_trajectories(bath, V, Y, times, edges, active_controls, model.H, C,
                microwave_operators, columns=columns, rng=rng, rtol=rtol, atol=atol, max_step=max_step)
            engine = 'full-space DOP853 quantum-jump trajectories'
    elif not flux and not s['drives']:
        if model.basis.dimension <= DENSE_ENCODING_LIMIT:
            _idle_states(model, V, times, Y)
            engine = 'cached parity-block spectral idle evolution'
        else:
            engine = _sparse_idle_states(model, V, times, Y, rtol, atol)
    elif not s['drives']:
        blocks = []
        for p in (0, 1):
            rows = np.flatnonzero(model.basis.parity == p)
            X = V[rows]; cols = np.flatnonzero(np.sum(np.abs(X)**2, axis=0) > 0)
            if not len(cols): continue
            B = model.H[rows][:, rows].tocsr(); Cb = {i: C[i][rows][:, rows].tocsr() for i in flux_couplers}
            X = np.ascontiguousarray(X[:, cols]); E = rayleigh(B, X)
            blocks.append([rows, cols, B, Cb, E, X])
        for rows, cols, B, Cb, E, X in blocks:
            def rhs(t, y, B=B, Cb=Cb, E=E, shape=X.shape):
                _, dl, _ = active_controls(t)
                Xt = y.reshape(shape); Z = _real_spmm(B, Xt)
                for i, dv in dl.items():
                    if dv: Z -= dv*_real_spmm(Cb[i], Xt)
                Z -= Xt*E
                return (-2j*np.pi*Z).ravel()
            y = X.ravel().copy(); out = np.empty((len(times), *X.shape), complex); out[0] = X
            for lo, hi in zip(edges[:-1], edges[1:]):
                idx = np.flatnonzero((times > lo) & (times <= hi)); req = times[idx]
                ev = req if len(req) and req[-1] == hi else np.r_[req, hi]
                sol = solve_ivp(rhs, (lo, hi), y, method='DOP853', rtol=rtol, atol=atol, t_eval=ev)
                if not sol.success: raise RuntimeError(sol.message)
                out[idx] = sol.y[:, :len(idx)].T.reshape(len(idx), *X.shape); y = sol.y[:, -1]; nfev += int(sol.nfev)
            out *= np.exp(-2j*np.pi*times[:, None, None]*E[None, None, :])
            for j, c in enumerate(cols): Y[:, rows, c] = out[:, :, j]
        engine = 'parity-block flux-only DOP853 on arbitrary vectors (v2 schedule)'
    else:
        H = model.H; N = microwave_operators; E = rayleigh(H, V); shape = V.shape
        local_pulses = ()

        def rhs(t, y):
            _, dl, mw = active_controls(t, local_pulses)
            X = y.reshape(shape); Z = _real_spmm(H, X)
            for i, dv in dl.items():
                if dv: Z -= dv*_real_spmm(C[i], X)
            for i, a in mw.items():
                if a: Z += a*_real_spmm(N[i], X)
            Z -= X*E
            return (-2j*np.pi*Z).ravel()
        Y[0] = V; y = V.ravel().copy()
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.flatnonzero((times > lo) & (times <= hi)); req = times[idx]
            ev = req if len(req) and req[-1] == hi else np.r_[req, hi]
            local_pulses = tuple(p for p in pulses if p[1]['start_ns'] < hi
                                 and p[1]['start_ns']+p[1]['duration_ns'] > lo)
            local_carrier = max((p[1]['frequency_GHz'] for p in local_pulses), default=0.)
            step = 1/(CARRIER_STEPS_PER_CYCLE*local_carrier) if local_carrier else np.inf
            # A long undriven edge can share the same idle action as an
            # explicit wait. Short uncached gaps still use adaptive steps.
            cached_idle = hasattr(model, '_idle_spectral_blocks')
            if not flux and not local_pulses and (cached_idle or hi-lo >= MIN_IDLE_EDGE_NS):
                steps = np.r_[0., ev-lo]
                output = np.zeros((len(steps), *shape), complex)
                if model.basis.dimension <= DENSE_ENCODING_LIMIT:
                    _idle_states(model, y.reshape(shape), steps, output)
                else:
                    _sparse_idle_states(model, y.reshape(shape), steps, output, rtol, atol)
                exact_idle_segments += 1
                output = output[1:]*np.exp(2j*np.pi*steps[1:, None, None]*E[None, None, :])
            else:
                sol = solve_ivp(rhs, (lo, hi), y, method='DOP853', rtol=rtol, atol=atol, max_step=step, t_eval=ev)
                if not sol.success: raise RuntimeError(sol.message)
                output = sol.y.T.reshape(len(ev), *shape)
                nfev += int(sol.nfev)
            Y[idx] = output[:len(idx)]
            y = output[-1].ravel()
        Y *= np.exp(-2j*np.pi*times[:, None, None]*E[None, None, :])
        engine = 'full-space parity-breaking lab-frame DOP853 on arbitrary vectors; no RWA (v2 schedule)'
    if bath is None:
        g0 = V.conj().T@V
        norm_err = max(float(np.abs(x.conj().T@x-g0).max()) for x in Y)
    out = dict(final=Y[-1].copy(), times_ns=times, nfev=nfev, elapsed_s=time.perf_counter()-started, engine=engine, schedule=s,
               schedule_sha256=digest(s), norm_error=norm_err, rtol=rtol, atol=atol, carrier_time_offset_ns=t0)
    if bath is not None:
        out['quantum_jumps'] = jumps
        out['trajectory_count'] = active
    if exact_idle_segments:
        out['exact_idle_segments'] = exact_idle_segments
    if s.get('frame') == 'rotating_wave': out['propagator_cache_hits'] = cache_hits
    if keep_states: out['states'] = Y
    return out
