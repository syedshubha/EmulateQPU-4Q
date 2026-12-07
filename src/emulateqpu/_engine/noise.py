"""Explicit local Markov baths for the finite chain's quantum trajectories."""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, sin

import numpy as np
from scipy.integrate import DOP853
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, diags

from .model import _real
from .propagate import _real_spmm

NOISE_MODEL = 'local_markov_trajectories'


def validate_noise(cell, spec):
    """Validate labels and rate semantics without allocating a retained basis."""
    if spec is None:
        return
    if not isinstance(spec, dict) or set(spec)-{'model', 'trajectories', 'modes', 'flux_noise_Phi0_sqrt_ns'}:
        raise ValueError('Unknown chain noise fields')
    if spec.get('model') != NOISE_MODEL:
        raise ValueError(f'Chain noise model must be {NOISE_MODEL}')
    count = spec.get('trajectories', 1)
    if type(count) is not int or not 1 <= count <= 1024:
        raise ValueError('Noise trajectories must be an integer from 1 to 1024')
    modes = spec.get('modes', {})
    flux = spec.get('flux_noise_Phi0_sqrt_ns', {})
    labels = cell['mode_labels']
    couplers = {label for label, role in zip(labels, cell['mode_roles']) if role == 'coupler'}
    if not isinstance(modes, dict) or set(modes)-set(labels):
        raise ValueError('Noise modes must name declared circuit modes')
    if not isinstance(flux, dict) or set(flux)-couplers:
        raise ValueError('Flux noise must name declared tunable couplers')
    if not modes and not flux:
        raise ValueError('Declare at least one mode bath or flux-noise amplitude')
    for label, amplitude in flux.items():
        _real(amplitude, f'{label} white flux noise amplitude', 0., 1.)
    for label, fields in modes.items():
        allowed = {'T1_ns', 'T2_ns', 'thermal_excited_population', 'two_level_defects'}
        if not isinstance(fields, dict) or not fields or set(fields)-allowed:
            raise ValueError(f'Invalid noise parameters for {label}')
        t1 = _real(fields['T1_ns'], f'{label} T1', 1e-9) if 'T1_ns' in fields else None
        if 'T2_ns' in fields:
            t2 = _real(fields['T2_ns'], f'{label} T2', 1e-9)
            if t1 is not None and t2 > 2.*t1:
                raise ValueError(f'{label} T2 must be at most 2*T1')
        if 'thermal_excited_population' in fields:
            population = _real(fields['thermal_excited_population'], f'{label} thermal population', 0., .5)
            if population == .5 or t1 is None:
                raise ValueError('Thermal population must be below 0.5 and requires T1_ns')
        defects = fields.get('two_level_defects', [])
        if not isinstance(defects, list) or len(defects) > 32:
            raise ValueError(f'{label} permits at most 32 declared two-level defects')
        for defect in defects:
            if not isinstance(defect, dict) or set(defect) != {'frequency_GHz', 'coupling_MHz', 'linewidth_MHz'}:
                raise ValueError('A two-level defect needs frequency_GHz, coupling_MHz and linewidth_MHz')
            _real(defect['frequency_GHz'], 'defect frequency', 1e-9, 1000.)
            linewidth = _real(defect['linewidth_MHz'], 'defect linewidth', 1e-9, 1e6)
            _real(defect['coupling_MHz'], 'weak defect coupling', 1e-9, linewidth/4.)
        if t1 is None and 'T2_ns' not in fields and not defects:
            raise ValueError(f'{label} noise requires a lifetime, coherence time or two-level defect')


@dataclass
class Jump:
    name: str
    operator: csr_matrix
    flux_mode: int | None = None


@dataclass
class Bath:
    channels: list[Jump]
    static_loss: csr_matrix
    flux_losses: tuple[tuple[int, csr_matrix], ...]


def _transition(model, mode, src_level, dst_level, rate):
    """Projected |dst><src| with identity on unresolved spectator levels."""
    basis = model.basis
    src = np.flatnonzero(basis.states[:, mode] == src_level)
    dst = basis.lookup(basis.codes[src]+(dst_level-src_level)*basis.strides[mode])
    keep = dst >= 0
    n = basis.dimension
    return csr_matrix((np.full(keep.sum(), np.sqrt(rate)), (dst[keep], src[keep])), shape=(n, n))


def _defect_rate(frequency, defects):
    """Weak-coupling, Lorentzian relaxation from eliminated lossy defects."""
    total = 0.
    for defect in defects:
        detuning = 2.*pi*(frequency-defect['frequency_GHz'])
        g = 2.*pi*defect['coupling_MHz']/1000.
        width = 2.*pi*defect['linewidth_MHz']/1000.
        total += g*g*width/(detuning**2+.25*width*width)
    return total


def build_bath(model, spec):
    """Build projected jump operators; all decay rates use inverse ns."""
    validate_noise(model.cell, spec)
    channels = []
    dimension = model.basis.dimension
    loss = csr_matrix((dimension, dimension))
    flux_losses = []
    for mode, label in enumerate(model.cell['mode_labels']):
        levels = model.basis.states[:, mode]
        params = spec.get('modes', {}).get(label, {})
        gaps = np.diff(model.local[mode][0])
        rate = 1./params['T1_ns'] if 'T1_ns' in params else 0.
        population = params.get('thermal_excited_population', 0.)
        ratio = population/(1.-population)
        defects = params.get('two_level_defects', [])
        for k, gap in enumerate(gaps, start=1):
            odds = ratio**(gap/gaps[0])
            down = k*rate/(1.+odds)+_defect_rate(gap, defects)
            up = k*rate*odds/(1.+odds)
            for name, origin, target, strength in (('relax', k, k-1, down), ('heat', k-1, k, up)):
                if strength:
                    op = _transition(model, mode, origin, target, strength)
                    channels.append(Jump(f'{label}:{name}:{origin}->{target}', op))
                    loss += op.T@op
        if 'T2_ns' in params:
            pure_rate = max(0., 1./params['T2_ns']-.5*rate)
            if pure_rate:
                op = diags(np.sqrt(2.*pure_rate)*levels, format='csr')
                channels.append(Jump(f'{label}:dephase', op))
                loss += op.T@op
        sigma = spec.get('flux_noise_Phi0_sqrt_ns', {}).get(label, 0.)
        if sigma:
            # d(H/h)/dPhi = pi EJmax sin(pi Phi) [cos - cos_00 I]. A real
            # identity shift in a Hermitian jump leaves its dissipator unchanged.
            scale = 2.*pi*pi*sigma*model.EJmax(mode)
            centered = model.cos_ops[mode]-diags(np.full(dimension, model.local[mode][2][0, 0]), format='csr')
            op = centered*scale
            channels.append(Jump(f'{label}:white_flux', op, mode))
            flux_losses.append((mode, op.T@op))
    return Bath(channels, loss, tuple(flux_losses))


def _norm_squared(vector):
    return float(np.vdot(vector, vector).real)


def _reference_energies(H, state):
    norms = np.sum(np.abs(state)**2, axis=0)
    expectations = np.real(np.sum(state.conj()*_real_spmm(H, state), axis=0))
    return expectations/np.where(norms > 0., norms, 1.)


def evolve_trajectories(bath, V, Y, times, edges, controls, H, flux_operators, charge_ops, *,
                        columns, rng, rtol, atol, max_step):
    """Run exact-time norm-threshold jumps for each retained process factor.

    A factor's columns share every jump and normalization. Sampling the joint
    input-reference state preserves linear process action in the ensemble.
    """
    counts = {channel.name: 0 for channel in bath.channels}
    evaluations = 0
    trace_error = 0.
    active = 0
    Y[0] = V

    for start in range(0, V.shape[1], columns):
        selection = slice(start, start+columns)
        X = V[:, selection]
        mass = _norm_squared(X)
        if mass == 0.:
            continue
        active += 1
        shape = X.shape
        energies = _reference_energies(H, X)
        frame_start = 0.
        frame_phase = np.ones(columns, complex)
        y = np.ascontiguousarray(X.ravel()/np.sqrt(mass))
        threshold = rng.random()

        def rhs(t, vector):
            flux, shifts, drives = controls(t)
            state = vector.reshape(shape)
            Z = _real_spmm(H, state)-state*energies
            for i, amount in shifts.items():
                Z -= amount*_real_spmm(flux_operators[i], state)
            for i, amount in drives.items():
                Z += amount*_real_spmm(charge_ops[i], state)
            decay = _real_spmm(bath.static_loss, state)
            for i, loss in bath.flux_losses:
                decay += sin(pi*flux[i])**2*_real_spmm(loss, state)
            return (-2j*pi*Z-.5*decay).ravel()

        sample = 1
        t = 0.
        for end in edges[1:]:
            while t < end:
                solver = DOP853(rhs, t, y, end, rtol=rtol, atol=atol, max_step=max_step)
                jumped_here = False
                while solver.status == 'running':
                    message = solver.step()
                    if solver.status == 'failed':
                        raise RuntimeError(message)
                    t = solver.t
                    y = solver.y
                    jumped_here = _norm_squared(y) <= threshold
                    if jumped_here or (sample < len(times) and times[sample] <= t):
                        interpolate = solver.dense_output()
                        if jumped_here:
                            t = brentq(lambda u: _norm_squared(interpolate(u))-threshold, solver.t_old, t,
                                       xtol=4.*np.finfo(float).eps)
                            y = interpolate(t)
                        while sample < len(times) and times[sample] <= t:
                            at_sample = interpolate(times[sample]).reshape(shape)
                            phase = frame_phase*np.exp(-2j*pi*(times[sample]-frame_start)*energies)
                            Y[sample, :, selection] = at_sample*phase*np.sqrt(mass/_norm_squared(at_sample))
                            trace_error = max(trace_error, abs(_norm_squared(Y[sample, :, selection])-mass))
                            sample += 1
                    if jumped_here:
                        break
                evaluations += int(solver.nfev)
                if jumped_here:
                    flux, _, _ = controls(t)
                    state = y.reshape(shape)
                    # Keep only scalar weights until a channel has been drawn.
                    weights = []
                    for channel in bath.channels:
                        scale = sin(pi*flux[channel.flux_mode]) if channel.flux_mode is not None else 1.
                        weights.append(scale*scale*_norm_squared(_real_spmm(channel.operator, state)))
                    total = sum(weights)
                    if total <= 0.:
                        raise RuntimeError('Quantum-jump event has zero collapse probability')
                    picked = int(rng.choice(len(weights), p=np.asarray(weights)/total))
                    channel = bath.channels[picked]
                    jumped = _real_spmm(channel.operator, state).ravel()
                    y = jumped/np.sqrt(_norm_squared(jumped))
                    # Recenter after a jump while retaining phase coherence across input columns.
                    frame_phase *= np.exp(-2j*pi*(t-frame_start)*energies)
                    frame_start = t
                    energies = _reference_energies(H, y.reshape(shape))
                    counts[channel.name] += 1
                    threshold = rng.random()
    return evaluations, trace_error, counts, active
