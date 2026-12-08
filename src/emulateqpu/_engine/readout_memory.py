"""Persistent dispersive readout with explicit finite resonator Fock states.

The joint basis is qubit-major: a row has indices (chain row, photon row).
Qubit controls remain in the lab frame and each pole has a fixed frame at its
nominal resonance. The CP model traces the output bath continuously while
preserving the retained qubit-photon state across program operations.
"""
from __future__ import annotations

from copy import deepcopy
from math import pi, prod, sin, sqrt
from time import perf_counter

import numpy as np
from scipy.integrate import DOP853
from scipy.sparse import diags, eye, kron

from .evolve import (
    CARRIER_STEPS_PER_CYCLE,
    _compiled_flux,
    _flux_line_edges,
    _microwave_at_time,
    _prepare_flux,
    integration_boundaries,
    validate_schedule_v2,
)
from .model import _real, digest, squid_EJ_GHz

MAX_JOINT_DIMENSION = 256
MAX_POLES = 4
MAX_POLE_LEVELS = 32
COHERENT_DRESSED = 'coherent_dressed'
FOCK_TRAJECTORY = 'fock_trajectory'
DEFAULT_PROJECTION_AMPLITUDE = 1e-3


def validate_config(cell, dimensions, spec):
    """Normalize a readout-memory specification without allocating a circuit."""
    if not isinstance(spec, dict) or set(spec) - {'poles', 'transitions', 'reference', 'representation',
                                                  'projection_amplitude_tolerance', 'spectator_gates', 'shared_feedline', 'step_ns'}:
        raise ValueError('Readout memory requires poles and optional transition and reference records')
    representation = spec.get('representation', 'fock_density')
    if representation not in ('fock_density', FOCK_TRAJECTORY, COHERENT_DRESSED):
        raise ValueError('Unknown persistent readout representation')
    coherent = representation == COHERENT_DRESSED
    if coherent and spec.get('transitions', []):
        raise ValueError('Coherent dressed readout does not support measurement-induced transitions')
    if not coherent and 'projection_amplitude_tolerance' in spec:
        raise ValueError('Projection amplitude tolerance requires coherent dressed readout')
    if not coherent and 'spectator_gates' in spec:
        raise ValueError('Spectator gate settings require coherent dressed readout')
    poles = spec.get('poles')
    if not isinstance(poles, list) or not 1 <= len(poles) <= MAX_POLES:
        raise ValueError('Readout memory supports one to four explicit resonator poles')
    if len(dimensions) != len(cell['mode_labels']):
        raise ValueError('Expected one circuit dimension per mode')
    qubit_dims = {q: dim for q, role, dim in zip(cell['mode_labels'], cell['mode_roles'], dimensions, strict=True)
                  if role == 'data'}
    normalized = []
    pole_levels = {}
    for pole in poles:
        allowed = {'name', 'frequency_GHz', 'energy_decay_per_ns', 'input_decay_per_ns', 'levels',
                   'dispersive_shifts_MHz'}
        if not isinstance(pole, dict) or set(pole) - allowed:
            raise ValueError('Unknown readout memory pole fields')
        name = pole.get('name')
        if not isinstance(name, str) or not name or name in pole_levels:
            raise ValueError('Readout poles require unique nonempty names')
        levels = pole.get('levels')
        if coherent and 'levels' in pole:
            raise ValueError('Coherent dressed readout poles do not have Fock levels')
        if not coherent and (type(levels) is not int or not 2 <= levels <= MAX_POLE_LEVELS):
            raise ValueError(f'Readout poles require 2 to {MAX_POLE_LEVELS} retained Fock levels')
        kappa = _real(pole.get('energy_decay_per_ns'), name + ' energy decay', 0., 10.)
        shifts = pole.get('dispersive_shifts_MHz', {})
        if not isinstance(shifts, dict) or set(shifts) - set(qubit_dims):
            raise ValueError('Dispersive shifts must name data modes')
        for q, values in shifts.items():
            if not isinstance(values, list) or len(values) != qubit_dims[q]:
                raise ValueError('Dispersive shifts require one value per retained level of ' + q)
        normalized.append({
            'name': name,
            'frequency_GHz': _real(pole.get('frequency_GHz'), name + ' frequency', 1., 20.),
            'energy_decay_per_ns': kappa,
            'input_decay_per_ns': _real(pole.get('input_decay_per_ns', kappa), name + ' input decay', 0., kappa),
            'dispersive_shifts_MHz': {q: [_real(v, q + ' level shift', -1000., 1000.) for v in values]
                                       for q, values in shifts.items()},
        })
        pole_levels[name] = levels if not coherent else 1
        if not coherent:
            normalized[-1]['levels'] = levels
    if representation != FOCK_TRAJECTORY and prod(pole_levels.values()) > MAX_JOINT_DIMENSION:
        raise ValueError('Retained resonator basis alone exceeds the joint readout-memory dimension limit')

    from .readout_transitions import parse_transitions

    result = {'poles': normalized, 'representation': representation,
              'transitions': parse_transitions(spec.get('transitions', []), qubit_dims, pole_levels)}
    if representation == FOCK_TRAJECTORY:
        result['step_ns'] = _real(spec.get('step_ns', .02), 'trajectory timestep', 1e-6, 1.)
    elif 'step_ns' in spec:
        raise ValueError('Readout step_ns applies to finite-Fock trajectories')
    if 'shared_feedline' in spec:
        feed = spec['shared_feedline']
        if coherent or not isinstance(feed, dict) or not feed or set(feed)-set(pole_levels):
            raise ValueError('Shared loss requires named finite-Fock resonators')
        if 'shared' in pole_levels:
            raise ValueError('The output port name shared is reserved when declaring a shared feedline')
        result['shared_feedline'] = {}
        for pole in normalized:
            if pole['name'] not in feed:
                continue
            port = feed[pole['name']]
            if not isinstance(port, dict) or set(port)-{'rate_per_ns','phase_rad'}:
                raise ValueError('Shared feedline entries declare a decay rate and optional phase')
            result['shared_feedline'][pole['name']] = {
                'rate_per_ns': _real(port.get('rate_per_ns'), 'feedline rate', 0., pole['energy_decay_per_ns']),
                'phase_rad': _real(port.get('phase_rad', 0.), 'feedline phase'),
            }
    if coherent:
        result['projection_amplitude_tolerance'] = _real(
            spec.get('projection_amplitude_tolerance', DEFAULT_PROJECTION_AMPLITUDE),
            'Projection amplitude tolerance', 1e-12, .01)
        if 'spectator_gates' in spec:
            gates = spec['spectator_gates']
            if not isinstance(gates, dict) or set(gates) != {'qubits', 'max_omitted_action'}:
                raise ValueError('Spectator gates require qubits and a max_omitted_action bound')
            qubits = gates['qubits']
            if (not isinstance(qubits, list) or not qubits
                    or any(not isinstance(q, str) or q not in qubit_dims for q in qubits)
                    or len(set(qubits)) != len(qubits)):
                raise ValueError('Spectator gates require a nonempty list of distinct data qubits')
            result['spectator_gates'] = {
                'qubits': list(qubits),
                'max_omitted_action': _real(gates['max_omitted_action'], 'Spectator max omitted action', 0., 1.),
            }
    if 'reference' in spec:
        if not isinstance(spec['reference'], dict):
            raise ValueError('Readout reference provenance must be an object')
        result['reference'] = deepcopy(spec['reference'])
        digest(result['reference'])
    return result


def validate_spectator_schedule(cell, config, schedule):
    """Require declared spectator controls before testing their projected action."""
    drives = schedule.get('drives', [])
    flux = schedule.get('flux', []) or any(schedule.get('flux_line_state', {}).get('values_Phi0', ()))
    if not (drives or flux):
        return
    gates = config.get('spectator_gates')
    if gates is None:
        raise ValueError('Coherent dressed readout supports active circuit pulses only before the first readout '
                         'window unless spectator_gates is declared')
    if flux:
        raise ValueError('Coherent spectator gates support microwave schedules; use finite Fock readout for flux')
    for drive in drives:
        if not isinstance(drive, dict):
            raise ValueError('Invalid coherent spectator gate drive')
        if 'line' in drive:
            transfer = cell.get('drive_lines', {}).get(drive['line'])
            if transfer is None:
                raise ValueError('Coherent spectator gate needs a bound physical voltage line')
            from ..line_response import drive_coefficients
            transfer = drive_coefficients(cell, drive['line'], drive['frequency_GHz'])
            strongest = max(range(len(transfer)), key=lambda i: abs(transfer[i]))
            target = drive.get('phase_reference', cell['mode_labels'][strongest])
        else:
            target = drive.get('mode')
        if target not in gates['qubits']:
            raise ValueError('Coherent readout microwave drive must target a declared spectator qubit')


def spectator_sectors(cell, labels, qubits, excitation_cap):
    """Return the spectator positions and fixed non-spectator bits for each label."""
    data = [name for name, role in zip(cell['mode_labels'], cell['mode_roles'], strict=True) if role == 'data']
    positions = tuple(i for i, q in enumerate(data) if q in qubits)
    keys = tuple(''.join(bit for i, bit in enumerate(label) if i not in positions) for label in labels)
    if len(labels) != len(set(keys)) * 2 ** len(positions):
        raise ValueError('Dressed encoding must include all spectator bit values in each readout sector')
    if excitation_cap is not None and max(key.count('1') for key in keys) + 2*len(positions) > excitation_cap:
        raise ValueError('Excitation cap excludes required spectator level-2 states for coherent readout')
    return positions, keys


def validate_drives(spec, drives):
    """Validate incident readout tones specified in the pole's rotating frame."""
    if drives is None:
        return []
    if not isinstance(drives, list) or len(drives) > 64:
        raise ValueError('Persistent readout supports at most 64 declared tones')
    poles = {pole['name']: pole for pole in spec['poles']}
    parsed = []
    for drive in drives:
        allowed = {'resonator', 'frequency_GHz', 'amplitude_sqrt_photons_per_ns', 'phase_rad'}
        if not isinstance(drive, dict) or set(drive) - allowed:
            raise ValueError('Unknown persistent readout drive fields')
        name = drive.get('resonator')
        if not isinstance(name, str) or name not in poles:
            raise ValueError('Persistent readout tone must name a declared resonator')
        pole = poles[name]
        amplitude = _real(drive.get('amplitude_sqrt_photons_per_ns'), name + ' incident amplitude', 0., 100.)
        if amplitude and pole.get('input_decay_per_ns', pole['energy_decay_per_ns']) == 0.:
            raise ValueError('A nonzero readout tone requires a nonzero input-coupling rate')
        parsed.append({
            'resonator': name,
            'frequency_GHz': _real(drive.get('frequency_GHz', pole['frequency_GHz']), name + ' tone frequency', 1., 20.),
            'amplitude_sqrt_photons_per_ns': amplitude,
            'phase_rad': _real(drive.get('phase_rad', 0.), name + ' tone phase'),
        })
    return parsed


def _commutator(operator, rho):
    left = operator @ rho
    return -1j * (left - (operator.T @ rho.T).T)


def _dissipator(jumps, loss, rho):
    left = loss @ rho
    derivative = -.5 * (left + (loss.T @ rho.T).T)
    for jump in jumps:
        derivative += (jump.conj() @ (jump @ rho).T).T
    return derivative


class ReadoutMemory:
    """Bounded joint density evolution with dispersive and dissipative coupling."""

    def __init__(self, model, spec, noise):
        from .readout_transitions import transition_operators

        self.model = model
        self.spec = spec
        self.qubit_dimension = model.basis.dimension
        self.photon_dims = tuple(pole['levels'] for pole in spec['poles'])
        self.photon_dimension = prod(self.photon_dims)
        self.dimension = self.qubit_dimension * self.photon_dimension
        if spec['representation'] != FOCK_TRAJECTORY and self.dimension > MAX_JOINT_DIMENSION:
            raise ValueError(f'Readout memory joint basis exceeds {MAX_JOINT_DIMENSION} states')
        self.pole_labels = tuple(pole['name'] for pole in spec['poles'])
        self.photon_states = np.array(list(np.ndindex(self.photon_dims)))
        self.photon_vectors = np.tile(self.photon_states.T, (1, self.qubit_dimension))
        self.photon_boundary = self.photon_vectors == np.asarray(self.photon_dims)[:, None] - 1
        qubit_identity = eye(self.qubit_dimension, format='csr')
        photon_identity = eye(self.photon_dimension, format='csr')

        shifts = np.zeros((self.qubit_dimension, self.photon_dimension))
        chain_labels = model.cell['mode_labels']
        self._annihilation = {}
        jumps = []
        self.output_ports = {}
        self.frames_GHz = {}
        feed = spec.get('shared_feedline')
        shared = None
        for i, pole in enumerate(spec['poles']):
            qubit_shift = np.zeros(self.qubit_dimension)
            for qubit, values in pole['dispersive_shifts_MHz'].items():
                local_level = model.basis.states[:, chain_labels.index(qubit)]
                qubit_shift += np.asarray(values)[local_level]
            shifts += qubit_shift[:, None] * self.photon_states[:, i][None, :]
            pole_operator = eye(1, format='csr')
            for j, d in enumerate(self.photon_dims):
                factor = diags(np.sqrt(np.arange(1, d)), 1, format='csr') if i == j else eye(d, format='csr')
                pole_operator = kron(pole_operator, factor, format='csr')
            ladder = kron(qubit_identity, pole_operator, format='csr')
            self._annihilation[pole['name']] = ladder, ladder.T.tocsr()
            name = pole['name']
            self.frames_GHz[name] = spec['poles'][0]['frequency_GHz'] if feed else pole['frequency_GHz']
            shifts += 1000*(pole['frequency_GHz']-self.frames_GHz[name])*self.photon_states[:, i][None, :]
            port = (feed or {}).get(name, {})
            shared_rate = port.get('rate_per_ns', 0.)
            if shared_rate:
                term = np.exp(1j*port['phase_rad'])*sqrt(shared_rate)*ladder
                shared = term if shared is None else shared+term
            residual = pole['energy_decay_per_ns']-shared_rate
            if residual:
                self.output_ports[name] = len(jumps)
                jumps.append(sqrt(residual)*ladder)
        if shared is not None:
            self.output_ports['shared'] = len(jumps)
            jumps.append(shared.tocsr())

        self._idle_h = 2 * pi * kron(model.H, photon_identity, format='csr') + diags(
            2 * pi * 1e-3 * shifts.ravel(), format='csr')
        self._charge_h = {mode: 2 * pi * kron(op, photon_identity, format='csr') for mode, op in model.charge_ops.items()}
        self._flux_h = {mode: -2 * pi * kron(op, photon_identity, format='csr') for mode, op in model.cos_ops.items()}
        self._mist_names = []
        mist_loss_vectors = []
        mist_cap_excluded = []
        for name, jump, excluded in transition_operators(spec['transitions'], model, self.pole_labels, self.photon_states):
            self._mist_names.append(name)
            jumps.append(jump)
            mist_loss_vectors.append((jump.T.conj() @ jump).diagonal().real)
            mist_cap_excluded.append(excluded)
        self._observables = np.vstack([self.photon_vectors, *mist_loss_vectors, *mist_cap_excluded]).astype(float)

        self._flux_jumps = []
        if noise is not None:
            from .noise import build_bath

            for channel in build_bath(model, noise).channels:
                op = kron(channel.operator, photon_identity, format='csr')
                if channel.flux_mode is None:
                    jumps.append(op)
                else:
                    self._flux_jumps.append((channel.flux_mode, op, (op.T.conj() @ op).tocsr()))
        self._jumps = tuple(jumps)
        self._port_losses = {name:(jumps[index].conj().T @ jumps[index]).tocsr()
                             for name, index in self.output_ports.items()} if feed else {}
        self._loss = sum((op.T.conj() @ op for op in jumps),
                         start=diags(np.zeros(self.dimension), format='csr')).tocsr()

    def initial_density(self, rho_qubits):
        """Embed a qubit density with every resonator in vacuum."""
        source = np.asarray(rho_qubits, complex)
        if source.shape != (self.qubit_dimension, self.qubit_dimension):
            raise ValueError('Qubit density dimensions differ from the circuit basis')
        rho = np.zeros((self.dimension, self.dimension), complex)
        rho[::self.photon_dimension, ::self.photon_dimension] = source
        return rho

    def reduced_density(self, rho_joint):
        """Return the subnormalized qubit density by tracing the poles."""
        return np.asarray(rho_joint).reshape(
            self.qubit_dimension, self.photon_dimension, self.qubit_dimension, self.photon_dimension
        ).trace(axis1=1, axis2=3)

    def photon_evidence(self, rho_joint):
        """Population diagnostics conditioned on the branch, normalized by its mass."""
        diagonal = np.real(np.diagonal(rho_joint))
        mass = float(np.sum(diagonal))
        if mass > 0.:
            diagonal = diagonal / mass
        photon_marginal = diagonal.reshape(self.qubit_dimension, self.photon_dimension).sum(axis=0)
        evidence = {}
        for i, label in enumerate(self.pole_labels):
            occupations = np.bincount(self.photon_states[:, i], weights=photon_marginal,
                                      minlength=self.photon_dims[i])
            evidence[label] = {
                'mean_photons': float(np.arange(len(occupations)) @ occupations),
                'top_level_probability': float(occupations[-1]),
                'populations': occupations.tolist(),
            }
        return evidence

    def evolve(self, rho_joint, schedule, t0, drives=None, drive_duration_ns=None, *, rtol=1e-9, atol=1e-11):
        """Propagate one joint density and integrate occupation and MIST exposure.

        A readout tone is on from local time zero to drive_duration_ns. Its
        declared phase is referenced to absolute program time zero, so splitting
        identical drive intervals preserves the carrier phase.
        """
        wall_start = perf_counter()
        model = self.model
        s = validate_schedule_v2(model, schedule)
        duration = s['duration_ns']
        t0 = _real(t0, 'readout carrier offset', 0., 1e9)
        drive_duration = duration if drive_duration_ns is None else _real(
            drive_duration_ns, 'readout drive window', 0., duration)
        tones = validate_drives(self.spec, drives)
        rho = np.asarray(rho_joint, complex)
        if rho.shape != (self.dimension, self.dimension) or not np.isfinite(rho).all():
            raise ValueError('Joint density must be finite in the declared circuit and resonator basis')
        mass = float(np.trace(rho).real)
        if mass < 0. or np.max(abs(rho - rho.conj().T)) > 1e-10 * max(1., mass):
            raise ValueError('Joint density requires nonnegative trace and Hermiticity')
        evidence = {
            'engine': 'persistent dispersive Lindblad',
            'schedule_sha256': digest(s),
            'nfev': 0,
            'norm_error': 0.,
            'photons_start': self.photon_evidence(rho),
        }
        start_diagonal = rho.diagonal().real / mass if mass else np.zeros(self.dimension)
        max_mean = self.photon_vectors @ start_diagonal
        max_top = self.photon_boundary @ start_diagonal
        integral = np.zeros(len(self._observables)+len(self._port_losses))
        if mass and duration:
            rho, integral, max_mean, max_top, evaluations = self._integrate(
                rho / mass, s, t0, drive_duration, tones, max_mean, max_top, rtol, atol)
            # Explicit integration preserves this by construction up to solver error.
            # Report the error and preserve the returned trace.
            evidence['norm_error'] = float(abs(np.trace(rho).real - 1.))
            evidence['nfev'] = evaluations
            rho = .5 * (rho + rho.conj().T)
            minimum_density_eigenvalue = float(np.linalg.eigvalsh(rho)[0])
            if minimum_density_eigenvalue < -max(1e-9, 10. * rtol, 50. * atol):
                raise RuntimeError('Persistent readout solver produced a nonphysical density; tighten its tolerances')
            evidence['minimum_density_eigenvalue'] = minimum_density_eigenvalue
            rho *= mass
        n_poles = len(self.pole_labels)
        n_tracked = n_poles+len(self._mist_names)
        evidence.update(
            photons_end=self.photon_evidence(rho),
            max_sampled_photons=dict(zip(self.pole_labels, max_mean.tolist(), strict=True)),
            max_sampled_top_level_probability=dict(zip(self.pole_labels, max_top.tolist(), strict=True)),
            integrated_occupation_ns=dict(zip(self.pole_labels, integral[:n_poles].tolist(), strict=True)),
            emitted_photons={label: float(config['energy_decay_per_ns'] * value)
                             for label, config, value in zip(self.pole_labels, self.spec['poles'], integral[:n_poles],
                                                             strict=True)},
            measurement_transition_events=dict(zip(self._mist_names, integral[n_poles:n_tracked].tolist(), strict=True)),
            cap_excluded_transition_exposure=dict(zip(self._mist_names, integral[n_tracked:len(self._observables)].tolist(), strict=True)),
            elapsed_s=perf_counter() - wall_start,
        )
        if self._port_losses:
            evidence['emitted_photons'] = dict(zip(self._port_losses, integral[len(self._observables):].tolist(), strict=True))
        return rho, evidence

    def _integrate(self, rho, schedule, t0, drive_duration, tones, max_mean, max_top, rtol, atol):
        model = self.model
        prepared_flux = _prepare_flux(model, schedule)
        flux = _compiled_flux(model, prepared_flux)
        idle = model.cell['idle_flux_Phi0']
        ej0 = model.EJ
        ejmax = {i: model.EJmax(i) for i in flux}
        pole_map = {pole['name']: pole for pole in self.spec['poles']}
        tone_terms = []
        microwave_carrier = max((d['frequency_GHz'] for d in schedule['drives']), default=0.)
        if drive_duration:
            for tone in tones:
                pole = pole_map[tone['resonator']]
                detuning = tone['frequency_GHz'] - self.frames_GHz[pole['name']]
                scale = -sqrt(pole['input_decay_per_ns']) * tone['amplitude_sqrt_photons_per_ns']
                if scale:
                    tone_terms.append((self._annihilation[pole['name']], 2 * pi * detuning,
                                       scale * np.exp(1j * tone['phase_rad'])))
        n_density = self.dimension**2
        state = np.r_[rho.ravel(), np.zeros(len(self._observables)+len(self._port_losses), complex)]
        edges = np.unique(np.r_[integration_boundaries(schedule), _flux_line_edges(prepared_flux), drive_duration])
        edges = edges[(edges >= 0.) & (edges <= schedule['duration_ns'])]
        evaluations = 0
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            active_tones = tone_terms if left < drive_duration else ()
            carrier = max(microwave_carrier, max((abs(detuning) / (2 * pi) for _, detuning, _ in active_tones), default=0.))
            max_step = 1. / (CARRIER_STEPS_PER_CYCLE * carrier) if carrier else np.inf

            def rhs(t, y):
                current = y[:n_density].reshape(self.dimension, self.dimension)
                diag = current.diagonal().real
                change = _commutator(self._idle_h, current) + _dissipator(self._jumps, self._loss, current)
                phi = {i: offset + sum(response(t) for response in responses)
                       for i, (offset, responses) in flux.items()}
                for i, value in phi.items():
                    if abs(value) >= .47:
                        raise ValueError('Delivered flux leaves the supported |Phi/Phi0|<.47 branch')
                    delta = squid_EJ_GHz(ejmax[i], value) - ej0[i]
                    change += delta * _commutator(self._flux_h[i], current)
                for i, value in _microwave_at_time(model, schedule, t, t0).items():
                    change += value * _commutator(self._charge_h[i], current)
                for i, op, loss in self._flux_jumps:
                    weight = sin(pi * phi.get(i, idle[i]))**2
                    if weight:
                        change += weight * _dissipator((op,), loss, current)
                for (lower, raise_), detuning, gain in active_tones:
                    force = gain * np.exp(-1j * detuning * (t + t0))
                    emitted = raise_ @ current - (lower @ current.T).T
                    absorbed = lower @ current - (raise_ @ current.T).T
                    change += force * emitted - force.conjugate() * absorbed
                port_rates = [op.multiply(current.T).sum().real for op in self._port_losses.values()]
                return np.r_[change.ravel(), self._observables @ diag, port_rates]

            solver = DOP853(rhs, left, state, right, rtol=rtol, atol=atol, max_step=max_step)
            while solver.status == 'running':
                message = solver.step()
                if solver.status == 'failed':
                    raise RuntimeError('Persistent readout integration failed: ' + str(message))
                diag = solver.y[:n_density].reshape(self.dimension, self.dimension).diagonal().real
                np.maximum(max_mean, self.photon_vectors @ diag, out=max_mean)
                np.maximum(max_top, self.photon_boundary @ diag, out=max_top)
            state = solver.y
            evaluations += int(solver.nfev)
        return state[:n_density].reshape(self.dimension, self.dimension), state[n_density:].real, max_mean, max_top, evaluations


def build_readout_memory(model, spec, noise=None):
    """Build the requested circuit-resonator representation."""
    config = validate_config(model.cell, model.basis.dims, spec)
    if config['representation'] == COHERENT_DRESSED:
        from .coherent_readout import CoherentReadout

        if noise is not None:
            raise ValueError('Coherent dressed readout does not support circuit noise')
        return CoherentReadout(model, config)
    if config['representation'] == FOCK_TRAJECTORY:
        from .readout_trajectory import ReadoutTrajectory
        return ReadoutTrajectory(model, config, noise)
    return ReadoutMemory(model, config, noise)
