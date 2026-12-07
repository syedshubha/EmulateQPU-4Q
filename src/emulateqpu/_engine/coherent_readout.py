"""Conditional coherent fields for a dressed-diagonal dispersive model."""
from __future__ import annotations

from itertools import product
from math import pi, sqrt
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from . import measurement as ms
from .evolve import (CARRIER_STEPS_PER_CYCLE, _compile_microwaves, _microwave_coefficients,
                     integration_boundaries, validate_schedule_v2)
from .model import digest, extend_dressed_encoding
from .readout_memory import spectator_sectors, validate_drives


def _decay_integral(rate, duration):
    """Integral of exp(-rate * t), including the limit at zero rate."""
    return np.divide(-np.expm1(-rate*duration), rate, out=np.full_like(rate, duration), where=rate != 0.)


def _envelope_bound(pulse):
    """Conservative peak |I+iQ| for a normalized microwave envelope."""
    if pulse['envelope'] == 'sampled':
        return float(np.max(np.hypot(pulse['samples_I'], pulse['samples_Q'])))
    if pulse['envelope'] == 'drag':
        half_width = pulse['duration_ns']/2.
        sigma = pulse['sigma_ns']
        extent = min(sigma, half_width)
        scale = -np.expm1(-.5*(half_width/sigma)**2)
        slope = extent/sigma**2 * np.exp(-.5*(extent/sigma)**2) / scale
        return float(np.hypot(1., pulse['drag_coefficient_ns']*slope))
    return 1.


class CoherentReadout:
    """Advance linear poles and a qubit coherence multiplier without Fock states.

    The projected shift of each pole is diagonal in the selected dressed
    eigenstates. Every density element has a counterpart involving two
    coherent fields. Tracing the Lindblad equation over the poles gives
    d log K[s,t] = -i sum_p (chi[s,p]-chi[t,p]) a[s,p] conj(a[t,p]) dt.
    K is cumulative because photons stay entangled across window boundaries.
    """

    def __init__(self, model, spec):
        if model.analysis.get('encoding_kind', 'dressed') != 'dressed':
            raise ValueError('Coherent dressed readout needs a dressed encoding')
        self.model = model
        self.spec = spec
        computational_labels = tuple(model.analysis.get('encoding_labels') or
                                     (''.join(bits) for bits in product('01', repeat=len(model.data_modes))))
        self.labels = tuple(pole['name'] for pole in spec['poles'])
        self.kappa = np.array([pole['energy_decay_per_ns'] for pole in spec['poles']])
        self.spectators = spec.get('spectator_gates')
        self.encoding = model.encoding
        self.energies = model.encoded_energies
        self.added_spectator_labels = ()
        sectors = ()
        if self.spectators is not None:
            positions, sectors = spectator_sectors(model.cell, computational_labels, self.spectators['qubits'],
                                                    model.basis.cap)
            added, added_sectors = [], []
            representatives = dict(zip(sectors, computational_labels, strict=True))
            leakage_levels = [levels for levels in product('012', repeat=len(positions)) if '2' in levels]
            for sector, label in representatives.items():
                chars = list(label)
                for levels in leakage_levels:
                    for position, level in zip(positions, levels, strict=True):
                        chars[position] = level
                    added.append(''.join(chars))
                    added_sectors.append(sector)
            self.added_spectator_labels = tuple(added)
            self.encoding, self.energies = extend_dressed_encoding(model, self.added_spectator_labels)
            sectors += tuple(added_sectors)
        self.dressed_labels = computational_labels + self.added_spectator_labels
        local = np.zeros((model.basis.dimension, len(self.labels)))
        for i, pole in enumerate(self.spec['poles']):
            for qubit, shifts in pole['dispersive_shifts_MHz'].items():
                mode = model.cell['mode_labels'].index(qubit)
                local[:, i] += np.asarray(shifts)[model.basis.states[:, mode]]
        weights = abs(self.encoding)**2
        mean = weights.T @ local
        self.shift_residual_MHz = np.sqrt(np.maximum(0., weights.T @ (local**2)-mean**2))
        self.shift_MHz = mean
        shift = (2*pi*1e-3)*mean
        pointer = shift.copy()
        if self.spectators is not None:
            sectors = np.array(sectors)
            for value in np.unique(sectors):
                rows = sectors == value
                pointer[rows] = .5*(shift[rows].max(axis=0) + shift[rows].min(axis=0))
            # Every group has one pointer shift per pole. Equal shifts give
            # identical field and bath histories from vacuum.
            self.same_pointer = np.all(pointer[:, None, :] == pointer[None, :, :], axis=2)
        self.pointer_shift_MHz = pointer/(2*pi*1e-3)
        self.stark_gradient = shift-pointer
        self.z = self.kappa/2 + 1j*pointer
        self.shift_difference = pointer[:, None, :] - pointer[None, :, :]
        self.amplitudes = np.zeros_like(self.z)
        self.log_kernel = np.zeros((len(shift), len(shift)), complex)
        self._factor = None
        self.active = False

    def payload(self):
        return {'amplitudes': self.amplitudes.copy(), 'log_kernel': self.log_kernel.copy()}

    def restore(self, active, payload):
        if type(active) is not bool or not isinstance(payload, dict) or set(payload) != {'amplitudes', 'log_kernel'}:
            raise ValueError('Invalid coherent readout checkpoint state')
        for name, value in payload.items():
            if value.shape != getattr(self, name).shape or not np.isfinite(value).all():
                raise ValueError('Coherent readout checkpoint dimensions differ from the active basis')
            setattr(self, name, value.copy())
        self.active = active
        self._factor = None

    def project(self, branches):
        """Check the closure of the declared dressed subspace at first readout."""
        projected = []
        maximum = 0.
        dropped = 0.
        for branch in branches:
            vectors = self.encoding @ (self.encoding.conj().T @ branch.V)
            omitted = branch.V-vectors
            error = np.linalg.norm(omitted, axis=0)
            loss = max(0., float(np.real(np.trace(branch.W @ (omitted.conj().T @ omitted)))))
            mass = branch.probability()
            weighted = sqrt(loss/max(1., mass))
            maximum = max(maximum, weighted, float(np.max(error, initial=0.)))
            if maximum > self.spec['projection_amplitude_tolerance']:
                raise ValueError(f'Coherent readout input leaves the dressed subspace by {maximum:.3g} in amplitude; '
                                 'choose a closed dressed encoding or use finite-Fock readout')
            new = branch.copy(V=vectors)
            new.discarded_trace += loss
            dropped += loss
            projected.append(new)
        self.active = True
        return projected, maximum, dropped

    def reduced_branch(self, branch):
        """Materialize the Schur channel in the existing low-rank branch format."""
        if not self.active or branch.V.shape[1] == 0:
            return branch
        amplitudes = self.encoding.conj().T @ branch.V
        if self._factor is None:
            self._factor, _ = ms.kernel_factor(np.exp(self.log_kernel), tol=0.)
        factor = self._factor
        if branch.block == 0:
            density = amplitudes @ branch.W @ amplitudes.conj().T
            return branch.copy(V=self.encoding, W=density*(factor@factor.conj().T))
        vectors = np.hstack([self.encoding @ (row[:, None]*amplitudes) for row in factor.T])
        return branch.copy(V=vectors, W=np.kron(np.eye(factor.shape[1]), branch.W))

    def _populations(self, branch):
        coordinates = self.encoding.conj().T @ branch.V
        return np.einsum('kj,jl,kl->k', coordinates, branch.W, coordinates.conj()).real

    def _photon_values(self, weights, amplitudes):
        total = weights.sum()
        occupations = (weights @ abs(amplitudes)**2)/total if total > 0. else np.zeros(len(self.labels))
        return {label: float(value) for label, value in zip(self.labels, occupations, strict=True)}

    def photon_evidence(self, branch, amplitudes=None):
        amplitudes = self.amplitudes if amplitudes is None else amplitudes
        means = self._photon_values(self._populations(branch), amplitudes)
        return {label: {'mean_photons': value} for label, value in means.items()}

    def input_photon_evidence(self, branch):
        """Per labelled input, in request order. A zero-mass outcome has no mean."""
        if not branch.block:
            return None
        coordinates = self.encoding.conj().T @ branch.V
        rows = []
        for i in range(branch.block):
            indices = np.arange(i, coordinates.shape[1], branch.block)
            cols = coordinates[:, indices]
            weight = branch.W[np.ix_(indices, indices)]
            populations = np.einsum('kj,jl,kl->k', cols, weight, cols.conj()).real
            rows.append(self._photon_values(populations, self.amplitudes) if populations.sum() > 0. else None)
        return rows

    def _rate(self, amplitudes):
        return -1j*np.sum(self.shift_difference * amplitudes[:, None, :] * amplitudes[None, :, :].conj(), axis=2)

    def _tone_parameters(self, tones, t0):
        pole_map = {pole['name']: pole for pole in self.spec['poles']}
        slot = np.array([self.labels.index(t['resonator']) for t in tones], dtype=int)
        detuning = np.array([2*pi*(tone['frequency_GHz']-pole_map[tone['resonator']]['frequency_GHz']) for tone in tones])
        gain = np.array([-sqrt(pole_map[tone['resonator']]['input_decay_per_ns']) *
                         tone['amplitude_sqrt_photons_per_ns']*np.exp(1j*tone['phase_rad']) for tone in tones])
        return slot, detuning, gain*np.exp(-1j*detuning*t0)

    def _drive(self, parameters, duration, rtol, atol):
        initial = self.amplitudes
        size = initial.size
        kernel_size = self.log_kernel.size
        slot, detuning, gain = parameters

        def derivative(t, y):
            alpha = y[:size].reshape(initial.shape)
            force = np.zeros(len(self.labels), complex)
            np.add.at(force, slot, gain*np.exp(-1j*detuning*t))
            return np.r_[(-self.z*alpha+force).ravel(), self._rate(alpha).ravel(), (abs(alpha)**2).ravel()]

        y = np.r_[initial.ravel(), np.zeros(kernel_size+size, complex)]
        detuning_bound = max(float(np.max(abs(detuning))), float(np.max(abs(self.z.imag))))
        step = min(duration, pi/(4*detuning_bound)) if detuning_bound else duration
        result = solve_ivp(derivative, (0., duration), y, method='DOP853',
                           rtol=min(rtol, 2e-11), atol=min(atol, 2e-13), t_eval=[duration], max_step=step)
        if not result.success:
            raise RuntimeError('Coherent readout integration failed: ' + result.message)
        final = result.y[:, -1]
        self.amplitudes = final[:size].reshape(initial.shape)
        self.log_kernel += final[size:size+kernel_size].reshape(self.log_kernel.shape)
        return final[size+kernel_size:].real.reshape(initial.shape), result.nfev

    def _ringdown(self, duration):
        initial = self.amplitudes
        cross_rates = self.z[:, None, :]+self.z[None, :, :].conj()
        integrals = _decay_integral(cross_rates, duration)
        cross = initial[:, None, :]*initial[None, :, :].conj()
        self.log_kernel += -1j*np.sum(self.shift_difference*cross*integrals, axis=2)
        self.amplitudes = initial*np.exp(-self.z*duration)
        return abs(initial)**2*_decay_integral(self.kappa, duration)

    def _field_path(self, parameters, drive_time):
        """Closed-form fields at gate solver times, including the exact drive turn-off."""
        initial = self.amplitudes
        slots, detunings, gains = parameters
        shifted_decay = self.z[:, slots] - 1j*detunings

        def driven(t):
            output = initial*np.exp(-self.z*t)
            added = gains*np.exp(-1j*detunings*t)*_decay_integral(shifted_decay, t)
            np.add.at(output.T, slots, added.T)
            return output

        turn_off = driven(drive_time)

        def field(t):
            return driven(t) if t < drive_time else turn_off*np.exp(-self.z*(t-drive_time))

        return field

    def _photon_action_bound(self, parameters, duration, drive_time):
        """Bound the displaced-vacuum coupling omitted by classical spectator Stark shifts."""
        slots, _, gain = parameters
        force = np.zeros(len(self.labels))
        np.add.at(force, slots, abs(gain))
        decay = self.kappa/2
        first = _decay_integral(decay, drive_time)
        tail = _decay_integral(decay, duration-drive_time)
        x = decay*drive_time
        small = x < 1e-4
        # Integral of the decaying response to a constant positive force.
        # This polynomial is an upper bound on the Taylor series at small x.
        int_force = drive_time**2*(.5-x/6+x**2/24)
        np.divide(drive_time-first, decay, out=int_force, where=~small)
        initial = np.max(abs(self.amplitudes), axis=0)
        integrated_abs = initial*first + force*int_force + (initial*np.exp(-x) + force*first)*tail
        return float(np.max(abs(self.stark_gradient), axis=0) @ integrated_abs)

    def _projected_controls(self, schedule):
        schedule = validate_schedule_v2(self.model, schedule)
        pulses, operators = _compile_microwaves(self.model, schedule['drives'])
        projected = {}
        cross_sector = {}
        external = {}
        for key in {pulse[0] for pulse in pulses}:
            action = operators[key] @ self.encoding
            matrix = self.encoding.conj().T @ action
            residual = action-self.encoding @ matrix
            gram = residual.conj().T @ residual
            external[key] = np.sqrt(max(0., np.linalg.eigvalsh(gram)[-1]))
            projected[key] = np.where(self.same_pointer, matrix, 0.)
            cross_sector[key] = np.linalg.norm(matrix-projected[key], ord=2)
        omitted = outside = 0.
        for key, pulse, amplitude, _ in pulses:
            pulse_action = 2*pi*abs(amplitude)*_envelope_bound(pulse)*pulse['duration_ns']
            omitted += pulse_action*cross_sector[key]
            outside += pulse_action*external[key]
        return schedule, pulses, projected, float(omitted), float(outside)

    def _spectator_evolve(self, coordinates, controls, duration, t0, field, drive_time, detuning, rtol, atol):
        schedule, pulses, projected, _, _ = controls
        energy = (2*pi*self.energies)[:, None]

        def derivative(t, flat):
            rotating = np.exp(-1j*energy*t)*flat.reshape(coordinates.shape)
            stark = np.sum(self.stark_gradient * abs(field(t))**2, axis=1)
            action = stark[:, None]*rotating
            for key, weight in _microwave_coefficients(local_pulses, t, t0).items():
                action += 2*pi*weight*(projected[key] @ rotating)
            return (-1j*np.exp(1j*energy*t)*action).ravel()

        edges = integration_boundaries(schedule)
        edges = np.r_[edges[edges < duration], duration]
        if 0. < drive_time < duration:
            edges = np.union1d(edges, [drive_time])
        y = coordinates.ravel()
        nfev = 0
        for start, end in zip(edges[:-1], edges[1:]):
            local_pulses = tuple(pulse for pulse in pulses if pulse[1]['start_ns'] < end
                                 and pulse[1]['start_ns'] + pulse[1]['duration_ns'] > start)
            if not local_pulses and start >= drive_time:
                occupation = abs(field(start))**2*_decay_integral(self.kappa, end-start)
                phase = np.sum(self.stark_gradient*occupation, axis=1)
                y = (np.exp(-1j*phase[:, None])*y.reshape(coordinates.shape)).ravel()
                continue
            carrier = max((pulse[1]['frequency_GHz'] for pulse in local_pulses), default=0.)
            carrier_step = 1/(CARRIER_STEPS_PER_CYCLE*carrier) if carrier else np.inf
            field_step = pi/(4*detuning) if start < drive_time and detuning else np.inf
            result = solve_ivp(derivative, (start, end), y, method='DOP853', rtol=rtol, atol=atol,
                               t_eval=[end], max_step=min(carrier_step, field_step))
            if not result.success:
                raise RuntimeError('Coherent spectator gate integration failed: '+result.message)
            y = result.y[:, -1]
            nfev += result.nfev
        return np.exp(-1j*energy*duration)*y.reshape(coordinates.shape), nfev

    def evolve(self, branches, duration, t0, instrument, *, schedule_for, frame_schedule, rtol, atol):
        start = perf_counter()
        schedule_id = digest(dict(duration_ns=duration, flux=[], drives=[]))
        if not duration:
            return []
        drive_time, tones = 0., []
        if instrument is not None:
            tones = [tone for tone in validate_drives(self.spec, instrument.get('drives', []))
                     if tone['amplitude_sqrt_photons_per_ns']]
            if tones:
                drive_time = instrument.get('drive_duration_ns', min(200., duration))
        parameters = self._tone_parameters(tones, t0)
        detuning = max(float(np.max(abs(parameters[1]), initial=0.)), float(np.max(abs(self.z.imag))))
        old_amplitudes = self.amplitudes
        controls, control_cache = [], {}
        photon_bound = 0.
        if self.spectators is not None:
            field = self._field_path(parameters, drive_time)
            photon_bound = self._photon_action_bound(parameters, duration, drive_time)
            action_budget = self.spectators['max_omitted_action']
            for branch in branches:
                raw = schedule_for(branch)
                control = None
                if raw and raw.get('drives'):
                    framed = frame_schedule(self.model, raw, branch.frame)
                    key = digest(framed)
                    if key not in control_cache:
                        control_cache[key] = self._projected_controls(framed)
                    control = control_cache[key]
                bound = photon_bound + (control[3] if control else 0.)
                if bound > action_budget:
                    raise ValueError(f'Coherent spectator approximation omitted action within the encoding '
                                     f'{bound:.6g} exceeds '
                                     f'max_omitted_action {action_budget:.6g}')
                controls.append(control)
        else:
            controls = [None]*len(branches)
        integrated = np.zeros(self.amplitudes.shape)
        evaluations = 0
        if drive_time:
            integrated, evaluations = self._drive(parameters, drive_time, rtol, atol)
        if duration > drive_time:
            integrated += self._ringdown(duration-drive_time)
        self._factor = None
        stark_phase = np.sum(self.stark_gradient*integrated, axis=1)
        energy_phase = np.exp(-1j*(2*pi*self.energies*duration + stark_phase))
        events = []
        for branch, control in zip(branches, controls, strict=True):
            previous_mass = branch.probability()
            coordinates = self.encoding.conj().T @ branch.V
            circuit_evaluations = 0
            if control is not None and control[1] and coordinates.size:
                coordinates, circuit_evaluations = self._spectator_evolve(coordinates, control, duration, t0,
                                                                         field, drive_time, detuning, rtol, atol)
            else:
                coordinates = energy_phase[:, None]*coordinates
            branch.V = self.encoding @ coordinates
            weights = self._populations(branch)
            total = weights.sum()
            occupation = (weights @ integrated)/total if total > 0. else np.zeros(len(self.labels))
            event = dict(engine='persistent coherent dressed dispersive',
                               schedule_sha256=schedule_id if control is None else digest(control[0]),
                               nfev=evaluations+circuit_evaluations, record=dict(branch.record),
                               norm_error=abs(branch.probability()-previous_mass),
                               photons_start=self.photon_evidence(branch, old_amplitudes),
                               photons_end=self.photon_evidence(branch),
                               integrated_occupation_ns=dict(zip(self.labels, occupation.tolist(), strict=True)),
                               emitted_photons=dict(zip(self.labels, (self.kappa*occupation).tolist(), strict=True)),
                               elapsed_s=perf_counter()-start)
            if self.spectators is not None:
                cross_bound = control[3] if control is not None else 0.
                event['spectator_gate_approximation'] = {
                    'projected_microwave': bool(circuit_evaluations),
                    'spectator_photon_fluctuation_action_bound': photon_bound,
                    'inter_sector_microwave_action_bound': cross_bound,
                    'in_encoding_omitted_action_bound': photon_bound+cross_bound,
                    'out_of_encoding_microwave_action_bound': control[4] if control is not None else 0.,
                }
            events.append(event)
        return events

    def basis_record(self):
        result = dict(representation='coherent_dressed', circuit_dimension=self.model.basis.dimension,
                    dressed_labels=list(self.dressed_labels), poles=list(self.labels),
                    dispersive_shift_MHz=self.shift_MHz.tolist(),
                    discarded_shift_rms_MHz=self.shift_residual_MHz.tolist())
        if self.spectators is not None:
            result.update(spectator_gates=self.spectators, pointer_shift_MHz=self.pointer_shift_MHz.tolist(),
                          spectator_stark_shift_MHz=(self.stark_gradient/(2*pi*1e-3)).tolist(),
                          added_spectator_labels=list(self.added_spectator_labels))
        return result
