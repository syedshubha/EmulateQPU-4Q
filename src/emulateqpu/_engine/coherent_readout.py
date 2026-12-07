"""Conditional coherent fields for a dressed-diagonal dispersive model."""
from __future__ import annotations

from math import pi, sqrt
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from . import measurement as ms
from .model import digest
from .readout_memory import validate_drives


def _decay_integral(rate, duration):
    """Integral of exp(-rate * t), including the limit at zero rate."""
    return np.divide(-np.expm1(-rate*duration), rate, out=np.full_like(rate, duration), where=rate != 0.)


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
        self.encoding = model.encoding
        self.dressed_labels = tuple(model.analysis.get('encoding_labels') or
                                   (''.join(map(str, bits)) for bits in np.ndindex((2,)*len(model.data_modes))))
        self.labels = tuple(pole['name'] for pole in spec['poles'])
        self.kappa = np.array([pole['energy_decay_per_ns'] for pole in spec['poles']])
        local = np.zeros((model.basis.dimension, len(self.labels)))
        for i, pole in enumerate(spec['poles']):
            for qubit, shifts in pole['dispersive_shifts_MHz'].items():
                mode = model.cell['mode_labels'].index(qubit)
                local[:, i] += np.asarray(shifts)[model.basis.states[:, mode]]
        weights = abs(self.encoding)**2
        mean = weights.T @ local
        self.shift_residual_MHz = np.sqrt(np.maximum(0., weights.T @ (local**2)-mean**2))
        self.shift_MHz = mean
        shift = (2*pi*1e-3)*mean
        self.z = self.kappa/2 + 1j*shift
        self.shift_difference = shift[:, None, :] - shift[None, :, :]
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
            error = np.linalg.norm(branch.V-vectors, axis=0)
            maximum = max(maximum, float(np.max(error, initial=0.)))
            if maximum > self.spec['projection_amplitude_tolerance']:
                raise ValueError(f'Coherent readout input leaves the dressed subspace by {maximum:.3g} in amplitude; '
                                 'choose a closed dressed encoding or use finite-Fock readout')
            new = branch.copy(V=vectors)
            loss = max(0., branch.probability()-new.probability())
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

    def _drive(self, tones, duration, t0, rtol, atol):
        initial = self.amplitudes
        size = initial.size
        kernel_size = self.log_kernel.size
        pole_map = {pole['name']: pole for pole in self.spec['poles']}
        slot = np.array([self.labels.index(t['resonator']) for t in tones])
        detuning = np.array([2*pi*(tone['frequency_GHz']-pole_map[tone['resonator']]['frequency_GHz']) for tone in tones])
        gain = np.array([-sqrt(pole_map[tone['resonator']]['input_decay_per_ns']) *
                         tone['amplitude_sqrt_photons_per_ns']*np.exp(1j*tone['phase_rad']) for tone in tones])

        def derivative(t, y):
            alpha = y[:size].reshape(initial.shape)
            force = np.zeros(len(self.labels), complex)
            np.add.at(force, slot, gain*np.exp(-1j*detuning*(t+t0)))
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

    def evolve(self, branches, duration, t0, instrument, *, rtol, atol):
        start = perf_counter()
        schedule_id = digest(dict(duration_ns=duration, flux=[], drives=[]))
        if not duration:
            return []
        drive_time = 0.
        if instrument is not None:
            tones = [tone for tone in validate_drives(self.spec, instrument.get('drives', []))
                     if tone['amplitude_sqrt_photons_per_ns']]
            if tones:
                drive_time = instrument.get('drive_duration_ns', min(200., duration))
        old_amplitudes = self.amplitudes
        integrated = np.zeros(self.amplitudes.shape)
        evaluations = 0
        if drive_time:
            integrated, evaluations = self._drive(tones, drive_time, t0, rtol, atol)
        if duration > drive_time:
            integrated += self._ringdown(duration-drive_time)
        self._factor = None
        energy_phase = np.exp(-2j*pi*self.model.encoded_energies*duration)
        events = []
        for branch in branches:
            previous_mass = branch.probability()
            branch.V = self.encoding @ (energy_phase[:, None]*(self.encoding.conj().T @ branch.V))
            weights = self._populations(branch)
            total = weights.sum()
            occupation = (weights @ integrated)/total if total > 0. else np.zeros(len(self.labels))
            events.append(dict(engine='persistent coherent dressed dispersive', schedule_sha256=schedule_id,
                               nfev=evaluations, record=dict(branch.record),
                               norm_error=abs(branch.probability()-previous_mass),
                               photons_start=self.photon_evidence(branch, old_amplitudes),
                               photons_end=self.photon_evidence(branch),
                               integrated_occupation_ns=dict(zip(self.labels, occupation.tolist(), strict=True)),
                               emitted_photons=dict(zip(self.labels, (self.kappa*occupation).tolist(), strict=True)),
                               elapsed_s=perf_counter()-start))
        return events

    def basis_record(self):
        return dict(representation='coherent_dressed', circuit_dimension=self.model.basis.dimension,
                    dressed_labels=list(self.dressed_labels), poles=list(self.labels),
                    dispersive_shift_MHz=self.shift_MHz.tolist(),
                    discarded_shift_rms_MHz=self.shift_residual_MHz.tolist())
