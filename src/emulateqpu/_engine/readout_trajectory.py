"""Heterodyne diffusion of the finite circuit and persistent Fock resonators."""
from math import ceil, pi, sin, sqrt

import numpy as np
from scipy.sparse.linalg import expm_multiply

from .evolve import (_compiled_flux, _flux_line_edges, _microwave_at_time, _prepare_flux,
                     CARRIER_STEPS_PER_CYCLE, integration_boundaries, validate_schedule_v2)
from .model import _real, squid_EJ_GHz
from .readout_memory import ReadoutMemory, validate_drives


def receiver_config(config, instrument, qubits):
    receiver = instrument.get('receiver')
    if instrument.get('outcome', 'unconditional') == 'unconditional':
        if receiver is not None:
            raise ValueError('A readout receiver needs a recorded or classified outcome')
        return None
    if len(qubits) != 1 or not isinstance(receiver, dict):
        raise ValueError('One integrated heterodyne receiver and one reported qubit per acquired window required')
    if set(receiver)-{'port', 'efficiency', 'lo_frequency_GHz', 'angle_rad', 'threshold'}:
        raise ValueError('Unknown heterodyne receiver field')
    port = receiver.get('port')
    poles = {p['name']:p for p in config['poles']}
    feed = config.get('shared_feedline', {})
    if port == 'shared' and feed:
        rate = sum(value['rate_per_ns'] for value in feed.values())
    elif port in poles:
        rate = poles[port]['energy_decay_per_ns']-feed.get(port, {}).get('rate_per_ns', 0.)
    else:
        raise ValueError('Receiver port must name a declared output')
    if rate <= 0.:
        raise ValueError('Receiver port requires nonzero output coupling')
    nominal = config['poles'][0]['frequency_GHz'] if feed else poles[port]['frequency_GHz']
    return dict(port=port, efficiency=_real(receiver.get('efficiency', 1.), 'efficiency', 0., 1.),
                detuning_GHz=_real(receiver.get('lo_frequency_GHz', nominal), 'receiver LO', 1., 20.)-nominal,
                angle_rad=_real(receiver.get('angle_rad', 0.), 'classification angle'),
                threshold=_real(receiver.get('threshold', 0.), 'classification threshold'))


class ReadoutTrajectory(ReadoutMemory):
    def __init__(self, model, spec, noise):
        super().__init__(model, spec, noise)
        self._rate_bound = float(np.max(abs(self._loss).sum(axis=1)))
        self._rate_bound += sum(float(np.max(abs(loss).sum(axis=1))) for _, _, loss in self._flux_jumps)

    def initial(self, branch):
        vectors = np.zeros((self.dimension, 1), complex)
        vectors[::self.photon_dimension] = branch.V
        return branch.copy(V=vectors, block=0)

    def reduced(self, branch):
        amplitudes = branch.V.reshape(self.qubit_dimension, self.photon_dimension)
        return branch.copy(V=amplitudes, W=np.eye(self.photon_dimension, dtype=complex), block=0)

    def photons(self, branch):
        weights = abs(branch.V.ravel())**2
        values = self.photon_vectors @ weights/weights.sum()
        top = self.photon_boundary @ weights/weights.sum()
        return {key:{'mean_photons': float(n), 'top_level_probability': float(p)}
                for key, n, p in zip(self.pole_labels, values, top, strict=True)}

    def evolve_state(self, branch, schedule, t0, instrument, receiver, rng):
        """Symmetric midpoint Hamiltonian steps around normalized complex Itô increments.

        All ports have independent vacuum innovations. A receiver observes its
        port innovation after loss of efficiency and complex demodulation.
        """
        model = self.model
        s = validate_schedule_v2(model, schedule)
        if s.get('frame', 'lab') != 'lab':
            raise ValueError('Finite-Fock readout trajectories use the lab-frame circuit controls')
        duration = s['duration_ns']
        instrument = instrument or {}
        tone_end = instrument.get('drive_duration_ns', min(200., duration))
        tones = validate_drives(self.spec, instrument.get('drives', []))
        poles = {p['name']:p for p in self.spec['poles']}
        terms = []
        for tone in tones:
            name = tone['resonator']
            delta = tone['frequency_GHz']-self.frames_GHz[name]
            gain = (-sqrt(poles[name]['input_decay_per_ns'])*tone['amplitude_sqrt_photons_per_ns']
                    *np.exp(1j*tone['phase_rad']))
            terms.append((*self._annihilation[name], delta, gain))
        prepared = _prepare_flux(model, s)
        flux = _compiled_flux(model, prepared)
        idle = model.cell['idle_flux_Phi0']
        edges = np.unique(np.r_[integration_boundaries(s), _flux_line_edges(prepared), tone_end])
        edges = edges[(edges >= 0.) & (edges <= duration)]
        receiver_index = self.output_ports[receiver['port']] if receiver else None
        carrier = max([abs(item[2]) for item in terms] + [drive['frequency_GHz'] for drive in s['drives']]
                      + [abs(receiver['detuning_GHz']) if receiver else 0.])
        step = min(self.spec['step_ns'], 1./(CARRIER_STEPS_PER_CYCLE*carrier) if carrier else np.inf)
        # Limit the total dissipative rate times dt. The Hamiltonian part
        # uses exponential actions and can have much faster absolute energies.
        if self._rate_bound:
            step = min(step, .05/self._rate_bound)
        initial_photons = self.photons(branch)
        state = branch.V.ravel().copy()
        mass = np.vdot(state, state).real
        state /= sqrt(mass)
        record = 0j
        steps = 0
        max_step_used = 0.
        maximum_top = np.array([entry['top_level_probability'] for entry in initial_photons.values()])
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            count = max(1, ceil((right-left)/step))
            dt = (right-left)/count
            max_step_used = max(max_step_used, dt)
            for j in range(count):
                t = left + (j+.5)*dt
                h = self._idle_h
                phi = {i: offset + sum(f(t) for f in response) for i, (offset, response) in flux.items()}
                for i, value in phi.items():
                    if abs(value) >= .47:
                        raise ValueError('Delivered flux exceeds supported branch')
                    h = h+(squid_EJ_GHz(model.EJmax(i), value)-model.EJ[i])*self._flux_h[i]
                for i, value in _microwave_at_time(model, s, t, t0).items():
                    h = h+value*self._charge_h[i]
                if t < tone_end:
                    for lower, raise_, delta, gain in terms:
                        force = gain*np.exp(-2j*pi*delta*(t+t0))
                        h = h+1j*(force*raise_-force.conjugate()*lower)
                evolution = (-.5j*dt)*h
                state = expm_multiply(evolution, state)
                loss = self._loss @ state
                jumps = [op @ state for op in self._jumps]
                for i, op, squared in self._flux_jumps:
                    weight = sin(pi*phi.get(i, idle[i]))
                    jumps.append(weight*(op @ state))
                    loss += weight**2*(squared @ state)
                change = -.5*dt*loss
                for k, action in enumerate(jumps):
                    mean = np.vdot(state, action)
                    dW = sqrt(dt/2)*(rng.normal()+1j*rng.normal())
                    change += dt*(mean.conjugate()*action-.5*abs(mean)**2*state) + dW.conjugate()*(action-mean*state)
                    if k == receiver_index:
                        eta = receiver['efficiency']
                        increment = sqrt(eta)*(mean*dt+dW)
                        if eta < 1.:
                            increment += sqrt((1.-eta)*dt/2)*(rng.normal()+1j*rng.normal())
                        record += np.exp(2j*pi*receiver['detuning_GHz']*(t+t0))*increment
                state = expm_multiply(evolution, state+change)
                state /= np.linalg.norm(state)
                maximum_top = np.maximum(maximum_top, self.photon_boundary @ abs(state)**2)
            steps += count
        branch.V = (sqrt(mass)*state)[:, None]
        ev = dict(engine='finite Fock heterodyne trajectory', steps=steps, max_step_ns=step, max_step_used_ns=max_step_used,
                  norm_error=abs(branch.probability()-mass), photons_start=initial_photons, photons_end=self.photons(branch),
                  max_sampled_top_level_probability=dict(zip(self.pole_labels, maximum_top.tolist(), strict=True)))
        if receiver:
            z = record/sqrt(duration)
            ev['record'] = {'real':[float(z.real)], 'imag':[float(z.imag)]}
            ev['classified'] = str(int((np.exp(-1j*receiver['angle_rad'])*z).real > receiver['threshold']))
        return ev
