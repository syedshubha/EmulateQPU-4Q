import math
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from emulateqpu._engine.model import build_model
from emulateqpu._engine.readout_memory import build_readout_memory
from emulateqpu.chain import linear_chain_cell


class PersistentReadoutCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cell = linear_chain_cell(2, coupling_GHz=0.)
        cls.model = build_model(cell, (3, 2, 3))
        states = cls.model.basis.states
        cls.q0_ground = int(np.flatnonzero(np.all(states == [0, 0, 0], axis=1))[0])
        cls.q0_excited = int(np.flatnonzero(np.all(states == [1, 0, 0], axis=1))[0])

    def _model(self, *, kappa=.04, levels=6, shifts=None, transitions=None):
        pole = {'name': 'r0', 'frequency_GHz': 6., 'energy_decay_per_ns': kappa, 'levels': levels}
        if shifts is not None:
            pole['dispersive_shifts_MHz'] = {'q0': shifts}
        return build_readout_memory(self.model, {'poles': [pole], 'transitions': transitions or []})

    def _prepare(self, memory, circuit_levels, fock_level):
        joint = np.zeros(memory.dimension, complex)
        for i in circuit_levels:
            joint[i * memory.photon_dimension + fock_level] = 1 / math.sqrt(len(circuit_levels))
        return np.outer(joint, joint.conj())

    def test_resonant_ringup_and_ringdown_match_damped_oscillator(self):
        kappa, beta, T, delay = .04, .035, 30., 22.
        memory = self._model(kappa=kappa)
        rho0 = self._prepare(memory, [self.q0_ground], 0)
        tone = {'resonator': 'r0', 'amplitude_sqrt_photons_per_ns': beta}
        with threadpool_limits(limits=1):
            rho, evidence = memory.evolve(rho0, {'duration_ns': T}, 0., [tone])
            end, tail = memory.evolve(rho, {'duration_ns': delay}, T)
        n_T = 4 * beta**2 / kappa * (1 - math.exp(-kappa * T / 2))**2
        self.assertAlmostEqual(evidence['photons_end']['r0']['mean_photons'], n_T, places=8)
        n_end = n_T * math.exp(-kappa * delay)
        self.assertAlmostEqual(tail['photons_end']['r0']['mean_photons'], n_end, places=8)
        self.assertAlmostEqual(tail['emitted_photons']['r0'], n_T - n_end, places=8)
        self.assertLess(tail['norm_error'], 1e-11)
        self.assertAlmostEqual(memory.reduced_density(end).trace().real, 1., places=11)

    def test_detuned_tone_keeps_its_phase_through_a_window_boundary(self):
        memory = self._model()
        source = self._prepare(memory, [self.q0_ground], 0)
        tone = {'resonator': 'r0', 'frequency_GHz': 6.025, 'amplitude_sqrt_photons_per_ns': .02, 'phase_rad': .6}
        with threadpool_limits(limits=1):
            both, _ = memory.evolve(source, {'duration_ns': 28.}, 10., [tone])
            first, _ = memory.evolve(source, {'duration_ns': 9.}, 10., [tone])
            second, _ = memory.evolve(first, {'duration_ns': 19.}, 19., [tone])
        np.testing.assert_allclose(second, both, atol=5e-10)

    def test_one_remaining_photon_changes_qubit_phase_during_wait(self):
        kappa, shift_MHz, delay = .06, 35., 24.
        memory = self._model(kappa=kappa, levels=2, shifts=[0., shift_MHz, 2 * shift_MHz])
        levels = [self.q0_ground, self.q0_excited]
        with threadpool_limits(limits=1):
            have, _ = memory.evolve(self._prepare(memory, levels, 1), {'duration_ns': delay}, 0.)
            vacuum, _ = memory.evolve(self._prepare(memory, levels, 0), {'duration_ns': delay}, 0.)
        # Photon loss is exponential; each coherent sector accrues phase
        # until the photon leaves. Divide out the chain's lab-frame phase.
        z = -kappa + 2j * math.pi * shift_MHz * 1e-3
        expected = np.exp(z * delay) + kappa * np.expm1(z * delay) / z
        denominator = memory.reduced_density(vacuum)[tuple(levels)]
        ratio = memory.reduced_density(have)[tuple(levels)] / denominator
        self.assertAlmostEqual(ratio, expected, places=7)

    def test_measurement_transition_consumes_a_carried_photon(self):
        rate, time = .125, 8.
        transition = {'qubit': 'q0', 'from_level': 0, 'to_level': 1, 'resonator': 'r0',
                      'rates_per_ns': [0., rate], 'photons_lost': 1}
        memory = self._model(kappa=0., levels=2, transitions=[transition])
        with threadpool_limits(limits=1):
            result, evidence = memory.evolve(
                self._prepare(memory, [self.q0_ground], 1), {'duration_ns': time}, 0.)
        probability = 1 - math.exp(-rate * time)
        reduced = memory.reduced_density(result)
        self.assertAlmostEqual(reduced[self.q0_excited, self.q0_excited].real, probability, places=9)
        self.assertAlmostEqual(evidence['photons_end']['r0']['mean_photons'], 1 - probability, places=9)
        self.assertAlmostEqual(next(iter(evidence['measurement_transition_events'].values())), probability, places=9)

    def test_qubit_lifetime_and_photon_ringdown_share_the_joint_evolution(self):
        kappa, t1, delay = .025, 30., 18.
        spec = {'poles': [{'name': 'r0', 'frequency_GHz': 6., 'energy_decay_per_ns': kappa, 'levels': 2}]}
        noise = {'model': 'local_markov_trajectories', 'modes': {'q0': {'T1_ns': t1}}}
        memory = build_readout_memory(self.model, spec, noise=noise)
        source = self._prepare(memory, [self.q0_excited], 1)
        with threadpool_limits(limits=1):
            result, evidence = memory.evolve(source, {'duration_ns': delay}, 0.)
        reduced = memory.reduced_density(result)
        self.assertAlmostEqual(reduced[self.q0_excited, self.q0_excited].real, math.exp(-delay / t1), places=9)
        self.assertAlmostEqual(evidence['photons_end']['r0']['mean_photons'], math.exp(-kappa * delay), places=9)
        self.assertGreaterEqual(evidence['minimum_density_eigenvalue'], -1e-10)


if __name__ == '__main__':
    unittest.main()
