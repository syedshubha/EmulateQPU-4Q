import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from emulateqpu._engine.evolve import VOLTAGE_TO_GHZ_PER_UV, propagate_states
from emulateqpu._engine.model import build_model
from emulateqpu._engine.noise import _IdleBlock, build_bath, evolve_trajectories
from emulateqpu.chain import linear_chain_cell


class IdleAccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(linear_chain_cell(2), (3, 3, 3))

    def test_sparse_idle_action_matches_dense_at_many_sample_times(self):
        rng = np.random.default_rng(10)
        states = rng.normal(size=(27, 2))+1j*rng.normal(size=(27, 2))
        states /= np.linalg.norm(states, axis=0)
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2):
            result = propagate_states(self.model, {'duration_ns': .73}, states, samples=11, keep_states=True)
        self.assertIn('sparse exponential idle', result['engine'])
        for t, sample in zip(result['times_ns'], result['states'], strict=True):
            np.testing.assert_allclose(sample, expm(-2j*np.pi*t*self.model.H.toarray())@states, atol=5e-13)

    def test_dressed_span_shortcut_includes_coherent_superpositions(self):
        Q = self.model.encoding
        weights = np.array([1., -.1j, .15j, -.01])[:, None]
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2):
            result = propagate_states(self.model, {'duration_ns': 126.}, Q@weights, samples=4, keep_states=True)
        self.assertIn('residual-certified', result['engine'])
        for t, sample in zip(result['times_ns'], result['states'], strict=True):
            expected = Q@(np.exp(-2j*np.pi*t*self.model.encoded_energies)[:, None]*weights)
            np.testing.assert_allclose(sample, expected, atol=2e-12)

    def test_defective_idle_generator_uses_sparse_exponential(self):
        generator = np.array([[-1., -.5j], [-.5j, 0.]])
        block = _IdleBlock.build(np.arange(2), csr_matrix(generator))
        self.assertIsNone(block.spectrum)
        vector = np.array([[1.], [1j]])/np.sqrt(2.)
        evolve = block.prepare(vector)
        for t in (.03, 1., 21.):
            np.testing.assert_allclose(evolve(t), expm(t*generator)@vector, atol=1e-13)

    def test_seeded_idle_jump_paths_match_the_driven_solver_at_zero_drive(self):
        model = self.model
        noise = {'model': 'local_markov_trajectories',
                 'modes': {'q0': {'T1_ns': 2.3, 'T2_ns': 3.8, 'thermal_excited_population': .07},
                           'q1': {'T1_ns': 3.3}}, 'flux_noise_Phi0_sqrt_ns': {'c01': .004}}
        bath = build_bath(model, noise)
        rng = np.random.default_rng(18)
        states = rng.normal(size=(27, 6))+1j*rng.normal(size=(27, 6))
        states /= np.linalg.norm(states)
        flux = {i: model.cell['idle_flux_Phi0'][i] for i, _ in bath.flux_losses}
        times = np.linspace(0., 6.5, 6)
        reference = np.zeros((len(times), *states.shape), complex)
        with threadpool_limits(1):
            result = propagate_states(model, {'duration_ns': times[-1]}, states, samples=len(times), keep_states=True,
                                      bath=bath, trajectory_columns=2, rng=np.random.default_rng(28),
                                      rtol=1e-11, atol=1e-13)
            counts = evolve_trajectories(bath, states, reference, times, [0., times[-1]], lambda _: (flux, {}, {}),
                                         model.H, {}, model.charge_ops, columns=2, rng=np.random.default_rng(28),
                                         rtol=1e-11, atol=1e-13, max_step=times[-1])[2]
        self.assertIn('fixed-generator', result['engine'])
        self.assertGreater(sum(counts.values()), 0)
        self.assertEqual(result['quantum_jumps'], counts)
        np.testing.assert_allclose(result['states'], reference, atol=2e-9)

    def test_compiled_drive_line_and_quiet_tail_match_split_mode_controls(self):
        cell = linear_chain_cell(2)
        transfer = [.25, -.05, .03]
        cell['drive_lines'] = {'xy0': transfer}
        model = build_model(cell, (3, 3, 3))
        initial = model.encoding[:, :2]
        voltage = .21
        tone = {'start_ns': .7, 'duration_ns': 1.2, 'frequency_GHz': 4.9, 'phase_rad': .28, 'envelope': 'cosine'}
        line = {'duration_ns': 15., 'drives': [dict(tone, line='xy0', amplitude_uV=voltage)]}
        driven = {'duration_ns': 1.9, 'drives': [
            dict(tone, mode=label, amplitude_GHz=coefficient*voltage*VOLTAGE_TO_GHZ_PER_UV)
            for label, coefficient in zip(cell['mode_labels'], transfer, strict=True)]}
        with threadpool_limits(1):
            result = propagate_states(model, line, initial, samples=11, keep_states=True)
            split = propagate_states(model, driven, initial)
            tail = propagate_states(model, {'duration_ns': 13.1}, split['final'])
        self.assertEqual(result['exact_idle_segments'], 1)
        np.testing.assert_allclose(result['final'], tail['final'], atol=3e-11)


if __name__ == '__main__':
    unittest.main()
