import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import eig, eigh, expm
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

    def test_large_auto_encoding_certifies_the_davidson_assignment(self):
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2):
            model = build_model(linear_chain_cell(2), (3, 3, 3))
        self.assertTrue(model.analysis['encoding']['majority_overlap_assignment'])
        np.testing.assert_allclose(model.encoded_energies, self.model.encoded_energies, atol=3e-13)
        np.testing.assert_allclose(model.encoding, self.model.encoding, atol=3e-12)

    def test_low_energy_idle_carries_perturbations_and_preserves_the_exact_fallback(self):
        model = build_model(linear_chain_cell(2), (3, 3, 3))
        H = model.H.toarray()
        energies, vectors = eigh(H)
        outside_dressed = np.linalg.norm(model.encoding.conj().T@vectors, axis=0) < .001
        extra = vectors[:, outside_dressed]
        initial = model.encoding[:, -1]+.001j*extra[:, 0]
        generic = extra[:, -1]+.01j*extra[:, -2]
        inputs = np.column_stack((initial, generic))
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2), patch(
                'emulateqpu._engine.evolve.LOW_ENERGY_IDLE_RANK', 3):
            result = propagate_states(model, {'duration_ns': 10.}, initial[:, None])
            self.assertIn('low-energy spectral idle', result['engine'])
            cache = model._low_energy_idle_blocks
            mixed = propagate_states(model, {'duration_ns': 10.}, inputs, samples=4, keep_states=True)
            self.assertIs(cache, model._low_energy_idle_blocks)
        self.assertIn('sparse exponential idle', mixed['engine'])
        for t, state in zip(mixed['times_ns'], mixed['states'], strict=True):
            expected = vectors@(np.exp(-2j*np.pi*t*energies)[:, None]*(vectors.T@inputs))
            np.testing.assert_allclose(state, expected, atol=4e-12)

    def test_real_pulse_tail_uses_bounded_correction_at_both_tolerances(self):
        model = build_model(linear_chain_cell(2), (3, 3, 3))
        H = model.H.toarray()
        ground = model.encoding[:, :1]
        f01 = float(model.encoded_energies[2]-model.encoded_energies[0])
        microwave = {'duration_ns': 24., 'drives': [{'mode': 'q0', 'duration_ns': 24.,
                      'amplitude_GHz': .0197, 'frequency_GHz': f01, 'phase_rad': 0.,
                      'envelope': 'gaussian', 'sigma_ns': 4.8}]}
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2), patch(
                'emulateqpu._engine.evolve.LOW_ENERGY_IDLE_RANK', 5):
            initial = propagate_states(model, microwave, ground)['final']
            for rtol in (1e-10, 1e-8):
                result = propagate_states(model, {'duration_ns': 100.}, initial, samples=3,
                                          keep_states=True, rtol=rtol, atol=1e-12)
                self.assertIn('Krylov corrections', result['engine'])
                for t, state in zip(result['times_ns'], result['states'], strict=True):
                    expected = expm(-2j*np.pi*t*H)@initial
                    self.assertLess(np.linalg.norm(state-expected), rtol+np.sqrt(len(initial))*1e-12)
            with patch('emulateqpu._engine.evolve.IDLE_KRYLOV_RANKS', (1,)):
                with self.assertLogs('emulateqpu._engine.evolve', level='WARNING') as messages:
                    fallback = propagate_states(model, {'duration_ns': 100.}, initial)
        self.assertIn('expm_multiply for 1 of 1 columns (27 states, 100 ns', messages.output[0])
        self.assertIn('sparse exponential idle', fallback['engine'])
        np.testing.assert_allclose(fallback['final'], expm(-200j*np.pi*H)@initial, atol=3e-12)

    def test_long_idle_restarts_the_residual_and_certifies_intermediate_samples(self):
        model = build_model(linear_chain_cell(2), (3, 3, 3))
        model.analysis['encoding_kind'] = 'bare'
        dimension = model.basis.dimension
        rng = np.random.default_rng(19)
        vectors = np.zeros((dimension, dimension))
        energies = np.empty(dimension)
        weights = np.zeros((dimension, 1), complex)
        for parity in (0, 1):
            rows = np.flatnonzero(model.basis.parity == parity)
            vectors[np.ix_(rows, rows)], _ = np.linalg.qr(rng.normal(size=(len(rows), len(rows))))
            energies[rows] = 5.+parity+np.linspace(0., .01, len(rows))
            weights[rows[0]] = 1./np.sqrt(2.)
            weights[rows[2:], 0] = 3e-8*np.exp(1j*rng.normal(size=len(rows)-2))
        model.H = csr_matrix((vectors*energies)@vectors.T)
        initial = vectors@weights
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2), patch(
                'emulateqpu._engine.evolve.LOW_ENERGY_IDLE_RANK', 2), patch(
                'emulateqpu._engine.evolve.IDLE_KRYLOV_RANKS', (8,)), patch(
                'scipy.sparse.linalg.expm_multiply', side_effect=AssertionError('unexpected sparse fallback')):
            with self.assertLogs('emulateqpu._engine.evolve', level='INFO') as messages:
                result = propagate_states(model, {'duration_ns': 1000.}, initial, samples=11, keep_states=True)
        self.assertIn('Krylov corrections', result['engine'])
        self.assertIn('segments per parity', messages.output[0])
        budget = 1e-10*np.linalg.norm(initial)+np.sqrt(dimension)*1e-12
        for t, sample in zip(result['times_ns'], result['states'], strict=True):
            expected = vectors@(np.exp(-2j*np.pi*t*energies)[:, None]*weights)
            self.assertLess(np.linalg.norm(sample-expected), budget)

    def test_long_idle_refines_an_occupied_dressed_mode_in_its_private_cache(self):
        model = build_model(linear_chain_cell(2), (3, 3, 3))
        _, vectors = eigh(model.H.toarray())
        ground_parity = model.basis.parity == 0
        even = np.flatnonzero(np.linalg.norm(vectors[ground_parity], axis=0) > .99)
        occupied = vectors[:, even[:2]]
        weights = np.array([1., 1e-4j])[:, None]
        initial = occupied @ weights
        # The ground energy is tiny relative to the spectral width. LAPACK's
        # absolute eigenvalue error can dominate its phase over a microsecond.
        # Evaluate the two occupied energies directly against the original H.
        energies = np.sum(occupied*(model.H@occupied), axis=0)/np.sum(occupied**2, axis=0)
        model.encoding[:, 0] += 1e-12*occupied[:, 1]
        original_encoding = model.encoding.copy()
        with threadpool_limits(1), patch('emulateqpu._engine.model.DENSE_ENCODING_LIMIT', 2), patch(
                'scipy.sparse.linalg.expm_multiply', side_effect=AssertionError('unexpected sparse fallback')):
            result = propagate_states(model, {'duration_ns': 1000.}, initial, samples=5, keep_states=True)
        self.assertIn('spectral idle', result['engine'])
        self.assertIn(0, model._idle_refined_dressed_modes)
        np.testing.assert_array_equal(model.encoding, original_encoding)
        budget = 1e-10*np.linalg.norm(initial)+np.sqrt(len(initial))*1e-12
        for t, sample in zip(result['times_ns'], result['states'], strict=True):
            expected = occupied @ (np.exp(-2j*np.pi*t*energies)[:, None]*weights)
            self.assertLess(np.linalg.norm(sample-expected), budget)

    def test_fixed_noisy_idle_uses_only_a_certified_low_energy_subset(self):
        rng = np.random.default_rng(80)
        basis, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        H = (basis*np.arange(12))@basis.T
        generator = -2j*np.pi*H-np.diag(np.linspace(.005, .015, len(H)))
        energies, vectors = eig(generator)
        order = np.argsort(-energies.imag)
        low, high = vectors[:, order[:2]], vectors[:, order[-2:]]
        initial = (low@np.array([1., .001j]))[:, None]
        outside = (high@np.array([.03j, 1.]))[:, None]
        with threadpool_limits(1), patch('emulateqpu._engine.noise.DENSE_NOISY_IDLE_LIMIT', 2), patch(
                'emulateqpu._engine.noise.LOW_ENERGY_NOISY_IDLE_RANK', 3):
            block = _IdleBlock.build(np.arange(len(H)), csr_matrix(generator))
            action, error = block.prepare_certified(initial, 10., 1e-10, 1e-12)
            self.assertIsNone(block.prepare_certified(outside, 10., 1e-10, 1e-12))
        for t in (0., 5., 10.):
            target = expm(t*generator)@initial
            self.assertLessEqual(np.linalg.norm(action(t)-target), error+1e-13)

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

    def test_low_energy_noisy_idle_localizes_possible_jumps_in_full_space(self):
        model = self.model
        spec = {'model': 'local_markov_trajectories', 'modes': {'q0': {'T1_ns': .5}}}
        bath = build_bath(model, spec)
        rows = np.flatnonzero(model.basis.parity == 1)
        generator = (-2j*np.pi*model.H-.5*bath.static_loss)[rows][:, rows].toarray()
        eigenvalues, vectors = eig(generator)
        low = np.argsort(-eigenvalues.imag)[:3]
        decaying = low[np.argmin(eigenvalues[low].real)]
        initial = np.zeros((model.basis.dimension, 1), complex)
        initial[rows, 0] = vectors[:, decaying]
        schedule = {'duration_ns': 7.}
        with threadpool_limits(1):
            expected = propagate_states(model, schedule, initial, bath=bath, rng=np.random.default_rng(91),
                                        samples=8, keep_states=True)
            with patch('emulateqpu._engine.noise.DENSE_NOISY_IDLE_LIMIT', 2), patch(
                    'emulateqpu._engine.noise.LOW_ENERGY_NOISY_IDLE_RANK', 3):
                prepared = build_bath(model, spec)
                with patch.object(_IdleBlock, 'prepare_certified', autospec=True,
                                  side_effect=_IdleBlock.prepare_certified) as certify:
                    result = propagate_states(model, schedule, initial, bath=prepared, rng=np.random.default_rng(91),
                                              samples=8, keep_states=True)
                    self.assertTrue(any(args.args[2] == 0. for args in certify.call_args_list))
        self.assertGreater(sum(expected['quantum_jumps'].values()), 0)
        self.assertEqual(expected['quantum_jumps'], result['quantum_jumps'])
        np.testing.assert_allclose(result['states'], expected['states'], atol=1e-10)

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
