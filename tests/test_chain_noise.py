"""Analytic or independently assembled checks for the seeded chain bath."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.linalg import expm
from threadpoolctl import threadpool_limits

from emulateqpu import example, run_request
from emulateqpu._engine.evolve import propagate_states
from emulateqpu._engine.model import _local, build_model
from emulateqpu._engine.noise import build_bath
from emulateqpu.api import load_result
from emulateqpu.chain import linear_chain_cell


class ChainNoise(unittest.TestCase):
    def setUp(self):
        cell = linear_chain_cell(2, coupling_GHz=0.)
        cell.update(mode_labels=['q0'], mode_roles=['data'], EC_matrix_GHz=[[.25]], EJ_idle_GHz=[14.],
                    idle_flux_Phi0=[0.], lines={})
        self.model = build_model(cell, (3,))

    def evolve(self, vector, duration, **params):
        bath = build_bath(self.model, {'model': 'local_markov_trajectories', 'modes': {'q0': params}})
        ensemble = np.tile(vector[:, None], (1, 512))/np.sqrt(512)
        with threadpool_limits(1):
            result = propagate_states(self.model, {'duration_ns': duration}, ensemble, bath=bath, trajectory_columns=1,
                                      rng=np.random.default_rng(491), samples=3, keep_states=True)
        self.assertAlmostEqual(np.sum(abs(result['final'])**2), 1., places=12)
        return result

    def test_relaxation_and_thermal_population_against_rate_equation(self):
        initial = np.array([0., 1., 0.])
        decay = self.evolve(initial, 2., T1_ns=3.)
        self.assertAlmostEqual(np.sum(abs(decay['final'][1])**2), np.exp(-2./3.), delta=.06)
        thermal = self.evolve(initial, 2., T1_ns=3., thermal_excited_population=.2)
        gaps = np.diff(self.model.local[0][0])
        upper_odds = .25**(gaps[1]/gaps[0])
        up12 = (2./3.)*upper_odds/(1.+upper_odds)
        down21 = (2./3.)/(1.+upper_odds)
        up01, down10 = .2/3., .8/3.
        master = np.array([[-up01, down10, 0.], [up01, -down10-up12, down21], [0., up12, -down21]])
        np.testing.assert_allclose(np.sum(abs(thermal['final'])**2, axis=1), expm(2.*master)@initial, atol=.06)
        self.assertGreater(thermal['quantum_jumps']['q0:heat:1->2'], 0)

    def test_dephasing_matches_coherence_decay_without_population_transfer(self):
        initial = np.array([1., 1., 0.])/np.sqrt(2.)
        out = self.evolve(initial, .3, T2_ns=.4)['final']
        rho = out@out.conj().T
        self.assertAlmostEqual(rho[0, 0].real, .5, delta=.06)
        self.assertAlmostEqual(abs(rho[0, 1]), .5*np.exp(-.3/.4), delta=.06)
        self.assertEqual(rho[2, 2], 0.)

    def test_white_flux_derivative_and_resonant_defect_rate(self):
        cell = linear_chain_cell(2, coupling_GHz=0.)
        model = build_model(cell, (3, 2, 3))
        frequency = model.local[0][0][1]
        sigma = .02
        bath = build_bath(model, {'model': 'local_markov_trajectories',
                                  'modes': {'q0': {'two_level_defects': [
                                      {'frequency_GHz': float(frequency), 'coupling_MHz': 1., 'linewidth_MHz': 8.}]}},
                                  'flux_noise_Phi0_sqrt_ns': {'c01': sigma}})
        jumps = {jump.name: jump for jump in bath.channels}
        decay = jumps['q0:relax:1->0'].operator
        self.assertAlmostEqual(abs(decay[0, 6])**2, 2.*np.pi*4./8000., places=14)
        eps = 1e-5
        phi = cell['idle_flux_Phi0'][1]
        ec, ej = model.EC[1, 1], model.EJmax(1)
        plus, minus = (_local(ec, ej*np.cos(np.pi*(phi+x)), 2, cell['ncut'])[0][1] for x in (eps, -eps))
        derivative = (plus-minus)/(2.*eps)
        op = jumps['c01:white_flux'].operator
        self.assertAlmostEqual(np.sin(np.pi*phi)*(op[3, 3]-op[0, 0]), 2.*np.pi*sigma*derivative, delta=1e-8)

    def test_noise_api_checkpoints_and_keeps_the_ensemble_after_measurement(self):
        request = example('small-pulse')
        request.pop('schedule')
        request['measurement'] = None
        request['device'].update(cell=self.model.cell, topology=[])
        request['model'].update(dimensions=[3], encoding={'kind': 'dressed', 'labels': ['0', '1']})
        request['initial']['labels'] = ['1']
        request['noise'] = {'model': 'local_markov_trajectories', 'trajectories': 24,
                            'modes': {'q0': {'T1_ns': 2., 'thermal_excited_population': .3}}}
        request['program'] = {'operations': [
            {'op': 'measure', 'key': 'm', 'qubits': ['q0'],
             'instrument': {'model': 'ideal_projective', 'basis': 'dressed_computational'}},
            {'op': 'wait', 'duration_ns': .2}, {'op': 'wait', 'duration_ns': .3}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = run_request(request, root/'full')
            run_request(request, root/'partial', stop_after_stages=2)
            resumed = run_request(request, root/'resumed', resume_from=root/'partial')
            self.assertEqual(full['status'], 'PASS')
            self.assertTrue(full['checks']['trajectory_trace_pass'])
            self.assertEqual(full['trace'][-1]['evolution'][0]['trajectory_count'], 24)
            self.assertEqual(full['trace'][-1]['evolution'][0]['quantum_jumps'], resumed['trace'][-1]['evolution'][0]['quantum_jumps'])
            _, a = load_result(root/'full')
            _, b = load_result(root/'resumed')
            for left, right in zip(a, b):
                np.testing.assert_array_equal(left.V, right.V)
            invalid = deepcopy(request)
            invalid['noise']['modes']['q0'].update(T2_ns=5.)
            with self.assertRaisesRegex(ValueError, r'at most 2\*T1'):
                run_request(invalid, root/'invalid')


class IdleEvolution(unittest.TestCase):
    def test_arbitrary_states_and_long_idle_match_dense_exponential(self):
        model = build_model(linear_chain_cell(2), (3, 3, 3))
        rng = np.random.default_rng(13)
        V = rng.normal(size=(27, 2))+1j*rng.normal(size=(27, 2))
        V /= np.linalg.norm(V, axis=0)
        with threadpool_limits(1):
            out = propagate_states(model, {'duration_ns': .71}, V, samples=3, keep_states=True)
            cached = propagate_states(model, {'duration_ns': 24000.}, V)
        self.assertEqual(out['nfev'], 0)
        self.assertEqual(cached['nfev'], 0)
        self.assertLess(cached['norm_error'], 1e-9)
        for t, actual in zip(out['times_ns'], out['states']):
            np.testing.assert_allclose(actual, expm(-2j*np.pi*t*model.H.toarray())@V, atol=2e-13)
