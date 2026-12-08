"""Ground-state stationarity and replay of physically realized slow drift."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from emulateqpu import example, run_request
from emulateqpu._engine.evolve import propagate_states
from emulateqpu._engine.model import _local, build_model
from emulateqpu._engine.noise import build_bath
from emulateqpu.api import load_model
from emulateqpu.chain import linear_chain_cell
from emulateqpu.contracts import bind_calibration
from emulateqpu.drift import realize_drift
from emulateqpu.gate_demo import gate_demo_request
from emulateqpu.io import digest
from emulateqpu.planner import plan_request


class DressedNoise(unittest.TestCase):
    def test_gate_demo_ground_and_excited_transitions(self):
        source = gate_demo_request()['device']['cell']
        cell = linear_chain_cell(2)
        for field in ('EJ_idle_GHz', 'idle_flux_Phi0'):
            cell[field] = source[field][:3]
        cell['EC_matrix_GHz'] = [row[:3] for row in source['EC_matrix_GHz'][:3]]
        spec = {'model': 'dressed_markov_trajectories',
                'modes': {label: {'T1_ns': 20000.} for label in cell['mode_labels']}}
        with threadpool_limits(1):
            model = build_model(cell, (4, 4, 4))
            energies, U = eigh(model.H.toarray())
            ground = U[:, :1].astype(complex)
            legacy = build_bath(model, {**spec, 'model': 'local_markov_trajectories'})
            local_rate_per_ms = 1e6*sum(np.linalg.norm(c.operator@ground)**2 for c in legacy.channels)
            self.assertAlmostEqual(local_rate_per_ms, .0242188, delta=1e-6)
            bath = build_bath(model, spec)
            for channel in bath.channels:
                transitions = U.T@(channel.operator @ U)
                forbidden = energies[:, None] >= energies[None, :]
                np.testing.assert_allclose(transitions[forbidden], 0., atol=1e-14)
            actual = propagate_states(model, {'duration_ns': 20000.}, ground, bath=bath, trajectory_columns=1,
                                      rng=np.random.default_rng(73))['final']
            self.assertAlmostEqual(abs((ground.conj().T @ actual).item()), 1., places=12)
            self.assertAlmostEqual((actual.conj().T@(model.H@actual)).item().real, energies[0], places=12)
            rate = sum(np.linalg.norm(c.operator@U[:, 1])**2 for c in bath.channels)
            self.assertGreater(rate, 0.)

    def test_isolated_adjacent_thermal_relaxation(self):
        cell = linear_chain_cell(2, coupling_GHz=0.)
        model = build_model(cell, (3, 2, 3))
        params = {'model': 'dressed_markov_trajectories',
                  'modes': {'q0': {'T1_ns': 10., 'thermal_excited_population': .1,
                                   'two_level_defects': [{'frequency_GHz': 5., 'linewidth_MHz': 8., 'coupling_MHz': 1.}]}}}
        local = build_bath(model, {**params, 'model': 'local_markov_trajectories'})
        dressed = build_bath(model, params)
        for a, b in zip(local.channels, dressed.channels, strict=True):
            np.testing.assert_allclose(a.operator.toarray(), b.operator.toarray(), atol=1e-13)

    def test_noise_model_must_be_named(self):
        cell = linear_chain_cell(2)
        model = build_model(cell, (3, 2, 3))
        with self.assertRaisesRegex(ValueError, 'must name its model'):
            build_bath(model, {'modes': {'q0': {'T1_ns': 10.}}})
        request = example('small-pulse')
        request['noise'] = {'modes': {'q0': {'T1_ns': 10.}}}
        with self.assertRaises(ValueError):
            plan_request(request)
        request['noise']['model'] = 'local_markov_trajectories'
        self.assertGreater(plan_request(request)['estimates']['bath_operators_bytes'], 0)


def drift_request():
    req = example('small-pulse')
    req['schedule'] = {'duration_ns': .06, 'drives': [
        {'mode': 'q0', 'amplitude_GHz': .03, 'frequency_GHz': 5., 'envelope': 'square'}]}
    req['measurement'] = {'qubits': ['q0'], 'instrument': {
        'model': 'dispersive_qnd_heterodyne', 'duration_ns': 5., 'outcome': 'record'}}
    req['noise'] = {'model': 'dressed_markov_trajectories', 'modes': {'q0': {'two_level_defects': [
        {'frequency_GHz': 5., 'linewidth_MHz': 8., 'coupling_MHz': 1.}]}}}
    req['drift'] = {'model': 'band_limited_1_over_f', 'scope': 'job', 'seed': 32,
                    'interval_s': .01, 'frequency_band_Hz': [.05, 10.],
                    'rms': {'qubit_frequency_GHz': {'q0': .01}, 'drive_gain_fraction': {'q0': .02},
                            'drive_phase_rad': {'q0': .02}, 'readout_phase_rad': {'r_q0': .02},
                            'coupler_flux_Phi0': {'c01': .003}, 'defect_frequency_GHz': {'q0:0': .001}}}
    return req


class SlowDrift(unittest.TestCase):
    def test_materializes_physical_controls_and_replays_acquisition_index(self):
        req = drift_request()
        nominal = deepcopy(req)
        realized, record = realize_drift(req, index=4)
        self.assertEqual(req, nominal)
        req['drift']['start_index'] = 4
        self.assertEqual((realized, record), realize_drift(req))
        self.assertNotEqual(record['offsets'], realize_drift(req, index=1)[1]['offsets'])
        ds = record['offsets']
        c0, c1 = [r['device']['cell'] for r in (req, realized)]
        def f01(cell):
            return _local(cell['EC_matrix_GHz'][0][0], cell['EJ_idle_GHz'][0], 2, cell['ncut'])[0][1]
        self.assertAlmostEqual(f01(c1)-f01(c0), ds['qubit_frequency_GHz']['q0'], places=12)
        self.assertAlmostEqual(c1['idle_flux_Phi0'][1]-c0['idle_flux_Phi0'][1], ds['coupler_flux_Phi0']['c01'])
        ejmax = [c['EJ_idle_GHz'][1]/np.cos(np.pi*c['idle_flux_Phi0'][1]) for c in (c0, c1)]
        self.assertAlmostEqual(*ejmax)
        d = realized['schedule']['drives'][0]
        self.assertAlmostEqual(d['amplitude_GHz'], .03*(1+ds['drive_gain_fraction']['q0']))
        self.assertEqual(d['phase_rad'], ds['drive_phase_rad']['q0'])
        ro = complex(*realized['measurement']['instrument']['channels'][0]['drive_amplitude_sqrt_photons_per_ns'])
        self.assertAlmostEqual(ro, .01*np.exp(1j*ds['readout_phase_rad']['r_q0']))
        tls = realized['noise']['modes']['q0']['two_level_defects'][0]
        self.assertAlmostEqual(tls['frequency_GHz']-5., ds['defect_frequency_GHz']['q0:0'])
        self.assertEqual(record['realized_request_sha256'], digest(realized))

    def test_api_job_resume_and_shot_drift(self):
        req = drift_request()
        req.pop('measurement')
        req['drift']['rms'].pop('readout_phase_rad')
        req['program'] = {'operations': [{'op': 'evolve', 'schedule': req.pop('schedule')},
                                         {'op': 'wait', 'duration_ns': .1}]}
        req = bind_calibration(req, source='synthetic reference', achieved_metrics={})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            concrete, rec = realize_drift(req)
            self.assertIsNone(concrete['calibration'])
            expected = run_request(concrete, root/'concrete')
            job = run_request(req, root/'job')
            self.assertEqual(job['summary'], expected['summary'])
            self.assertEqual(job['drift'], rec)
            self.assertEqual(load_model(root/'job').identity(), load_model(root/'concrete').identity())
            run_request(req, root/'checkpoint', stop_after_stages=1)
            resumed = run_request(req, root/'resume', resume_from=root/'checkpoint')
            self.assertEqual(resumed['drift'], job['drift'])
            for original, replay in zip(job['trace'], resumed['trace'], strict=True):
                self.assertEqual([e['quantum_jumps'] for e in original['evolution']],
                                 [e['quantum_jumps'] for e in replay['evolution']])
            original, replay = job['summary'].copy(), resumed['summary'].copy()
            # These observables project onto the encoding with a BLAS reduction;
            # subtraction from unit survival exposes roundoff in tiny leakage.
            for key in ('selected_encoding_survival', 'mean_dressed_computational_leakage'):
                np.testing.assert_allclose(replay.pop(key), original.pop(key), rtol=0., atol=8*np.finfo(float).eps)
            self.assertEqual(replay, original)
            req['shots'] = 3
            sampled_job = run_request(req, root/'sampledjob')
            self.assertEqual(sampled_job['drift']['offsets'], job['drift']['offsets'])
            req['drift']['scope'] = 'shot'
            sampled = run_request(req, root/'sampled')
            records = sampled['sampling']['drift']
            for i, record in enumerate(records):
                self.assertEqual(record['offsets'], realize_drift(req, index=i)[1]['offsets'])
            self.assertEqual(len({r['model_sha256'] for r in records}), 3)

    def test_invalid_cutoffs_rejected_at_plan(self):
        req = drift_request()
        req['drift']['frequency_band_Hz'][1] = 51.
        with self.assertRaisesRegex(ValueError, 'Nyquist'):
            plan_request(req)
