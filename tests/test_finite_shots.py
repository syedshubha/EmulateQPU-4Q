from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jsonschema
import numpy as np

from emulateqpu import example, run_request
from emulateqpu.contracts import schema
from emulateqpu.io import inspect_result
from emulateqpu.planner import plan_request


def _one_qubit():
    r = example()
    r['device']['cell'].update(mode_labels=['q0'], mode_roles=['data'], EC_matrix_GHz=[[.24]],
                               EJ_idle_GHz=[16.], idle_flux_Phi0=[0.], lines={})
    r['device']['topology'] = []
    r['model'].update(dimensions=[3], encoding={'kind':'dressed', 'labels':['0', '1']})
    r['initial']['labels'] = ['0']
    del r['schedule'], r['measurement']
    r['observables'] = ['measurement', 'populations']
    return r


class ShotTests(unittest.TestCase):
    def test_repeated_joint_measurements_use_one_branch_and_budget_states(self):
        r = example('four-qubit')
        del r['schedule']
        measurement = r.pop('measurement')
        r['program'] = {'operations':[dict(measurement, op='measure', key=str(k)) for k in range(6)]}
        with self.assertRaisesRegex(ValueError, 'branches'):
            plan_request(r)
        r.update(shots=3)
        r['resources']['max_branches'] = 1
        self.assertEqual(plan_request(r)['branches_upper_bound'], 1)
        with TemporaryDirectory() as d:
            result = run_request(r, Path(d)/'r')
            persisted = inspect_result(Path(d)/'r')
            jsonschema.validate(persisted, schema('result'))
            self.assertEqual(persisted['sampling']['records'], result['sampling']['records'])
            self.assertEqual(persisted['sampling']['iq'], [{}, {}, {}])
            for row in result['sampling']['records']:
                self.assertEqual(set(row.values()), {'1000'})
            with np.load(Path(d)/'r'/'shot_states.npz', allow_pickle=False) as states:
                self.assertEqual(len(states), 9)
        r['shots'] = 100000
        with self.assertRaisesRegex(ValueError, 'budget'):
            plan_request(r)

    def test_classified_iq_counts_match_reference_and_control_feedback(self):
        r = _one_qubit()
        # At zero drive and an explicitly declared classifier, the vacuum IQ is CN(0,1).
        measure = dict(op='measure', key='m', qubits=['q0'], instrument={
            'model':'dispersive_qnd_heterodyne', 'duration_ns':.1, 'drive_duration_ns':0.,
            'classifier':{'0':{'angle_rad':0., 'threshold':.25}}})
        r['program'] = {'operations':[measure, dict(op='virtual_z', qubit='q0', angle_rad=.7,
                                                    condition={'key':'m', 'equals':'1'})]}
        with TemporaryDirectory() as d:
            exact = run_request(r, Path(d)/'reference')['summary']
            r.update(shots=256)
            r['observables'].append('states')
            result = run_request(r, Path(d)/'sample')
            self.assertEqual(result['status'], 'PASS')
            data = result['sampling']
            self.assertAlmostEqual(data['counts']['m']['1']/256, exact['branch_probabilities'][1], delta=.1)
            for row, points in zip(data['records'], data['iq'], strict=True):
                self.assertEqual(row['m'], str(int(points['m']['real'][0] > .25)))
            with np.load(Path(d)/'sample'/'shot_states.npz') as states:
                for i, row in enumerate(data['records']):
                    self.assertAlmostEqual(states[f'shot_{i}_frame'][0], -.7*int(row['m']))
            r['shots'] = 5
            repeated = run_request(r, Path(d)/'repeat')['sampling']
            self.assertEqual(repeated['iq'], data['iq'][:5])

    def test_continuous_and_unconditional_windows_have_no_digitized_counts(self):
        r = _one_qubit()
        r['shots'] = 4
        def window(key, outcome):
            return dict(op='measure', key=key, qubits=['q0'], instrument=dict(
                model='dispersive_qnd_heterodyne', duration_ns=.1, drive_duration_ns=0., outcome=outcome))
        r['program'] = {'operations':[window('idle', 'unconditional'), window('z', 'record')]}
        with TemporaryDirectory() as d:
            sample = run_request(r, Path(d)/'r')['sampling']
            self.assertEqual(sample['counts'], {})
            self.assertEqual(sample['joint_counts'], [])
            self.assertEqual(sample['records'], [{}]*4)
            self.assertTrue(all(set(iq) == {'z'} for iq in sample['iq']))
        r['program']['operations'][1]['instrument']['record'] = {'real':[0.], 'imag':[0.]}
        with self.assertRaisesRegex(ValueError, 'fresh IQ'):
            plan_request(r)

    def test_shared_port_records_and_memory_on_full_chain(self):
        r = example('four-qubit')
        del r['schedule'], r['measurement']
        r['model']['excitation_cap'] = None
        r['shots'] = 2
        r['noise'] = dict(model='local_markov_trajectories', modes={'q0':{'T1_ns':20000.}})
        poles = [dict(name=name, frequency_GHz=6.5, energy_decay_per_ns=.1, levels=2,
                      dispersive_shifts_MHz={'q0':[0., -2., -4.]}) for name in ('a','b')]
        spec = dict(representation='fock_trajectory', poles=poles, step_ns=.05,
                    shared_feedline={name:{'rate_per_ns':.08} for name in ('a','b')})
        inst = dict(model='persistent_dispersive', outcome='classified', duration_ns=.1,
                    drives=[{'resonator':'a', 'frequency_GHz':6.5, 'amplitude_sqrt_photons_per_ns':.12}],
                    receiver={'port':'shared','angle_rad':0.,'threshold':0.})
        r['program'] = dict(readout_memory=spec, operations=[
            dict(op='measure', key='m', qubits=['q0'], instrument=inst),
            dict(op='wait', duration_ns=.05, condition={'key':'m','equals':'1'}),
            dict(op='observe', label='remaining')])
        plan = plan_request(r)
        self.assertEqual(plan['estimates']['readout_joint_dimension'], 2187*4)
        with TemporaryDirectory() as d:
            data = run_request(r, Path(d)/'r')['sampling']
        for i, row in enumerate(data['records']):
            self.assertEqual(row['m'], str(int(data['iq'][i]['m']['real'][0] > 0)))
            self.assertGreater(data['observations'][i][0]['branches'][0]['readout_photons']['a']['mean_photons'], 0.)

    def test_shared_loss_preserves_dark_superposition_in_exact_reference(self):
        from emulateqpu._engine.model import build_model
        from emulateqpu._engine.readout_memory import build_readout_memory
        r = _one_qubit()
        model = build_model(r['device']['cell'], (3,), None)
        poles = [dict(name=name, frequency_GHz=6.5, energy_decay_per_ns=.2, levels=2) for name in ('a','b')]
        spec = dict(poles=poles, shared_feedline={name:{'rate_per_ns':.2} for name in ('a','b')})
        memory = build_readout_memory(model, spec)
        for sign in (1., -1.):
            psi = np.zeros(memory.dimension)
            psi[1:3] = np.array([1., sign])/np.sqrt(2)
            rho, evidence = memory.evolve(np.outer(psi, psi), {'duration_ns':1., 'flux':[], 'drives':[]}, 0.)
            population = rho[1,1].real+rho[2,2].real
            self.assertAlmostEqual(population, np.exp(-.4) if sign > 0. else 1., places=8)
            self.assertAlmostEqual(evidence['emitted_photons']['shared'], 1.-population, places=8)

    def test_trajectory_mean_recovers_density_with_circuit_relaxation(self):
        r = _one_qubit()
        r['initial']['labels'] = ['1']
        r['noise'] = dict(model='local_markov_trajectories', modes={'q0':{'T1_ns':1.}})
        spec = dict(poles=[dict(name='a', frequency_GHz=6.5, energy_decay_per_ns=.2, levels=2)])
        r['program'] = dict(readout_memory=spec, operations=[dict(op='wait', duration_ns=.4)])
        with TemporaryDirectory() as d:
            exact = run_request(r, Path(d)/'exact')['summary']['bare_level_populations']['q0']
            r['shots'] = 150
            spec.update(representation='fock_trajectory', step_ns=.04)
            sampled = run_request(r, Path(d)/'sample')['summary']['bare_level_populations']['q0']
        self.assertAlmostEqual(sampled[1], exact[1], delta=.065)
