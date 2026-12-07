"""Coherent persistent readout phase, carryover, and labelled-input checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from emulateqpu._engine.evolve import propagate_states
from emulateqpu._engine.measurement import process_blocks
from emulateqpu._engine.model import build_model
from emulateqpu._engine.program import run_program
from emulateqpu.api import load_model, load_result, resume_request, run_request
from emulateqpu.contracts import example_request, validate_request
from emulateqpu.gate_demo import gate_demo_request
from emulateqpu.gates import demo_calibrations
from emulateqpu.planner import plan_request


def _poles(levels=None):
    pole1 = dict(name='r_q0', frequency_GHz=6.5, energy_decay_per_ns=.09, input_decay_per_ns=.06,
                 dispersive_shifts_MHz={'q0': [0., -17., -34.]})
    pole2 = dict(name='r_aux', frequency_GHz=6.506, energy_decay_per_ns=.14, input_decay_per_ns=.08,
                 dispersive_shifts_MHz={'q0': [0., 7., 14.]})
    if levels:
        pole1['levels'] = levels
        pole2['levels'] = levels
    return [pole1, pole2]


def _paired_windows(amplitude):
    # One source tone couples to both poles, with a fixed relative transfer phase.
    windows = []
    for key, phase in [('first', 0.), ('second', .7)]:
        drives = [dict(resonator=name, frequency_GHz=6.5,
                       amplitude_sqrt_photons_per_ns=amplitude*transfer, phase_rad=phase+offset)
                  for name, transfer, offset in [('r_q0', 1., 0.), ('r_aux', .5, -.3)]]
        windows.append(dict(op='measure', key=key, qubits=['q0'], instrument=dict(
            model='persistent_dispersive', duration_ns=5., drive_duration_ns=4.5, drives=drives)))
    return [windows[0], {'op': 'wait', 'duration_ns': 3.}, {'op': 'observe', 'label': 'carryover'}, windows[1]]


def _single_circuit_request():
    request = example_request()
    request['device']['cell'].update(mode_labels=['q0'], mode_roles=['data'], EC_matrix_GHz=[[.24]], EJ_idle_GHz=[16.],
                                     idle_flux_Phi0=[0.], lines={})
    request['device']['topology'] = []
    request['model'].update(dimensions=[3], encoding={'kind': 'dressed', 'labels': ['0', '1']})
    request['initial']['labels'] = ['0', '1']
    request.pop('schedule')
    request['measurement'] = None
    request['program'] = dict(readout_memory=dict(representation='coherent_dressed', poles=_poles()),
                              operations=_paired_windows(.025))
    return request


def _spectator_program(model, *, tolerance=.05, spectator_shift=.4):
    pole = dict(name='r_q0', frequency_GHz=6.5, energy_decay_per_ns=.1, input_decay_per_ns=.06,
                dispersive_shifts_MHz={'q0': [0., -15., -30.], 'q1': [0., spectator_shift, 2*spectator_shift]})
    frequency = model.encoded_energies[1]-model.encoded_energies[0]
    drive = dict(mode='q1', frequency_GHz=frequency, amplitude_GHz=.04, envelope='cosine')
    tone = dict(resonator='r_q0', frequency_GHz=6.5, amplitude_sqrt_photons_per_ns=.12)
    simultaneous = dict(op='measure', key='readout', qubits=['q0'],
                        instrument=dict(model='persistent_dispersive', duration_ns=8., drives=[tone]),
                        concurrent=dict(duration_ns=8., drives=[drive]))
    later = dict(op='evolve', schedule=dict(duration_ns=8., drives=[{**drive, 'phase_rad': .7}]))
    return dict(initial=dict(kind='dressed_superposition', amplitudes={s: .5 for s in ('00', '01', '10', '11')}),
                readout_memory=dict(representation='coherent_dressed', poles=[pole],
                                    spectator_gates=dict(qubits=['q1'], max_omitted_action=tolerance)),
                operations=[simultaneous, {'op': 'observe', 'label': 'ringup'}, later],
                solver=dict(rtol=1e-12, atol=1e-14))


class CoherentReadoutTests(unittest.TestCase):
    def test_two_linear_poles_match_fock_joint_phase_and_populations(self):
        request = _single_circuit_request()
        model = build_model(request['device']['cell'], [3])
        coherent = request['program']
        coherent['initial'] = {'kind': 'dressed_superposition', 'amplitudes': {'0': np.sqrt(.5), '1': np.sqrt(.5)}}
        coherent['solver'] = {'rtol': 1e-12, 'atol': 1e-14}
        exact = deepcopy(coherent)
        exact['readout_memory'] = {'poles': _poles(5)}
        with threadpool_limits(limits=1):
            wanted = run_program(model, exact)
            actual = run_program(model, coherent)
        np.testing.assert_allclose(actual['branches'][0].density(), wanted['branches'][0].density(), atol=2e-9, rtol=0.)
        for name in ('r_q0', 'r_aux'):
            self.assertAlmostEqual(actual['readout_photons'][0][name]['mean_photons'],
                                   wanted['readout_photons'][0][name]['mean_photons'], places=8)
            self.assertGreater(actual['observations'][0]['branches'][0]['readout_photons'][name]['mean_photons'], 0.)
        kernel = np.exp(actual['coherent_readout_state']['log_kernel'][0, 1])
        self.assertLess(abs(kernel), .9999)
        self.assertGreater(abs(kernel.imag), 1e-4)

    def test_checkpoint_preserves_common_fields_and_labelled_input_channel(self):
        request = _single_circuit_request()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            whole = run_request(request, root / 'whole')
            cut = run_request(request, root / 'cut', stop_after_stages=1)
            resumed = resume_request(root / 'cut', root / 'resumed')
            self.assertEqual((whole['status'], cut['status'], resumed['status']), ('PASS', 'CHECKPOINTED', 'PASS'))
            with np.load(root / 'whole' / 'readout_states.npz') as original, np.load(
                    root / 'resumed' / 'readout_states.npz') as replay:
                np.testing.assert_array_equal(original['amplitudes'], replay['amplitudes'])
                np.testing.assert_array_equal(original['log_kernel'], replay['log_kernel'])
            _, branches = load_result(root / 'resumed')
            self.assertEqual(branches[0].block, 2)
            self.assertEqual(whole['readout']['branch_input_photons'], resumed['readout']['branch_input_photons'])
            inputs = whole['readout']['branch_input_photons'][0]
            self.assertNotAlmostEqual(inputs[0]['r_aux'], inputs[1]['r_aux'], places=7)

    def test_uncapped_four_qubit_program_drives_two_poles_and_drag_spectator(self):
        request = gate_demo_request()
        labels = request['initial']['labels']
        request.pop('schedule')
        gate = next(row for row in demo_calibrations()['gates'] if row['gate'] == 'x' and row['qubits'] == ['q1'])
        schedule = gate['schedule']
        poles = _poles()
        poles[1]['dispersive_shifts_MHz'] = {'q0': [0., -1., -2.], 'q1': [0., .3, .6]}
        operations = _paired_windows(.11)
        operations[0]['concurrent'] = schedule
        operations[0]['instrument'].update(duration_ns=schedule['duration_ns'], drive_duration_ns=22.)
        request['program'] = dict(readout_memory=dict(representation='coherent_dressed', poles=poles,
                                                       spectator_gates=dict(qubits=['q1'], max_omitted_action=1.)),
                                  operations=operations)
        plan = plan_request(request)
        self.assertEqual(plan['dimension'], 2187)
        self.assertEqual(plan['state_columns'], 16)
        self.assertEqual(plan['estimates']['readout_dressed_states'], 24)
        self.assertNotIn('readout_joint_dimension', plan['estimates'])
        capped_request = deepcopy(request)
        capped_request['model']['excitation_cap'] = 4
        with self.assertRaisesRegex(ValueError, 'cap excludes required spectator level-2 states'):
            plan_request(capped_request)
        isolated_gate = deepcopy(request['program'])
        isolated_gate['operations'] = isolated_gate['operations'][:1]
        for pole in isolated_gate['readout_memory']['poles']:
            pole['dispersive_shifts_MHz'] = {}
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            result = run_request(request, output)
            model = load_model(output)
            _, branches = load_result(output)
            with threadpool_limits(limits=1):
                reference = propagate_states(model, schedule, model.encoding[:, :1], rtol=1e-8, atol=1e-10)['final']
                flipped = model.encoding[:, labels.index('0100')].conj()
                population = sum(abs(flipped @ block[:, 0])**2 for block in process_blocks(branches[0]))
                isolated = run_program(model, isolated_gate, process_inputs=model.encoding)
                retention = sum(np.linalg.norm(model.encoding.conj().T @ block)**2
                                for block in process_blocks(isolated['branches'][0]))
        self.assertAlmostEqual(1. - retention/len(labels), gate['metrics']['mean_leakage'], delta=1e-7)
        event = isolated['trace'][0]['evolution'][0]['spectator_gate_approximation']
        self.assertEqual(event['inter_sector_microwave_action_bound'], 0.)
        self.assertAlmostEqual(population, abs(flipped @ reference[:, 0])**2, delta=4e-4)
        self.assertEqual(result['status'], 'PASS')
        basis = result['readout']['basis']
        self.assertEqual(basis['circuit_dimension'], 2187)
        self.assertEqual(basis['dressed_labels'], labels + basis['added_spectator_labels'])
        self.assertEqual(basis['added_spectator_labels'], [label[:1] + '2' + label[2:] for label in labels if label[1] == '0'])
        self.assertEqual(result['readout']['input_labels'], labels)
        self.assertGreater(result['summary']['mean_dressed_computational_leakage'], 5e-9)
        self.assertLess(result['summary']['mean_dressed_computational_leakage'], 2e-5)
        carryover = result['observations'][0]['branches'][0]['readout_input_photons']
        self.assertEqual(len(carryover), 16)
        self.assertTrue(all(values['r_q0'] > .001 and values['r_aux'] > .001 for values in carryover))

    def test_unsupported_transitions_active_controls_and_basis_are_rejected(self):
        request = _single_circuit_request()
        request['program']['readout_memory']['transitions'] = [dict(qubit='q0')]
        with self.assertRaisesRegex(ValueError, 'measurement-induced transitions'):
            validate_request(request)
        request = _single_circuit_request()
        request['program']['operations'].append({'op': 'evolve', 'schedule': {'duration_ns': 1., 'drives': [{}]}})
        with self.assertRaisesRegex(ValueError, 'only before the first readout'):
            validate_request(request)
        request = _single_circuit_request()
        request['model']['encoding']['kind'] = 'bare'
        with self.assertRaisesRegex(ValueError, 'requires a dressed encoding'):
            validate_request(request)

    def test_input_projection_guard_accounts_for_a_declared_small_leakage(self):
        request = _single_circuit_request()
        model = build_model(request['device']['cell'], [3])
        program = request['program']
        vector = [np.sqrt(1.-9e-6), 0., .003]
        program['initial'] = dict(kind='vector', real=vector, imag=[0., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'leaves the dressed subspace'):
            run_program(model, program)
        program['readout_memory']['projection_amplitude_tolerance'] = .004
        accepted = run_program(model, program)
        self.assertAlmostEqual(accepted['compression_discarded_trace'], 9e-6, places=13)
        self.assertLess(accepted['probability_balance_error'], 1e-12)

    def test_real_microwave_preparation_uses_the_default_projection_bound(self):
        request = _single_circuit_request()
        model = build_model(request['device']['cell'], [3])
        pulse = dict(mode='q0', frequency_GHz=model.encoded_energies[1]-model.encoded_energies[0],
                     amplitude_GHz=.02, envelope='cosine')
        schedule = dict(duration_ns=24., drives=[pulse])
        program = request['program']
        program['operations'].insert(0, dict(op='evolve', schedule=schedule))
        with threadpool_limits(limits=1):
            result = run_program(model, program)
            prepared = propagate_states(model, schedule, model.encoding[:, :1])['final']
        leakage = np.linalg.norm(prepared-model.encoding@(model.encoding.conj().T@prepared))
        self.assertGreater(leakage, 1e-8)
        self.assertLess(leakage, 1e-3)
        event = result['trace'][1]['evolution'][0]['dressed_readout_projection']
        self.assertAlmostEqual(event['maximum_removed_amplitude'], leakage, places=11)
        self.assertAlmostEqual(event['discarded_input_trace'], leakage**2, places=13)

    def test_concurrent_and_later_spectator_microwaves_match_finite_fock(self):
        cell = _single_circuit_request()['device']['cell']
        cell.update(mode_labels=['q0', 'q1'], mode_roles=['data', 'data'], EC_matrix_GHz=[[.24, 0.], [0., .26]],
                    EJ_idle_GHz=[16., 18.], idle_flux_Phi0=[0., 0.])
        model = build_model(cell, [3, 3])
        approximate = _spectator_program(model)
        exact = deepcopy(approximate)
        exact['readout_memory'] = {'poles': [{**exact['readout_memory']['poles'][0], 'levels': 6}]}
        zero_stark = _spectator_program(model, spectator_shift=0.)
        checkpoints = []
        with threadpool_limits(limits=1):
            actual = run_program(model, approximate, checkpoint_callback=checkpoints.append)
            resumed = run_program(model, approximate, resume_state=checkpoints[0])
            reference = run_program(model, exact)
            no_shift = run_program(model, zero_stark)
        measured = actual['branches'][0].density()
        leaked = model.basis.states[:, 1] == 2
        self.assertGreater(np.sum(np.diag(measured).real[leaked]), 1e-4)
        self.assertEqual(actual['readout_basis']['added_spectator_labels'], ['02', '12'])
        np.testing.assert_allclose(resumed['branches'][0].density(), measured, rtol=0., atol=1e-13)
        difference = measured-reference['branches'][0].density()
        without_stark = no_shift['branches'][0].density()-reference['branches'][0].density()
        observed_error = np.linalg.norm(difference, ord='nuc')
        ground_sector = model.encoding[:, :2]
        events = [actual['trace'][i]['evolution'][0]['spectator_gate_approximation'] for i in (0, 2)]
        self.assertTrue(all(record['projected_microwave'] for record in events))
        self.assertTrue(all(record['spectator_photon_fluctuation_action_bound'] > 0. for record in events))
        self.assertLess(observed_error, 2*sum(record['in_encoding_omitted_action_bound'] for record in events))
        self.assertTrue(all(record['out_of_encoding_microwave_action_bound'] < 1e-12 for record in events))
        self.assertLess(np.linalg.norm(ground_sector.conj().T@difference@ground_sector, ord='nuc'),
                        .15*np.linalg.norm(ground_sector.conj().T@without_stark@ground_sector, ord='nuc'))
        first = actual['observations'][0]['branches'][0]['readout_photons']['r_q0']['mean_photons']
        self.assertGreater(first, actual['readout_photons'][0]['r_q0']['mean_photons'])
        self.assertLess(actual['probability_balance_error'], 1e-9)
        guard = _spectator_program(model, spectator_shift=30.)
        with self.assertRaisesRegex(ValueError, 'omitted action.*max_omitted_action'):
            run_program(model, guard)
        guard = _spectator_program(model)
        guard['operations'][2]['schedule']['drives'][0]['mode'] = 'q0'
        with self.assertRaisesRegex(ValueError, 'must target a declared spectator'):
            run_program(model, guard)

    def test_dressed_projection_branches_keep_their_input_probabilities(self):
        request = _single_circuit_request()
        program = request['program']
        projection = dict(op='measure', key='before', qubits=['q0'],
                          instrument=dict(model='ideal_projective', basis='dressed_computational'))
        program['operations'].insert(0, projection)
        program['operations'].append({**projection, 'key': 'after'})
        with TemporaryDirectory() as directory:
            result = run_request(request, Path(directory) / 'run')
        self.assertEqual(result['status'], 'PASS')
        for record, trace in zip(result['summary']['measurement_records'],
                                 result['summary']['branch_probabilities'], strict=True):
            expected = float(record['before'] == record['after'] and record['before'] in ('0', '1'))
            self.assertAlmostEqual(trace, expected, places=12)
